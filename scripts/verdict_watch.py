#!/usr/bin/env python3
"""Watch committed verdicts for change against a stored baseline.

verdict_interpretation.py renders the full decision sheet from committed
evidence, but nothing answers the endgame question "what changed since I
last looked?" — with the box draining the sprint and verdicts landing as
commits, the operator would have to re-read the whole sheet after every
`git pull` to spot a newly decided gate.

This script snapshots the committed verdict state (per-gate status,
verdict, config and verdict-file SHA256; per-compare status and log
SHA256; the resolved submission config per incumbent family under the
same promotion rule as the decision sheet; orphan verdicts) and diffs it
against a baseline snapshot stored in the repo
(results/verdict-snapshot.json). New decisions are named with their
consequence (ACCEPT promotes its config for the family; REJECT /
INCONCLUSIVE leave the incumbent standing), resolved-config changes are
called out old -> new, and a verdict file whose bytes changed without a
verdict change is flagged (committed verdicts should be immutable).

Usage:
    uv run python scripts/verdict_watch.py [--root PATH]
        check against the baseline; exit 0 = no changes, 2 = changes
    uv run python scripts/verdict_watch.py --write-baseline
        (re)write the baseline from the current committed state
    uv run python scripts/verdict_watch.py --json
        print the current snapshot as JSON

Exit code 1 is an error (missing or unreadable baseline); a missing or
malformed tasks.json is a hard error via gate_status.inventory, mirroring
the other verdict tools. Nothing is uploaded or submitted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gate_status import inventory
from verdict_interpretation import (
    INCUMBENT_CONFIG,
    _committed_path,
    _family,
    _load_verdict,
    _task_extras,
)

SCHEMA = 1
DEFAULT_BASELINE = Path("results") / "verdict-snapshot.json"
CONFLICT = "CONFLICT"


def _sha256_file(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def snapshot(root: Path) -> dict:
    """Machine-readable committed verdict state for `root`."""
    inv = inventory(root)
    extras = _task_extras(root)

    gates: dict[str, dict] = {}
    accepts: dict[str, list[str]] = {}
    families: set[str] = set()
    for row in inv["rows"]:
        if row["kind"] != "gate":
            continue
        family = _family(row["incumbent_dir"])
        families.add(family)
        name = row["name"]
        verdict = None
        config = extras.get(row["task_id"], {}).get("config")
        if row["status"] == "DECIDED":
            report = _load_verdict(root, name)
            if report is not None:
                verdict = report.get("verdict")
                config = report.get("config") or config
        gates[name] = {
            "family": family,
            "status": row["status"],
            "verdict": verdict,
            "config": config,
            "verdict_sha256": _sha256_file(root / "results" / "gates" / f"{name}.json"),
        }
        if verdict == "ACCEPT":
            accepts.setdefault(family, []).append(config or "?")

    compares: dict[str, dict] = {}
    for row in inv["rows"]:
        if row["kind"] != "compare":
            continue
        extra = extras.get(row["task_id"], {})
        family = _family(extra.get("incumbent_dir", "?"))
        log_sha = None
        if row["compare_dir"]:
            log = _committed_path(root, row["compare_dir"]) / "compare.log"
            log_sha = _sha256_file(log)
        compares[row["name"]] = {
            "family": family,
            "status": row["status"],
            "log_sha256": log_sha,
        }

    # Same promotion rule as verdict_interpretation.interpret: one ACCEPT
    # promotes its config, two or more conflict (never silently picked),
    # none leaves the incumbent config standing.
    resolved: dict[str, str] = {}
    for family in sorted(families):
        fam_accepts = accepts.get(family, [])
        if len(fam_accepts) > 1:
            resolved[family] = CONFLICT
        elif len(fam_accepts) == 1:
            resolved[family] = fam_accepts[0]
        else:
            resolved[family] = INCUMBENT_CONFIG

    state = {
        "schema": SCHEMA,
        "gates": gates,
        "compares": compares,
        "resolved": resolved,
        "orphans": list(inv["orphans"]),
    }
    canonical = json.dumps(state, sort_keys=True, separators=(",", ":"))
    state["fingerprint"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return state


def _consequence(entry: dict) -> str:
    verdict = entry.get("verdict")
    if verdict == "ACCEPT":
        return f"PROMOTE {entry.get('config') or '?'} for {entry['family']}"
    if verdict in ("REJECT", "INCONCLUSIVE"):
        return "incumbent stands"
    return "unresolved"


def diff(baseline: dict, current: dict) -> list[str]:
    """Human-readable change lines; empty list means no changes."""
    lines: list[str] = []

    base_gates = baseline.get("gates", {})
    cur_gates = current.get("gates", {})
    for name in sorted(set(base_gates) | set(cur_gates)):
        old = base_gates.get(name)
        new = cur_gates.get(name)
        if old is None:
            lines.append(f"NEW GATE {name} [{new['family']}] {new['status']}")
            continue
        if new is None:
            lines.append(f"GATE REMOVED {name} [{old['family']}] (was {old['status']})")
            continue
        if old["status"] != "DECIDED" and new["status"] == "DECIDED":
            lines.append(
                f"NEW DECISION {name} [{new['family']}] {new['verdict']} — {_consequence(new)}"
            )
        elif old["status"] != new["status"]:
            lines.append(
                f"STATUS CHANGE {name} [{new['family']}] {old['status']} -> {new['status']}"
            )
        elif old.get("verdict") != new.get("verdict"):
            lines.append(
                f"VERDICT CHANGED {name} [{new['family']}] "
                f"{old.get('verdict')} -> {new.get('verdict')} — {_consequence(new)}"
            )
        elif old.get("verdict_sha256") != new.get("verdict_sha256"):
            lines.append(
                f"VERDICT FILE CHANGED {name} [{new['family']}] bytes differ, "
                f"verdict still {new.get('verdict')} — committed verdicts should be immutable"
            )

    base_cmps = baseline.get("compares", {})
    cur_cmps = current.get("compares", {})
    for name in sorted(set(base_cmps) | set(cur_cmps)):
        old = base_cmps.get(name)
        new = cur_cmps.get(name)
        if old is None:
            lines.append(f"NEW COMPARE {name} [{new['family']}] {new['status']}")
            continue
        if new is None:
            lines.append(f"COMPARE REMOVED {name} [{old['family']}] (was {old['status']})")
            continue
        if old["status"] != "RAN" and new["status"] == "RAN":
            lines.append(f"NEW COMPARE RAN {name} [{new['family']}]")
        elif old["status"] != new["status"]:
            lines.append(
                f"COMPARE STATUS CHANGE {name} [{new['family']}] {old['status']} -> {new['status']}"
            )
        elif old.get("log_sha256") != new.get("log_sha256"):
            lines.append(f"COMPARE LOG CHANGED {name} [{new['family']}] bytes differ")

    base_res = baseline.get("resolved", {})
    cur_res = current.get("resolved", {})
    for family in sorted(set(base_res) | set(cur_res)):
        old = base_res.get(family)
        new = cur_res.get(family)
        if old != new:
            lines.append(f"RESOLVED CONFIG {family}: {old} -> {new}")

    base_orphans = set(baseline.get("orphans", []))
    cur_orphans = set(current.get("orphans", []))
    for name in sorted(cur_orphans - base_orphans):
        lines.append(f"NEW ORPHAN VERDICT {name} (no queued gate task)")
    for name in sorted(base_orphans - cur_orphans):
        lines.append(f"ORPHAN VERDICT GONE {name}")

    return lines


def _summary(state: dict) -> str:
    gates = state["gates"]
    decided = sum(1 for g in gates.values() if g["status"] == "DECIDED")
    ran = sum(1 for c in state["compares"].values() if c["status"] == "RAN")
    resolved = ", ".join(f"{fam}={cfg}" for fam, cfg in sorted(state["resolved"].items()))
    return (
        f"gates decided {decided}/{len(gates)}, compares ran "
        f"{ran}/{len(state['compares'])}; resolved: {resolved}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="repo root (default: parent of scripts/)",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help=f"baseline snapshot path (default: <root>/{DEFAULT_BASELINE})",
    )
    parser.add_argument(
        "--write-baseline",
        action="store_true",
        help="write the current snapshot as the baseline and exit",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="print the current snapshot as JSON and exit",
    )
    args = parser.parse_args(argv)

    baseline_path = args.baseline or (args.root / DEFAULT_BASELINE)
    current = snapshot(args.root)

    if args.json:
        sys.stdout.write(json.dumps(current, indent=2, sort_keys=True) + "\n")
        return 0

    if args.write_baseline:
        baseline_path.parent.mkdir(parents=True, exist_ok=True)
        baseline_path.write_text(
            json.dumps(current, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(f"baseline written: {baseline_path} (fingerprint {current['fingerprint']})")
        print(_summary(current))
        return 0

    try:
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(
            f"error: cannot read baseline {baseline_path}: {exc}\n"
            "create one with: uv run python scripts/verdict_watch.py --write-baseline",
            file=sys.stderr,
        )
        return 1
    if not isinstance(baseline, dict) or baseline.get("schema") != SCHEMA:
        print(f"error: baseline {baseline_path} has unsupported schema", file=sys.stderr)
        return 1

    changes = diff(baseline, current)
    if not changes:
        print(f"NO CHANGES since baseline (fingerprint {current['fingerprint']})")
        print(_summary(current))
        return 0
    print(f"CHANGES since baseline ({len(changes)}):")
    for line in changes:
        print(f"  {line}")
    print(_summary(current))
    print("next: uv run python scripts/verdict_interpretation.py for the full decision sheet")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
