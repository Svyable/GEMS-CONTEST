#!/usr/bin/env python3
"""Turn committed gate verdicts + compare logs into the final decision sheet.

gate_status.py inventories which queued decisions have landed and
render_gate_verdict.py drafts one EXPERIMENT_LOG entry per verdict, but
nothing applies the promotion rules across all of them: which config
actually gets trained for the final submission, per incumbent family,
once the box results land. This script is that last mechanical step —
it reads only committed evidence (results/gates/<NAME>.json verdicts,
compare logs under the CMP dirs, the queued tasks) and prints:

- one block per gate: verdict, per-view delta vs required margin, and
  the consequence (ACCEPT promotes the candidate config for its
  incumbent family; REJECT / INCONCLUSIVE leave the incumbent standing);
- one block per manual compare: the parsed paired deltas and the
  stated mechanical reading (seed probe vs decided gate margins;
  schedule candidate vs its own fold noise — a recommendation only,
  since the compare scripts write no verdict);
- the resolved submission config per incumbent family, with CONFLICT
  flagged (never silently picked) when two candidates ACCEPT against
  the same incumbent — no head-to-head exists in the queue;
- the exact next commands (train_full_map + validate_submission) with
  the resolved config substituted, or the blocker when unresolved.

Incumbent families are the incumbent gate dirs (ref-b16, ref-b32,
ref-full); every family's incumbent config is configs/reference_unet.yaml
(the recorded config of every ref run manifest). A verdict whose config
disagrees with the queued gate task's config is flagged, since the
verdict would not describe the queued candidate.

Usage:
    uv run python scripts/verdict_interpretation.py [--root PATH]

Exit code is 0 whenever the sheet could be produced, even when every
decision is still pending; a missing or malformed tasks.json is a hard
error (nonzero exit), mirroring gate_status.py. Unparseable verdicts are
reported BROKEN, not silently skipped. Nothing is written.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gate_status import inventory

VIEWS = ("spatial", "fault", "trace")
INCUMBENT_CONFIG = "configs/reference_unet.yaml"

_VIEW_HEADER_RE = re.compile(r"^\[(spatial|fault|trace)\]")
_VIEW_SKIPPED_RE = re.compile(r"^  (spatial|fault|trace): SKIPPED")
_BLOCK_TITLE_RE = re.compile(r"^  ([A-Za-z][^:]*):$")
_DELTA_RE = re.compile(r"mean delta ([+-]\d+\.\d+) \((?:seed-effect|fold-delta) std (\d+\.\d+)\)")


def _tokens(cmd: str) -> list[str]:
    return cmd.split()


def _find_script_token(tokens: list[str], basename: str) -> int | None:
    for i, token in enumerate(tokens):
        if token.rsplit("/", 1)[-1] == basename:
            return i
    return None


def _task_extras(root: Path) -> dict[str, dict]:
    """Per-task fields gate_status does not carry: gate config, compare dirs."""
    tasks = json.loads((root / "scripts" / "queue" / "tasks.json").read_text(encoding="utf-8"))
    extras: dict[str, dict] = {}
    for task in tasks:
        tokens = _tokens(task.get("cmd", ""))
        idx = _find_script_token(tokens, "gate.sh")
        if idx is not None and len(tokens) > idx + 4:
            extras[task.get("id", "?")] = {"config": tokens[idx + 4]}
            continue
        for basename in ("compare_seed.sh", "compare_schedule.sh"):
            idx = _find_script_token(tokens, basename)
            if idx is not None and len(tokens) > idx + 2:
                extras[task.get("id", "?")] = {
                    "incumbent_dir": tokens[idx + 1],
                    "candidate_dir": tokens[idx + 2],
                }
                break
    return extras


def _family(incumbent_dir: str) -> str:
    return incumbent_dir.rstrip("/").rsplit("/", 1)[-1]


def _load_verdict(root: Path, name: str) -> dict | None:
    path = root / "results" / "gates" / f"{name}.json"
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return report if isinstance(report, dict) else None


def _fmt_delta(value: float) -> str:
    # Fixed 5-decimal matches the compare logs, but a nonzero delta below
    # that resolution would print as 0.00000 and read as exactly zero.
    if value != 0 and abs(value) < 5e-6:
        return f"{value:+.2g}"
    return f"{value:+.5f}"


def _fmt_view(view: dict) -> str:
    name = view.get("view", "?")
    if not view.get("comparable"):
        return f"{name} not comparable ({view.get('reason') or 'no reason recorded'})"
    delta = view.get("delta")
    margin = view.get("required_margin")
    delta_s = _fmt_delta(delta) if isinstance(delta, (int, float)) else "?"
    margin_s = f"{margin:.5f}" if isinstance(margin, (int, float)) else "?"
    won = "won" if view.get("won") else "not won"
    return f"{name} delta {delta_s} vs margin {margin_s} ({won})"


def _spatial_margin(report: dict) -> float | None:
    for view in report.get("views") or []:
        if isinstance(view, dict) and view.get("view") == "spatial" and view.get("comparable"):
            margin = view.get("required_margin")
            return float(margin) if isinstance(margin, (int, float)) else None
    return None


def _parse_compare_log(text: str) -> dict[str, dict[str, tuple[float, float]]]:
    """{view: {block title: (mean delta, std)}} from a compare_*.py log."""
    out: dict[str, dict[str, tuple[float, float]]] = {}
    view: str | None = None
    title: str | None = None
    for line in text.splitlines():
        header = _VIEW_HEADER_RE.match(line)
        if header:
            view = header.group(1)
            out.setdefault(view, {})
            title = None
            continue
        skipped = _VIEW_SKIPPED_RE.match(line)
        if skipped:
            out.setdefault(skipped.group(1), {})
            view = None
            continue
        block = _BLOCK_TITLE_RE.match(line)
        if block and view is not None:
            title = block.group(1)
            continue
        delta = _DELTA_RE.search(line)
        if delta and view is not None and title is not None:
            out[view][title] = (float(delta.group(1)), float(delta.group(2)))
    return out


def _committed_path(root: Path, queue_dir: str) -> Path:
    prefixed = root / "results" / queue_dir
    if prefixed.exists():
        return prefixed
    return root / queue_dir


def interpret(root: Path) -> str:
    inv = inventory(root)
    extras = _task_extras(root)
    lines = ["DECISION SHEET — committed verdicts only", ""]

    # --- gates -------------------------------------------------------------
    lines.append("GATES")
    accepts: dict[str, list[dict]] = {}
    decided_margins: dict[str, list[float]] = {}
    families: dict[str, dict] = {}
    for row in inv["rows"]:
        if row["kind"] != "gate":
            continue
        family = _family(row["incumbent_dir"])
        fam = families.setdefault(family, {"pending": 0, "decided": 0})
        name = row["name"]
        if row["status"] == "DECIDED":
            fam["decided"] += 1
            report = _load_verdict(root, name)
            if report is None:
                lines.append(f"  {name} [{family}] DECIDED but verdict unreadable — unresolved")
                continue
            verdict = report.get("verdict")
            views = report.get("views")
            view_s = (
                "; ".join(_fmt_view(v) for v in views if isinstance(v, dict))
                if isinstance(views, list)
                else "views malformed"
            )
            lines.append(f"  {name} [{family}] {verdict} — {view_s}")
            queued_config = extras.get(row["task_id"], {}).get("config")
            verdict_config = report.get("config") or ""
            if queued_config and verdict_config and verdict_config != queued_config:
                lines.append(
                    f"    WARNING: verdict config {verdict_config} != queued config {queued_config}"
                )
            margin = _spatial_margin(report)
            if margin is not None:
                decided_margins.setdefault(family, []).append(margin)
            if verdict == "ACCEPT":
                config = verdict_config or queued_config or "?"
                accepts.setdefault(family, []).append(
                    {"name": name, "config": config, "report": report}
                )
                lines.append(f"    -> PROMOTE {config} for {family}")
            elif verdict == "INCONCLUSIVE":
                lines.append("    -> incumbent stands (no evidence either way)")
            else:
                lines.append("    -> incumbent stands")
        elif row["status"] == "BROKEN":
            lines.append(f"  {name} [{family}] BROKEN — {row['detail']}; unresolved")
        else:
            fam["pending"] += 1
            lines.append(f"  {name} [{family}] PENDING — {row['detail']}")
    for orphan in inv["orphans"]:
        report = _load_verdict(root, orphan)
        verdict = report.get("verdict") if report else "unreadable"
        lines.append(
            f"  {orphan} [no queued gate task] {verdict} — orphan verdict, not applied to any family"
        )
    lines.append("")

    # --- compares ----------------------------------------------------------
    lines.append("COMPARES")
    for row in inv["rows"]:
        if row["kind"] != "compare":
            continue
        extra = extras.get(row["task_id"], {})
        family = _family(extra.get("incumbent_dir", "?"))
        if row["status"] != "RAN":
            lines.append(f"  {row['name']} [{family}] PENDING — {row['detail']}")
            continue
        log = _committed_path(root, row["compare_dir"]) / "compare.log"
        try:
            parsed = _parse_compare_log(log.read_text(encoding="utf-8"))
        except OSError as exc:
            lines.append(f"  {row['name']} [{family}] RAN but log unreadable: {exc}")
            continue
        for view in VIEWS:
            blocks = parsed.get(view, {})
            if not blocks:
                lines.append(f"  {row['name']} [{family}] {view}: skipped in log")
                continue
            for title, (mean_d, std_d) in blocks.items():
                lines.append(
                    f"  {row['name']} [{family}] {view} {title}: "
                    f"mean delta {mean_d:+.5f}, std {std_d:.5f}"
                )
        spatial_raw = parsed.get("spatial", {}).get("raw distance-weighted Tversky")
        if spatial_raw is None:
            lines.append("    -> no spatial raw block parsed; reading left to the human")
        elif row["name"] == "compare_seed":
            _, std_d = spatial_raw
            margins = decided_margins.get(family, [])
            if not margins:
                lines.append(
                    "    -> no decided spatial margins in this family yet; "
                    "seed-noise reading deferred"
                )
            elif std_d < min(margins):
                lines.append(
                    f"    -> seed noise ({std_d:.5f}) below smallest decided spatial margin "
                    f"in {family} ({min(margins):.5f}); single-seed watch can retire (human confirms)"
                )
            else:
                lines.append(
                    f"    -> seed noise ({std_d:.5f}) reaches decided spatial margin scale "
                    f"in {family} (smallest {min(margins):.5f}); treat near-margin verdicts with caution"
                )
        else:  # compare_schedule
            mean_d, std_d = spatial_raw
            if mean_d > 0 and mean_d > std_d:
                lines.append(
                    "    -> RECOMMENDATION: schedule candidate beats its own fold noise on "
                    "spatial; incumbency is the human's call (compares write no verdict)"
                )
            else:
                lines.append(
                    "    -> no recommendation: spatial delta within fold noise; incumbent stands"
                )
    lines.append("")

    # --- resolved config per family ---------------------------------------
    lines.append("RESOLVED SUBMISSION CONFIG")
    resolved: dict[str, str | None] = {}
    for family in sorted(families):
        fam_accepts = accepts.get(family, [])
        pending = families[family]["pending"]
        if len(fam_accepts) > 1:
            names = ", ".join(a["name"] for a in fam_accepts)
            deltas = []
            for a in fam_accepts:
                spatial = next(
                    (
                        v
                        for v in a["report"].get("views") or []
                        if isinstance(v, dict) and v.get("view") == "spatial"
                    ),
                    {},
                )
                d = spatial.get("delta")
                deltas.append(
                    f"{a['name']} {_fmt_delta(d)}" if isinstance(d, (int, float)) else a["name"]
                )
            lines.append(
                f"  {family}: CONFLICT — {names} all ACCEPT vs {family}; no head-to-head "
                f"exists, not resolved here (spatial deltas: {'; '.join(deltas)})"
            )
            resolved[family] = None
        elif len(fam_accepts) == 1:
            a = fam_accepts[0]
            lines.append(f"  {family}: {a['config']} ({a['name']} ACCEPT)")
            resolved[family] = a["config"]
        else:
            note = f"; {pending} gate(s) still pending" if pending else ""
            lines.append(f"  {family}: {INCUMBENT_CONFIG} (incumbent stands{note})")
            resolved[family] = INCUMBENT_CONFIG
    lines.append("")

    # --- next commands -----------------------------------------------------
    lines.append("NEXT COMMANDS")
    for family in sorted(resolved):
        config = resolved[family]
        if config is None:
            lines.append(f"  {family}: blocked — resolve the CONFLICT above first")
            continue
        lines.append(f"  {family}:")
        lines.append(
            "    uv run python scripts/train_full_map.py "
            "--features data/raw/gems-geodawn-numerical-features.tif "
            "--labels data/raw/existing_faults.tif "
            "--template data/raw/example_submission.tif "
            f"--config {config} "
            f"--output submissions/full-map-{family}.tif "
            f"--metrics-json runs/full-map-{family}.json"
        )
        lines.append(
            "    uv run python scripts/validate_submission.py "
            f"--submission submissions/full-map-{family}.tif "
            "--template data/raw/example_submission.tif"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="repo root (default: parent of scripts/)",
    )
    args = parser.parse_args(argv)
    sys.stdout.write(interpret(args.root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
