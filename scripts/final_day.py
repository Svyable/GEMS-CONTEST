#!/usr/bin/env python3
"""Final-day runbook: one command for the Dec 3 submission sequence.

Steps 56-58 rehearsed every link of the endgame separately (verdict
interpretation, the sheet's exact train+validate commands, the
overlap/patch invariant), but on Dec 3 the sequence itself would still
be run by hand under time pressure: read the sheet, pick a family,
check the data files are where the commands expect them, run train,
run validate, eyeball the result. This script composes that sequence
into one checked path:

- default (check): resolve the decision sheet, then audit every
  precondition the printed commands rely on — resolved config files,
  --features/--labels/--template paths, output dirs, and that the
  validate command targets the file the train command writes.
  Blockers are named, never silently skipped.
- --dry-run [--family F]: print the exact commands, run nothing.
- --run --family F: refuse unless that family's preconditions are
  clean, then execute train_full_map + validate_submission, hash the
  output raster, and print the upload-ready summary. The upload
  itself stays manual (DrivenData; Sven's per-action decision) — this
  script never uploads anything.

Usage:
    uv run python scripts/final_day.py [--root PATH]
    uv run python scripts/final_day.py --dry-run [--family ref-b16]
    uv run python scripts/final_day.py --run --family ref-b16
"""

from __future__ import annotations

import argparse
import hashlib
import shlex
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from verdict_interpretation import interpret

CUTOFF = datetime(2026, 12, 3, 22, 0, tzinfo=UTC)
TRAIN_BUDGET_MIN = 7  # full-map-v1 precedent: 416s MPS @ 20 epochs


def sheet_commands(root: Path) -> dict[str, dict[str, list[str]]]:
    """Parse the NEXT COMMANDS block of the decision sheet."""
    sheet = interpret(root)
    commands: dict[str, dict[str, list[str]]] = {}
    family = None
    in_block = False
    for line in sheet.splitlines():
        if line.strip() == "NEXT COMMANDS":
            in_block = True
            continue
        if not in_block:
            continue
        stripped = line.strip()
        if stripped.endswith(":") and not stripped.startswith("uv "):
            family = stripped[:-1]
            commands[family] = {}
        elif stripped.startswith("uv run python ") and family is not None:
            tokens = shlex.split(stripped)[3:]  # drop: uv run python
            script = Path(tokens[0]).name
            kind = "train" if script == "train_full_map.py" else "validate"
            commands[family][kind] = tokens
    return commands


def _flag_values(tokens: list[str]) -> dict[str, str]:
    pairs = {}
    for i, tok in enumerate(tokens):
        if tok.startswith("--") and i + 1 < len(tokens):
            pairs[tok] = tokens[i + 1]
    return pairs


def check_preconditions(
    root: Path, commands: dict[str, dict[str, list[str]]]
) -> dict[str, list[str]]:
    """Per-family blockers for the sheet's printed commands."""
    blockers: dict[str, list[str]] = {}
    for family, kinds in commands.items():
        found: list[str] = []
        train = kinds.get("train")
        validate = kinds.get("validate")
        if train is None or validate is None:
            found.append("sheet printed no complete train+validate pair")
            blockers[family] = found
            continue
        flags = _flag_values(train)
        for flag in ("--config", "--features", "--labels", "--template"):
            value = flags.get(flag)
            if value is None:
                found.append(f"train command missing {flag}")
            elif not (root / value).exists():
                found.append(f"{flag} path missing: {value}")
        output = flags.get("--output")
        if output is None:
            found.append("train command missing --output")
        else:
            parent = (root / output).parent
            if not parent.exists():
                found.append(f"output dir missing: {parent.relative_to(root)}")
        vflags = _flag_values(validate)
        if vflags.get("--submission") != output:
            found.append("validate --submission does not target the train --output")
        if vflags.get("--template") != flags.get("--template"):
            found.append("validate --template differs from train --template")
        blockers[family] = found
    return blockers


def _time_left(now: datetime) -> str:
    delta = CUTOFF - now
    if delta.total_seconds() <= 0:
        return "PAST the 2026-12-03 22:00 UTC safe cutoff"
    hours = delta.total_seconds() / 3600
    return f"{hours:.1f}h to the 2026-12-03 22:00 UTC safe cutoff"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--family", default=None)
    args = parser.parse_args(argv)
    root = args.root

    commands = sheet_commands(root)
    if not commands:
        print("ERROR: decision sheet printed no NEXT COMMANDS")
        return 1
    if args.family and args.family not in commands:
        print(f"ERROR: unknown family {args.family!r} (have: {sorted(commands)})")
        return 1
    families = [args.family] if args.family else sorted(commands)
    blockers = check_preconditions(root, commands)

    print(f"Final-day runbook — {_time_left(datetime.now(UTC))}")
    print(f"Train budget per family: ~{TRAIN_BUDGET_MIN} min (self-validating)")
    for family in families:
        kinds = commands[family]
        print(f"\n{family}:")
        for kind in ("train", "validate"):
            print(f"  {kind}: {' '.join(kinds[kind])}")
        if blockers[family]:
            for blocker in blockers[family]:
                print(f"  BLOCKER: {blocker}")
        else:
            print("  preconditions: clean")

    if args.dry_run:
        print("\nDry run — nothing executed.")
        return 0
    if not args.run:
        dirty = [f for f in families if blockers[f]]
        if dirty:
            print(f"\nNot ready: blockers in {', '.join(dirty)}")
            return 1
        print("\nReady: all preconditions clean. Re-run with --run --family <F>.")
        return 0

    if not args.family:
        print("\nERROR: --run needs --family (one submission per entity)")
        return 1
    if blockers[args.family]:
        print(f"\nRefusing to run {args.family}: preconditions not clean.")
        return 1
    kinds = commands[args.family]
    for kind in ("train", "validate"):
        print(f"\n$ {' '.join(kinds[kind])}")
        proc = subprocess.run([sys.executable, *kinds[kind]], cwd=root, check=False)
        if proc.returncode != 0:
            print(f"ERROR: {kind} exited {proc.returncode} — stopping.")
            return proc.returncode
    output = root / _flag_values(kinds["train"])["--output"]
    print(f"\nSubmission ready: {output.relative_to(root)}")
    print(f"SHA256: {_sha256(output)}")
    print("Upload is manual on DrivenData — nothing was uploaded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
