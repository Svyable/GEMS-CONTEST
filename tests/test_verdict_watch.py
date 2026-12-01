"""Tests for scripts/verdict_watch.py (verdict-change watcher)."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "verdict_watch.py"
SHEET = REPO / "scripts" / "verdict_interpretation.py"


def run_watch(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--root", str(root), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def make_root(tmp_path: Path, tasks: list[dict]) -> Path:
    root = tmp_path / "repo"
    (root / "scripts" / "queue").mkdir(parents=True)
    (root / "scripts" / "queue" / "tasks.json").write_text(json.dumps(tasks))
    (root / "scripts" / "queue" / "compare_seed.sh").write_text(
        "#!/bin/bash\nCMP=runs/compare/seed20260923-b16\n"
    )
    (root / "scripts" / "queue" / "compare_schedule.sh").write_text(
        "#!/bin/bash\nCMP=runs/compare/longer_schedule-b16\n"
    )
    return root


def gate_task(task_id: str, name: str, incumbent: str, cand_dir: str, config: str) -> dict:
    return {
        "id": task_id,
        "cmd": f'/workspace/gems/queue/gate.sh {name} {incumbent} {cand_dir} {config} "hypothesis"',
    }


def compare_task(task_id: str, script: str, incumbent: str, cand_dir: str) -> dict:
    return {
        "id": task_id,
        "cmd": f"/workspace/gems/queue/{script} {incumbent} {cand_dir} "
        f'runs/ref-cv runs/cand "hypothesis"',
    }


def view(name: str, delta: float, margin: float, won: bool, comparable: bool = True) -> dict:
    return {
        "view": name,
        "comparable": comparable,
        "delta": delta if comparable else None,
        "required_margin": margin if comparable else None,
        "won": won,
        "reason": "" if comparable else "missing on candidate side",
    }


def write_verdict(root: Path, name: str, verdict: str, config: str, views: list[dict]) -> None:
    gates = root / "results" / "gates"
    gates.mkdir(parents=True, exist_ok=True)
    (gates / f"{name}.json").write_text(
        json.dumps(
            {
                "candidate": name,
                "verdict": verdict,
                "config": config,
                "hypothesis": "h",
                "views": views,
            }
        )
    )


def write_compare_log(root: Path, cmp_dir: str, text: str) -> None:
    path = root / "results" / cmp_dir
    path.mkdir(parents=True, exist_ok=True)
    (path / "compare.log").write_text(text)


def two_gate_tasks() -> list[dict]:
    return [
        gate_task("g1", "CAND-A", "runs/gate/ref-b16", "runs/gate/cand-a", "configs/a.yaml"),
        gate_task("g2", "CAND-B", "runs/gate/ref-b16", "runs/gate/cand-b", "configs/b.yaml"),
        compare_task("c1", "compare_seed.sh", "runs/gate/ref-b16", "runs/gate/cand-a"),
    ]


def sheet_resolved(root: Path) -> dict[str, str]:
    proc = subprocess.run(
        [sys.executable, str(SHEET), "--root", str(root)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    resolved: dict[str, str] = {}
    in_section = False
    for line in proc.stdout.splitlines():
        if line == "RESOLVED SUBMISSION CONFIG":
            in_section = True
            continue
        if in_section:
            if line == "NEXT COMMANDS":
                break
            match = re.match(r"^  (\S+): (\S+)", line)
            if match:
                resolved[match.group(1)] = match.group(2)
    return resolved


def test_real_repo_resolved_matches_decision_sheet() -> None:
    proc = run_watch(REPO, "--json")
    assert proc.returncode == 0, proc.stderr
    snap = json.loads(proc.stdout)
    assert snap["schema"] == 1
    assert snap["resolved"] == sheet_resolved(REPO)


def test_real_repo_fingerprint_stable() -> None:
    first = json.loads(run_watch(REPO, "--json").stdout)
    second = json.loads(run_watch(REPO, "--json").stdout)
    assert first["fingerprint"] == second["fingerprint"]
    assert first == second


def test_write_baseline_then_no_changes(tmp_path: Path) -> None:
    root = make_root(tmp_path, two_gate_tasks())
    proc = run_watch(root, "--write-baseline")
    assert proc.returncode == 0, proc.stderr
    assert (root / "results" / "verdict-snapshot.json").exists()
    proc = run_watch(root)
    assert proc.returncode == 0, proc.stderr
    assert "NO CHANGES" in proc.stdout


def test_new_accept_decision_detected(tmp_path: Path) -> None:
    root = make_root(tmp_path, two_gate_tasks())
    assert run_watch(root, "--write-baseline").returncode == 0
    write_verdict(root, "CAND-A", "ACCEPT", "configs/a.yaml", [view("spatial", 0.01, 0.005, True)])
    proc = run_watch(root)
    assert proc.returncode == 2, proc.stdout + proc.stderr
    assert "NEW DECISION CAND-A [ref-b16] ACCEPT" in proc.stdout
    assert "PROMOTE configs/a.yaml for ref-b16" in proc.stdout
    assert "RESOLVED CONFIG ref-b16: configs/reference_unet.yaml -> configs/a.yaml" in proc.stdout


def test_new_reject_keeps_incumbent(tmp_path: Path) -> None:
    root = make_root(tmp_path, two_gate_tasks())
    assert run_watch(root, "--write-baseline").returncode == 0
    write_verdict(
        root, "CAND-A", "REJECT", "configs/a.yaml", [view("spatial", -0.01, 0.005, False)]
    )
    proc = run_watch(root)
    assert proc.returncode == 2, proc.stdout + proc.stderr
    assert "NEW DECISION CAND-A [ref-b16] REJECT" in proc.stdout
    assert "incumbent stands" in proc.stdout
    assert "RESOLVED CONFIG" not in proc.stdout


def test_compare_ran_detected(tmp_path: Path) -> None:
    root = make_root(tmp_path, two_gate_tasks())
    assert run_watch(root, "--write-baseline").returncode == 0
    write_compare_log(root, "runs/compare/seed20260923-b16", "[spatial] x\n")
    proc = run_watch(root)
    assert proc.returncode == 2, proc.stdout + proc.stderr
    assert "NEW COMPARE RAN compare_seed [ref-b16]" in proc.stdout


def test_two_accepts_conflict(tmp_path: Path) -> None:
    root = make_root(tmp_path, two_gate_tasks())
    write_verdict(root, "CAND-A", "ACCEPT", "configs/a.yaml", [view("spatial", 0.01, 0.005, True)])
    write_verdict(root, "CAND-B", "ACCEPT", "configs/b.yaml", [view("spatial", 0.02, 0.005, True)])
    snap = json.loads(run_watch(root, "--json").stdout)
    assert snap["resolved"]["ref-b16"] == "CONFLICT"
    assert snap["resolved"] == sheet_resolved(root)


def test_verdict_file_change_flagged(tmp_path: Path) -> None:
    root = make_root(tmp_path, two_gate_tasks())
    write_verdict(
        root, "CAND-A", "REJECT", "configs/a.yaml", [view("spatial", -0.01, 0.005, False)]
    )
    assert run_watch(root, "--write-baseline").returncode == 0
    # Same verdict, different bytes (e.g. a rewritten delta): must be flagged.
    write_verdict(
        root, "CAND-A", "REJECT", "configs/a.yaml", [view("spatial", -0.02, 0.005, False)]
    )
    proc = run_watch(root)
    assert proc.returncode == 2, proc.stdout + proc.stderr
    assert "VERDICT FILE CHANGED CAND-A" in proc.stdout


def test_missing_baseline_errors(tmp_path: Path) -> None:
    root = make_root(tmp_path, two_gate_tasks())
    proc = run_watch(root)
    assert proc.returncode == 1
    assert "--write-baseline" in proc.stderr


def test_json_mode(tmp_path: Path) -> None:
    root = make_root(tmp_path, two_gate_tasks())
    proc = run_watch(root, "--json")
    assert proc.returncode == 0, proc.stderr
    snap = json.loads(proc.stdout)
    assert snap["schema"] == 1
    assert set(snap["gates"]) == {"CAND-A", "CAND-B"}
    assert snap["gates"]["CAND-A"]["status"] == "PENDING"
    assert snap["resolved"]["ref-b16"] == "configs/reference_unet.yaml"
    assert len(snap["fingerprint"]) == 64
