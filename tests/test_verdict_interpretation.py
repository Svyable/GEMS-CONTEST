"""Tests for scripts/verdict_interpretation.py (final decision sheet)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "verdict_interpretation.py"


def run_sheet(root: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--root", str(root)],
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


SEED_LOG = """[spatial] incumbent seed 20260922 vs candidate seed 20260923
  raw distance-weighted Tversky:
    incumbent 0.09628 -> candidate 0.09678
    per-fold deltas: f0:+0.00050, f1:+0.00040, f2:+0.00060, f3:+0.00050, f4:+0.00050
    mean delta +0.00050 (seed-effect std 0.00123)
  LOFO-calibrated: SKIPPED (no lofo summaries on one side)
  fault: SKIPPED (missing gate JSON on at least one side)
  trace: SKIPPED (missing gate JSON on at least one side)
"""

SCHEDULE_LOG_WIN = """[spatial] incumbent 5 epochs vs candidate 10 epochs
  raw distance-weighted Tversky:
    incumbent 0.09628 -> candidate 0.10428
    per-fold deltas: f0:+0.00800, f1:+0.00700, f2:+0.00900, f3:+0.00800, f4:+0.00800
    mean delta +0.00800 (fold-delta std 0.00063)
  LOFO-calibrated: SKIPPED (no lofo summaries on one side)
  fault: SKIPPED (missing gate JSON on at least one side)
  trace: SKIPPED (missing gate JSON on at least one side)
"""

SCHEDULE_LOG_NOISE = SCHEDULE_LOG_WIN.replace(
    "mean delta +0.00800 (fold-delta std 0.00063)",
    "mean delta +0.00040 (fold-delta std 0.00110)",
)


def test_real_repo_lock() -> None:
    result = run_sheet(REPO)
    assert result.returncode == 0, result.stderr
    out = result.stdout
    assert "ENDPOINT-EXT-02 [ref-full] REJECT" in out
    assert "ref-b16: configs/reference_unet.yaml (incumbent stands; 7 gate(s) still pending)" in out
    assert "ref-b32: configs/reference_unet.yaml (incumbent stands; 2 gate(s) still pending)" in out
    assert "ref-full: configs/reference_unet.yaml (incumbent stands)" in out
    assert "CONFLICT" not in out
    assert "compare_seed [ref-b16] PENDING" in out
    assert "compare_schedule [ref-b16] PENDING" in out
    assert "--config configs/reference_unet.yaml" in out


def test_accept_promotes_candidate_config(tmp_path: Path) -> None:
    root = make_root(
        tmp_path,
        [
            gate_task(
                "s7",
                "CAND-X-B16",
                "runs/gate/ref-b16",
                "runs/gate/cand-x-b16",
                "configs/candidates/cand_x.yaml",
            )
        ],
    )
    write_verdict(
        root,
        "CAND-X-B16",
        "ACCEPT",
        "configs/candidates/cand_x.yaml",
        [
            view("spatial", 0.0123, 0.0100, True),
            view("fault", 0.001, 0.006, False),
            view("trace", 0.0, 0.003, False, comparable=False),
        ],
    )
    result = run_sheet(root)
    assert result.returncode == 0, result.stderr
    out = result.stdout
    assert "CAND-X-B16 [ref-b16] ACCEPT" in out
    assert "spatial delta +0.01230 vs margin 0.01000 (won)" in out
    assert "trace not comparable (missing on candidate side)" in out
    assert "-> PROMOTE configs/candidates/cand_x.yaml for ref-b16" in out
    assert "ref-b16: configs/candidates/cand_x.yaml (CAND-X-B16 ACCEPT)" in out
    assert "--config configs/candidates/cand_x.yaml" in out


def test_reject_and_inconclusive_leave_incumbent(tmp_path: Path) -> None:
    root = make_root(
        tmp_path,
        [
            gate_task(
                "s5",
                "CAND-A-B16",
                "runs/gate/ref-b16",
                "runs/gate/cand-a-b16",
                "configs/candidates/cand_a.yaml",
            ),
            gate_task(
                "s9",
                "CAND-B-B16",
                "runs/gate/ref-b16",
                "runs/gate/cand-b-b16",
                "configs/candidates/cand_b.yaml",
            ),
        ],
    )
    write_verdict(
        root,
        "CAND-A-B16",
        "REJECT",
        "configs/candidates/cand_a.yaml",
        [view("spatial", -0.002, 0.010, False)],
    )
    write_verdict(
        root,
        "CAND-B-B16",
        "INCONCLUSIVE",
        "configs/candidates/cand_b.yaml",
        [view("spatial", 0.004, 0.010, False)],
    )
    result = run_sheet(root)
    assert result.returncode == 0, result.stderr
    out = result.stdout
    assert "CAND-A-B16 [ref-b16] REJECT" in out
    assert "CAND-B-B16 [ref-b16] INCONCLUSIVE" in out
    assert "incumbent stands (no evidence either way)" in out
    assert "ref-b16: configs/reference_unet.yaml (incumbent stands)" in out


def test_two_accepts_same_family_conflict(tmp_path: Path) -> None:
    root = make_root(
        tmp_path,
        [
            gate_task(
                "s5",
                "CAND-A-B16",
                "runs/gate/ref-b16",
                "runs/gate/cand-a-b16",
                "configs/candidates/cand_a.yaml",
            ),
            gate_task(
                "s9",
                "CAND-B-B16",
                "runs/gate/ref-b16",
                "runs/gate/cand-b-b16",
                "configs/candidates/cand_b.yaml",
            ),
        ],
    )
    write_verdict(
        root,
        "CAND-A-B16",
        "ACCEPT",
        "configs/candidates/cand_a.yaml",
        [view("spatial", 0.0123, 0.010, True)],
    )
    write_verdict(
        root,
        "CAND-B-B16",
        "ACCEPT",
        "configs/candidates/cand_b.yaml",
        [view("spatial", 0.0098, 0.008, True)],
    )
    result = run_sheet(root)
    assert result.returncode == 0, result.stderr
    out = result.stdout
    assert "ref-b16: CONFLICT — CAND-A-B16, CAND-B-B16 all ACCEPT vs ref-b16" in out
    assert "CAND-A-B16 +0.01230" in out
    assert "CAND-B-B16 +0.00980" in out
    assert "ref-b16: blocked — resolve the CONFLICT above first" in out
    assert "--config configs/candidates/cand_a.yaml" not in out


def test_accepts_in_different_families_resolve_independently(tmp_path: Path) -> None:
    root = make_root(
        tmp_path,
        [
            gate_task(
                "s5",
                "CAND-A-B16",
                "runs/gate/ref-b16",
                "runs/gate/cand-a-b16",
                "configs/candidates/cand_a.yaml",
            ),
            gate_task(
                "s6",
                "CAND-C-B32",
                "runs/gate/ref-b32",
                "runs/gate/cand-c-b32",
                "configs/candidates/cand_c.yaml",
            ),
        ],
    )
    write_verdict(
        root,
        "CAND-A-B16",
        "ACCEPT",
        "configs/candidates/cand_a.yaml",
        [view("spatial", 0.0123, 0.010, True)],
    )
    write_verdict(
        root,
        "CAND-C-B32",
        "ACCEPT",
        "configs/candidates/cand_c.yaml",
        [view("spatial", 0.0110, 0.009, True)],
    )
    result = run_sheet(root)
    assert result.returncode == 0, result.stderr
    out = result.stdout
    assert "ref-b16: configs/candidates/cand_a.yaml (CAND-A-B16 ACCEPT)" in out
    assert "ref-b32: configs/candidates/cand_c.yaml (CAND-C-B32 ACCEPT)" in out
    assert "CONFLICT" not in out


def test_config_mismatch_warns(tmp_path: Path) -> None:
    root = make_root(
        tmp_path,
        [
            gate_task(
                "s7",
                "CAND-X-B16",
                "runs/gate/ref-b16",
                "runs/gate/cand-x-b16",
                "configs/candidates/cand_x.yaml",
            )
        ],
    )
    write_verdict(
        root,
        "CAND-X-B16",
        "REJECT",
        "configs/candidates/cand_other.yaml",
        [view("spatial", -0.001, 0.010, False)],
    )
    result = run_sheet(root)
    assert result.returncode == 0, result.stderr
    assert (
        "WARNING: verdict config configs/candidates/cand_other.yaml != queued config configs/candidates/cand_x.yaml"
        in result.stdout
    )


def test_seed_compare_reading_against_decided_margins(tmp_path: Path) -> None:
    root = make_root(
        tmp_path,
        [
            gate_task(
                "s5",
                "CAND-A-B16",
                "runs/gate/ref-b16",
                "runs/gate/cand-a-b16",
                "configs/candidates/cand_a.yaml",
            ),
            compare_task(
                "s14", "compare_seed.sh", "runs/gate/ref-b16", "runs/gate/ref-seed20260923-b16"
            ),
        ],
    )
    write_verdict(
        root,
        "CAND-A-B16",
        "REJECT",
        "configs/candidates/cand_a.yaml",
        [view("spatial", -0.002, 0.0100, False)],
    )
    write_compare_log(root, "runs/compare/seed20260923-b16", SEED_LOG)
    result = run_sheet(root)
    assert result.returncode == 0, result.stderr
    out = result.stdout
    assert (
        "compare_seed [ref-b16] spatial raw distance-weighted Tversky: mean delta +0.00050, std 0.00123"
        in out
    )
    assert "seed noise (0.00123) below smallest decided spatial margin in ref-b16 (0.01000)" in out


def test_seed_compare_reading_deferred_without_margins(tmp_path: Path) -> None:
    root = make_root(
        tmp_path,
        [
            compare_task(
                "s14", "compare_seed.sh", "runs/gate/ref-b16", "runs/gate/ref-seed20260923-b16"
            )
        ],
    )
    write_compare_log(root, "runs/compare/seed20260923-b16", SEED_LOG)
    result = run_sheet(root)
    assert result.returncode == 0, result.stderr
    assert "no decided spatial margins in this family yet" in result.stdout


def test_schedule_compare_recommendation(tmp_path: Path) -> None:
    root = make_root(
        tmp_path,
        [
            compare_task(
                "s12",
                "compare_schedule.sh",
                "runs/gate/ref-b16",
                "runs/gate/cand-longer_schedule-b16",
            )
        ],
    )
    write_compare_log(root, "runs/compare/longer_schedule-b16", SCHEDULE_LOG_WIN)
    result = run_sheet(root)
    assert result.returncode == 0, result.stderr
    assert "RECOMMENDATION: schedule candidate beats its own fold noise on spatial" in result.stdout


def test_schedule_compare_within_noise(tmp_path: Path) -> None:
    root = make_root(
        tmp_path,
        [
            compare_task(
                "s12",
                "compare_schedule.sh",
                "runs/gate/ref-b16",
                "runs/gate/cand-longer_schedule-b16",
            )
        ],
    )
    write_compare_log(root, "runs/compare/longer_schedule-b16", SCHEDULE_LOG_NOISE)
    result = run_sheet(root)
    assert result.returncode == 0, result.stderr
    assert "no recommendation: spatial delta within fold noise" in result.stdout


def test_broken_verdict_reported_not_skipped(tmp_path: Path) -> None:
    root = make_root(
        tmp_path,
        [
            gate_task(
                "s7",
                "CAND-X-B16",
                "runs/gate/ref-b16",
                "runs/gate/cand-x-b16",
                "configs/candidates/cand_x.yaml",
            )
        ],
    )
    gates = root / "results" / "gates"
    gates.mkdir(parents=True)
    (gates / "CAND-X-B16.json").write_text("{not json")
    result = run_sheet(root)
    assert result.returncode == 0, result.stderr
    assert "CAND-X-B16 [ref-b16] BROKEN" in result.stdout


def test_orphan_verdict_not_applied(tmp_path: Path) -> None:
    root = make_root(tmp_path, [])
    write_verdict(
        root,
        "ORPHAN-01",
        "ACCEPT",
        "configs/candidates/cand_o.yaml",
        [view("spatial", 0.02, 0.01, True)],
    )
    result = run_sheet(root)
    assert result.returncode == 0, result.stderr
    out = result.stdout
    assert (
        "ORPHAN-01 [no queued gate task] ACCEPT — orphan verdict, not applied to any family" in out
    )
    assert "PROMOTE" not in out


def test_missing_queue_is_hard_error(tmp_path: Path) -> None:
    result = run_sheet(tmp_path / "empty")
    assert result.returncode != 0
