"""Skip-recovery rehearsal (step 55).

Step 52 built ``queue_skip_decision.py`` and step 54 rehearsed the
resumption chain through a fast failure — but the recovery composition
Sven runs when a train fails *permanently* during the resumption
window had never executed: resume installs the sprint, the first train
fails, the doctor reports STOPPED, the operator skips that decision
with ``--write`` against the live queue dir (real runner-produced
markers), restarts the runner, and the chain continues at the next
decision while progress and the doctor agree on what happened.

These tests compose all five real tools in one sandbox (resume_box.sh,
runner.py, queue_doctor.py, queue_skip_decision.py,
queue_progress.py) over the step-54 synthetic two-decision queue with
the A train failing permanently. They also pin the two reporting
contracts the recovery depends on: the doctor's STOPPED text must
carry the restart step after the skip command (it dead-ended at the
skip), and progress must keep reporting the skipped decision instead
of silently shrinking its denominator to "1 of 1". A second test pins
that re-running resume_box.sh after a skip refuses without undoing
the skip — its old "regenerate the sprint" remedy would have restored
the skipped decision.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
QUEUE = REPO / "scripts" / "queue"
RESUME = QUEUE / "resume_box.sh"
RUNNER = QUEUE / "runner.py"
DOCTOR = REPO / "scripts" / "queue_doctor.py"
PROGRESS = REPO / "scripts" / "queue_progress.py"
SKIP = REPO / "scripts" / "queue_skip_decision.py"
BASH = shutil.which("bash") or "/bin/bash"

WRAPPERS = (
    "train_folds.sh",
    "score_view.sh",
    "record.sh",
    "gate.sh",
    "endpoint_view.sh",
    "curved_view.sh",
    "compare_seed.sh",
    "compare_schedule.sh",
    "rival_threshold.sh",
    "runner.py",
    "lofo_calibrate_view.py",
)

STUB_INSTALLER = """\
#!/usr/bin/env bash
exit 0
"""

NOW = "2026-11-29T12:00:00+00:00"


def _tasks(qdir: Path) -> tuple[list[dict], list[dict]]:
    """(live order, sprint order) for two gate decisions A and B.

    Same shape as the step-54 rehearsal: live lists B first, sprint
    lists A first, commands point at stub wrappers in the queue dir
    with the real argument shapes.
    """
    w = str(qdir)

    def train(task_id: str, run: str) -> dict:
        return {
            "id": task_id,
            "step": 7,
            "cmd": f"{w}/train_folds.sh {run} configs/ref.yaml spatial "
            "data/processed/cv-spatial-v1.tif 16",
        }

    def score(task_id: str, run: str, gate_dir: str) -> dict:
        return {
            "id": task_id,
            "step": 7,
            "cmd": f"{w}/score_view.sh {run} spatial data/processed/cv-spatial-v1.tif {gate_dir}",
        }

    def gate(task_id: str, name: str, cand: str) -> dict:
        return {
            "id": task_id,
            "step": 7,
            "cmd": f'{w}/gate.sh {name} runs/gate/ref {cand} configs/cand.yaml "hyp"',
        }

    a = [
        train("t-a", "runs/cand-a-spatial"),
        score("s-a", "runs/cand-a-spatial", "runs/gate/cand-a"),
        gate("g-a", "GATE-A", "runs/gate/cand-a"),
    ]
    b = [
        train("t-b", "runs/cand-b-spatial"),
        score("s-b", "runs/cand-b-spatial", "runs/gate/cand-b"),
        gate("g-b", "GATE-B", "runs/gate/cand-b"),
    ]
    return b + a, a + b


def _sandbox(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Workspace (git, no upstream) + queue dir + stub installer.

    The A train wrapper fails permanently (rc=3); every other wrapper
    exits 0. Identical copies in workspace and queue dir keep the
    doctor's SYNC check clean until the skip diverges the queue.
    """
    ws = tmp_path / "ws"
    qdir = tmp_path / "queue"
    (ws / "scripts" / "queue").mkdir(parents=True)
    (qdir / "state").mkdir(parents=True)

    live, sprint = _tasks(qdir)
    (ws / "scripts" / "queue" / "tasks.json").write_text(json.dumps(live), encoding="utf-8")
    (ws / "scripts" / "queue" / "tasks.sprint.json").write_text(
        json.dumps(sprint), encoding="utf-8"
    )
    (qdir / "tasks.json").write_text(json.dumps(live), encoding="utf-8")

    for name in WRAPPERS:
        if name in ("runner.py", "lofo_calibrate_view.py"):
            shutil.copy2(QUEUE / name, ws / "scripts" / "queue" / name)
            shutil.copy2(QUEUE / name, qdir / name)
            continue
        body = "#!/usr/bin/env bash\nexit 0\n"
        if name == "train_folds.sh":
            body = '#!/usr/bin/env bash\ncase "$1" in *cand-a*) exit 3;; *) exit 0;; esac\n'
        for dest in (ws / "scripts" / "queue" / name, qdir / name):
            dest.write_text(body, encoding="utf-8")
            dest.chmod(0o755)

    subprocess.run(["git", "-C", str(ws), "init", "-q"], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(ws),
            "-c",
            "user.email=t@t",
            "-c",
            "user.name=t",
            "commit",
            "-q",
            "--allow-empty",
            "-m",
            "sandbox",
        ],
        check=True,
    )
    installer = tmp_path / "stub_installer.sh"
    installer.write_text(STUB_INSTALLER, encoding="utf-8")
    return ws, qdir, installer


def _env(ws: Path, qdir: Path, installer: Path) -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        {
            "GEMS_WORKSPACE": str(ws),
            "QUEUE_DIR": str(qdir),
            "GEMS_RESUME_RUNNER": str(RUNNER),
            "GEMS_RESUME_INSTALLER": str(installer),
            "GEMS_RESUME_DOCTOR": str(DOCTOR),
        }
    )
    return env


def _resume(ws: Path, qdir: Path, installer: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [BASH, str(RESUME)],
        env=_env(ws, qdir, installer),
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )


def _doctor(ws: Path, qdir: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(DOCTOR), "--queue-dir", str(qdir), "--workspace", str(ws)],
        capture_output=True,
        text=True,
        check=False,
    )


def _progress(ws: Path, qdir: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(PROGRESS),
            "--root",
            str(ws),
            "--queue-dir",
            str(qdir),
            "--now",
            NOW,
            "--rate",
            "2.86",
        ],
        capture_output=True,
        text=True,
        check=False,
    )


def _resume_into_failure(ws: Path, qdir: Path, installer: Path) -> str:
    """Run resume_box.sh into the permanent A-train failure; return stdout."""
    proc = _resume(ws, qdir, installer)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "runner started and stopped at once" in proc.stdout
    assert "VERDICT: STOPPED" in proc.stdout
    assert (qdir / "state" / "t-a.failed").exists()
    return proc.stdout


def _skip_a(ws: Path, qdir: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(SKIP),
            "--root",
            str(ws),
            "--decision",
            "GATE-A",
            "--queue",
            str(qdir / "tasks.json"),
            "--write",
        ],
        capture_output=True,
        text=True,
        check=False,
    )


def test_skip_recovery_chain_lands_remaining_decision(tmp_path: Path) -> None:
    ws, qdir, installer = _sandbox(tmp_path)
    resume_out = _resume_into_failure(ws, qdir, installer)

    # The doctor's STOPPED text is the on-box recovery script: it must
    # carry the skip command AND the restart that follows it (the
    # pre-step-55 text dead-ended at the skip — nothing would run).
    assert "queue_skip_decision.py" in resume_out
    assert "then restart the runner" in resume_out

    # Skip decision A against the live queue with real markers.
    skip = _skip_a(ws, qdir)
    assert skip.returncode == 0, skip.stdout + skip.stderr
    for task_id in ("t-a", "s-a", "g-a"):
        assert f"REMOVE {task_id}" in skip.stdout
    live = json.loads((qdir / "tasks.json").read_text(encoding="utf-8"))
    assert [t["id"] for t in live] == ["t-b", "s-b", "g-b"]
    # The failed marker is cleaned so the doctor does not report a
    # stale STOPPED, and the pre-skip queue is backed up.
    assert not (qdir / "state" / "t-a.failed").exists()
    assert list(qdir.glob("tasks.json.bak.*")), "skip --write must back up the queue"

    # Restart the runner the way the doctor's text says; it drains B.
    run = subprocess.run(
        [sys.executable, str(RUNNER)],
        env=_env(ws, qdir, installer),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    for task_id in ("t-b", "s-b", "g-b"):
        assert (qdir / "state" / f"{task_id}.done").exists(), task_id

    # Progress keeps the skipped decision in the report: B landed, A
    # skipped — not a silent "1 of 1".
    prog = _progress(ws, qdir)
    assert prog.returncode == 0, prog.stderr
    assert "PROGRESS: 1 of 2 decisions landed" in prog.stdout
    assert re.search(r"LANDED\s+gate\s+GATE-B", prog.stdout)
    assert re.search(r"SKIPPED\s+gate\s+GATE-A", prog.stdout)
    assert "VERDICT: COMPLETE WITH SKIPS" in prog.stdout

    # The doctor agrees: everything installed is done, and SYNC names
    # the skip divergence instead of hiding it.
    doc = _doctor(ws, qdir)
    assert "VERDICT: ALL-DONE" in doc.stdout, doc.stdout + doc.stderr
    assert "SYNC: DIVERGED" in doc.stdout
    for task_id in ("t-a", "s-a", "g-a"):
        assert task_id in doc.stdout


def test_resume_after_skip_refuses_without_undoing_skip(tmp_path: Path) -> None:
    ws, qdir, installer = _sandbox(tmp_path)
    _resume_into_failure(ws, qdir, installer)
    skip = _skip_a(ws, qdir)
    assert skip.returncode == 0, skip.stdout + skip.stderr
    before = (qdir / "tasks.json").read_bytes()

    # Re-running the one-command resume after a skip must refuse (the
    # sprint file no longer permutes the live queue) and must NOT
    # prescribe regenerating the sprint — that would restore the
    # skipped decision. The live queue stays skipped either way.
    proc = _resume(ws, qdir, installer)
    assert proc.returncode != 0, proc.stdout + proc.stderr
    out = proc.stdout + proc.stderr
    assert "skipped" in out.lower()
    assert "regenerate it with scripts/queue_sprint.py" not in out
    assert (qdir / "tasks.json").read_bytes() == before
