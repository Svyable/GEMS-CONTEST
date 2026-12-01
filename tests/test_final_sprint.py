"""Tests for scripts/final_sprint.sh pins and scripts/final_sprint_summary.py."""

from __future__ import annotations

import copy
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SPRINT = (REPO / "scripts" / "final_sprint.sh").read_text()
SUMMARY = REPO / "scripts" / "final_sprint_summary.py"
SPEC = importlib.util.spec_from_file_location("final_sprint_summary", SUMMARY)
summ = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(summ)

REF_SCORE = json.loads(summ.REF_SCORE.read_text())
REF_LOFO = json.loads(summ.REF_LOFO.read_text())


def _pin(name: str) -> str:
    m = re.search(rf"^{name}=(\S+)$", SPRINT, flags=re.MULTILINE)
    assert m, f"{name} not pinned in final_sprint.sh"
    return m.group(1)


def test_sprint_pins_match_committed_incumbent_protocol() -> None:
    assert _pin("FMAP_SHA") == REF_SCORE["evaluation_protocol"]["fold_map_sha256"]
    fault = json.loads((REPO / "results/runs/ref-cv-fault-full/fault.json").read_text())
    assert _pin("FAULT_FMAP_SHA") == fault["evaluation_protocol"]["fold_map_sha256"]
    official = json.loads((REPO / "data/manifests/official.json").read_text())
    labels = [f for f in official["files"] if f["path"] == "existing_faults.tif"]
    assert _pin("LABELS_SHA") == labels[0]["sha256"]
    assert _pin("LABELS_SHA") == REF_SCORE["evaluation_protocol"]["truth_sha256"]


def test_sprint_default_config_and_scripts_exist() -> None:
    cfg = re.search(r"^CFG=\$\{1:-(\S+)\}$", SPRINT, flags=re.MULTILINE).group(1)
    assert (REPO / cfg).exists()
    for script in re.findall(r"scripts/[\w/]+\.(?:py|sh)", SPRINT):
        assert (REPO / script).exists(), script


def test_sprint_script_parses() -> None:
    result = subprocess.run(["bash", "-n", str(REPO / "scripts" / "final_sprint.sh")], check=False)
    assert result.returncode == 0


def _candidate(pooled: float, raw: list[float], cal: list[float]) -> tuple[dict, dict]:
    score = copy.deepcopy(REF_SCORE)
    score["aggregate_score"] = pooled
    score["macro_std"] = 0.01
    lofo = {
        "raw_mean": sum(raw) / len(raw),
        "raw_std": 0.01,
        "calibrated_mean": sum(cal) / len(cal),
        "folds": [
            {"fold": k, "threshold": 0.9, "raw_score": r, "calibrated_score": c}
            for k, (r, c) in enumerate(zip(raw, cal))
        ],
    }
    return score, lofo


def test_clear_win_and_threshold_count() -> None:
    score, lofo = _candidate(0.14, [0.14] * 5, [0.16, 0.16, 0.13, 0.17, 0.15])
    out = summ.summarize(REF_SCORE, REF_LOFO, score, lofo)
    assert out["model_verdict"] == "CLEAR WIN"
    assert out["pooled_delta"] == pytest.approx(0.14 - REF_SCORE["aggregate_score"])
    assert out["margin"] == pytest.approx(1.5 * max(REF_SCORE["macro_std"], 0.01))
    assert out["threshold_helped_folds"] == "4 of 5"


def test_small_gain_is_not_clear() -> None:
    score, lofo = _candidate(REF_SCORE["aggregate_score"] + 0.005, [0.1] * 5, [0.1] * 5)
    assert summ.summarize(REF_SCORE, REF_LOFO, score, lofo)["model_verdict"] == "NOT CLEAR"


def test_protocol_mismatch_is_hard_error(tmp_path: Path) -> None:
    score, lofo = _candidate(0.2, [0.1] * 5, [0.1] * 5)
    score["evaluation_protocol"]["fold_map_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="fold_map_sha256"):
        summ.summarize(REF_SCORE, REF_LOFO, score, lofo)
    (tmp_path / "s.json").write_text(json.dumps(score))
    (tmp_path / "l.json").write_text(json.dumps(lofo))
    result = subprocess.run(
        [
            sys.executable,
            str(SUMMARY),
            "--candidate-score",
            str(tmp_path / "s.json"),
            "--candidate-lofo",
            str(tmp_path / "l.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "NOT COMPARABLE" in result.stderr


def test_cli_prints_verdict(tmp_path: Path) -> None:
    score, lofo = _candidate(0.15, [0.14] * 5, [0.16] * 5)
    (tmp_path / "s.json").write_text(json.dumps(score))
    (tmp_path / "l.json").write_text(json.dumps(lofo))
    result = subprocess.run(
        [
            sys.executable,
            str(SUMMARY),
            "--candidate-score",
            str(tmp_path / "s.json"),
            "--candidate-lofo",
            str(tmp_path / "l.json"),
            "--output-json",
            str(tmp_path / "o.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "MODEL: CLEAR WIN" in result.stdout
    assert "helped 5 of 5 folds" in result.stdout
    assert json.loads((tmp_path / "o.json").read_text())["model_verdict"] == "CLEAR WIN"
