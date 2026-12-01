"""Final-day runbook (step 59).

Steps 56-58 rehearsed verdict interpretation, the sheet's exact
train+validate commands, and the overlap/patch invariant as separate
links. scripts/final_day.py composes them into the single Dec 3
sequence: resolve the sheet, audit every precondition the printed
commands rely on, and (only on --run with clean preconditions)
execute train+validate and hash the output. These tests pin the
composition: the real sheet parses to all three families, missing
box-side data is named as blockers (never a crash), a synthetic root
with the files in place is clean, --run refuses on blockers, and
--dry-run executes nothing.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


final_day = _load("final_day")


def test_real_sheet_parses_all_families():
    commands = final_day.sheet_commands(ROOT)
    assert set(commands) == {"ref-b16", "ref-b32", "ref-full"}
    for kinds in commands.values():
        assert set(kinds) == {"train", "validate"}


def test_real_repo_check_names_missing_box_data():
    commands = final_day.sheet_commands(ROOT)
    blockers = final_day.check_preconditions(ROOT, commands)
    # The VM holds no competition data (never committed), so the
    # data/raw paths must be named as blockers, not crash or pass.
    for family, found in blockers.items():
        assert any("data/raw" in b for b in found), (family, found)
        assert not any("--config" in b for b in found), (family, found)


def _synthetic_root(tmp_path: Path) -> Path:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "reference_unet.yaml").write_text("model: {}\n")
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    for name in (
        "gems-geodawn-numerical-features.tif",
        "existing_faults.tif",
        "example_submission.tif",
    ):
        (raw / name).write_bytes(b"stub")
    (tmp_path / "submissions").mkdir()
    return tmp_path


def _synthetic_commands() -> dict:
    train = [
        "scripts/train_full_map.py",
        "--features",
        "data/raw/gems-geodawn-numerical-features.tif",
        "--labels",
        "data/raw/existing_faults.tif",
        "--template",
        "data/raw/example_submission.tif",
        "--config",
        "configs/reference_unet.yaml",
        "--output",
        "submissions/full-map-ref-b16.tif",
    ]
    validate = [
        "scripts/validate_submission.py",
        "--submission",
        "submissions/full-map-ref-b16.tif",
        "--template",
        "data/raw/example_submission.tif",
    ]
    return {"ref-b16": {"train": train, "validate": validate}}


def test_synthetic_root_is_clean(tmp_path):
    root = _synthetic_root(tmp_path)
    blockers = final_day.check_preconditions(root, _synthetic_commands())
    assert blockers == {"ref-b16": []}


def test_validate_must_target_train_output(tmp_path):
    root = _synthetic_root(tmp_path)
    commands = _synthetic_commands()
    commands["ref-b16"]["validate"][2] = "submissions/other.tif"
    blockers = final_day.check_preconditions(root, commands)
    assert any("does not target" in b for b in blockers["ref-b16"])


def test_run_refuses_on_blockers(capsys):
    rc = final_day.main(["--root", str(ROOT), "--run", "--family", "ref-b16"])
    assert rc == 1
    assert "Refusing to run" in capsys.readouterr().out


def test_dry_run_executes_nothing(capsys):
    rc = final_day.main(["--root", str(ROOT), "--dry-run", "--family", "ref-b32"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "train_full_map.py" in out
    assert "nothing executed" in out
    assert not (ROOT / "submissions" / "full-map-ref-b32.tif").exists()
