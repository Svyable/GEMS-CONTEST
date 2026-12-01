"""Final-submission rehearsal (step 57).

Steps 54/55/56 rehearsed resumption, skip recovery, and verdict
interpretation, but the last mile had never executed in composed form:
the exact train/validate commands the decision sheet prints for the
resolved submission config. The existing end-to-end train test
(test_training_ml.py) covers CV mode (--fold-map/--fold); the sheet's
final command runs full-map mode (train on all known faults, no fold),
which nothing exercised end to end.

CPU tests (run everywhere): the sheet's printed commands reference
existing repo paths, use only flags the real CLIs accept, validate the
file the train command writes, stay in full-map mode, and rely on the
trainer's pinned default seed (the sheet prints no --seed). The sheet
also prints no --overlap, so the trainer's default overlap must stay
below every resolved config's patch_size (the tiling invariant).

The composed torch execution of the sheet's train command shape
(synthetic fixtures -> validated raster -> validate command) lives
in tests/test_training_ml.py, which CI's training-smoke job runs;
it loads this module's sheet-parsing helpers by path.
"""

from __future__ import annotations

import importlib.util
import re
import shlex
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sheet_commands() -> dict[str, dict[str, list[str]]]:
    """Parse the NEXT COMMANDS block of the real-repo decision sheet."""
    sheet = _load_script("verdict_interpretation").interpret(ROOT)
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


def _cli_options(script: str) -> set[str]:
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / script), "--help"],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert out.returncode == 0, out.stderr
    return set(re.findall(r"--[a-z][a-z-]*", out.stdout))


def test_sheet_commands_reference_existing_repo_paths():
    commands = _sheet_commands()
    assert commands, "decision sheet printed no NEXT COMMANDS"
    for family, pair in commands.items():
        assert set(pair) == {"train", "validate"}, family
        for tokens in pair.values():
            assert (ROOT / tokens[0]).is_file(), tokens[0]
        config = _flag_values(pair["train"])["--config"]
        assert (ROOT / config).is_file(), config


def test_sheet_command_flags_are_accepted_by_clis():
    commands = _sheet_commands()
    train_options = _cli_options("train_full_map.py")
    validate_options = _cli_options("validate_submission.py")
    for pair in commands.values():
        train_flags = {t for t in pair["train"] if t.startswith("--")}
        validate_flags = {t for t in pair["validate"] if t.startswith("--")}
        assert train_flags <= train_options, train_flags - train_options
        assert validate_flags <= validate_options, validate_flags - validate_options


def test_sheet_validates_train_output_in_full_map_mode():
    for family, pair in _sheet_commands().items():
        train = _flag_values(pair["train"])
        validate = _flag_values(pair["validate"])
        assert validate["--submission"] == train["--output"], family
        # Full-map intent: train on all known faults, no CV fold flags.
        assert "--fold-map" not in train and "--fold" not in train, family
        assert "--metrics-json" in train, family


def test_sheet_relies_on_pinned_default_seed():
    # The sheet prints no --seed, so reproducibility rests on the
    # trainer's argparse default staying pinned.
    for pair in _sheet_commands().values():
        assert "--seed" not in pair["train"]
    source = (ROOT / "scripts" / "train_full_map.py").read_text()
    match = re.search(r'"--seed",\s*type=int,\s*default=(\d+)', source)
    assert match and match.group(1) == "20260922"


def test_sheet_overlap_fits_resolved_patch_sizes():
    # The sheet prints no --overlap, so the trainer's default overlap is
    # what runs; tiling requires overlap < patch_size for every resolved
    # config, or the printed final train command fails before training.
    source = (ROOT / "scripts" / "train_full_map.py").read_text()
    match = re.search(r'"--overlap",\s*type=int,\s*default=(\d+)', source)
    assert match, "trainer --overlap default not found"
    default_overlap = int(match.group(1))
    for family, pair in _sheet_commands().items():
        train = _flag_values(pair["train"])
        overlap = int(train.get("--overlap", default_overlap))
        config = yaml.safe_load((ROOT / train["--config"]).read_text())
        patch_size = config["patches"]["patch_size"]
        assert 0 <= overlap < patch_size, (family, overlap, patch_size)
