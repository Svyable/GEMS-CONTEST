"""Tests for Wave 3 configs and TTA checkpoint inference CLI.

Validates that:
1. Wave 3 YAML configs load cleanly and reference valid model.family values
2. infer_tta_checkpoints.py --help runs without torch
3. Checkpoint re-inference round-trips work (when torch is available)

Note: TTA transform tests are in tests/test_tta.py (merged in PR #51).
Model factory tests are in tests/test_model_factory.py (merged in PR #52).
"""

import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).parent.parent
CONFIGS_DIR = REPO / "configs"
SCRIPTS_DIR = REPO / "scripts"


WAVE3_CONFIGS = [
    "convnextv2_tiny_unetpp_w3_e15_dt.yaml",
    "convnextv2_tiny_fpn_w3_e15_dt.yaml",
    "resnet34_unetpp_w3_e20_dt.yaml",
]

VALID_MODEL_FAMILIES = {
    "unet",
    "unetplusplus",
    "fpn",
    "manet",
    "deeplabv3plus",
}


def test_wave3_configs_exist():
    """All Wave 3 configs should exist in configs/."""
    for config_name in WAVE3_CONFIGS:
        config_path = CONFIGS_DIR / config_name
        assert config_path.exists(), f"Missing Wave 3 config: {config_name}"


def test_wave3_configs_load_cleanly():
    """Wave 3 configs should parse as valid YAML."""
    for config_name in WAVE3_CONFIGS:
        config_path = CONFIGS_DIR / config_name
        with open(config_path, encoding="utf-8") as f:
            config = yaml.safe_load(f)
        assert isinstance(config, dict), f"{config_name}: not a dict"
        assert "model" in config, f"{config_name}: missing 'model' key"


def test_wave3_configs_have_valid_family():
    """Wave 3 configs should reference valid model.family values."""
    for config_name in WAVE3_CONFIGS:
        config_path = CONFIGS_DIR / config_name
        with open(config_path, encoding="utf-8") as f:
            config = yaml.safe_load(f)

        family = config["model"].get("family")
        assert family is not None, f"{config_name}: model.family is missing"
        assert (
            family in VALID_MODEL_FAMILIES
        ), f"{config_name}: invalid model.family={family!r}"


def test_wave3_configs_have_distance_tversky_loss():
    """Wave 3 configs should use distance_tversky loss."""
    for config_name in WAVE3_CONFIGS:
        config_path = CONFIGS_DIR / config_name
        with open(config_path, encoding="utf-8") as f:
            config = yaml.safe_load(f)

        loss = config["training"].get("loss")
        assert (
            loss == "distance_tversky"
        ), f"{config_name}: expected loss=distance_tversky, got {loss!r}"


def test_wave3_configs_schema_completeness():
    """Wave 3 configs should have required schema keys."""
    required_top_level = {"data", "patches", "model", "training", "augmentation"}
    required_model = {"family", "library", "encoder", "encoder_weights", "classes"}
    required_training = {"epochs", "batch_size", "optimizer", "learning_rate", "loss"}

    for config_name in WAVE3_CONFIGS:
        config_path = CONFIGS_DIR / config_name
        with open(config_path, encoding="utf-8") as f:
            config = yaml.safe_load(f)

        # Top-level keys
        missing = required_top_level - config.keys()
        assert not missing, f"{config_name}: missing top-level keys {missing}"

        # model keys
        missing_model = required_model - config["model"].keys()
        assert not missing_model, f"{config_name}: missing model keys {missing_model}"

        # training keys
        missing_training = required_training - config["training"].keys()
        assert (
            not missing_training
        ), f"{config_name}: missing training keys {missing_training}"


def test_tta_cli_help_without_torch():
    """infer_tta_checkpoints.py --help should work without torch imported."""
    # Run in subprocess to ensure clean import state
    result = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "infer_tta_checkpoints.py"), "--help"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 0, f"--help failed: {result.stderr}"
    assert "usage:" in result.stdout.lower() or "re-inference" in result.stdout.lower()


def test_tta_integration_with_gems_tta():
    """Test that infer_tta_checkpoints.py uses gems.tta correctly."""
    pytest.importorskip("torch")
    pytest.importorskip("segmentation_models_pytorch")
    import torch

    sys.path.insert(0, str(REPO / "src"))

    from gems.tta import predict_with_tta

    # Quick smoke test: gems.tta.predict_with_tta is available and callable
    # Detailed TTA transform tests are in tests/test_tta.py
    assert callable(predict_with_tta), "gems.tta.predict_with_tta should be callable"

    # Create a tiny dummy model
    class DummyModel(torch.nn.Module):
        def forward(self, x):
            return torch.zeros(x.shape[0], 1, x.shape[2], x.shape[3])

    model = DummyModel()
    x = torch.randn(1, 3, 32, 32)

    # Test all modes work
    for mode in ["none", "flips", "d4"]:
        result = predict_with_tta(model, x, mode=mode)
        assert result.shape == (1, 32, 32)
        assert result.dtype == torch.float32


def test_checkpoint_inference_round_trip(tmp_path):
    """Test checkpoint save/load and inference with TTA (synthetic)."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("segmentation_models_pytorch")
    import yaml

    sys.path.insert(0, str(REPO / "src"))
    sys.path.insert(0, str(SCRIPTS_DIR))

    from infer_tta_checkpoints import load_config_and_model

    from gems.model_factory import build_segmentation_model

    # Create minimal synthetic config
    config = {
        "model": {
            "family": "unet",
            "encoder": "resnet18",
            "encoder_weights": None,
            "classes": 1,
        },
        "patches": {"patch_size": 64},
    }
    config_path = tmp_path / "test_config.yaml"
    config_path.write_text(yaml.dump(config))

    # Create and save a tiny model
    model = build_segmentation_model(
        family="unet",
        encoder_name="resnet18",
        encoder_weights=None,
        in_channels=4,
        classes=1,
    )

    checkpoint_path = tmp_path / "fold-0.pth"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": {"in_channels": 4},
        },
        checkpoint_path,
    )

    # Load it back
    loaded_model, loaded_config = load_config_and_model(
        config_path, checkpoint_path, torch.device("cpu")
    )
    assert loaded_model is not None
    assert loaded_config["model"]["family"] == "unet"

    # Quick inference smoke test
    loaded_model.eval()
    with torch.no_grad():
        dummy_input = torch.randn(1, 4, 64, 64)
        output = loaded_model(dummy_input)
        assert output.shape == (1, 1, 64, 64)
