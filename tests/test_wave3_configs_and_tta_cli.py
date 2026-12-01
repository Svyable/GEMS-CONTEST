"""Tests for Wave 3 configs and TTA checkpoint inference CLI.

Validates that:
1. Wave 3 YAML configs load cleanly and reference valid model.family values
2. infer_tta_checkpoints.py --help runs without torch
3. Checkpoint re-inference round-trips work (when torch is available)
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


def test_tta_transforms_8way():
    """8-way TTA should produce 8 augmented views and invert correctly."""
    pytest.importorskip("torch")
    sys.path.insert(0, str(SCRIPTS_DIR))
    import numpy as np
    from infer_tta_checkpoints import apply_tta_8way, invert_tta_8way

    # Simple test pattern
    patch = np.arange(16, dtype=np.float32).reshape(4, 4)
    augmented = list(apply_tta_8way(patch))

    assert len(augmented) == 8, "8-way TTA should produce 8 augmentations"

    # First augmentation should be identity
    assert np.allclose(augmented[0], patch), "First TTA should be identity"

    # Invert and average should be close to original (within numerical precision)
    reconstructed = invert_tta_8way(augmented)
    assert reconstructed.shape == patch.shape
    # Allow small numerical error from averaging
    assert np.allclose(reconstructed, patch, atol=1e-6)


def test_tta_transforms_4way():
    """4-way TTA should produce 4 rotations and invert correctly."""
    pytest.importorskip("torch")
    sys.path.insert(0, str(SCRIPTS_DIR))
    import numpy as np
    from infer_tta_checkpoints import apply_tta_4way, invert_tta_4way

    patch = np.arange(16, dtype=np.float32).reshape(4, 4)
    augmented = list(apply_tta_4way(patch))

    assert len(augmented) == 4, "4-way TTA should produce 4 augmentations"
    assert np.allclose(augmented[0], patch), "First TTA should be identity"

    reconstructed = invert_tta_4way(augmented)
    assert reconstructed.shape == patch.shape
    assert np.allclose(reconstructed, patch, atol=1e-6)


def test_model_factory_creates_valid_families(tmp_path):
    """Model factory should instantiate all Wave 3 decoder families."""
    pytest.importorskip("torch")
    pytest.importorskip("segmentation_models_pytorch")

    sys.path.insert(0, str(REPO / "src"))
    from gems.model_factory import create_model

    test_cases = [
        ("unet", "resnet18"),
        ("unetplusplus", "resnet34"),
        ("fpn", "resnet18"),
        ("manet", "resnet18"),
        ("deeplabv3plus", "resnet34"),
    ]

    for family, encoder in test_cases:
        model = create_model(
            family=family,
            encoder=encoder,
            encoder_weights=None,
            in_channels=3,
            classes=1,
        )
        assert model is not None, f"Failed to create {family} with {encoder}"
        assert hasattr(model, "forward"), f"{family} model missing forward method"


def test_model_factory_rejects_invalid_family():
    """Model factory should raise ValueError for unknown families."""
    pytest.importorskip("torch")
    pytest.importorskip("segmentation_models_pytorch")
    sys.path.insert(0, str(REPO / "src"))
    from gems.model_factory import create_model

    with pytest.raises(ValueError, match="Unknown model family"):
        create_model(
            family="invalid_decoder",
            encoder="resnet18",
            encoder_weights=None,
            in_channels=3,
            classes=1,
        )


def test_checkpoint_inference_round_trip(tmp_path):
    """Test checkpoint save/load and inference with TTA (synthetic)."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("segmentation_models_pytorch")
    import yaml

    sys.path.insert(0, str(REPO / "src"))
    sys.path.insert(0, str(SCRIPTS_DIR))
    from infer_tta_checkpoints import load_config_and_model

    from gems.model_factory import create_model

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
    model = create_model(
        family="unet",
        encoder="resnet18",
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
