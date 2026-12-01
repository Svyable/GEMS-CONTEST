"""Lineament features and the Wave 3 MiT / 384px training configs.

SMP 0.5 cannot train the requested Unet++ pairs:

* ``UnetPlusPlus`` raises ``ValueError`` for every ``mit_b*`` encoder.
* ``tu-convnextv2_tiny`` inserts a 0-channel half-resolution stage, and
  Unet++ then builds a 0-channel convolution and crashes.

The new configs keep the requested filenames and use the skip / FPN
decoders that ``build_segmentation_model`` actually runs.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from rasterio.transform import from_origin

from gems.lineament_features import (
    LINEAMENT_CHANNEL_KEYS,
    compute_hessian_lineament,
    compute_structure_tensor_coherence,
    extract_lineament_stack,
)
from gems.model_factory import SUPPORTED_FAMILIES, normalize_family

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
SCRIPT = ROOT / "scripts" / "precompute_lineament_features.py"

# family is the decoder that forward-passes, not the Unet++ name in the filename.
WAVE_CONFIGS = {
    "mit_b2_unetpp_w3_e15_dt.yaml": {
        "family": "unet",
        "encoder": "mit_b2",
        "patch_size": 128,
        "train_step": 32,
        "batch_size": 4,
    },
    "mit_b2_fpn_w3_e15_dt.yaml": {
        "family": "fpn",
        "encoder": "mit_b2",
        "patch_size": 128,
        "train_step": 32,
        "batch_size": 4,
    },
    "convnextv2_tiny_unetpp_w3_e15_dt_384.yaml": {
        "family": "unet",
        "encoder": "tu-convnextv2_tiny",
        "patch_size": 384,
        "train_step": 96,
        "batch_size": 2,
    },
}


def _straight_ridge(
    shape: tuple[int, int],
    angle_deg: float,
    *,
    sigma: float = 4.0,
    amplitude: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Bright (or dark) Gaussian ridge through the image center.

    ``angle_deg`` is the ridge direction from the +x axis: 0 is horizontal,
    90 is vertical, 45 runs up-right. The second return is the signed
    distance to that line.
    """
    height, width = shape
    yy, xx = np.mgrid[0:height, 0:width]
    center_y = (height - 1) / 2.0
    center_x = (width - 1) / 2.0
    theta = np.deg2rad(angle_deg)
    distance = (xx - center_x) * np.sin(theta) - (yy - center_y) * np.cos(theta)
    image = amplitude * np.exp(-0.5 * (distance / sigma) ** 2)
    return image.astype(np.float64), distance


def _on_off_masks(
    distance: np.ndarray,
    *,
    margin: int = 24,
    on_width: float = 2.5,
    off_distance: float = 30.0,
) -> tuple[np.ndarray, np.ndarray]:
    interior = np.zeros(distance.shape, dtype=bool)
    interior[margin:-margin, margin:-margin] = True
    on_ridge = interior & (np.abs(distance) <= on_width)
    off_ridge = interior & (np.abs(distance) >= off_distance)
    return on_ridge, off_ridge


@pytest.mark.parametrize("angle", [0.0, 90.0, 45.0])
def test_fault_ridge_is_strong_against_flat_noisy_background(angle: float):
    rng = np.random.default_rng(0)
    image, distance = _straight_ridge((160, 160), angle)
    noisy = image + rng.normal(0.0, 0.02, image.shape)
    hessian = compute_hessian_lineament(noisy)
    structure = compute_structure_tensor_coherence(noisy)
    on_ridge, off_ridge = _on_off_masks(distance)

    ridge = hessian["ridge_max"]
    coherence = structure["coherence"]
    assert float(ridge[on_ridge].mean()) > 0.5
    assert float(ridge[off_ridge].mean()) < 0.05
    assert float(coherence[on_ridge].mean()) > 0.9
    assert float(coherence[off_ridge].mean()) < 0.15
    assert float(hessian["ridge_pos"][on_ridge].mean()) > 0.5
    assert float(hessian["ridge_neg"][on_ridge].max()) < 0.05
    assert float(structure["gradient_energy"][on_ridge].mean()) > float(
        structure["gradient_energy"][off_ridge].mean()
    )


def test_dark_valley_lights_ridge_neg_not_ridge_pos():
    image, distance = _straight_ridge((160, 160), 0.0, amplitude=-1.0)
    hessian = compute_hessian_lineament(image)
    on_ridge, _ = _on_off_masks(distance)
    assert float(hessian["ridge_neg"][on_ridge].mean()) > 0.5
    assert float(hessian["ridge_pos"][on_ridge].max()) < 0.05
    np.testing.assert_allclose(
        hessian["ridge_max"],
        np.maximum(hessian["ridge_pos"], hessian["ridge_neg"]),
        atol=1e-6,
    )


def test_flat_field_has_no_lineament():
    flat = np.full((64, 64), 2.5)
    hessian = compute_hessian_lineament(flat)
    structure = compute_structure_tensor_coherence(flat)
    assert float(hessian["ridge_max"].max()) == 0.0
    assert float(structure["coherence"].max()) == 0.0
    assert float(structure["gradient_energy"].max()) == 0.0


def test_nan_and_inf_stay_out_of_outputs_and_are_remasked():
    image, _ = _straight_ridge((96, 96), 0.0, sigma=3.0)
    image = image.copy()
    image[:6, :8] = np.nan
    image[40, 40] = np.inf
    image[20:28, 70:80] = np.nan

    hessian = compute_hessian_lineament(image)
    structure = compute_structure_tensor_coherence(image)
    stack = extract_lineament_stack(image)
    arrays = [*hessian.values(), *structure.values(), stack]
    assert all(np.isfinite(values).all() for values in arrays)
    assert float(hessian["ridge_max"][:6, :8].max()) == 0.0
    assert float(hessian["sin2theta"][40, 40]) == 0.0
    assert float(structure["coherence"][40, 40]) == 0.0
    assert float(structure["gradient_energy"][22, 74]) == 0.0
    assert stack.shape == (len(LINEAMENT_CHANNEL_KEYS), 96, 96)
    assert stack.dtype == np.float32
    assert not np.isnan(stack).any()


def test_all_nonfinite_input_is_zero():
    blank = np.full((12, 12), np.nan)
    hessian = compute_hessian_lineament(blank, sigmas=(1.5,))
    structure = compute_structure_tensor_coherence(blank)
    assert all(float(values.max()) == 0.0 for values in hessian.values())
    assert float(structure["coherence"].max()) == 0.0


@pytest.mark.parametrize(
    ("angle", "sin_sign", "cos_sign"),
    [(0.0, 0.0, 1.0), (90.0, 0.0, -1.0), (45.0, 1.0, 0.0), (135.0, -1.0, 0.0)],
)
def test_orientation_matches_ridge_direction_and_is_bounded(angle, sin_sign, cos_sign):
    image, distance = _straight_ridge((128, 128), angle)
    hessian = compute_hessian_lineament(image, sigmas=(2.0, 5.0))
    on_ridge, _ = _on_off_masks(distance, margin=16, off_distance=24.0)
    sin2 = hessian["sin2theta"]
    cos2 = hessian["cos2theta"]
    assert float(sin2.min()) >= -1.0
    assert float(sin2.max()) <= 1.0
    assert float(cos2.min()) >= -1.0
    assert float(cos2.max()) <= 1.0
    assert float(sin2[on_ridge].mean()) == pytest.approx(sin_sign, abs=0.05)
    assert float(cos2[on_ridge].mean()) == pytest.approx(cos_sign, abs=0.05)


def test_orientation_rotates_by_double_angle_under_rot90():
    image, _ = _straight_ridge((128, 128), 0.0)
    base = compute_hessian_lineament(image, sigmas=(2.0, 5.0))
    turned = compute_hessian_lineament(np.rot90(image), sigmas=(2.0, 5.0))

    def window(values: np.ndarray) -> tuple[float, float]:
        sin2 = float(values["sin2theta"][60:68, 60:68].mean())
        cos2 = float(values["cos2theta"][60:68, 60:68].mean())
        return sin2, cos2

    sin0, cos0 = window(base)
    sin90, cos90 = window(turned)
    assert sin0 == pytest.approx(0.0, abs=0.05)
    assert cos0 == pytest.approx(1.0, abs=0.05)
    # A +90 degree image rotation adds pi to the double angle, which flips
    # both components: (sin 2θ, cos 2θ) -> (-sin 2θ, -cos 2θ).
    assert sin90 == pytest.approx(-sin0, abs=0.05)
    assert cos90 == pytest.approx(-cos0, abs=0.05)


def test_extract_lineament_stack_selects_channels_and_order():
    horizontal, _ = _straight_ridge((64, 64), 0.0, sigma=3.0)
    vertical, _ = _straight_ridge((64, 64), 90.0, sigma=3.0)
    stack = np.stack([horizontal, vertical], axis=0)
    selected = extract_lineament_stack(stack, channel_indices=[1], sigmas=(2.0, 4.0))
    assert selected.shape == (len(LINEAMENT_CHANNEL_KEYS), 64, 64)
    cos_index = LINEAMENT_CHANNEL_KEYS.index("cos2theta")
    assert float(selected[cos_index, 32, 32]) < -0.9

    both = extract_lineament_stack(stack, sigmas=(2.0, 4.0))
    assert both.shape == (2 * len(LINEAMENT_CHANNEL_KEYS), 64, 64)
    with pytest.raises(ValueError, match="channel index"):
        extract_lineament_stack(stack, channel_indices=[3])
    with pytest.raises(ValueError, match="2D"):
        compute_hessian_lineament(np.ones((4, 4, 2)))


@pytest.mark.parametrize("filename", list(WAVE_CONFIGS))
def test_wave_configs_parse_and_match_loss_and_model(filename: str):
    expected = WAVE_CONFIGS[filename]
    path = CONFIGS / filename
    assert path.is_file()
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(config, dict)

    model = config["model"]
    training = config["training"]
    patches = config["patches"]
    assert normalize_family(model["family"]) == expected["family"]
    assert model["family"] in SUPPORTED_FAMILIES
    assert model["library"] == "segmentation_models_pytorch"
    assert model["encoder"] == expected["encoder"]
    assert model["encoder_weights"] == "imagenet"
    assert model["classes"] == 1
    assert patches["patch_size"] == expected["patch_size"]
    assert patches["patch_size"] % 32 == 0
    assert patches["train_step"] == expected["train_step"]
    assert training["epochs"] == 15
    assert training["batch_size"] == expected["batch_size"]
    assert 2 <= training["batch_size"] <= 4
    assert training["optimizer"] == "adamw"
    assert training["loss"] == "distance_tversky"
    assert training["alpha"] == pytest.approx(0.2)
    assert training["beta"] == pytest.approx(0.8)


@pytest.mark.parametrize("filename", list(WAVE_CONFIGS))
def test_wave_configs_build_distance_tversky_and_forward(filename: str):
    pytest.importorskip("torch")
    pytest.importorskip("segmentation_models_pytorch")
    import torch

    from gems.distance_tversky import build_training_loss
    from gems.model_factory import build_segmentation_model

    config = yaml.safe_load((CONFIGS / filename).read_text(encoding="utf-8"))
    criterion, needs_spatial = build_training_loss(config)
    assert needs_spatial
    assert criterion is not None

    model = build_segmentation_model(
        family=config["model"]["family"],
        encoder_name=config["model"]["encoder"],
        encoder_weights=None,
        in_channels=4,
        classes=int(config["model"]["classes"]),
    )
    model.eval()
    batch = torch.zeros(1, 4, 64, 64)
    with torch.inference_mode():
        output = model(batch)
    assert tuple(output.shape) == (1, 1, 64, 64)


def test_precompute_cli_npy_and_geotiff_do_not_require_labels(tmp_path):
    image, _ = _straight_ridge((48, 48), 0.0, sigma=2.5)
    image = image.astype(np.float32)
    image[0, 0] = np.nan
    stack = np.stack([image, image * 0.5], axis=0)
    source = tmp_path / "features.npy"
    output = tmp_path / "lineaments.npy"
    np.save(source, stack)

    help_run = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_run.returncode == 0
    assert "--input" in help_run.stdout
    assert "--channels" in help_run.stdout
    assert "--sigmas" in help_run.stdout
    assert "label" in help_run.stdout.lower()

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--input",
            str(source),
            "--output",
            str(output),
            "--channels",
            "1",
            "--sigmas",
            "1.5,3",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    saved = np.load(output)
    assert saved.shape == (len(LINEAMENT_CHANNEL_KEYS), 48, 48)
    assert saved.dtype == np.float32
    assert np.isfinite(saved).all()
    assert float(saved[:, 0, 0].max()) == 0.0

    rasterio = pytest.importorskip("rasterio")
    tif_in = tmp_path / "features.tif"
    tif_out = tmp_path / "lineaments.tif"
    transform = from_origin(300000, 4400000, 100, 100)
    with rasterio.open(
        tif_in,
        "w",
        driver="GTiff",
        width=48,
        height=48,
        count=2,
        dtype="float32",
        crs="EPSG:32611",
        transform=transform,
        nodata=-9999.0,
    ) as dst:
        written = stack.copy()
        written[:, 0, 1] = -9999.0
        dst.write(written)
    tif_run = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--input",
            str(tif_in),
            "--output",
            str(tif_out),
            "--sigmas",
            "1.5,3",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert tif_run.returncode == 0, tif_run.stderr
    with rasterio.open(tif_out) as src:
        assert src.count == 2 * len(LINEAMENT_CHANNEL_KEYS)
        assert src.crs is not None and src.crs.to_epsg() == 32611
        assert src.transform == transform
        bands = src.read()
        assert np.isfinite(bands).all()
        assert float(bands[:, 0, 1].max()) == 0.0
        descriptions = list(src.descriptions)
    assert descriptions[0] == "band0:ridge_pos"
    assert "band0:coherence" in descriptions
    assert descriptions[-1] == "band1:gradient_energy"
