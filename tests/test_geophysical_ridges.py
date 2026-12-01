"""Synthetic checks for Blakely–Simpson HGM ridges and the tilt derivative."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from scipy.ndimage import gaussian_filter

from gems.geophysical_ridges import (
    DEFAULT_SIGMAS,
    blakely_simpson_ridges,
    channel_names,
    horizontal_gradient_magnitude,
    potential_field_ridge_stack,
    ridge_distance_decay,
    stack_potential_fields,
    tdr_zero_crossings,
    tilt_derivative,
    vertical_derivative_fft,
)

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "compute_geophysical_ridges.py"


def test_blakely_simpson_score_on_an_isolated_peak_is_four():
    hgm = np.zeros((15, 15), dtype=np.float64)
    hgm[7, 7] = 5.0
    hgm[7, 6] = hgm[7, 8] = hgm[6, 7] = hgm[8, 7] = 1.0
    score, prominence = blakely_simpson_ridges(hgm)

    assert score[7, 7] == 4.0
    assert prominence[7, 7] > 0.0
    assert score.min() >= 0.0
    assert score.max() <= 4.0
    assert np.all(prominence >= 0.0)
    # Prominence is zero exactly where no direction is a strict maximum.
    assert np.all((prominence > 0.0) == (score > 0.0))


def test_straight_horizontal_ridge_scores_at_least_two():
    y, x = np.mgrid[0:40, 0:60]
    hgm = np.exp(-((y - 20.0) ** 2) / 2.0) * np.exp(-((x - 30.0) ** 2) / 80.0)
    score, prominence = blakely_simpson_ridges(hgm)

    assert score[20, 30] >= 2.0
    assert prominence[20, 30] > prominence[0, 0]
    decay = ridge_distance_decay(score, min_score=2, radius_px=3.0)
    assert decay[20, 30] == pytest.approx(1.0)
    assert np.all((decay >= 0.0) & (decay <= 1.0))


def test_distance_decay_is_the_three_pixel_triangular_kernel():
    score = np.zeros((15, 15), dtype=np.float64)
    score[7, 7] = 2.0
    decay = ridge_distance_decay(score, min_score=2, radius_px=3.0)

    assert decay[7, 7] == pytest.approx(1.0)
    assert decay[7, 8] == pytest.approx(1.0 - 1.0 / 3.0)
    assert decay[7, 10] == pytest.approx(0.0)
    assert decay[8, 8] == pytest.approx(max(1.0 - np.sqrt(2.0) / 3.0, 0.0))


def test_border_pixels_do_not_count_a_missing_neighbor_as_a_peak():
    hgm = np.zeros((8, 8), dtype=np.float64)
    hgm[0, 0] = 10.0
    score, _prominence = blakely_simpson_ridges(hgm)
    # Both neighbors of every direction leave the array or land on a zero.
    # N-S and NW-SE and NE-SW each have an out-of-grid neighbor, so they
    # cannot fire. E-W compares the in-grid neighbor (0) and an out-of-grid
    # neighbor (+inf), so it cannot fire either.
    assert score[0, 0] == 0.0


def test_vertical_derivative_of_a_gaussian_is_positive_at_the_peak():
    y, x = np.mgrid[0:64, 0:64]
    blob = np.exp(-((y - 32.0) ** 2 + (x - 32.0) ** 2) / (2.0 * 6.0**2))
    dz = vertical_derivative_fft(blob, pixel_size=1.0)

    assert dz[32, 32] > 0.0
    assert dz[2, 2] < 0.0
    constant = np.full((32, 32), 4.0)
    assert np.max(np.abs(vertical_derivative_fft(constant))) < 1e-8


def test_tdr_zero_crossing_rings_a_positive_anomaly():
    y, x = np.mgrid[0:80, 0:80]
    blob = np.exp(-((y - 40.0) ** 2 + (x - 40.0) ** 2) / (2.0 * 5.0**2))
    smooth = gaussian_filter(blob, sigma=1.0)
    dz = vertical_derivative_fft(smooth, pixel_size=1.0)
    gy, gx = np.gradient(smooth)
    hgm = np.hypot(gx, gy)
    tdr = tilt_derivative(dz, hgm)
    edge = tdr_zero_crossings(tdr)

    assert tdr[40, 40] > 0.5
    assert edge[40, 40] == 0.0
    assert int(edge.sum()) > 20
    # The contour sits off the peak, in the annulus around the source.
    ring = edge[30:51, 30:51].sum()
    assert ring > 10


def test_stack_is_finite_float32_and_respects_nan_holes():
    y, x = np.mgrid[0:48, 0:48]
    field = np.exp(-((y - 24.0) ** 2 + (x - 16.0) ** 2) / 18.0)
    field[:4, :4] = np.nan
    stack = potential_field_ridge_stack(field, sigmas=(1.0, 2.5), pixel_size=1.0)

    names = channel_names((1.0, 2.5))
    assert stack.shape == (len(names), 48, 48)
    assert stack.dtype == np.float32
    assert np.all(np.isfinite(stack))
    assert np.all(stack[:, :4, :4] == 0.0)
    hgm_fine = stack[names.index("hgm_sigma1")]
    hgm_broad = stack[names.index("hgm_sigma2p5")]
    assert hgm_fine.max() > hgm_broad.max()
    score = stack[names.index("bs_score_sigma1")]
    assert score.max() >= 2.0
    assert score.max() <= 4.0
    decay = stack[names.index("ridge_decay_sigma1")]
    assert decay.max() == pytest.approx(1.0)
    assert set(np.unique(stack[names.index("tdr_zero_crossing")])).issubset({0.0, 1.0})


def test_horizontal_gradient_peaks_on_a_vertical_contact():
    field = np.zeros((40, 60), dtype=np.float64)
    field[:, :30] = 1.0
    field = gaussian_filter(field, sigma=1.5)
    hgm = horizontal_gradient_magnitude(field, sigma=1.0, pixel_size=1.0)
    column = int(np.argmax(hgm[20]))
    assert 27 <= column <= 33
    assert hgm[20, column] > hgm[20, 5]


def test_stack_potential_fields_prefixes_and_rejects_a_shape_mismatch():
    grid = np.zeros((12, 16), dtype=np.float64)
    grid[6, 8] = 1.0
    stack, names = stack_potential_fields([("gravity", grid), ("mag", grid)], sigmas=(1.0,))
    assert stack.shape[0] == len(names)
    assert names[0].startswith("gravity_")
    assert any(name.startswith("mag_") for name in names)
    assert np.all(np.isfinite(stack))
    with pytest.raises(ValueError, match="shape"):
        stack_potential_fields([("gravity", grid), ("mag", np.zeros((4, 4)))])


def test_empty_and_all_nan_grids_are_finite_zeros():
    stack = potential_field_ridge_stack(np.full((8, 8), np.nan), sigmas=DEFAULT_SIGMAS)
    assert stack.shape[0] == len(channel_names())
    assert np.all(stack == 0.0)
    assert np.all(np.isfinite(potential_field_ridge_stack(np.zeros((6, 6)))))


def _write_band(path: Path, data: np.ndarray, category: str | None) -> None:
    height, width = data.shape
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype="float32",
        crs="EPSG:32611",
        transform=from_origin(500000, 4400000, 100, 100),
        nodata=np.nan,
    ) as dst:
        dst.write(data.astype(np.float32), 1)
        if category is not None:
            dst.update_tags(1, data_category=category)


def test_cli_reads_a_tagged_feature_stack_and_writes_npy_plus_manifest(tmp_path: Path):
    y, x = np.mgrid[0:32, 0:36]
    gravity = np.exp(-((y - 16.0) ** 2 + (x - 12.0) ** 2) / 20.0).astype(np.float32)
    mag = np.exp(-((y - 16.0) ** 2 + (x - 24.0) ** 2) / 20.0).astype(np.float32)
    feature = tmp_path / "features.tif"
    height, width = gravity.shape
    with rasterio.open(
        feature,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=2,
        dtype="float32",
        crs="EPSG:32611",
        transform=from_origin(500000, 4400000, 100, 100),
    ) as dst:
        dst.write(gravity, 1)
        dst.write(mag, 2)
        dst.update_tags(1, data_category="gravity_data")
        dst.update_tags(2, data_category="magnetic_data")

    output = tmp_path / "ridges.npy"
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--feature-tif", str(feature), "--output", str(output)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    stack = np.load(output)
    manifest = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
    assert stack.dtype == np.float32
    assert stack.shape[1:] == (height, width)
    assert stack.shape[0] == len(manifest["channels"])
    assert np.all(np.isfinite(stack))
    assert manifest["channels"][0].startswith("gravity_")
    assert any(name.startswith("mag_") for name in manifest["channels"])
    assert manifest["method"] == "blakely-simpson-hgm-tdr"
    assert manifest["pixel_size_m"] == pytest.approx(100.0)


def test_cli_accepts_explicit_geotiffs(tmp_path: Path):
    grid = np.zeros((16, 18), dtype=np.float32)
    grid[8, 4:14] = 1.0
    gravity = tmp_path / "gravity.tif"
    _write_band(gravity, grid, None)
    output = tmp_path / "out.npy"
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--gravity-tif",
            str(gravity),
            "--output",
            str(output),
            "--sigma",
            "1.0",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    stack = np.load(output)
    assert stack.shape[0] == len(channel_names((1.0,), prefix="gravity_"))
    assert np.all(np.isfinite(stack))
