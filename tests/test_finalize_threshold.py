"""Tests for scripts/finalize_threshold.py (final-submission threshold step)."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from gems.calibration import exact_threshold_curve
from gems.metric import distance_weighted_tversky

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "finalize_threshold.py"
SPEC = importlib.util.spec_from_file_location("finalize_threshold", SCRIPT)
fin = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fin)

H, W = 40, 60


def _truth() -> np.ndarray:
    gt = np.zeros((H, W), dtype=bool)
    gt[10, 5:55] = True
    gt[5:35, 30] = True
    return gt


def _prediction(gt: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pred = rng.uniform(0.5, 0.9, size=gt.shape)  # compressed, high background
    pred[gt] = rng.uniform(0.92, 1.0, size=int(gt.sum()))
    return pred


def _write(path: Path, array: np.ndarray, dtype: str = "float32", nodata=np.nan) -> None:
    profile = {
        "driver": "GTiff",
        "height": H,
        "width": W,
        "count": 1,
        "dtype": dtype,
        "crs": "EPSG:32611",
        "transform": from_origin(243350.0, 4508550.0, 100.0, 100.0),
        "nodata": nodata,
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(array.astype(dtype), 1)


def test_select_threshold_maximizes_mean_over_all_folds() -> None:
    gt = _truth()
    curves = {k: exact_threshold_curve(_prediction(gt, k), gt) for k in range(3)}
    t, mean = fin.select_threshold(curves)
    brute = []
    for cand in np.round(np.arange(0.0, 1.0005, 0.001), 6):
        scores = [
            distance_weighted_tversky((_prediction(gt, k) >= cand).astype(float), gt)
            for k in range(3)
        ]
        brute.append(np.mean(scores))
    assert mean == pytest.approx(max(brute), abs=1e-9)
    assert mean >= max(brute) - 1e-9
    # The compressed background (<= 0.9) should be cut away.
    assert 0.9 <= t <= 0.92


def test_score_at_matches_direct_metric() -> None:
    gt = _truth()
    pred = _prediction(gt, 7)
    curve = exact_threshold_curve(pred, gt)
    for t in (0.0, 0.5, 0.91, 0.95, 0.999):
        direct = distance_weighted_tversky((pred >= t).astype(float), gt)
        assert fin.score_at(curve, t) == pytest.approx(direct, abs=1e-9)


def test_apply_threshold_keeps_nan_and_refuses_degenerate() -> None:
    gt = _truth()
    full = _prediction(gt, 3)
    valid = np.ones((H, W), dtype=bool)
    valid[:, :3] = False
    full[~valid] = np.nan
    out = fin.apply_threshold(full, 0.91, valid)
    assert out.dtype == np.float32
    assert np.isnan(out[~valid]).all()
    assert set(np.unique(out[valid])) == {0.0, 1.0}
    with pytest.raises(ValueError, match="constant"):
        fin.apply_threshold(full, 0.0, valid)
    with pytest.raises(ValueError, match="constant"):
        fin.apply_threshold(full, 1.5, valid)


def test_cli_end_to_end(tmp_path: Path) -> None:
    gt = _truth()
    valid = np.ones((H, W), dtype=bool)
    valid[:, :2] = False
    labels = np.where(valid, gt.astype(np.int8), -1)
    _write(tmp_path / "truth.tif", labels, dtype="int8", nodata=-1)
    folds = np.full((H, W), -1, dtype=np.int16)
    folds[:, 2:20], folds[:, 20:40], folds[:, 40:] = 0, 1, 2
    _write(tmp_path / "folds.tif", folds, dtype="int16", nodata=-32768)
    run = tmp_path / "run"
    run.mkdir()
    for k in range(3):
        pred = _prediction(gt, 10 + k)
        pred[folds != k] = np.nan
        _write(run / f"fold-{k}.tif", pred)
    full = _prediction(gt, 99)
    full[~valid] = np.nan
    _write(tmp_path / "full.tif", full)

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--run-dir",
            str(run),
            "--fold-map",
            str(tmp_path / "folds.tif"),
            "--truth",
            str(tmp_path / "truth.tif"),
            "--full-map",
            str(tmp_path / "full.tif"),
            "--output",
            str(tmp_path / "out.tif"),
            "--output-json",
            str(tmp_path / "out.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    summary = json.loads((tmp_path / "out.json").read_text())
    t = summary["threshold"]
    assert 0.9 <= t <= 0.92
    assert set(summary["per_fold_fit_at_threshold"]) == {"0", "1", "2"}
    with rasterio.open(tmp_path / "out.tif") as src:
        out = src.read(1)
        assert src.dtypes[0] == "float32"
        assert np.isnan(src.nodata)
    assert np.isnan(out[~valid]).all()
    np.testing.assert_array_equal(out[valid], (full[valid] >= t).astype(np.float32))


def test_cli_missing_fold_is_hard_error(tmp_path: Path) -> None:
    gt = _truth()
    _write(tmp_path / "truth.tif", gt.astype(np.int8), dtype="int8", nodata=-1)
    folds = np.zeros((H, W), dtype=np.int16)
    folds[:, 30:] = 1
    _write(tmp_path / "folds.tif", folds, dtype="int16", nodata=-32768)
    (tmp_path / "run").mkdir()
    _write(tmp_path / "run" / "fold-0.tif", _prediction(gt, 1))
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--run-dir",
            str(tmp_path / "run"),
            "--fold-map",
            str(tmp_path / "folds.tif"),
            "--truth",
            str(tmp_path / "truth.tif"),
            "--full-map",
            str(tmp_path / "run" / "fold-0.tif"),
            "--output",
            str(tmp_path / "o.tif"),
            "--output-json",
            str(tmp_path / "o.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "missing fold prediction" in result.stderr
