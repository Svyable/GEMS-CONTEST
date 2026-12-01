"""Oriented ridge NMS after dual-threshold hysteresis.

Thickened fault responses are unimodal across strike (a 5-pixel tent). Flat
plateaus are local maxima everywhere, so the NMS rule keeps them intact; the
synthetic blobs here have a single crest, which is what a probability map of a
thin fault looks like after smoothing.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import label as label_components

from gems.metric import distance_weighted_tversky
from gems.postprocess import (
    apply_postprocess,
    estimate_ridge_normal,
    fit_lofo_hysteresis_nms,
    oriented_ridge_nms,
    postprocess_hysteresis_nms,
)

_EIGHT = np.ones((3, 3), dtype=int)
# Across-strike tent: offsets -2..+2, so the support is exactly 5 pixels wide.
_PROFILE = ((-2, 0.30), (-1, 0.65), (0, 1.0), (1, 0.65), (2, 0.30))


def _paint_horizontal(prob: np.ndarray, center: int, cols: slice) -> None:
    for offset, value in _PROFILE:
        row = center + offset
        prob[row, cols] = np.maximum(prob[row, cols], value)


def _horizontal_blob(height: int = 31, width: int = 31, center: int = 15) -> np.ndarray:
    prob = np.zeros((height, width), dtype=np.float64)
    _paint_horizontal(prob, center, slice(0, width))
    return prob


def _vertical_blob(height: int = 31, width: int = 31, center: int = 15) -> np.ndarray:
    return _horizontal_blob(width, height, center).T.copy()


def _diagonal_blob(size: int = 35) -> np.ndarray:
    prob = np.zeros((size, size), dtype=np.float64)
    rows, cols = np.indices(prob.shape)
    for offset, value in _PROFILE:
        prob[rows - cols == offset] = value
    return prob


def _positive(mask_or_prob: np.ndarray) -> np.ndarray:
    return np.asarray(mask_or_prob) > 0


def _components(binary: np.ndarray) -> int:
    _labeled, count = label_components(_positive(binary), structure=_EIGHT)
    return int(count)


def test_horizontal_blob_thins_to_centered_one_pixel_ridge():
    center = 15
    prob = _horizontal_blob(center=center)
    assert int((_positive(prob).sum(axis=0) > 0).sum()) == prob.shape[1]
    assert int(_positive(prob).sum(axis=0).max()) == 5

    thinned = oriented_ridge_nms(prob, half_width=1.5)
    assert thinned.dtype == np.float64
    kept = _positive(thinned)
    assert kept.sum(axis=0).max() == 1
    assert np.unique(np.where(kept)[0]).tolist() == [center]
    # Crest probability is preserved; shoulders are zeroed.
    assert thinned[center, 10] == pytest.approx(1.0)
    assert thinned[center - 1, 10] == 0.0


def test_vertical_blob_thins_to_centered_one_pixel_ridge():
    center = 15
    prob = _vertical_blob(center=center)
    assert int(_positive(prob).sum(axis=1).max()) == 5

    kept = _positive(oriented_ridge_nms(prob, half_width=1.5))
    assert kept.sum(axis=1).max() == 1
    assert np.unique(np.where(kept)[1]).tolist() == [center]


def test_diagonal_blob_thins_to_centered_one_pixel_ridge():
    prob = _diagonal_blob()
    rows, cols = np.indices(prob.shape)
    support = _positive(prob)
    # Five diagonal offsets, so a perpendicular slice is 5 pixels wide.
    assert np.unique(np.abs(rows[support] - cols[support])).tolist() == [0, 1, 2]

    kept = _positive(oriented_ridge_nms(prob, half_width=1.5))
    kept_rows, kept_cols = np.where(kept)
    assert kept_rows.size > 0
    assert np.all(kept_rows == kept_cols)
    # Interior of the diagonal is present, not just a couple of endpoints.
    interior = (kept_rows > 4) & (kept_rows < prob.shape[0] - 5)
    assert int(interior.sum()) >= prob.shape[0] - 12


def test_normals_point_across_strike():
    horizontal = _horizontal_blob()
    ny, nx = estimate_ridge_normal(horizontal)
    assert ny.shape == horizontal.shape and nx.shape == horizontal.shape
    assert np.allclose(ny**2 + nx**2, 1.0)
    crest = horizontal > 0.9
    assert np.abs(ny[crest]).mean() > 0.9
    assert np.abs(nx[crest]).mean() < 0.1

    vertical = _vertical_blob()
    ny, nx = estimate_ridge_normal(vertical)
    crest = vertical > 0.9
    assert np.abs(nx[crest]).mean() > 0.9
    assert np.abs(ny[crest]).mean() < 0.1

    diagonal = _diagonal_blob()
    ny, nx = estimate_ridge_normal(diagonal)
    strike_y = strike_x = 1.0 / np.sqrt(2.0)
    crest = diagonal > 0.9
    alignment = np.abs(ny[crest] * strike_y + nx[crest] * strike_x)
    assert alignment.mean() < 0.15

    flat = np.zeros((9, 9), dtype=np.float64)
    ny, nx = estimate_ridge_normal(flat)
    assert np.allclose(ny, 1.0)
    assert np.allclose(nx, 0.0)


def test_parallel_strands_stay_two_ridges_after_nms():
    """Relay / en-echelon pair whose hysteresis mask is one glued blob.

    Centers are 4 pixels apart. Shoulders of 0.30 bridge the gap, so a low
    hysteresis threshold is a single 8-connected component. Oriented NMS must
    put a crest back on each strand instead of leaving that blob.
    """
    prob = np.zeros((31, 40), dtype=np.float64)
    _paint_horizontal(prob, center=10, cols=slice(0, 28))
    _paint_horizontal(prob, center=14, cols=slice(12, 40))
    assert _components(prob >= 0.25) == 1

    glued = postprocess_hysteresis_nms(
        prob, t_high=0.8, t_low=0.25, min_area=0, use_nms=False
    )
    assert _components(glued) == 1

    split = postprocess_hysteresis_nms(
        prob,
        t_high=0.8,
        t_low=0.25,
        min_area=0,
        use_nms=True,
        half_width=1.5,
        redilate_radius=0,
    )
    assert _components(split) == 2
    labeled, _count = label_components(_positive(split), structure=_EIGHT)
    centers = []
    for component_id in (1, 2):
        component = labeled == component_id
        rows = np.unique(np.where(component)[0])
        assert rows.tolist() in ([10], [14])
        assert int(component.sum(axis=0).max()) == 1
        centers.append(int(rows[0]))
    assert sorted(centers) == [10, 14]


def test_redilate_thickens_one_pixel_without_merging_strands():
    prob = np.zeros((31, 40), dtype=np.float64)
    _paint_horizontal(prob, center=10, cols=slice(0, 28))
    _paint_horizontal(prob, center=14, cols=slice(12, 40))
    dilated = postprocess_hysteresis_nms(
        prob,
        t_high=0.8,
        t_low=0.25,
        min_area=0,
        use_nms=True,
        half_width=1.5,
        redilate_radius=1,
    )
    assert _components(dilated) == 2
    labeled, _count = label_components(_positive(dilated), structure=_EIGHT)
    for component_id in (1, 2):
        component = labeled == component_id
        # Cross dilation of a one-pixel horizontal crest is three pixels tall.
        assert int(component.sum(axis=0).max()) == 3


def test_mask_returns_bool_and_bare_map_zeroes_non_crests():
    prob = _horizontal_blob()
    region = prob >= 0.25
    masked = oriented_ridge_nms(prob, mask=region, half_width=1.5)
    assert masked.dtype == bool
    assert masked.shape == prob.shape
    assert np.array_equal(masked, _positive(oriented_ridge_nms(prob, half_width=1.5)))
    bare = oriented_ridge_nms(prob, half_width=1.5)
    assert bare.dtype == np.float64
    assert np.all(bare[~_positive(bare)] == 0.0)


def test_nan_inputs_stay_finite_and_remote_crest_still_thins():
    prob = _horizontal_blob()
    prob[0, :] = np.nan
    prob[2, 2] = np.nan
    prob[15, 4] = np.nan

    ny, nx = estimate_ridge_normal(prob)
    assert np.isfinite(ny).all()
    assert np.isfinite(nx).all()
    assert np.allclose(ny**2 + nx**2, 1.0)

    thinned = oriented_ridge_nms(prob, half_width=1.5)
    assert np.isfinite(thinned).all()
    assert thinned[15, 4] == 0.0
    for col in (8, 12, 20, 28):
        assert np.flatnonzero(thinned[:, col] > 0).tolist() == [15]

    empty = np.full((6, 6), np.nan)
    ny, nx = estimate_ridge_normal(empty)
    assert np.allclose(ny, 1.0)
    assert np.allclose(nx, 0.0)
    assert np.all(oriented_ridge_nms(empty) == 0.0)


def test_use_nms_false_matches_apply_postprocess():
    prob = _horizontal_blob()
    prob[0, 0] = np.nan
    without_nms = postprocess_hysteresis_nms(
        prob, t_high=0.7, t_low=0.3, min_area=1, use_nms=False
    )
    legacy = apply_postprocess(prob, low=0.3, high=0.7, min_area=1)
    assert without_nms.dtype == legacy.dtype
    np.testing.assert_array_equal(without_nms, legacy)


def test_min_area_prunes_specks_before_nms():
    prob = _horizontal_blob(height=24, width=24, center=12)
    prob[1:3, 1:3] = 0.95
    result = postprocess_hysteresis_nms(
        prob, t_high=0.8, t_low=0.8, min_area=10, use_nms=True, half_width=1.5
    )
    assert result[1:3, 1:3].sum() == 0
    assert result[12, :].sum() == 24


def test_lofo_held_out_labels_do_not_change_that_folds_parameters():
    height, width, center = 21, 30, 10
    prob = _horizontal_blob(height, width, center)
    fold_map = np.zeros((height, width), dtype=np.int32)
    fold_map[:, 10:20] = 1
    fold_map[:, 20:] = 2
    thin = np.zeros((height, width), dtype=bool)
    thin[center, :] = True
    wide = prob >= 0.30
    grid = {
        "t_high_values": (0.3, 0.9),
        "t_low_values": (0.3, 0.9),
        "min_area_values": (0,),
        "use_nms_values": (False, True),
        "half_width_values": (1.5,),
        "redilate_radius_values": (0,),
    }

    def chosen(report, fold_id):
        row = next(item for item in report["per_fold"] if item["fold"] == fold_id)
        return (
            row["t_high"],
            row["t_low"],
            row["min_area"],
            row["use_nms"],
            row["half_width"],
            row["redilate_radius"],
        )

    thin_fit = fit_lofo_hysteresis_nms(prob, thin, fold_map, **grid)
    # Calibration labels for fold 1 change; its selected parameters must move.
    mixed = wide.copy()
    mixed[fold_map == 1] = thin[fold_map == 1]
    mixed_fit = fit_lofo_hysteresis_nms(prob, mixed, fold_map, **grid)
    assert chosen(thin_fit, 1) != chosen(mixed_fit, 1)

    # Labels inside fold 1 itself are not part of its calibration set.
    flipped = thin.copy()
    flipped[fold_map == 1] = ~thin[fold_map == 1]
    flipped_fit = fit_lofo_hysteresis_nms(prob, flipped, fold_map, **grid)
    assert chosen(flipped_fit, 1) == chosen(thin_fit, 1)

    # Same guard when folds are passed as an explicit list of masks.
    masks = [(fold_map == fold_id) for fold_id in (0, 1, 2)]
    masked_fit = fit_lofo_hysteresis_nms(prob, flipped, masks, **grid)
    assert chosen(masked_fit, 1) == chosen(thin_fit, 1)


def test_reported_holdout_score_matches_rescore():
    prob = _horizontal_blob(height=21, width=24, center=10)
    truth = np.zeros(prob.shape, dtype=bool)
    truth[10, :] = True
    fold_map = np.zeros(prob.shape, dtype=np.int32)
    fold_map[:, 8:16] = 1
    fold_map[:, 16:] = 2
    report = fit_lofo_hysteresis_nms(
        prob,
        truth,
        fold_map,
        t_high_values=(0.5, 0.9),
        t_low_values=(0.3, 0.5),
        min_area_values=(0,),
        use_nms_values=(False, True),
        half_width_values=(1.5,),
        redilate_radius_values=(0, 1),
    )
    for row in report["per_fold"]:
        prediction = postprocess_hysteresis_nms(
            prob,
            row["t_high"],
            row["t_low"],
            min_area=row["min_area"],
            use_nms=row["use_nms"],
            half_width=1.5 if row["half_width"] is None else row["half_width"],
            redilate_radius=0 if row["redilate_radius"] is None else row["redilate_radius"],
        )
        score = distance_weighted_tversky(
            prediction.astype(np.float64),
            truth,
            valid_mask=fold_map == row["fold"],
        )
        assert score == pytest.approx(row["holdout_score"])


def test_invalid_half_width_and_fold_map_raise():
    prob = _horizontal_blob(height=9, width=9, center=4)
    with pytest.raises(ValueError, match="half_width"):
        oriented_ridge_nms(prob, half_width=0)
    with pytest.raises(ValueError, match="at least two folds"):
        fit_lofo_hysteresis_nms(
            prob,
            prob > 0.5,
            np.zeros(prob.shape, dtype=np.int32),
            t_high_values=(0.5,),
            t_low_values=(0.5,),
            min_area_values=(0,),
            use_nms_values=(False,),
        )


def test_tune_ridge_nms_cli_help():
    script = Path(__file__).resolve().parents[1] / "scripts" / "tune_ridge_nms.py"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    result = subprocess.run(
        [sys.executable, str(script), "--help"],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
        env=env,
    )
    assert result.returncode == 0, result.stderr
    assert "--oof-prob" in result.stdout
    assert "--labels" in result.stdout
    assert "--folds" in result.stdout
    assert "--out-json" in result.stdout


def test_tune_ridge_nms_cli_writes_json_summary(tmp_path: Path):
    prob = _horizontal_blob(height=21, width=24, center=10)
    labels = np.zeros(prob.shape, dtype=np.uint8)
    labels[10, :] = 1
    fold_map = np.zeros(prob.shape, dtype=np.int32)
    fold_map[:, 8:16] = 1
    fold_map[:, 16:] = 2
    oof_path = tmp_path / "oof.npy"
    label_path = tmp_path / "labels.npy"
    fold_path = tmp_path / "folds.npy"
    out_path = tmp_path / "nested" / "summary.json"
    np.save(oof_path, prob)
    np.save(label_path, labels)
    np.save(fold_path, fold_map)

    script = Path(__file__).resolve().parents[1] / "scripts" / "tune_ridge_nms.py"
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--oof-prob",
            str(oof_path),
            "--labels",
            str(label_path),
            "--folds",
            str(fold_path),
            "--out-json",
            str(out_path),
            "--t-high",
            "0.5",
            "0.9",
            "--t-low",
            "0.3",
            "0.5",
            "--min-area",
            "0",
            "--half-width",
            "1.5",
            "--redilate-radius",
            "0",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    summary = json.loads(out_path.read_text())
    for key in (
        "raw_mean",
        "hysteresis_mean",
        "hysteresis_nms_mean",
        "delta_nms_minus_raw",
        "delta_nms_minus_hysteresis",
        "final_hysteresis",
        "final_hysteresis_nms",
        "per_fold",
    ):
        assert key in summary
    assert len(summary["per_fold"]) == 3
    assert summary["final_hysteresis_nms"]["use_nms"] is True
    assert summary["final_hysteresis"]["use_nms"] is False
    assert summary["inputs"]["oof_prob_sha256"]
    assert "hysteresis + NMS" in result.stdout
