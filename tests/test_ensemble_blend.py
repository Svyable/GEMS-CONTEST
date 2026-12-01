"""LOFO logit/rank blending and seam-free stitch windows."""

from __future__ import annotations

import inspect
import itertools
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from scipy.special import expit

from gems.calibration import exact_threshold_curve
from gems.ensemble_blend import apply_blend, fit_lofo_blend
from gems.metric import distance_weighted_tversky
from gems.tiling import blend_predictions, extract_patch, generate_windows
from gems.tta import make_stitch_window

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import finalize_ensemble
import infer_tta_checkpoints


def _sigmoid_ridge(height: int = 32, width: int = 40, row: int = 16) -> tuple[np.ndarray, np.ndarray]:
    distance = np.abs(np.arange(height) - row)[:, None]
    logits = 5.0 - distance.astype(np.float64) * 1.8
    sharp = np.broadcast_to(1.0 / (1.0 + np.exp(-logits)), (height, width)).copy()
    labels = np.zeros((height, width), dtype=bool)
    labels[row, 4 : width - 4] = True
    return sharp, labels


def _disagreement(height: int = 36, width: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """Sharp model with a confident false spur, plus a compressed but correct model."""
    labels = np.zeros((height, width), dtype=bool)
    fault_row = height // 2
    labels[fault_row, 2:-2] = True
    spur = np.zeros_like(labels)
    spur[fault_row + 4, 2:-2] = True
    sharp = np.full((height, width), 0.04, dtype=np.float64)
    sharp[labels] = 0.62
    sharp[spur] = 0.98
    compressed = np.full((height, width), 0.34, dtype=np.float64)
    compressed[labels] = 0.66
    compressed[spur] = 0.36
    return np.stack([sharp, compressed]), labels


def _strips(shape: tuple[int, int], n_folds: int) -> list[np.ndarray]:
    _height, width = shape
    edges = np.linspace(0, width, n_folds + 1, dtype=int)
    masks = []
    for start, stop in itertools.pairwise(edges):
        mask = np.zeros(shape, dtype=bool)
        mask[:, start:stop] = True
        masks.append(mask)
    return masks


def _best_binary_score(probabilities: np.ndarray, labels: np.ndarray, mask: np.ndarray | None = None) -> float:
    curve = exact_threshold_curve(probabilities, labels, valid_mask=mask)
    return float(curve.scores.max())


def _naive_prob_lofo(probs: np.ndarray, labels: np.ndarray, masks: list[np.ndarray]) -> float:
    """Equal-weight probability mean with the threshold fit on the other folds."""
    weights = np.ones(probs.shape[0], dtype=np.float64) / probs.shape[0]
    blended = apply_blend(probs, weights, mode="prob")
    scores = []
    for index, heldout in enumerate(masks):
        train = np.zeros(labels.shape, dtype=bool)
        for other_index, other in enumerate(masks):
            if other_index != index:
                train |= other
        curve = exact_threshold_curve(blended, labels, valid_mask=train)
        binary = np.zeros(labels.shape, dtype=np.float64)
        binary[heldout] = blended[heldout] >= curve.best_threshold
        scores.append(
            distance_weighted_tversky(binary, labels, valid_mask=heldout)
        )
    return float(np.mean(scores))


def test_prob_blend_is_the_weighted_mean_and_normalizes_weights():
    left = np.array([[1.0, 0.0], [0.25, 0.75]], dtype=np.float64)
    right = np.array([[0.0, 1.0], [0.75, 0.25]], dtype=np.float64)
    blended = apply_blend([left, right], [2.0, 2.0], mode="prob")
    assert blended.shape == left.shape
    assert np.allclose(blended, 0.5 * (left + right))


def test_logit_blend_matches_temperature_scaled_log_odds():
    left = np.array([[0.9, 0.2], [0.8, 0.4]], dtype=np.float64)
    right = np.array([[0.6, 0.7], [0.3, 0.55]], dtype=np.float64)
    stack = np.stack([left, right])
    weights = np.array([0.25, 0.75])
    temperatures = np.array([0.5, 2.0])
    clipped = np.clip(stack, 1e-6, 1.0 - 1e-6)
    logits = np.log(clipped / (1.0 - clipped))
    manual = expit(np.tensordot(weights / temperatures, logits, axes=(0, 0)))
    blended = apply_blend(stack, weights, mode="logit", temperatures=temperatures)
    assert np.allclose(blended, manual)
    arithmetic = apply_blend(stack, weights, mode="prob")
    assert not np.allclose(blended, arithmetic)


def test_power_mean_matches_prob_at_gamma_one_and_geometric_at_zero():
    rng = np.random.default_rng(1)
    probs = rng.uniform(0.05, 0.95, size=(3, 6, 7))
    weights = np.array([0.2, 0.5, 0.3])
    assert np.allclose(
        apply_blend(probs, weights, mode="power", power=1.0),
        apply_blend(probs, weights, mode="prob"),
    )
    geometric = apply_blend(probs, weights, mode="power", power=0.0)
    manual = np.exp(np.tensordot(weights, np.log(probs), axes=(0, 0)))
    assert np.allclose(geometric, manual)
    quadratic = apply_blend(probs, weights, mode="power", power=2.0)
    expected = np.sqrt(np.tensordot(weights, probs**2, axes=(0, 0)))
    assert np.allclose(quadratic, expected)
    assert np.all((quadratic >= 0.0) & (quadratic <= 1.0))


def test_rank_blend_is_invariant_to_monotonic_recalibration():
    sharp, _labels = _sigmoid_ridge()
    compressed = 0.3 + 0.4 * sharp
    assert compressed.min() >= 0.3 - 1e-9
    assert compressed.max() <= 0.7 + 1e-9
    weights = np.array([0.3, 0.7])
    reference = apply_blend(np.stack([sharp, sharp]), weights, mode="rank")
    squeezed = apply_blend(np.stack([sharp, compressed]), weights, mode="rank")
    cubed = apply_blend(np.stack([sharp, sharp**3]), weights, mode="rank")
    assert np.allclose(reference, squeezed)
    assert np.allclose(reference, cubed)


def test_logit_temperature_and_rank_beat_naive_prob_mean():
    """Compressed and over-confident models: logit temperature and ranks separate the fault."""
    sharp, labels = _sigmoid_ridge()
    compressed = 0.3 + 0.4 * sharp
    stack = np.stack([sharp, compressed])
    naive = apply_blend(stack, [0.5, 0.5], mode="prob")
    calibrated = apply_blend(stack, [0.5, 0.5], mode="logit", temperatures=[1.0, 0.2])
    assert distance_weighted_tversky(calibrated, labels) > distance_weighted_tversky(naive, labels) + 0.05

    probs, fault = _disagreement()
    naive_binary = _best_binary_score(apply_blend(probs, [0.5, 0.5], mode="prob"), fault)
    logit = apply_blend(probs, [0.5, 0.5], mode="logit", temperatures=[1.0, 0.25])
    ranked = apply_blend(probs, [0.2, 0.8], mode="rank")
    assert _best_binary_score(logit, fault) > naive_binary
    assert _best_binary_score(ranked, fault) > naive_binary
    assert distance_weighted_tversky(logit, fault) > distance_weighted_tversky(
        apply_blend(probs, [0.5, 0.5], mode="prob"), fault
    )


def test_lofo_logit_and_rank_beat_naive_prob_mean():
    probs, labels = _disagreement()
    masks = _strips(labels.shape, 5)
    naive = _naive_prob_lofo(probs, labels, masks)
    logit = fit_lofo_blend(probs, labels, masks, mode="logit", calibrate_temperature=True)
    ranked = fit_lofo_blend(probs, labels, masks, mode="rank", calibrate_temperature=False)
    assert logit.mean_score > naive
    assert ranked.mean_score > naive
    assert logit.aggregate_oof_score > naive
    assert np.isclose(logit.mean_score, logit.per_fold_scores.mean())
    assert np.isclose(logit.std_score, logit.per_fold_scores.std())
    assert np.allclose(logit.full_data_weights.sum(), 1.0)
    assert np.all(logit.full_data_weights >= 0.0)
    assert np.all(logit.full_data_temperatures > 0.0)


def test_strict_lofo_ignores_held_out_fold_labels():
    """Fold k labels must not change the weights or threshold used on fold k."""
    height, width = 12, 20
    labels = np.zeros((height, width), dtype=bool)
    labels[6, 1:-1] = True
    masks = _strips((height, width), 5)
    correct = np.where(labels, 0.9, 0.1).astype(np.float64)
    inverted_on_fold0 = correct.copy()
    inverted_on_fold0[masks[0]] = np.where(labels[masks[0]], 0.1, 0.9)
    probs = np.stack([correct, inverted_on_fold0])

    flipped = labels.copy()
    flipped[masks[0]] = ~labels[masks[0]]

    for mode, calibrate in (("prob", False), ("logit", True)):
        original = fit_lofo_blend(
            probs, labels, masks, mode=mode, calibrate_temperature=calibrate
        )
        changed = fit_lofo_blend(
            probs, flipped, masks, mode=mode, calibrate_temperature=calibrate
        )
        held = original.folds[0]
        held_again = changed.folds[0]
        assert np.allclose(held.weights, held_again.weights)
        assert held.threshold == pytest.approx(held_again.threshold)
        assert np.allclose(held.temperatures, held_again.temperatures)
        # The other folds train on fold 0, so some fitted parameter must move.
        # Logit search can absorb the flip in temperature while weights stay put.
        neighbor = original.folds[1]
        neighbor_again = changed.folds[1]
        weights_moved = not np.allclose(neighbor.weights, neighbor_again.weights)
        temperatures_moved = not np.allclose(neighbor.temperatures, neighbor_again.temperatures)
        assert weights_moved or temperatures_moved


def test_tied_models_keep_equal_weights_and_unit_temperature():
    labels = np.zeros((12, 16), dtype=bool)
    labels[6, 2:-2] = True
    probability = np.where(labels, 0.85, 0.15).astype(np.float64)
    probs = np.stack([probability, probability])
    masks = _strips(labels.shape, 4)
    fitted = fit_lofo_blend(probs, labels, masks, mode="logit", calibrate_temperature=True)
    for fold in fitted.folds:
        assert np.allclose(fold.weights, [0.5, 0.5])
        assert np.allclose(fold.temperatures, [1.0, 1.0])
    assert np.allclose(fitted.full_data_weights, [0.5, 0.5])
    assert np.allclose(fitted.full_data_temperatures, [1.0, 1.0])
    assert 0.0 <= fitted.aggregate_oof_score <= 1.0


def test_integer_fold_map_is_accepted_and_invalid_masks_are_rejected():
    labels = np.zeros((8, 8), dtype=bool)
    labels[3, 1:7] = True
    probability = np.where(labels, 0.8, 0.2).astype(np.float64)
    fold_map = np.zeros((8, 8), dtype=np.int16)
    fold_map[:, 4:] = 1
    fold_map[0, 0] = -1
    fitted = fit_lofo_blend(
        np.stack([probability, probability]),
        labels,
        fold_map,
        mode="prob",
        calibrate_temperature=False,
    )
    assert [fold.fold_index for fold in fitted.folds] == [0, 1]

    overlap = _strips((8, 8), 2)
    overlap[1][:, 3] = True
    with pytest.raises(ValueError, match="disjoint"):
        fit_lofo_blend(np.stack([probability, probability]), labels, overlap, mode="prob")
    with pytest.raises(ValueError, match="at least two"):
        fit_lofo_blend(
            np.stack([probability, probability]),
            labels,
            [np.ones((8, 8), dtype=bool)],
            mode="prob",
        )


def test_apply_blend_rejects_bad_inputs():
    probs = np.zeros((2, 2, 2), dtype=np.float64)
    with pytest.raises(ValueError, match="mode"):
        apply_blend(probs, [0.5, 0.5], mode="mean")
    with pytest.raises(ValueError, match="non-negative"):
        apply_blend(probs, [0.5, -0.5], mode="prob")
    with pytest.raises(ValueError, match="positive"):
        apply_blend(probs, [0.5, 0.5], mode="logit", temperatures=[1.0, 0.0])
    with pytest.raises(ValueError, match="\\[0, 1\\]"):
        apply_blend(np.array([[[1.2]], [[0.2]]]), [0.5, 0.5], mode="prob")


@pytest.mark.parametrize("kind", ["hann", "gaussian"])
def test_stitch_window_is_symmetric_positive_and_tapered(kind: str):
    window = make_stitch_window(17, 13, kind=kind, min_weight=0.05)
    assert window.shape == (17, 13)
    assert window.dtype == np.float64
    assert np.allclose(window, window[::-1, :])
    assert np.allclose(window, window[:, ::-1])
    assert np.all(window >= 0.05 - 1e-12)
    assert window[0, 0] == pytest.approx(0.05)
    assert window[0, 0] == pytest.approx(window.min())
    assert window[8, 6] == pytest.approx(1.0)
    assert window[8, 6] > window[8, 0]
    if kind == "hann":
        # Hann endpoints are zero, so the whole border sits on the floor.
        assert window[8, 0] == pytest.approx(window[0, 0])
    else:
        assert window[8, 0] > window[0, 0]
    center_col = 6
    assert np.all(np.diff(window[8, : center_col + 1]) >= -1e-12)
    assert np.all(np.diff(window[8, center_col:]) <= 1e-12)
    midpoint = window[8, center_col // 2]
    assert window.min() < midpoint < window.max()


def test_stitch_window_uniform_and_even_sizes():
    uniform = make_stitch_window(8, 9, kind="uniform", min_weight=0.05)
    assert np.allclose(uniform, 1.0)
    even = make_stitch_window(16, 16, kind="hann", min_weight=0.05)
    assert np.allclose(even, even[::-1, ::-1])
    assert even.min() >= 0.05 - 1e-12
    assert even[7, 7] == pytest.approx(even.max())
    assert even[7, 7] == pytest.approx(even[8, 8])
    hann = make_stitch_window(17, 13, kind="hann")
    gaussian = make_stitch_window(17, 13, kind="gaussian")
    assert not np.allclose(hann, gaussian)
    assert make_stitch_window(1, 5, kind="hann").shape == (1, 5)
    with pytest.raises(ValueError, match="kind"):
        make_stitch_window(4, 4, kind="cosine")
    with pytest.raises(ValueError, match="min_weight"):
        make_stitch_window(4, 4, min_weight=0.0)


def test_hann_stitch_reconstructs_overlapping_tiles_without_seams():
    image = np.linspace(0.0, 1.0, 36 * 40, dtype=np.float64).reshape(36, 40)
    windows = generate_windows(image.shape, patch_size=16, overlap=8)
    patches = [extract_patch(image, window, patch_size=16, fill_value=0.0) for window in windows]
    weights = make_stitch_window(16, 16, kind="hann", min_weight=0.05)
    reconstructed = blend_predictions(
        image.shape,
        windows,
        patches,
        patch_size=16,
        weights=weights,
    )
    assert np.allclose(reconstructed, image, atol=1e-6)
    assert np.all(weights >= 0.05 - 1e-12)


def test_infer_tta_stitch_window_defaults_to_legacy_cosine():
    parameter = inspect.signature(infer_tta_checkpoints.infer_with_tta).parameters["stitch_window"]
    assert parameter.default is None
    result = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "infer_tta_checkpoints.py"), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "--stitch-window" in result.stdout
    for name in ("uniform", "hann", "gaussian"):
        assert name in result.stdout


def test_finalize_ensemble_help_keeps_legacy_modes_and_lists_blend_flags():
    result = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "finalize_ensemble.py"), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "--modes" in result.stdout
    assert "--blend-mode" in result.stdout
    assert "--calibrate-temp" in result.stdout
    for name in ("prob", "logit", "power", "rank"):
        assert name in result.stdout


def test_calibrate_temp_requires_logit_blend_mode(capsys: pytest.CaptureFixture[str]):
    old_argv = sys.argv
    try:
        sys.argv = [
            "finalize_ensemble.py",
            "--model", "name=a,oof=missing,full=missing.tif",
            "--model", "name=b,oof=missing,full=missing.tif",
            "--out-prefix", "unused",
            "--calibrate-temp",
        ]
        assert finalize_ensemble.main() == 1
    finally:
        sys.argv = old_argv
    assert "requires --blend-mode logit" in capsys.readouterr().err


def _write_raster(path: Path, data: np.ndarray, dtype: str) -> None:
    height, width = data.shape
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=width,
        height=height,
        count=1,
        dtype=dtype,
        crs="EPSG:32611",
        transform=from_origin(0, height, 1, 1),
    ) as dst:
        dst.write(data, 1)


def test_finalize_ensemble_blend_mode_cli_is_opt_in(tmp_path: Path):
    truth = np.zeros((8, 10), dtype=np.uint8)
    truth[4, :] = 1
    fold_map = np.zeros((8, 10), dtype=np.int16)
    fold_map[:, 5:] = 1
    truth_path = tmp_path / "truth.tif"
    fold_path = tmp_path / "folds.tif"
    _write_raster(truth_path, truth, "uint8")
    _write_raster(fold_path, fold_map, "int16")

    model_a = np.where(truth, 0.9, 0.08).astype(np.float32)
    model_b = np.where(truth, 0.75, 0.12).astype(np.float32)
    specs = []
    for name, raster in (("model_a", model_a), ("model_b", model_b)):
        oof = tmp_path / name
        oof.mkdir()
        for fold in (0, 1):
            _write_raster(oof / f"fold-{fold}.tif", raster, "float32")
        full_path = tmp_path / f"{name}.tif"
        _write_raster(full_path, raster, "float32")
        specs.append(f"name={name},oof={oof},full={full_path}")

    out_prefix = tmp_path / "ensemble"
    old_argv = sys.argv
    try:
        sys.argv = [
            "finalize_ensemble.py",
            "--model", specs[0],
            "--model", specs[1],
            "--fold-map", str(fold_path),
            "--truth", str(truth_path),
            "--blend-mode", "logit",
            "--calibrate-temp",
            "--out-prefix", str(out_prefix),
        ]
        assert finalize_ensemble.main() == 0
    finally:
        sys.argv = old_argv

    summary = json.loads((tmp_path / "ensemble-summary.json").read_text())
    assert summary["best_mode"] == "logit"
    assert summary["lofo"]["mode"] == "logit"
    assert summary["lofo"]["mean"] > 0.0
    weights = np.asarray(summary["lofo"]["full_data_weights"], dtype=np.float64)
    assert np.allclose(weights.sum(), 1.0)
    assert (tmp_path / "ensemble.tif").exists()
    assert (tmp_path / "ensemble-thr.tif").exists()
