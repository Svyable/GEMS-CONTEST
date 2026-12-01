"""Tests for scripts/finalize_ensemble.py multi-model ensemble CLI."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

# Add repo to path for imports
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))

import finalize_ensemble


def test_parse_model_spec():
    """parse_model_spec extracts name, oof dir, and full path."""
    name, oof, full = finalize_ensemble.parse_model_spec(
        "name=model1,oof=runs/model1-spatial,full=submissions/model1.tif"
    )
    assert name == "model1"
    assert oof == "runs/model1-spatial"
    assert full == "submissions/model1.tif"


def test_parse_model_spec_requires_all_fields():
    """parse_model_spec rejects incomplete specs."""
    with pytest.raises(ValueError, match="must have name, oof, and full"):
        finalize_ensemble.parse_model_spec("name=model1,oof=runs/model1")


def test_blend_mean():
    """blend_mean computes equal-weight arithmetic mean."""
    pred_a = np.array([[0.2, 0.4], [0.6, 0.8]], dtype=np.float32)
    pred_b = np.array([[0.4, 0.6], [0.8, 1.0]], dtype=np.float32)
    
    result = finalize_ensemble.blend_mean([pred_a, pred_b])
    
    expected = np.array([[0.3, 0.5], [0.7, 0.9]], dtype=np.float64)
    assert result.shape == (2, 2)
    assert np.allclose(result, expected, atol=1e-6)


def test_blend_mean_multiple_models():
    """blend_mean handles 3+ models."""
    preds = [
        np.array([[0.2]], dtype=np.float32),
        np.array([[0.5]], dtype=np.float32),
        np.array([[0.8]], dtype=np.float32),
    ]
    
    result = finalize_ensemble.blend_mean(preds)
    
    assert np.allclose(result, [[0.5]], atol=1e-6)


def test_blend_logit_mean():
    """blend_logit_mean averages in logit space then applies sigmoid."""
    # Test with symmetric probabilities
    pred_a = np.array([[0.1, 0.5, 0.9]], dtype=np.float32)
    pred_b = np.array([[0.1, 0.5, 0.9]], dtype=np.float32)
    
    result = finalize_ensemble.blend_logit_mean([pred_a, pred_b])
    
    # Same inputs -> same output
    assert result.shape == (1, 3)
    assert np.allclose(result, [[0.1, 0.5, 0.9]], atol=1e-3)


def test_blend_logit_mean_clips_extremes():
    """blend_logit_mean safely handles probabilities near 0 and 1."""
    pred_a = np.array([[0.0, 0.5, 1.0]], dtype=np.float32)
    pred_b = np.array([[0.01, 0.5, 0.99]], dtype=np.float32)
    
    result = finalize_ensemble.blend_logit_mean([pred_a, pred_b])
    
    assert result.shape == (1, 3)
    assert np.all(np.isfinite(result))
    assert np.all((result >= 0) & (result <= 1))


def test_blend_logit_mean_differs_from_arithmetic():
    """blend_logit_mean produces different result than arithmetic mean."""
    # Use asymmetric values so logit mean differs from arithmetic
    pred_a = np.array([[0.2]], dtype=np.float32)
    pred_b = np.array([[0.8]], dtype=np.float32)
    pred_c = np.array([[0.3]], dtype=np.float32)
    
    arithmetic = finalize_ensemble.blend_mean([pred_a, pred_b, pred_c])
    logit = finalize_ensemble.blend_logit_mean([pred_a, pred_b, pred_c])
    
    # With 0.2, 0.8, 0.3, arithmetic mean is 0.433, logit mean should differ
    assert not np.allclose(logit, arithmetic, atol=1e-3)


def test_blend_weighted():
    """blend_weighted applies weight vector."""
    pred_a = np.array([[1.0, 0.0]], dtype=np.float32)
    pred_b = np.array([[0.0, 1.0]], dtype=np.float32)
    weights = np.array([0.7, 0.3])
    
    result = finalize_ensemble.blend_weighted([pred_a, pred_b], weights)
    
    assert np.allclose(result, [[0.7, 0.3]], atol=1e-6)


def test_blend_weighted_normalizes():
    """blend_weighted works with any positive weights (normalized internally in optimizer)."""
    pred_a = np.array([[1.0]], dtype=np.float32)
    pred_b = np.array([[0.0]], dtype=np.float32)
    weights = np.array([2.0, 2.0])  # Sum to 4, not 1
    
    # With equal weights, result should be mean
    result = finalize_ensemble.blend_weighted([pred_a, pred_b], weights / weights.sum())
    
    assert np.allclose(result, [[0.5]], atol=1e-6)


def test_fit_lofo_weights_regularized_single_model():
    """fit_lofo_weights_regularized returns weight=1.0 for single model."""
    from gems.ensemble import EnsembleMember
    
    members = [
        EnsembleMember("only", {0: np.array([[0.5, 0.6]], dtype=np.float32)})
    ]
    truth = np.array([[True, False]], dtype=bool)
    fold_map = np.array([[0, 0]], dtype=np.int16)
    valid = np.ones_like(truth, dtype=bool)
    
    weights = finalize_ensemble.fit_lofo_weights_regularized(
        members, [0], truth, fold_map, valid
    )
    
    assert 0 in weights
    assert np.allclose(weights[0], [1.0], atol=1e-6)


def test_fit_lofo_weights_regularized_two_folds():
    """fit_lofo_weights_regularized fits fold 0 on fold 1, vice versa."""
    from gems.ensemble import EnsembleMember
    
    members = [
        EnsembleMember(
            "a",
            {
                0: np.array([[0.9, 0.1]], dtype=np.float32),
                1: np.array([[0.2, 0.8]], dtype=np.float32),
            },
        ),
        EnsembleMember(
            "b",
            {
                0: np.array([[0.3, 0.7]], dtype=np.float32),
                1: np.array([[0.8, 0.2]], dtype=np.float32),
            },
        ),
    ]
    truth = np.array([[True, False]], dtype=bool)
    fold_map = np.array([[0, 1]], dtype=np.int16)
    valid = np.ones_like(truth, dtype=bool)
    
    # Fit weights with minimal regularization
    weights = finalize_ensemble.fit_lofo_weights_regularized(
        members, [0, 1], truth, fold_map, valid, l2_lambda=0.01
    )
    
    assert 0 in weights and 1 in weights
    # Each fold's weights should sum to 1
    assert np.allclose(weights[0].sum(), 1.0, atol=1e-6)
    assert np.allclose(weights[1].sum(), 1.0, atol=1e-6)
    # Weights should be non-negative
    assert np.all(weights[0] >= 0)
    assert np.all(weights[1] >= 0)


def test_fit_lofo_weights_regularized_prevents_collapse():
    """fit_lofo_weights_regularized with high l2_lambda stays near equal weights."""
    from gems.ensemble import EnsembleMember
    
    # Create models where one is clearly better
    members = [
        EnsembleMember(
            "perfect",
            {
                0: np.array([[0.99, 0.01]], dtype=np.float32),
                1: np.array([[0.99, 0.01]], dtype=np.float32),
            },
        ),
        EnsembleMember(
            "random",
            {
                0: np.array([[0.5, 0.5]], dtype=np.float32),
                1: np.array([[0.5, 0.5]], dtype=np.float32),
            },
        ),
    ]
    truth = np.array([[True, False]], dtype=bool)
    fold_map = np.array([[0, 1]], dtype=np.int16)
    valid = np.ones_like(truth, dtype=bool)
    
    # With high regularization, weights should stay close to equal
    weights = finalize_ensemble.fit_lofo_weights_regularized(
        members, [0, 1], truth, fold_map, valid, l2_lambda=10.0
    )
    
    # Both weights should be reasonably close to 0.5
    for fold in [0, 1]:
        assert np.all(weights[fold] >= 0.2), f"Weights collapsed: {weights[fold]}"
        assert np.all(weights[fold] <= 0.8), f"Weights collapsed: {weights[fold]}"


def test_fit_lofo_weights_respects_min_weight():
    """fit_lofo_weights_regularized respects min_weight constraint."""
    from gems.ensemble import EnsembleMember
    
    # Create models where one is much better
    members = [
        EnsembleMember(
            "perfect",
            {
                0: np.array([[0.99, 0.01]], dtype=np.float32),
                1: np.array([[0.99, 0.01]], dtype=np.float32),
            },
        ),
        EnsembleMember(
            "random",
            {
                0: np.array([[0.5, 0.5]], dtype=np.float32),
                1: np.array([[0.5, 0.5]], dtype=np.float32),
            },
        ),
    ]
    truth = np.array([[True, False]], dtype=bool)
    fold_map = np.array([[0, 1]], dtype=np.int16)
    valid = np.ones_like(truth, dtype=bool)
    
    # With min_weight=0.2, all weights should be >= 0.2
    weights = finalize_ensemble.fit_lofo_weights_regularized(
        members, [0, 1], truth, fold_map, valid, l2_lambda=0.1, min_weight=0.2
    )
    
    for fold in [0, 1]:
        assert np.all(weights[fold] >= 0.19), f"Min weight violated: {weights[fold]}"


def test_lofo_evaluation_leak_free():
    """score_oof_lofo evaluates fold k with weights fit on other folds.
    
    This is the critical LOFO property: changing fold 0's labels should NOT
    change fold 0's weight vector (which was fit on fold 1 only).
    """
    from gems.ensemble import EnsembleMember
    
    members = [
        EnsembleMember(
            "a",
            {
                0: np.array([[0.9, 0.1]], dtype=np.float32),
                1: np.array([[0.2, 0.8]], dtype=np.float32),
            },
        ),
        EnsembleMember(
            "b",
            {
                0: np.array([[0.3, 0.7]], dtype=np.float32),
                1: np.array([[0.8, 0.2]], dtype=np.float32),
            },
        ),
    ]
    
    truth_original = np.array([[True, False]], dtype=bool)
    fold_map = np.array([[0, 1]], dtype=np.int16)
    valid = np.ones_like(truth_original, dtype=bool)
    
    # Fit weights on original truth
    weights_original = finalize_ensemble.fit_lofo_weights_regularized(
        members, [0, 1], truth_original, fold_map, valid, l2_lambda=0.01
    )
    
    # Change fold 0's label
    truth_modified = np.array([[False, False]], dtype=bool)
    
    # Refit weights
    weights_modified = finalize_ensemble.fit_lofo_weights_regularized(
        members, [0, 1], truth_modified, fold_map, valid, l2_lambda=0.01
    )
    
    # Fold 0's weights should be IDENTICAL (fit on fold 1 only)
    assert np.allclose(weights_original[0], weights_modified[0], atol=1e-9), (
        "LOFO violation: fold 0 weights changed when fold 0 labels changed"
    )


def test_apply_binary_threshold():
    """apply_binary_threshold binarizes with >= convention."""
    full_map = np.array([[0.3, 0.5, 0.7]], dtype=np.float64)
    valid = np.ones((1, 3), dtype=bool)
    
    result = finalize_ensemble.apply_binary_threshold(full_map, 0.5, valid)
    
    # >= convention: 0.5 becomes positive
    expected = np.array([[0.0, 1.0, 1.0]], dtype=np.float32)
    assert np.allclose(result, expected, atol=1e-6)


def test_apply_binary_threshold_refuses_degenerate():
    """apply_binary_threshold rejects threshold that makes map constant."""
    full_map = np.array([[0.3, 0.3, 0.3]], dtype=np.float64)
    valid = np.ones((1, 3), dtype=bool)
    
    # Threshold below min makes all positive
    with pytest.raises(ValueError, match="constant inside the valid region"):
        finalize_ensemble.apply_binary_threshold(full_map, 0.0, valid)
    
    # Threshold above max makes all negative
    with pytest.raises(ValueError, match="constant inside the valid region"):
        finalize_ensemble.apply_binary_threshold(full_map, 0.9, valid)


def test_apply_binary_threshold_preserves_invalid():
    """apply_binary_threshold sets invalid pixels to NaN."""
    full_map = np.array([[0.3, 0.5, 0.7]], dtype=np.float64)
    valid = np.array([[True, False, True]], dtype=bool)
    
    result = finalize_ensemble.apply_binary_threshold(full_map, 0.5, valid)
    
    assert np.isnan(result[0, 1])
    assert np.isfinite(result[0, 0])
    assert np.isfinite(result[0, 2])


def test_sha256_array():
    """sha256_array computes reproducible hash."""
    data = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    
    hash1 = finalize_ensemble.sha256_array(data)
    hash2 = finalize_ensemble.sha256_array(data)
    
    assert isinstance(hash1, str)
    assert len(hash1) == 64  # SHA256 produces 64 hex chars
    assert hash1 == hash2


def test_sha256_array_differs_for_different_data():
    """sha256_array produces different hashes for different arrays."""
    data1 = np.array([[1.0, 2.0]], dtype=np.float32)
    data2 = np.array([[1.0, 3.0]], dtype=np.float32)
    
    hash1 = finalize_ensemble.sha256_array(data1)
    hash2 = finalize_ensemble.sha256_array(data2)
    
    assert hash1 != hash2


def test_integration_two_models_mean_mode(tmp_path):
    """Full integration: load 2 models, blend with mean, output GeoTIFFs and JSON."""
    # Create synthetic truth and fold map
    truth_path = tmp_path / "truth.tif"
    fold_map_path = tmp_path / "folds.tif"
    
    truth_data = np.array([
        [True, False, True, False],
        [False, True, False, True],
    ], dtype=bool).astype(np.uint8)
    
    fold_data = np.array([
        [0, 0, 1, 1],
        [0, 0, 1, 1],
    ], dtype=np.int16)
    
    transform = from_origin(0, 2, 1, 1)
    
    with rasterio.open(
        truth_path,
        "w",
        driver="GTiff",
        width=4,
        height=2,
        count=1,
        dtype="uint8",
        crs="EPSG:32611",
        transform=transform,
    ) as dst:
        dst.write(truth_data, 1)
    
    with rasterio.open(
        fold_map_path,
        "w",
        driver="GTiff",
        width=4,
        height=2,
        count=1,
        dtype="int16",
        crs="EPSG:32611",
        transform=transform,
    ) as dst:
        dst.write(fold_data, 1)
    
    # Create OOF predictions for two models
    oof_dir_a = tmp_path / "oof_a"
    oof_dir_b = tmp_path / "oof_b"
    oof_dir_a.mkdir()
    oof_dir_b.mkdir()
    
    # Model A: good on fold 0, diverse on fold 1
    pred_a_fold0 = np.array([[0.9, 0.1, 0.8, 0.2], [0.1, 0.9, 0.2, 0.8]], dtype=np.float32)
    pred_a_fold1 = np.array([[0.1, 0.1, 0.8, 0.2], [0.1, 0.1, 0.2, 0.8]], dtype=np.float32)
    
    # Model B: diverse on fold 0, good on fold 1
    pred_b_fold0 = np.array([[0.8, 0.2, 0.1, 0.1], [0.2, 0.8, 0.1, 0.1]], dtype=np.float32)
    pred_b_fold1 = np.array([[0.8, 0.2, 0.9, 0.1], [0.8, 0.2, 0.1, 0.9]], dtype=np.float32)
    
    for fold, pred in [(0, pred_a_fold0), (1, pred_a_fold1)]:
        with rasterio.open(
            oof_dir_a / f"fold-{fold}.tif",
            "w",
            driver="GTiff",
            width=4,
            height=2,
            count=1,
            dtype="float32",
            crs="EPSG:32611",
            transform=transform,
        ) as dst:
            dst.write(pred, 1)
    
    for fold, pred in [(0, pred_b_fold0), (1, pred_b_fold1)]:
        with rasterio.open(
            oof_dir_b / f"fold-{fold}.tif",
            "w",
            driver="GTiff",
            width=4,
            height=2,
            count=1,
            dtype="float32",
            crs="EPSG:32611",
            transform=transform,
        ) as dst:
            dst.write(pred, 1)
    
    # Create full-map predictions (average of OOF for simplicity)
    full_a = (pred_a_fold0 + pred_a_fold1) / 2
    full_b = (pred_b_fold0 + pred_b_fold1) / 2
    
    full_a_path = tmp_path / "full_a.tif"
    full_b_path = tmp_path / "full_b.tif"
    
    for path, data in [(full_a_path, full_a), (full_b_path, full_b)]:
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            width=4,
            height=2,
            count=1,
            dtype="float32",
            crs="EPSG:32611",
            transform=transform,
        ) as dst:
            dst.write(data, 1)
    
    # Run finalize_ensemble
    out_prefix = tmp_path / "ensemble"
    
    args = [
        "--model", f"name=model_a,oof={oof_dir_a},full={full_a_path}",
        "--model", f"name=model_b,oof={oof_dir_b},full={full_b_path}",
        "--fold-map", str(fold_map_path),
        "--truth", str(truth_path),
        "--modes", "mean",
        "--out-prefix", str(out_prefix),
    ]
    
    # Monkey-patch sys.argv
    import sys
    old_argv = sys.argv
    try:
        sys.argv = ["finalize_ensemble.py"] + args
        result = finalize_ensemble.main()
    finally:
        sys.argv = old_argv
    
    assert result == 0, "finalize_ensemble.main() failed"
    
    # Check outputs exist
    continuous_path = Path(str(out_prefix) + ".tif")
    thresholded_path = Path(str(out_prefix) + "-thr.tif")
    summary_path = Path(str(out_prefix) + "-summary.json")
    
    assert continuous_path.exists()
    assert thresholded_path.exists()
    assert summary_path.exists()
    
    # Check continuous blend
    with rasterio.open(continuous_path) as src:
        blended = src.read(1)
        assert blended.shape == (2, 4)
        assert blended.dtype == np.float32
        # Should be average of two models
        assert np.allclose(blended, (full_a + full_b) / 2, atol=1e-5)
    
    # Check thresholded blend is binary
    with rasterio.open(thresholded_path) as src:
        binary = src.read(1)
        assert binary.shape == (2, 4)
        # All finite values should be 0 or 1
        finite = binary[np.isfinite(binary)]
        assert np.all((finite == 0) | (finite == 1))
    
    # Check summary JSON
    with open(summary_path) as f:
        summary = json.load(f)
    
    assert summary["best_mode"] == "mean"
    assert "threshold" in summary
    assert "positive_fraction_in_valid" in summary
    assert "outputs" in summary
    assert summary["outputs"]["continuous"]["path"] == str(continuous_path)
    assert summary["outputs"]["thresholded"]["path"] == str(thresholded_path)
    assert len(summary["outputs"]["continuous"]["sha256"]) == 64
    assert len(summary["outputs"]["thresholded"]["sha256"]) == 64


def test_cli_requires_at_least_two_models(tmp_path):
    """CLI rejects less than 2 models."""
    truth_path = tmp_path / "truth.tif"
    fold_map_path = tmp_path / "folds.tif"
    
    # Create minimal files
    for path in [truth_path, fold_map_path]:
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            width=2,
            height=2,
            count=1,
            dtype="uint8",
            crs="EPSG:32611",
            transform=from_origin(0, 2, 1, 1),
        ) as dst:
            dst.write(np.ones((2, 2), dtype=np.uint8), 1)
    
    args = [
        "--model", "name=model_a,oof=/tmp/nonexistent,full=/tmp/nonexistent.tif",
        "--fold-map", str(fold_map_path),
        "--truth", str(truth_path),
        "--out-prefix", str(tmp_path / "out"),
    ]
    
    import sys
    old_argv = sys.argv
    try:
        sys.argv = ["finalize_ensemble.py"] + args
        result = finalize_ensemble.main()
    finally:
        sys.argv = old_argv
    
    assert result == 1  # Should fail with error


def test_cli_rejects_more_than_eight_models(tmp_path):
    """CLI rejects more than 8 models."""
    truth_path = tmp_path / "truth.tif"
    fold_map_path = tmp_path / "folds.tif"
    
    for path in [truth_path, fold_map_path]:
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            width=2,
            height=2,
            count=1,
            dtype="uint8",
            crs="EPSG:32611",
            transform=from_origin(0, 2, 1, 1),
        ) as dst:
            dst.write(np.ones((2, 2), dtype=np.uint8), 1)
    
    args = [
        "--fold-map", str(fold_map_path),
        "--truth", str(truth_path),
        "--out-prefix", str(tmp_path / "out"),
    ]
    
    # Add 9 models
    for i in range(9):
        args.extend(["--model", f"name=model_{i},oof=/tmp/x,full=/tmp/x.tif"])
    
    import sys
    old_argv = sys.argv
    try:
        sys.argv = ["finalize_ensemble.py"] + args
        result = finalize_ensemble.main()
    finally:
        sys.argv = old_argv
    
    assert result == 1  # Should fail
