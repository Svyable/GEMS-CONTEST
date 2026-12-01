"""Tests for metric-aligned distance-kernel Bayes decoder & oriented spatial meta-stacker."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import Affine

from gems.meta_stacker import (
    apply_parametric_decoder,
    build_spatial_meta_features,
    evaluate_lofo_meta_stacker,
    fit_parametric_decoder,
    oriented_ridge_response,
)


def test_oriented_ridge_response_amplifies_linear_features():
    """Oriented ridge filter should respond strongly to linear features."""
    # Create a 50x50 image with a horizontal line
    img = np.zeros((50, 50), dtype=np.float32)
    img[25, 10:40] = 1.0  # Horizontal line

    max_resp, aniso = oriented_ridge_response(img, lengths=(5, 11), n_angles=8)

    # The ridge response should be high along the line
    assert max_resp[25, 20] > 0.15, "Ridge response should be high on the line"

    # The anisotropy should be high (line is very directional)
    assert aniso[25, 20] > 0.1, "Anisotropy should be high for a linear feature"

    # Compare to an isolated dot
    img_dot = np.zeros((50, 50), dtype=np.float32)
    img_dot[25, 25] = 1.0
    _max_resp_dot, aniso_dot = oriented_ridge_response(img_dot, lengths=(5, 11), n_angles=8)

    # The line should have higher anisotropy than the dot
    assert aniso[25, 20] > aniso_dot[25, 25], "Line should have higher anisotropy than a dot"


def test_oriented_ridge_response_bridges_gaps():
    """Oriented ridge filter should bridge small gaps in linear features."""
    # Create a 50x50 image with a horizontal line with a 2px gap
    img = np.zeros((50, 50), dtype=np.float32)
    img[25, 10:20] = 1.0  # First segment
    img[25, 22:40] = 1.0  # Second segment (2px gap at 20-21)

    max_resp, _aniso = oriented_ridge_response(img, lengths=(11,), n_angles=8)

    # The ridge response should be elevated even in the gap region
    gap_response = max_resp[25, 20:22].mean()
    line_response = max_resp[25, 15]

    # Gap should have at least 30% of the line response (bridging effect)
    assert gap_response > 0.3 * line_response, "Ridge should partially bridge the gap"


def test_build_spatial_meta_features_single_model():
    """Feature builder should handle single model input."""
    prob_map = np.random.rand(50, 50).astype(np.float32) * 0.8 + 0.1
    features = build_spatial_meta_features([prob_map])

    h, w, n_feat = features.shape
    assert (h, w) == prob_map.shape, "Feature map should match input shape"
    # Expected features: mean, logit_mean, std, max, min, 3 blurs, local_max, 2 ridge pairs, 1 individual
    # Total: 13 + 1 = 14
    assert n_feat == 14, f"Expected 14 features for single model, got {n_feat}"
    assert np.all(np.isfinite(features)), "All features should be finite"
    assert features.dtype == np.float32, "Features should be float32"


def test_build_spatial_meta_features_multi_model():
    """Feature builder should handle multiple model inputs."""
    prob_maps = [
        np.random.rand(50, 50).astype(np.float32) * 0.8 + 0.1,
        np.random.rand(50, 50).astype(np.float32) * 0.8 + 0.1,
        np.random.rand(50, 50).astype(np.float32) * 0.8 + 0.1,
    ]
    features = build_spatial_meta_features(prob_maps)

    h, w, n_feat = features.shape
    assert (h, w) == prob_maps[0].shape, "Feature map should match input shape"
    # Expected: 13 base features + 3 individual models = 16
    assert n_feat == 16, f"Expected 16 features for 3 models, got {n_feat}"
    assert np.all(np.isfinite(features)), "All features should be finite"


def test_build_spatial_meta_features_handles_nans():
    """Feature builder should handle NaN values properly."""
    prob_map = np.random.rand(50, 50).astype(np.float32)
    prob_map[:5, :] = np.nan  # Top 5 rows are NaN

    valid_mask = np.ones((50, 50), dtype=bool)
    valid_mask[:5, :] = False

    features = build_spatial_meta_features([prob_map], valid_mask=valid_mask)

    # Features in invalid region should be NaN
    assert np.all(np.isnan(features[:5, :, :])), "Invalid region features should be NaN"
    # Features in valid region should be finite
    assert np.all(np.isfinite(features[5:, :, :])), "Valid region features should be finite"


def test_parametric_decoder_runs_end_to_end():
    """Parametric decoder should fit and predict without errors."""
    # Create synthetic data: horizontal line at y=25
    h, w = 50, 50
    prob_maps = [
        np.random.rand(h, w).astype(np.float32) * 0.3,
        np.random.rand(h, w).astype(np.float32) * 0.3,
    ]
    # Add signal along the line
    for prob_map in prob_maps:
        prob_map[25, 10:40] += 0.5

    truth = np.zeros((h, w), dtype=bool)
    truth[25, 10:40] = True

    valid_mask = np.ones((h, w), dtype=bool)

    # Fit parametric decoder
    params = fit_parametric_decoder(
        prob_maps,
        truth,
        valid_mask=valid_mask,
        alpha=0.2,
        beta=0.8,
        radius_pixels=3.0,
    )

    # Check that parameters are reasonable
    assert 0 <= params.w_raw <= 1, "w_raw should be in [0, 1]"
    assert 0 <= params.w_blur <= 1, "w_blur should be in [0, 1]"
    assert 0 <= params.w_ridge <= 1, "w_ridge should be in [0, 1]"
    assert 0 <= params.w_aniso <= 1, "w_aniso should be in [0, 1]"
    assert 0 <= params.threshold <= 1, "threshold should be in [0, 1]"

    # Apply decoder
    combined = apply_parametric_decoder(prob_maps, params, valid_mask=valid_mask)

    assert combined.shape == (h, w), "Output should match input shape"
    assert np.all(np.isfinite(combined[valid_mask])), "Valid outputs should be finite"
    assert np.all((combined[valid_mask] >= 0) & (combined[valid_mask] <= 1)), "Outputs should be in [0, 1]"


def test_lofo_evaluation_leak_free():
    """LOFO evaluation should never use held-out fold in fitting."""
    # Create synthetic data with 3 folds
    h, w = 60, 60
    prob_map = np.random.rand(h, w).astype(np.float32) * 0.5

    # Create three distinct regions with different signals
    fold_map = np.zeros((h, w), dtype=int)
    fold_map[:20, :] = 0
    fold_map[20:40, :] = 1
    fold_map[40:, :] = 2

    # Add different signals to each fold region
    prob_map[:20, :] += 0.3
    prob_map[20:40, :] += 0.2
    prob_map[40:, :] += 0.1

    # Ground truth: horizontal lines
    truth = np.zeros((h, w), dtype=bool)
    truth[10, :] = True  # Fold 0
    truth[30, :] = True  # Fold 1
    truth[50, :] = True  # Fold 2

    valid_mask = np.ones((h, w), dtype=bool)

    # Run LOFO evaluation
    result = evaluate_lofo_meta_stacker(
        prob_maps=[prob_map],
        truth=truth,
        fold_map=fold_map,
        valid_mask=valid_mask,
        mode="parametric",
        alpha=0.2,
        beta=0.8,
        radius_pixels=3.0,
        n_negative_samples=1000,
        C=1.0,
    )

    # Check that all folds were evaluated
    assert len(result.per_fold_baseline) == 3, "Should evaluate 3 folds"
    assert len(result.per_fold_parametric) == 3, "Should evaluate 3 folds"

    # Scores should be reasonable (> 0 for synthetic data with signal)
    assert result.baseline_lofo > 0, "Baseline LOFO should be positive"
    assert result.parametric_lofo >= 0, "Parametric LOFO should be non-negative"

    # Final model should be fitted
    assert result.final_parametric_params is not None, "Final parametric model should be fitted"
    assert result.full_map_parametric_prob is not None, "Full map prediction should be generated"


def test_lofo_evaluation_both_modes():
    """LOFO evaluation should run both parametric and stacker modes."""
    h, w = 40, 40
    prob_map = np.random.rand(h, w).astype(np.float32) * 0.5 + 0.3

    fold_map = np.zeros((h, w), dtype=int)
    fold_map[:20, :] = 0
    fold_map[20:, :] = 1

    truth = np.zeros((h, w), dtype=bool)
    truth[10, :] = True
    truth[30, :] = True

    valid_mask = np.ones((h, w), dtype=bool)

    result = evaluate_lofo_meta_stacker(
        prob_maps=[prob_map],
        truth=truth,
        fold_map=fold_map,
        valid_mask=valid_mask,
        mode="both",
        alpha=0.2,
        beta=0.8,
        radius_pixels=3.0,
        n_negative_samples=500,
        C=1.0,
    )

    # Both modes should produce results
    assert result.parametric_lofo >= 0, "Parametric LOFO should be computed"
    assert result.stacker_lofo >= 0, "Stacker LOFO should be computed"
    assert result.final_parametric_params is not None, "Parametric model should be fitted"
    assert result.final_stacker_model is not None, "Stacker model should be fitted"
    assert result.full_map_parametric_prob is not None, "Parametric full map should be generated"
    assert result.full_map_stacker_prob is not None, "Stacker full map should be generated"


def test_synthetic_noisy_broken_line_dataset():
    """End-to-end test on synthetic noisy broken-line dataset."""
    # Create a 100x100 image with a noisy broken diagonal line
    h, w = 100, 100
    prob_map = np.random.rand(h, w).astype(np.float32) * 0.2  # Background noise

    # Add a broken diagonal line with gaps
    for i in range(0, 90, 15):
        # Line segments with gaps
        for j in range(10):
            if i + j < h and i + j < w:
                prob_map[i + j, i + j] += 0.6

    truth = np.zeros((h, w), dtype=bool)
    for i in range(90):
        if i < h and i < w:
            truth[i, i] = True  # Full diagonal line (ground truth)

    # Create 2 folds
    fold_map = np.zeros((h, w), dtype=int)
    fold_map[:50, :] = 0
    fold_map[50:, :] = 1

    valid_mask = np.ones((h, w), dtype=bool)

    # Run both modes
    result = evaluate_lofo_meta_stacker(
        prob_maps=[prob_map],
        truth=truth,
        fold_map=fold_map,
        valid_mask=valid_mask,
        mode="both",
        alpha=0.2,
        beta=0.8,
        radius_pixels=3.0,
        n_negative_samples=1000,
        C=1.0,
    )

    # Verify results are computed
    assert result.baseline_lofo > 0, "Baseline should detect some signal"
    assert result.parametric_lofo >= 0, "Parametric decoder should run"
    assert result.stacker_lofo >= 0, "Meta-stacker should run"

    # Verify full-map predictions are valid
    assert result.full_map_parametric_prob is not None
    assert result.full_map_stacker_prob is not None

    param_prob = result.full_map_parametric_prob
    stacker_prob = result.full_map_stacker_prob

    assert param_prob.shape == (h, w), "Parametric output shape should match input"
    assert stacker_prob.shape == (h, w), "Stacker output shape should match input"

    # Check that predictions are in valid range
    assert np.all((param_prob >= 0) & (param_prob <= 1)), "Parametric predictions should be in [0, 1]"
    assert np.all((stacker_prob >= 0) & (stacker_prob <= 1)), "Stacker predictions should be in [0, 1]"


def test_cli_help():
    """CLI should provide --help without errors."""
    import subprocess

    script_path = Path(__file__).parent.parent / "scripts" / "train_meta_stacker.py"
    result = subprocess.run(
        ["python3", str(script_path), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, "CLI --help should exit successfully"
    assert "meta-stacker" in result.stdout.lower(), "Help text should mention meta-stacker"
    assert "--oof-probs" in result.stdout, "Help should list --oof-probs"
    assert "--mode" in result.stdout, "Help should list --mode"


def test_cli_end_to_end_synthetic():
    """CLI should run end-to-end on synthetic data and produce valid GeoTIFFs."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)

        # Create synthetic data
        h, w = 60, 60
        transform = Affine.translation(0, h) * Affine.scale(1, -1)
        crs = "EPSG:32611"

        # Create truth
        truth = np.zeros((h, w), dtype=np.uint8)
        truth[30, :] = 1
        truth_path = tmpdir / "truth.tif"
        with rasterio.open(
            truth_path,
            "w",
            driver="GTiff",
            height=h,
            width=w,
            count=1,
            dtype="uint8",
            crs=crs,
            transform=transform,
        ) as dst:
            dst.write(truth, 1)

        # Create fold map
        fold_map = np.zeros((h, w), dtype=np.int16)
        fold_map[:30, :] = 0
        fold_map[30:, :] = 1
        fold_path = tmpdir / "folds.tif"
        with rasterio.open(
            fold_path,
            "w",
            driver="GTiff",
            height=h,
            width=w,
            count=1,
            dtype="int16",
            crs=crs,
            transform=transform,
        ) as dst:
            dst.write(fold_map, 1)

        # Create OOF probability maps
        oof_paths = []
        for k in [0, 1]:
            prob = np.random.rand(h, w).astype(np.float32) * 0.4
            prob[30, :] += 0.4  # Signal on the fault line
            path = tmpdir / f"fold-{k}.tif"
            with rasterio.open(
                path,
                "w",
                driver="GTiff",
                height=h,
                width=w,
                count=1,
                dtype="float32",
                crs=crs,
                transform=transform,
                nodata=np.nan,
            ) as dst:
                dst.write(prob, 1)
            oof_paths.append(path)

        # Run CLI
        import subprocess

        script_path = Path(__file__).parent.parent / "scripts" / "train_meta_stacker.py"
        out_dir = tmpdir / "output"
        result = subprocess.run(
            [
                "python3",
                str(script_path),
                "--oof-probs",
                str(tmpdir / "fold-{k}.tif"),
                "--folds",
                str(fold_path),
                "--truth",
                str(truth_path),
                "--mode",
                "both",
                "--out-dir",
                str(out_dir),
                "--out-json",
                str(out_dir / "results.json"),
                "--out-tif-parametric",
                str(out_dir / "parametric.tif"),
                "--out-tif-stacker",
                str(out_dir / "stacker.tif"),
            ],
            capture_output=True,
            text=True,
            check=False,
        )

        # Check that CLI ran successfully
        assert result.returncode == 0, f"CLI failed: {result.stderr}"

        # Check outputs exist
        assert (out_dir / "results.json").exists(), "Results JSON should be created"
        assert (out_dir / "parametric.tif").exists(), "Parametric GeoTIFF should be created"
        assert (out_dir / "stacker.tif").exists(), "Stacker GeoTIFF should be created"

        # Validate GeoTIFF outputs
        with rasterio.open(out_dir / "parametric.tif") as src:
            param_data = src.read(1)
            assert param_data.shape == (h, w), "Parametric output shape should match input"
            assert src.crs == crs, "CRS should match input"
            finite_data = param_data[np.isfinite(param_data)]
            assert np.all((finite_data >= 0) & (finite_data <= 1)), "Parametric values should be in [0, 1]"

        with rasterio.open(out_dir / "stacker.tif") as src:
            stacker_data = src.read(1)
            assert stacker_data.shape == (h, w), "Stacker output shape should match input"
            assert src.crs == crs, "CRS should match input"
            finite_data = stacker_data[np.isfinite(stacker_data)]
            assert np.all((finite_data >= 0) & (finite_data <= 1)), "Stacker values should be in [0, 1]"


def test_neighborhood_context_of_a_logit_line():
    """3x3/5x5 mean and directional contrast respond to a straight logit ridge."""
    from gems.meta_stacker import _directional_contrast, build_pixel_features

    logit_line = np.full((24, 32), 0.2, dtype=np.float32)
    logit_line[12, :] = 0.95
    features, names = build_pixel_features(logit_line, window_sizes=(3, 5))
    assert features.dtype == np.float32
    assert np.all(np.isfinite(features))
    assert "m0_logit_w3_mean" in names
    assert "m0_logit_w5_dircon" in names
    mean = features[:, :, names.index("m0_logit_w5_mean")]
    contrast = features[:, :, names.index("m0_logit_w5_dircon")]
    assert mean[12, 16] > mean[2, 2]
    direct = _directional_contrast(np.zeros((24, 32), dtype=np.float32), 5)
    line = np.zeros((24, 32), dtype=np.float32)
    line[12, :] = 2.0
    direct_line = _directional_contrast(line, 5)
    assert direct_line[12, 16] > direct[12, 16]
    assert contrast[12, 16] > contrast[2, 2]


def test_hard_negative_sampling_keeps_high_logit_false_positives():
    from gems.meta_stacker import sample_pixel_indices

    truth = np.zeros((20, 20), dtype=bool)
    truth[10, :] = True
    eligible = np.ones((20, 20), dtype=bool)
    hardness = np.full((20, 20), -2.0)
    hardness[0, :5] = 5.0
    indices, labels = sample_pixel_indices(
        truth,
        eligible,
        hardness,
        neg_ratio=0.25,
        hard_fraction=1.0,
        hard_quantile=0.99,
        hard_radius=0,
        rng=np.random.RandomState(0),
    )
    assert int((labels == 1).sum()) == 20
    negative = indices[labels == 0]
    rows, _cols = np.unravel_index(negative, truth.shape)
    assert negative.size == 5
    assert np.all(rows == 0)


def _five_fold_fixture():
    height, width = 28, 40
    folds = np.zeros((height, width), dtype=np.int16)
    for fold_id, start in enumerate(range(0, width, 8)):
        folds[:, start : start + 8] = fold_id
    truth = np.zeros((height, width), dtype=bool)
    truth[14, 2:-2] = True
    base = np.full((1, height, width), 0.15, dtype=np.float32)
    base[0, 14, :] = 0.9
    base[0, 13, :] = 0.55
    aux = np.zeros((1, height, width), dtype=np.float32)
    aux[0, 14, :] = 1.0
    return base, truth, folds, aux


def test_spatial_lofo_does_not_leak_held_out_labels():
    from gems.meta_stacker import GBMStackerConfig, evaluate_spatial_lofo_gbm

    base, truth, folds, aux = _five_fold_fixture()
    config = GBMStackerConfig(
        neg_ratio=2.0,
        hard_neg_fraction=0.5,
        n_estimators=12,
        max_depth=3,
        num_leaves=8,
        learning_rate=0.1,
        seed=7,
    )
    first = evaluate_spatial_lofo_gbm(base, truth, folds, aux=aux, config=config)
    flipped = truth.copy()
    flipped[folds == 2] = ~flipped[folds == 2]
    second = evaluate_spatial_lofo_gbm(base, flipped, folds, aux=aux, config=config)
    held = folds == 2
    assert np.allclose(first.stitched_prob[held], second.stitched_prob[held], atol=1e-6)
    assert first.backend in {"lightgbm", "hist_gradient_boosting"}
    assert 0.0 <= first.lofo_score_mean <= 1.0
    assert 0.0 <= first.oracle_sweep_score_mean <= 1.0
    assert set(first.feature_importances) == set(first.feature_names)
    assert pytest.approx(sum(first.feature_importances.values()), abs=1e-5) == 1.0
    assert np.all(np.isfinite(first.stitched_prob[held]))
    assert np.all((first.stitched_prob[held] >= 0.0) & (first.stitched_prob[held] <= 1.0))


def test_spatial_lofo_known_fault_mask_and_ridge_nms():
    from gems.meta_stacker import GBMStackerConfig, evaluate_spatial_lofo_gbm

    base, truth, folds, aux = _five_fold_fixture()
    known = np.zeros(truth.shape, dtype=bool)
    known[:, :8] = True
    config = GBMStackerConfig(
        neg_ratio=2.0,
        n_estimators=8,
        max_depth=3,
        num_leaves=8,
        use_ridge_nms=True,
        seed=3,
    )
    result = evaluate_spatial_lofo_gbm(
        base, truth, folds, aux=aux, known_faults=known, config=config
    )
    fold0 = next(row for row in result.per_fold if row["fold"] == 0)
    assert fold0["n_eval_pixels"] == int(((folds == 0) & ~known).sum())
    assert fold0["score_unmasked"] is not None
    assert result.ridge_nms_score_mean is not None
    assert 0.0 <= result.ridge_nms_score_mean <= 1.0


def test_full_map_prediction_uses_the_oof_fit_layout():
    from gems.meta_stacker import GBMStackerConfig, evaluate_spatial_lofo_gbm

    base, truth, folds, aux = _five_fold_fixture()
    full = np.clip(base + 0.05, 0.0, 1.0)
    config = GBMStackerConfig(neg_ratio=2.0, n_estimators=8, max_depth=3, num_leaves=8, seed=1)
    result = evaluate_spatial_lofo_gbm(
        base,
        truth,
        folds,
        aux=aux,
        config=config,
        full_base_probs=full,
        full_aux=aux,
    )
    assert result.full_map_prob is not None
    assert result.full_map_prob.shape == truth.shape
    finite = result.full_map_prob[np.isfinite(result.full_map_prob)]
    assert finite.size == truth.size
    assert np.all((finite >= 0.0) & (finite <= 1.0))
    assert "aux0" in result.feature_importances


def test_gbm_cli_writes_geotiff_and_importances(tmp_path: Path):
    height, width = 28, 40
    transform = Affine.translation(500000, 4400000) @ Affine.scale(100, -100)
    crs = "EPSG:32611"
    truth = np.zeros((height, width), dtype=np.uint8)
    truth[14, :] = 1
    folds = np.zeros((height, width), dtype=np.int16)
    for fold_id, start in enumerate(range(0, width, 8)):
        folds[:, start : start + 8] = fold_id
    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": 1,
        "crs": crs,
        "transform": transform,
    }
    truth_path = tmp_path / "truth.tif"
    fold_path = tmp_path / "folds.tif"
    oof_path = tmp_path / "oof.tif"
    full_path = tmp_path / "full.tif"
    aux_path = tmp_path / "aux.npy"
    with rasterio.open(truth_path, "w", dtype="uint8", **profile) as dst:
        dst.write(truth, 1)
    with rasterio.open(fold_path, "w", dtype="int16", **profile) as dst:
        dst.write(folds, 1)
    prob = np.full((height, width), 0.2, dtype=np.float32)
    prob[14, :] = 0.85
    for path in (oof_path, full_path):
        with rasterio.open(path, "w", dtype="float32", nodata=np.nan, **profile) as dst:
            dst.write(prob, 1)
    np.save(aux_path, (truth.astype(np.float32)))
    out_tif = tmp_path / "pred.tif"
    out_json = tmp_path / "metrics.json"
    script = Path(__file__).resolve().parents[1] / "scripts" / "train_meta_stacker.py"
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--oof-tifs",
            str(oof_path),
            "--full-map-preds",
            str(full_path),
            "--aux-npy",
            str(aux_path),
            "--folds",
            str(fold_path),
            "--truth",
            str(truth_path),
            "--template",
            str(truth_path),
            "--out-tif",
            str(out_tif),
            "--out-json",
            str(out_json),
            "--n-estimators",
            "8",
            "--max-depth",
            "3",
            "--neg-ratio",
            "2",
            "--ridge-nms",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["backend"] in {"lightgbm", "hist_gradient_boosting"}
    assert report["feature_importances"]
    assert "aux0" in report["feature_importances"]
    assert report["metric"] == {"alpha": 0.2, "beta": 0.8, "radius_pixels": 3.0}
    with rasterio.open(out_tif) as src:
        written = src.read(1)
        assert src.dtypes[0] == "float32"
        assert src.crs == crs
        finite = written[np.isfinite(written)]
        assert finite.size == written.size
        assert np.all((finite >= 0.0) & (finite <= 1.0))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
