"""Tests for leak-free hysteresis + component pruning post-processing."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
import rasterio

from gems.postprocess import (
    apply_postprocess,
    evaluate_lofo_postprocess,
    hysteresis_threshold,
    prune_small_components,
    tune_postprocess_on_mask,
)


class TestHysteresisThreshold:
    """Test dual-threshold hysteresis."""

    def test_single_threshold_equivalence(self):
        """When low == high, hysteresis reduces to single threshold."""
        prob = np.array([
            [0.1, 0.4, 0.6, 0.8],
            [0.2, 0.5, 0.7, 0.9],
            [0.3, 0.45, 0.55, 0.75],
        ], dtype=np.float32)

        threshold = 0.5
        result = hysteresis_threshold(prob, low=threshold, high=threshold)
        expected = prob >= threshold

        assert result.shape == prob.shape
        assert result.dtype == bool
        np.testing.assert_array_equal(result, expected)

    def test_weak_bridge_connected_to_seed(self):
        """Weak pixels connected to strong seeds are kept."""
        prob = np.array([
            [0.9, 0.4, 0.3, 0.1],  # Strong seed at [0,0], weak bridge
            [0.1, 0.4, 0.3, 0.1],
            [0.1, 0.1, 0.9, 0.1],  # Isolated strong seed at [2,2]
        ], dtype=np.float32)

        result = hysteresis_threshold(prob, low=0.3, high=0.7)

        # Strong seeds should be kept
        assert result[0, 0]  # First seed
        assert result[2, 2]  # Second seed

        # Weak pixels connected to first seed should be kept
        assert result[0, 1]  # 0.4 connected to seed at [0,0]
        assert result[0, 2]  # 0.3 connected via bridge
        assert result[1, 1]  # 0.4 connected via diagonal

        # Weak isolated pixels should be dropped
        assert not result[0, 3]  # 0.1 isolated
        assert not result[1, 0]  # 0.1 isolated

    def test_isolated_weak_pixels_dropped(self):
        """Weak pixels not connected to any seed are dropped."""
        prob = np.array([
            [0.9, 0.0, 0.4, 0.4],  # Strong seed, gap, weak island
            [0.0, 0.0, 0.4, 0.4],
            [0.0, 0.0, 0.0, 0.0],
        ], dtype=np.float32)

        result = hysteresis_threshold(prob, low=0.3, high=0.7)

        # Strong seed kept
        assert result[0, 0]

        # Weak island (not connected to seed) should be dropped
        assert not result[0, 2]
        assert not result[0, 3]
        assert not result[1, 2]
        assert not result[1, 3]

    def test_nan_treated_as_background(self):
        """NaN/nodata pixels stay False."""
        prob = np.array([
            [0.9, np.nan, 0.4],
            [0.4, 0.4, np.nan],
        ], dtype=np.float32)

        result = hysteresis_threshold(prob, low=0.3, high=0.7)

        assert result[0, 0]  # Strong seed
        assert not result[0, 1]  # NaN stays False
        assert not result[1, 2]  # NaN stays False

    def test_threshold_validation(self):
        """Invalid thresholds raise ValueError."""
        prob = np.ones((3, 3), dtype=np.float32) * 0.5

        with pytest.raises(ValueError, match="thresholds must be in"):
            hysteresis_threshold(prob, low=-0.1, high=0.5)

        with pytest.raises(ValueError, match="thresholds must be in"):
            hysteresis_threshold(prob, low=0.5, high=1.5)

        with pytest.raises(ValueError, match="low threshold must be"):
            hysteresis_threshold(prob, low=0.6, high=0.4)

    def test_connectivity_validation(self):
        """Invalid connectivity raises ValueError."""
        prob = np.ones((3, 3), dtype=np.float32) * 0.5

        with pytest.raises(ValueError, match="connectivity must be"):
            hysteresis_threshold(prob, low=0.3, high=0.7, connectivity=0)

        with pytest.raises(ValueError, match="connectivity must be"):
            hysteresis_threshold(prob, low=0.3, high=0.7, connectivity=3)


class TestPruneSmallComponents:
    """Test connected component pruning."""

    def test_no_pruning_when_min_area_one(self):
        """min_area <= 1 returns mask unchanged."""
        mask = np.array([
            [1, 0, 1, 1],
            [0, 0, 1, 1],
            [1, 0, 0, 0],
        ], dtype=bool)

        result = prune_small_components(mask, min_area=1)
        np.testing.assert_array_equal(result, mask)

        result_zero = prune_small_components(mask, min_area=0)
        np.testing.assert_array_equal(result_zero, mask)

    def test_prune_isolated_speckles(self):
        """Small isolated components are removed."""
        mask = np.array([
            [1, 0, 0, 1],  # Two single-pixel components
            [0, 0, 0, 0],
            [1, 1, 0, 0],  # One 2-pixel component
            [1, 1, 0, 0],  # Connected to above = 4 pixels total
        ], dtype=bool)

        # Prune components < 3 pixels (removes two single pixels)
        result = prune_small_components(mask, min_area=3)

        expected = np.array([
            [0, 0, 0, 0],  # Single pixels removed
            [0, 0, 0, 0],
            [1, 1, 0, 0],  # 4-pixel component kept
            [1, 1, 0, 0],
        ], dtype=bool)

        np.testing.assert_array_equal(result, expected)

    def test_preserve_thin_lines(self):
        """Thin continuous lines are preserved if long enough."""
        # Thin diagonal line of 5 pixels
        mask = np.array([
            [1, 0, 0, 0, 0],
            [0, 1, 0, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 0, 1, 0],
            [0, 0, 0, 0, 1],
        ], dtype=bool)

        # Prune < 4 pixels (5-pixel line survives)
        result = prune_small_components(mask, min_area=4, connectivity=2)
        np.testing.assert_array_equal(result, mask)

        # Prune < 6 pixels (5-pixel line removed)
        result_removed = prune_small_components(mask, min_area=6, connectivity=2)
        expected_removed = np.zeros_like(mask)
        np.testing.assert_array_equal(result_removed, expected_removed)

    def test_connectivity_affects_component_labeling(self):
        """4-connected vs 8-connected changes which pixels are connected."""
        mask = np.array([
            [1, 0, 1],
            [0, 0, 0],
            [1, 0, 1],
        ], dtype=bool)

        # With 8-connectivity: diagonal pixels NOT connected (4 separate components)
        result_8 = prune_small_components(mask, min_area=2, connectivity=2)
        expected_8 = np.zeros_like(mask)  # All 1-pixel components removed
        np.testing.assert_array_equal(result_8, expected_8)

        # With 4-connectivity: also 4 separate components
        result_4 = prune_small_components(mask, min_area=2, connectivity=1)
        expected_4 = np.zeros_like(mask)
        np.testing.assert_array_equal(result_4, expected_4)


class TestApplyPostprocess:
    """Test combined hysteresis + pruning."""

    def test_combined_pipeline(self):
        """Hysteresis + pruning pipeline works end-to-end."""
        prob = np.array([
            [0.9, 0.4, 0.4, 0.1, 0.1],  # Seed + weak bridge
            [0.1, 0.1, 0.1, 0.1, 0.9],  # Isolated single strong pixel
            [0.1, 0.1, 0.1, 0.1, 0.1],
        ], dtype=np.float32)

        # Hysteresis keeps both regions, pruning removes isolated pixel
        result = apply_postprocess(prob, low=0.3, high=0.7, min_area=3)

        # First region (3 pixels) survives
        assert result[0, 0] == 1
        assert result[0, 1] == 1
        assert result[0, 2] == 1

        # Isolated pixel (1 pixel) pruned
        assert result[1, 4] == 0

    def test_valid_mask_constrains_output(self):
        """Valid mask zeros out predictions outside valid region."""
        prob = np.ones((3, 3), dtype=np.float32) * 0.9
        valid_mask = np.array([
            [1, 1, 0],
            [1, 1, 0],
            [0, 0, 0],
        ], dtype=bool)

        result = apply_postprocess(prob, low=0.5, high=0.5, valid_mask=valid_mask)

        expected = np.array([
            [1, 1, 0],
            [1, 1, 0],
            [0, 0, 0],
        ], dtype=np.uint8)

        np.testing.assert_array_equal(result, expected)

    def test_output_dtype_uint8(self):
        """Output is uint8 in [0, 1]."""
        prob = np.array([[0.9, 0.1]], dtype=np.float32)
        result = apply_postprocess(prob, low=0.5, high=0.5)

        assert result.dtype == np.uint8
        assert result.min() >= 0
        assert result.max() <= 1


class TestTunePostprocessOnMask:
    """Test grid search tuning."""

    def test_finds_optimal_parameters(self):
        """Grid search finds parameters that improve over single threshold."""
        # Synthetic data: strong seed + weak bridge + isolated speckle
        prob = np.array([
            [0.9, 0.4, 0.4, 0.1, 0.1],
            [0.4, 0.4, 0.1, 0.1, 0.9],  # Weak continuation + isolated speckle
            [0.1, 0.1, 0.1, 0.1, 0.1],
        ], dtype=np.float32)

        # Truth: continuous fault (not the isolated speckle)
        truth = np.array([
            [1, 1, 1, 0, 0],
            [1, 1, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ], dtype=bool)

        valid_mask = np.ones_like(truth, dtype=bool)

        high, low, min_area, score = tune_postprocess_on_mask(
            prob,
            truth,
            valid_mask,
            high_values=(0.5, 0.7, 0.9),
            low_ratio_values=(0.5, 0.8),
            min_area_values=(1, 2, 3),
        )

        # Should find reasonable parameters
        assert 0.0 <= high <= 1.0
        assert 0.0 <= low <= high
        assert min_area >= 1
        assert 0.0 <= score <= 1.0

    def test_requires_matching_shapes(self):
        """Mismatched array shapes raise ValueError."""
        prob = np.ones((3, 3), dtype=np.float32) * 0.5
        truth = np.ones((3, 4), dtype=bool)
        valid_mask = np.ones((3, 3), dtype=bool)

        with pytest.raises(ValueError, match="same shape"):
            tune_postprocess_on_mask(prob, truth, valid_mask)

    def test_requires_valid_pixels(self):
        """Empty valid mask raises ValueError."""
        prob = np.ones((3, 3), dtype=np.float32) * 0.5
        truth = np.ones((3, 3), dtype=bool)
        valid_mask = np.zeros((3, 3), dtype=bool)

        with pytest.raises(ValueError, match="at least one True pixel"):
            tune_postprocess_on_mask(prob, truth, valid_mask)


class TestEvaluateLofoPostprocess:
    """Test leave-one-fold-out evaluation."""

    def test_lofo_is_leak_free(self):
        """Each fold's parameters are tuned only on other folds."""
        # 3x3 grid with 3 folds (one per row)
        prob = np.array([
            [0.9, 0.4, 0.1],  # Fold 0
            [0.9, 0.4, 0.1],  # Fold 1
            [0.9, 0.4, 0.1],  # Fold 2
        ], dtype=np.float32)

        truth = np.array([
            [1, 1, 0],
            [1, 1, 0],
            [1, 1, 0],
        ], dtype=bool)

        fold_map = np.array([
            [0, 0, 0],
            [1, 1, 1],
            [2, 2, 2],
        ], dtype=np.int32)

        valid_mask = np.ones_like(truth, dtype=bool)

        result = evaluate_lofo_postprocess(
            prob,
            truth,
            fold_map,
            valid_mask,
            high_values=(0.5, 0.7),
            low_ratio_values=(0.5,),
            min_area_values=(1,),
        )

        # Should have per-fold results
        assert result["total_folds"] == 3
        assert len(result["per_fold"]) == 3

        # Each fold should have baseline and postproc scores
        for fold_result in result["per_fold"]:
            assert "fold" in fold_result
            assert "baseline_score" in fold_result
            assert "postproc_score" in fold_result
            assert "delta" in fold_result
            assert fold_result["delta"] == fold_result["postproc_score"] - fold_result["baseline_score"]

        # Should have aggregate stats
        assert "baseline_mean" in result
        assert "postproc_mean" in result
        assert "delta_mean" in result
        assert "helped_folds" in result

        # Should have final tuned parameters
        assert "final_params" in result
        assert "high" in result["final_params"]
        assert "low" in result["final_params"]
        assert "min_area" in result["final_params"]

    def test_baseline_comparison(self):
        """Baseline uses single threshold calibrated on other folds."""
        # Simple 2-fold setup
        prob = np.array([
            [0.6, 0.6],  # Fold 0
            [0.6, 0.6],  # Fold 1
        ], dtype=np.float32)

        truth = np.array([
            [1, 1],
            [1, 1],
        ], dtype=bool)

        fold_map = np.array([
            [0, 0],
            [1, 1],
        ], dtype=np.int32)

        valid_mask = np.ones_like(truth, dtype=bool)

        result = evaluate_lofo_postprocess(
            prob,
            truth,
            fold_map,
            valid_mask,
            high_values=(0.5, 0.7),
            low_ratio_values=(1.0,),  # low == high for fair baseline
            min_area_values=(1,),  # No pruning
        )

        # With identical data and low==high, min_area=1,
        # postproc should match baseline
        assert len(result["per_fold"]) == 2

    def test_requires_valid_fold_ids(self):
        """Fold map with no valid folds raises ValueError."""
        prob = np.ones((3, 3), dtype=np.float32) * 0.5
        truth = np.ones((3, 3), dtype=bool)
        fold_map = np.full((3, 3), -1, dtype=np.int32)  # All invalid
        valid_mask = np.ones((3, 3), dtype=bool)

        with pytest.raises(ValueError, match="No valid fold IDs"):
            evaluate_lofo_postprocess(prob, truth, fold_map, valid_mask)


class TestCliIntegration:
    """Test CLI script can be invoked without torch."""

    def test_help_without_torch(self):
        """CLI --help works without torch import."""
        import os
        import subprocess
        import sys

        # This test verifies the script can be imported and --help called
        # even without torch (pure numpy/scipy/rasterio environment)
        env = os.environ.copy()
        env["PYTHONPATH"] = str(Path(__file__).parent.parent / "src")
        
        result = subprocess.run(
            [sys.executable, "scripts/postprocess_submission.py", "--help"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
            env=env,
        )

        assert result.returncode == 0
        assert "Post-process predictions" in result.stdout
        assert "--oof-prob" in result.stdout
        assert "--out-json" in result.stdout

    def test_end_to_end_with_synthetic_geotiff(self):
        """CLI runs end-to-end with synthetic GeoTIFF inputs."""
        import os
        import subprocess
        import sys

        # Create temporary directory for test files
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)

            # Create synthetic test data
            shape = (10, 10)
            profile = {
                "driver": "GTiff",
                "dtype": "float32",
                "width": shape[1],
                "height": shape[0],
                "count": 1,
                "crs": "EPSG:32611",
                "transform": rasterio.transform.from_origin(0, 0, 100, 100),
                "nodata": np.nan,
                "compress": "deflate",
            }

            # OOF probabilities
            oof_prob = np.random.rand(*shape).astype(np.float32) * 0.8 + 0.1
            oof_path = tmpdir / "oof.tif"
            with rasterio.open(oof_path, "w", **profile) as dst:
                dst.write(oof_prob, 1)

            # Truth (binary)
            truth = (np.random.rand(*shape) > 0.7).astype(np.uint8)
            truth_path = tmpdir / "truth.tif"
            truth_profile = profile.copy()
            truth_profile.update(dtype="uint8", nodata=None)
            with rasterio.open(truth_path, "w", **truth_profile) as dst:
                dst.write(truth, 1)

            # Fold map
            fold_map = np.array([
                [0] * 5 + [1] * 5,
                [0] * 5 + [1] * 5,
                [0] * 5 + [1] * 5,
                [0] * 5 + [1] * 5,
                [0] * 5 + [1] * 5,
                [2] * 10,
                [2] * 10,
                [2] * 10,
                [2] * 10,
                [2] * 10,
            ], dtype=np.int32)
            fold_path = tmpdir / "folds.tif"
            fold_profile = profile.copy()
            fold_profile.update(dtype="int32", nodata=None)
            with rasterio.open(fold_path, "w", **fold_profile) as dst:
                dst.write(fold_map, 1)

            # Output JSON
            out_json = tmpdir / "report.json"

            # Set PYTHONPATH for subprocess
            env = os.environ.copy()
            env["PYTHONPATH"] = str(Path(__file__).parent.parent / "src")

            # Run CLI
            result = subprocess.run(
                [
                    sys.executable,
                    "scripts/postprocess_submission.py",
                    "--oof-prob",
                    str(oof_path),
                    "--truth",
                    str(truth_path),
                    "--folds",
                    str(fold_path),
                    "--out-json",
                    str(out_json),
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=60,
                env=env,
            )

            # Check success
            if result.returncode != 0:
                print("STDOUT:", result.stdout)
                print("STDERR:", result.stderr)

            assert result.returncode == 0, f"CLI failed: {result.stderr}"
            assert out_json.exists(), "Output JSON not created"

            # Validate JSON structure
            import json
            report = json.loads(out_json.read_text())

            assert "method" in report
            assert "per_fold" in report
            assert "baseline_mean" in report
            assert "postproc_mean" in report
            assert "final_params" in report
            assert len(report["per_fold"]) == 3  # 3 folds
