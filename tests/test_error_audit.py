"""
Unit tests for buffer-stratum error audit and map-area bias analysis.

Tests cover:
- Distance transform and stratum classification
- Exact matches, shifted predictions (buffer vs background)
- Producer's/User's accuracy computation
- Fold aggregation and area-bias calculation
- Threshold sweeps and omission/commission curves
"""

import numpy as np
import pytest

from gems.error_audit import (
    compute_distance_strata,
    audit_binary_predictions,
    audit_oof_by_fold,
    sweep_omission_commission,
    format_audit_markdown
)


def test_compute_distance_strata_simple():
    """Test distance strata on a simple 2-pixel vertical fault line."""
    gt_mask = np.zeros((10, 10), dtype=bool)
    gt_mask[4:6, 5] = True  # 2 vertical fault pixels at column 5

    distance, strata = compute_distance_strata(gt_mask, inner_radius=2, outer_radius=4)

    # Core: exactly the fault pixels
    assert np.sum(strata['core']) == 2
    assert strata['core'][4, 5] and strata['core'][5, 5]

    # Inner buffer: 0 < d <= 2
    # Adjacent pixels at distance 1
    assert strata['inner_buffer'][4, 4] and strata['inner_buffer'][4, 6]
    assert strata['inner_buffer'][5, 4] and strata['inner_buffer'][5, 6]

    # Outer buffer: 2 < d <= 4
    # Diagonal pixels at distance sqrt(2) ≈ 1.41 should be inner
    assert strata['inner_buffer'][3, 4]  # distance sqrt(2) from (4,5)

    # Far background: d > 4
    assert strata['background'][0, 0]  # distance sqrt(41) > 4


def test_compute_distance_strata_valid_mask():
    """Test that valid_mask correctly restricts strata."""
    gt_mask = np.zeros((10, 10), dtype=bool)
    gt_mask[5, 5] = True

    valid_mask = np.ones((10, 10), dtype=bool)
    valid_mask[0:3, :] = False  # Top 3 rows invalid

    distance, strata = compute_distance_strata(gt_mask, inner_radius=2, outer_radius=4, valid_mask=valid_mask)

    # Invalid pixels should not appear in any stratum
    for name, mask in strata.items():
        assert not np.any(mask[0:3, :])

    # Core should still have the fault pixel
    assert strata['core'][5, 5]


def test_audit_binary_predictions_exact_match():
    """Test audit when predictions exactly match ground truth."""
    gt_mask = np.zeros((20, 20), dtype=bool)
    gt_mask[10, 5:15] = True  # 10-pixel horizontal fault

    pred_mask = gt_mask.copy()

    report = audit_binary_predictions(pred_mask, gt_mask, inner_radius=2, outer_radius=4)

    # Exact match
    assert report['gt_pixels'] == 10
    assert report['pred_pixels'] == 10
    assert report['area_ratio'] == 1.0
    assert report['map_area_bias'] == 0.0

    # Perfect recall and precision on core
    assert report['exact_producers_accuracy'] == 1.0
    assert report['exact_users_accuracy'] == 1.0

    # All predictions within inner buffer (actually on core, d=0)
    assert report['buffered_users_accuracy_inner'] == 1.0
    assert report['buffered_users_accuracy_outer'] == 1.0

    # All predicted positives on core
    assert report['strata']['core']['pred_positive_count'] == 10
    assert report['strata']['inner_buffer']['pred_positive_count'] == 0
    assert report['strata']['outer_buffer']['pred_positive_count'] == 0
    assert report['strata']['background']['pred_positive_count'] == 0


def test_audit_binary_predictions_shifted_inner_buffer():
    """Test predictions shifted by 1 pixel (should land in inner buffer)."""
    gt_mask = np.zeros((20, 20), dtype=bool)
    gt_mask[10, 5:15] = True  # 10-pixel horizontal fault

    pred_mask = np.zeros((20, 20), dtype=bool)
    pred_mask[11, 5:15] = True  # Shifted down by 1 pixel (distance = 1)

    report = audit_binary_predictions(pred_mask, gt_mask, inner_radius=2, outer_radius=4)

    assert report['gt_pixels'] == 10
    assert report['pred_pixels'] == 10
    assert report['area_ratio'] == 1.0

    # Zero recall on core (no predictions on d=0)
    assert report['exact_producers_accuracy'] == 0.0

    # Zero precision on core
    assert report['exact_users_accuracy'] == 0.0

    # All predictions within inner buffer (d=1 <= 2)
    assert report['buffered_users_accuracy_inner'] == 1.0
    assert report['buffered_users_accuracy_outer'] == 1.0

    # All predicted positives in inner_buffer stratum
    assert report['strata']['core']['pred_positive_count'] == 0
    assert report['strata']['inner_buffer']['pred_positive_count'] == 10
    assert report['strata']['inner_buffer']['fp_share'] == 1.0  # 10/10


def test_audit_binary_predictions_shifted_outer_buffer():
    """Test predictions shifted by 3 pixels (should land in outer buffer)."""
    gt_mask = np.zeros((20, 20), dtype=bool)
    gt_mask[10, 5:15] = True

    pred_mask = np.zeros((20, 20), dtype=bool)
    pred_mask[13, 5:15] = True  # Shifted down by 3 pixels (distance = 3)

    report = audit_binary_predictions(pred_mask, gt_mask, inner_radius=2, outer_radius=4)

    # Zero core accuracy
    assert report['exact_producers_accuracy'] == 0.0
    assert report['exact_users_accuracy'] == 0.0

    # Not within inner buffer (d=3 > 2)
    assert report['buffered_users_accuracy_inner'] == 0.0

    # Within outer buffer (d=3 <= 4)
    assert report['buffered_users_accuracy_outer'] == 1.0

    # All predicted positives in outer_buffer stratum
    assert report['strata']['outer_buffer']['pred_positive_count'] == 10
    assert report['strata']['outer_buffer']['fp_share'] == 1.0


def test_audit_binary_predictions_shifted_background():
    """Test predictions shifted by 10 pixels (should land in far background)."""
    gt_mask = np.zeros((30, 30), dtype=bool)
    gt_mask[10, 10] = True  # Single fault pixel

    pred_mask = np.zeros((30, 30), dtype=bool)
    pred_mask[20, 10] = True  # Shifted down by 10 pixels (distance = 10)

    report = audit_binary_predictions(pred_mask, gt_mask, inner_radius=2, outer_radius=4)

    # Zero core accuracy
    assert report['exact_producers_accuracy'] == 0.0
    assert report['exact_users_accuracy'] == 0.0

    # Not within any buffer
    assert report['buffered_users_accuracy_inner'] == 0.0
    assert report['buffered_users_accuracy_outer'] == 0.0

    # Predicted positive in far background
    assert report['strata']['background']['pred_positive_count'] == 1
    assert report['strata']['background']['fp_share'] == 1.0


def test_audit_binary_predictions_over_prediction():
    """Test over-prediction (more predicted than ground truth)."""
    gt_mask = np.zeros((20, 20), dtype=bool)
    gt_mask[10, 5:10] = True  # 5 ground-truth pixels

    pred_mask = np.zeros((20, 20), dtype=bool)
    pred_mask[10, 5:15] = True  # 10 predicted pixels

    report = audit_binary_predictions(pred_mask, gt_mask, inner_radius=2, outer_radius=4)

    assert report['gt_pixels'] == 5
    assert report['pred_pixels'] == 10
    assert report['area_ratio'] == 2.0  # 10/5
    assert report['map_area_bias'] == 1.0  # (10-5)/5

    # Perfect recall (all 5 GT pixels predicted)
    assert report['exact_producers_accuracy'] == 1.0

    # 50% precision (5 TP out of 10 predictions)
    assert report['exact_users_accuracy'] == 0.5

    # 5 on core, 5 elsewhere
    assert report['strata']['core']['pred_positive_count'] == 5


def test_audit_binary_predictions_under_prediction():
    """Test under-prediction (fewer predicted than ground truth)."""
    gt_mask = np.zeros((20, 20), dtype=bool)
    gt_mask[10, 5:15] = True  # 10 ground-truth pixels

    pred_mask = np.zeros((20, 20), dtype=bool)
    pred_mask[10, 5:10] = True  # 5 predicted pixels

    report = audit_binary_predictions(pred_mask, gt_mask, inner_radius=2, outer_radius=4)

    assert report['gt_pixels'] == 10
    assert report['pred_pixels'] == 5
    assert report['area_ratio'] == 0.5  # 5/10
    assert report['map_area_bias'] == -0.5  # (5-10)/10

    # 50% recall (5 of 10 GT pixels predicted)
    assert report['exact_producers_accuracy'] == 0.5

    # Perfect precision (all 5 predictions on core)
    assert report['exact_users_accuracy'] == 1.0


def test_audit_oof_by_fold_simple():
    """Test fold-by-fold audit with 2 folds."""
    prob_map = np.zeros((20, 20), dtype=np.float32)
    gt_mask = np.zeros((20, 20), dtype=bool)
    fold_map = np.full((20, 20), -1, dtype=int)

    # Fold 0: rows 0-9
    fold_map[0:10, :] = 0
    gt_mask[5, 5:10] = True  # 5 GT pixels
    prob_map[5, 5:10] = 0.8  # Perfect predictions

    # Fold 1: rows 10-19
    fold_map[10:20, :] = 1
    gt_mask[15, 5:10] = True  # 5 GT pixels
    prob_map[15, 7:12] = 0.9  # Shifted by 2 pixels (3 overlap, 2 miss, 2 FP)

    report = audit_oof_by_fold(prob_map, gt_mask, fold_map, threshold=0.5, inner_radius=2, outer_radius=4)

    # Should have 2 fold reports
    assert len(report['folds']) == 2

    # Fold 0: perfect match
    fold0 = report['folds'][0]
    assert fold0['fold'] == 0
    assert fold0['gt_pixels'] == 5
    assert fold0['pred_pixels'] == 5
    assert fold0['area_ratio'] == 1.0
    assert fold0['exact_producers_accuracy'] == 1.0
    assert fold0['exact_users_accuracy'] == 1.0

    # Fold 1: shifted
    fold1 = report['folds'][1]
    assert fold1['fold'] == 1
    assert fold1['gt_pixels'] == 5
    assert fold1['pred_pixels'] == 5
    # 3 overlap on core, 2 miss, 2 FP
    assert fold1['exact_producers_accuracy'] == 0.6  # 3/5
    assert fold1['exact_users_accuracy'] == 0.6  # 3/5

    # Aggregate across folds
    agg = report['aggregate']
    assert agg['gt_pixels'] == 10
    assert agg['pred_pixels'] == 10
    assert agg['area_ratio'] == 1.0

    # Area ratio mean/std across 2 folds
    assert report['area_ratio_mean'] == 1.0  # (1.0 + 1.0) / 2
    assert report['area_ratio_std'] == 0.0


def test_audit_oof_by_fold_area_bias_variance():
    """Test area bias variance across folds."""
    prob_map = np.zeros((30, 30), dtype=np.float32)
    gt_mask = np.zeros((30, 30), dtype=bool)
    fold_map = np.full((30, 30), -1, dtype=int)

    # Fold 0: over-predict (10 GT, 20 pred)
    fold_map[0:10, :] = 0
    gt_mask[5, 5:15] = True  # 10 GT
    prob_map[5, 5:25] = 0.8  # 20 pred

    # Fold 1: under-predict (10 GT, 5 pred)
    fold_map[10:20, :] = 1
    gt_mask[15, 5:15] = True  # 10 GT
    prob_map[15, 5:10] = 0.9  # 5 pred

    report = audit_oof_by_fold(prob_map, gt_mask, fold_map, threshold=0.5)

    # Fold 0: ratio 2.0, bias +1.0
    fold0 = report['folds'][0]
    assert fold0['area_ratio'] == 2.0
    assert fold0['map_area_bias'] == 1.0

    # Fold 1: ratio 0.5, bias -0.5
    fold1 = report['folds'][1]
    assert fold1['area_ratio'] == 0.5
    assert fold1['map_area_bias'] == -0.5

    # Mean: (2.0 + 0.5) / 2 = 1.25
    # Bias mean: (1.0 - 0.5) / 2 = 0.25
    assert abs(report['area_ratio_mean'] - 1.25) < 1e-6
    assert abs(report['map_area_bias_mean'] - 0.25) < 1e-6

    # Std should be nonzero
    assert report['area_ratio_std'] > 0
    assert report['map_area_bias_std'] > 0


def test_sweep_omission_commission_curves():
    """Test threshold sweep for omission/commission curves."""
    prob_map = np.random.rand(50, 50).astype(np.float32)
    gt_mask = np.random.rand(50, 50) > 0.9  # ~10% GT positives

    thresholds = np.array([0.0, 0.3, 0.5, 0.7, 1.0])
    curves = sweep_omission_commission(prob_map, gt_mask, thresholds, inner_radius=2, outer_radius=4)

    # Should return all requested thresholds
    assert len(curves['thresholds']) == 5
    assert curves['gt_pixels'] == int(np.sum(gt_mask))

    # Monotonicity checks:
    # As threshold increases, predicted pixels should decrease (or stay same)
    pred_pixels = curves['pred_pixels']
    assert all(pred_pixels[i] >= pred_pixels[i+1] for i in range(len(pred_pixels)-1))

    # As threshold increases, omission rate should increase (or stay same)
    # (fewer predictions → more misses)
    omission = curves['omission_rate']
    # Allow slight numerical tolerance
    assert all(omission[i] - 1e-6 <= omission[i+1] for i in range(len(omission)-1))

    # Extreme thresholds:
    # At threshold=0, all pixels predicted (omission low, commission high if GT sparse)
    # At threshold=1, few/no pixels predicted (omission high, commission varies)


def test_sweep_omission_commission_empty_gt():
    """Test threshold sweep with empty ground truth (edge case)."""
    prob_map = np.random.rand(20, 20).astype(np.float32)
    gt_mask = np.zeros((20, 20), dtype=bool)  # No ground truth

    thresholds = np.array([0.0, 0.5, 1.0])
    curves = sweep_omission_commission(prob_map, gt_mask, thresholds)

    assert curves['gt_pixels'] == 0

    # With no GT, Producer's accuracy is undefined (we use max(gt, 1) in denominator)
    # So producers_accuracy should be 0 / 1 = 0
    assert all(curves['producers_accuracy'] == 0.0)

    # Omission rate = 1 - Producer's = 1.0
    assert all(curves['omission_rate'] == 1.0)


def test_format_audit_markdown_single():
    """Test Markdown formatting for single audit report."""
    gt_mask = np.zeros((20, 20), dtype=bool)
    gt_mask[10, 5:10] = True
    pred_mask = gt_mask.copy()

    report = audit_binary_predictions(pred_mask, gt_mask)
    md = format_audit_markdown(report)

    # Check key elements
    assert "# Buffer-Stratum Audit" in md
    assert "Ground-Truth Pixels" in md
    assert "Area Ratio" in md
    assert "Producer's Accuracy" in md
    assert "User's Accuracy" in md
    assert "Stratum Breakdown" in md
    assert "core" in md
    assert "inner_buffer" in md


def test_format_audit_markdown_folds():
    """Test Markdown formatting for fold-by-fold report."""
    prob_map = np.zeros((20, 20), dtype=np.float32)
    gt_mask = np.zeros((20, 20), dtype=bool)
    fold_map = np.zeros((20, 20), dtype=int)

    gt_mask[10, 5:10] = True
    prob_map[10, 5:10] = 0.8
    fold_map[:, :] = 0

    report = audit_oof_by_fold(prob_map, gt_mask, fold_map, threshold=0.5)
    md = format_audit_markdown(report)

    # Check key elements
    assert "# OOF Buffer-Stratum & Area-Bias Audit" in md
    assert "Folds:" in md
    assert "Area Ratio (mean" in md
    assert "Map-Area Bias (mean" in md
    assert "Aggregate Summary" in md
    assert "Per-Fold Details" in md
    assert "Fold 0" in md


def test_audit_binary_predictions_empty_predictions():
    """Test audit with zero predictions (edge case)."""
    gt_mask = np.zeros((20, 20), dtype=bool)
    gt_mask[10, 5:10] = True  # 5 GT pixels

    pred_mask = np.zeros((20, 20), dtype=bool)  # No predictions

    report = audit_binary_predictions(pred_mask, gt_mask)

    assert report['gt_pixels'] == 5
    assert report['pred_pixels'] == 0
    assert report['area_ratio'] == 0.0
    assert report['map_area_bias'] == -1.0  # (0-5)/5

    # Zero recall (no predictions)
    assert report['exact_producers_accuracy'] == 0.0

    # Undefined precision (we use max(pred, 1) → 0/1 = 0)
    assert report['exact_users_accuracy'] == 0.0

    # No predicted positives anywhere
    for name in ['core', 'inner_buffer', 'outer_buffer', 'background']:
        assert report['strata'][name]['pred_positive_count'] == 0


def test_audit_binary_predictions_empty_gt():
    """Test audit with zero ground truth (edge case)."""
    gt_mask = np.zeros((20, 20), dtype=bool)  # No GT

    pred_mask = np.zeros((20, 20), dtype=bool)
    pred_mask[10, 5:10] = True  # 5 predictions

    report = audit_binary_predictions(pred_mask, gt_mask)

    assert report['gt_pixels'] == 0
    assert report['pred_pixels'] == 5

    # Undefined area ratio (we use max(gt, 1) → 5/1 = 5)
    assert report['area_ratio'] == 5.0

    # Undefined recall (0/1 = 0)
    assert report['exact_producers_accuracy'] == 0.0

    # Zero precision (no TP, since no GT)
    assert report['exact_users_accuracy'] == 0.0


def test_compute_distance_strata_all_fault():
    """Test distance strata when entire raster is fault (edge case)."""
    gt_mask = np.ones((10, 10), dtype=bool)  # All fault

    distance, strata = compute_distance_strata(gt_mask, inner_radius=2, outer_radius=4)

    # All pixels should be core (d=0)
    assert np.sum(strata['core']) == 100
    assert np.sum(strata['inner_buffer']) == 0
    assert np.sum(strata['outer_buffer']) == 0
    assert np.sum(strata['background']) == 0


def test_audit_oof_by_fold_single_fold():
    """Test fold audit with only 1 fold."""
    prob_map = np.zeros((20, 20), dtype=np.float32)
    gt_mask = np.zeros((20, 20), dtype=bool)
    fold_map = np.zeros((20, 20), dtype=int)

    gt_mask[10, 5:10] = True
    prob_map[10, 5:10] = 0.8

    report = audit_oof_by_fold(prob_map, gt_mask, fold_map, threshold=0.5)

    assert len(report['folds']) == 1
    assert report['folds'][0]['fold'] == 0

    # With 1 fold, std should use ddof=0 (population std, not sample)
    # Actually our implementation uses ddof=1 if len > 1 else 0
    # With 1 element, std should be 0
    assert report['area_ratio_std'] == 0.0
    assert report['map_area_bias_std'] == 0.0


def test_audit_binary_predictions_partial_overlap():
    """Test predictions with partial overlap on core and spill into buffer."""
    gt_mask = np.zeros((20, 20), dtype=bool)
    gt_mask[10, 5:10] = True  # 5 GT pixels

    pred_mask = np.zeros((20, 20), dtype=bool)
    pred_mask[10, 7:12] = True  # 5 predictions: [7,8,9,10,11]
    # Overlap: [7,8,9] (3 TP on core)
    # GT misses: [5,6] (2 FN)
    # Pred extras: [10,11] (2 FP, distance 1 from nearest GT at 9)

    report = audit_binary_predictions(pred_mask, gt_mask, inner_radius=2, outer_radius=4)

    assert report['gt_pixels'] == 5
    assert report['pred_pixels'] == 5
    assert report['area_ratio'] == 1.0

    # 3 TP on core, 2 FN → recall 3/5 = 0.6
    assert abs(report['exact_producers_accuracy'] - 0.6) < 1e-6

    # 3 TP on core, 2 FP → precision 3/5 = 0.6
    assert abs(report['exact_users_accuracy'] - 0.6) < 1e-6

    # 3 on core, 2 in inner buffer (distance 1)
    assert report['strata']['core']['pred_positive_count'] == 3
    assert report['strata']['inner_buffer']['pred_positive_count'] == 2

    # Buffered User's accuracy: all 5 predictions within inner buffer (d <= 2)
    # (3 at d=0, 2 at d=1)
    assert report['buffered_users_accuracy_inner'] == 1.0
