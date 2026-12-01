"""
Buffer-stratum error audit and map-area bias analysis.

Pure NumPy + SciPy implementation (NO sklearn) to keep base CI green.
Stratifies OOF predictions into Core/Inner Buffer/Outer Buffer/Far Background
using distance transforms, computes Producer's/User's accuracy, and tracks
predicted-to-true fault area ratio to verify LOFO threshold stability.

Inspired by Eric Bullock's CODED continuous degradation detection and
BU/Olofsson stratified accuracy assessment methodology.
"""

import numpy as np
from scipy import ndimage
from typing import Dict, List, Tuple, Optional, Any


def compute_distance_strata(
    gt_mask: np.ndarray,
    inner_radius: int = 16,
    outer_radius: int = 32,
    valid_mask: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    Compute Euclidean distance transform from ground-truth fault mask and
    classify valid pixels into 4 strata: Core, Inner Buffer, Outer Buffer, Far Background.

    Parameters
    ----------
    gt_mask : np.ndarray, shape (H, W), dtype bool
        Ground-truth fault mask (True = fault pixel).
    inner_radius : int, default 16
        Inner buffer radius in pixels (0 < d <= inner_radius).
    outer_radius : int, default 32
        Outer buffer radius in pixels (inner_radius < d <= outer_radius).
    valid_mask : np.ndarray, shape (H, W), dtype bool, optional
        Valid study region mask (True = valid pixel). If None, all pixels are valid.

    Returns
    -------
    distance : np.ndarray, shape (H, W), dtype float
        Euclidean distance from nearest ground-truth fault pixel.
    strata : Dict[str, np.ndarray]
        Dictionary mapping stratum name to boolean mask:
        - 'core': d == 0 (exact fault pixels)
        - 'inner_buffer': 0 < d <= inner_radius
        - 'outer_buffer': inner_radius < d <= outer_radius
        - 'background': d > outer_radius
        All strata respect valid_mask (invalid pixels excluded).
    """
    if valid_mask is None:
        valid_mask = np.ones_like(gt_mask, dtype=bool)

    # Compute Euclidean distance transform from ground-truth fault pixels
    # scipy.ndimage.distance_transform_edt computes distance from False pixels,
    # so invert gt_mask (distance from background = distance to nearest fault)
    distance = ndimage.distance_transform_edt(~gt_mask)

    # Classify valid pixels into 4 strata
    strata = {
        'core': valid_mask & (distance == 0),
        'inner_buffer': valid_mask & (distance > 0) & (distance <= inner_radius),
        'outer_buffer': valid_mask & (distance > inner_radius) & (distance <= outer_radius),
        'background': valid_mask & (distance > outer_radius)
    }

    return distance, strata


def audit_binary_predictions(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    inner_radius: int = 16,
    outer_radius: int = 32
) -> Dict[str, Any]:
    """
    Audit binary predictions against ground truth with buffer-stratum analysis.

    Parameters
    ----------
    pred_mask : np.ndarray, shape (H, W), dtype bool
        Binary predictions (True = predicted fault).
    gt_mask : np.ndarray, shape (H, W), dtype bool
        Ground-truth fault mask (True = fault pixel).
    valid_mask : np.ndarray, shape (H, W), dtype bool, optional
        Valid study region mask. If None, all pixels are valid.
    inner_radius : int, default 16
        Inner buffer radius in pixels.
    outer_radius : int, default 32
        Outer buffer radius in pixels.

    Returns
    -------
    report : Dict[str, Any]
        Audit report with keys:
        - gt_pixels: int, number of ground-truth fault pixels
        - pred_pixels: int, number of predicted fault pixels
        - area_ratio: float, pred_pixels / max(gt_pixels, 1)
        - map_area_bias: float, (pred_pixels - gt_pixels) / max(gt_pixels, 1)
        - exact_producers_accuracy: float, recall on core (TP_core / gt_pixels)
        - exact_users_accuracy: float, precision on core (TP_core / max(pred_pixels, 1))
        - buffered_users_accuracy_inner: float, fraction of predictions within inner buffer
        - buffered_users_accuracy_outer: float, fraction of predictions within outer buffer
        - strata: Dict[str, Dict], per-stratum breakdown with:
            - pixel_count: int
            - pred_positive_count: int
            - fp_share: float (for non-core strata: pred_positive_count / max(pred_pixels, 1))
            - positive_rate: float (pred_positive_count / pixel_count)
    """
    if valid_mask is None:
        valid_mask = np.ones_like(gt_mask, dtype=bool)

    # Compute distance strata
    distance, strata = compute_distance_strata(gt_mask, inner_radius, outer_radius, valid_mask)

    # Global counts
    gt_pixels = int(np.sum(gt_mask & valid_mask))
    pred_pixels = int(np.sum(pred_mask & valid_mask))

    # Area metrics
    area_ratio = pred_pixels / max(gt_pixels, 1)
    map_area_bias = (pred_pixels - gt_pixels) / max(gt_pixels, 1)

    # Exact core metrics
    tp_core = int(np.sum(pred_mask & strata['core']))
    exact_producers_accuracy = tp_core / max(gt_pixels, 1)  # recall on core
    exact_users_accuracy = tp_core / max(pred_pixels, 1)  # precision on core

    # Buffered User's accuracy (fraction of predictions within buffer)
    pred_within_inner = int(np.sum(pred_mask & (distance <= inner_radius) & valid_mask))
    pred_within_outer = int(np.sum(pred_mask & (distance <= outer_radius) & valid_mask))
    buffered_users_accuracy_inner = pred_within_inner / max(pred_pixels, 1)
    buffered_users_accuracy_outer = pred_within_outer / max(pred_pixels, 1)

    # Per-stratum breakdown
    strata_report = {}
    for name, mask in strata.items():
        pixel_count = int(np.sum(mask))
        pred_positive_count = int(np.sum(pred_mask & mask))
        fp_share = pred_positive_count / max(pred_pixels, 1) if name != 'core' else 0.0
        positive_rate = pred_positive_count / max(pixel_count, 1)

        strata_report[name] = {
            'pixel_count': pixel_count,
            'pred_positive_count': pred_positive_count,
            'fp_share': fp_share,  # Share of all predicted positives (FP budget for non-core)
            'positive_rate': positive_rate
        }

    report = {
        'gt_pixels': gt_pixels,
        'pred_pixels': pred_pixels,
        'area_ratio': area_ratio,
        'map_area_bias': map_area_bias,
        'exact_producers_accuracy': exact_producers_accuracy,
        'exact_users_accuracy': exact_users_accuracy,
        'buffered_users_accuracy_inner': buffered_users_accuracy_inner,
        'buffered_users_accuracy_outer': buffered_users_accuracy_outer,
        'strata': strata_report
    }

    return report


def audit_oof_by_fold(
    prob_map: np.ndarray,
    gt_mask: np.ndarray,
    fold_map: np.ndarray,
    threshold: float = 0.5,
    valid_mask: Optional[np.ndarray] = None,
    inner_radius: int = 16,
    outer_radius: int = 32
) -> Dict[str, Any]:
    """
    Audit OOF predictions fold-by-fold with buffer-stratum analysis.

    Parameters
    ----------
    prob_map : np.ndarray, shape (H, W), dtype float
        OOF probability map [0, 1].
    gt_mask : np.ndarray, shape (H, W), dtype bool
        Ground-truth fault mask.
    fold_map : np.ndarray, shape (H, W), dtype int
        Fold assignment map (0-indexed, -1 or other negative = invalid).
    threshold : float, default 0.5
        Binary threshold for predictions.
    valid_mask : np.ndarray, shape (H, W), dtype bool, optional
        Valid study region mask.
    inner_radius : int, default 16
        Inner buffer radius.
    outer_radius : int, default 32
        Outer buffer radius.

    Returns
    -------
    report : Dict[str, Any]
        Fold-by-fold audit with keys:
        - folds: List[Dict], per-fold audit reports (from audit_binary_predictions)
        - aggregate: Dict, pooled audit across all folds
        - area_ratio_mean: float, mean area_ratio across folds
        - area_ratio_std: float, std of area_ratio across folds
        - map_area_bias_mean: float, mean map_area_bias across folds
        - map_area_bias_std: float, std of map_area_bias across folds
    """
    if valid_mask is None:
        valid_mask = np.ones_like(gt_mask, dtype=bool)

    # Threshold predictions
    pred_mask = prob_map >= threshold

    # Identify unique folds
    unique_folds = np.unique(fold_map[fold_map >= 0])

    # Per-fold audits
    fold_reports = []
    area_ratios = []
    area_biases = []

    for fold_id in unique_folds:
        fold_mask = (fold_map == fold_id) & valid_mask
        fold_gt = gt_mask & fold_mask
        fold_pred = pred_mask & fold_mask

        fold_report = audit_binary_predictions(
            fold_pred, fold_gt, fold_mask, inner_radius, outer_radius
        )
        fold_report['fold'] = int(fold_id)
        fold_reports.append(fold_report)

        area_ratios.append(fold_report['area_ratio'])
        area_biases.append(fold_report['map_area_bias'])

    # Aggregate (pooled across all folds)
    aggregate = audit_binary_predictions(
        pred_mask, gt_mask, valid_mask, inner_radius, outer_radius
    )

    report = {
        'folds': fold_reports,
        'aggregate': aggregate,
        'area_ratio_mean': float(np.mean(area_ratios)),
        'area_ratio_std': float(np.std(area_ratios, ddof=1 if len(area_ratios) > 1 else 0)),
        'map_area_bias_mean': float(np.mean(area_biases)),
        'map_area_bias_std': float(np.std(area_biases, ddof=1 if len(area_biases) > 1 else 0))
    }

    return report


def sweep_omission_commission(
    prob_map: np.ndarray,
    gt_mask: np.ndarray,
    thresholds: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    inner_radius: int = 16,
    outer_radius: int = 32
) -> Dict[str, np.ndarray]:
    """
    Sweep binary thresholds and compute omission/commission curves.

    Producer's accuracy = recall on core = TP_core / gt_pixels.
    User's accuracy = precision on core = TP_core / pred_pixels.
    Omission rate = 1 - Producer's accuracy.
    Commission rate = 1 - User's accuracy.

    Parameters
    ----------
    prob_map : np.ndarray, shape (H, W), dtype float
        Probability map [0, 1].
    gt_mask : np.ndarray, shape (H, W), dtype bool
        Ground-truth fault mask.
    thresholds : np.ndarray, shape (N,), dtype float
        Thresholds to evaluate.
    valid_mask : np.ndarray, shape (H, W), dtype bool, optional
        Valid study region mask.
    inner_radius : int, default 16
        Inner buffer radius.
    outer_radius : int, default 32
        Outer buffer radius.

    Returns
    -------
    curves : Dict[str, np.ndarray]
        Curves with keys:
        - thresholds: np.ndarray, shape (N,)
        - omission_rate: np.ndarray, shape (N,), 1 - Producer's accuracy
        - commission_rate: np.ndarray, shape (N,), 1 - User's accuracy
        - producers_accuracy: np.ndarray, shape (N,)
        - users_accuracy: np.ndarray, shape (N,)
        - buffered_users_inner: np.ndarray, shape (N,)
        - buffered_users_outer: np.ndarray, shape (N,)
        - gt_pixels: int
        - pred_pixels: np.ndarray, shape (N,)
    """
    if valid_mask is None:
        valid_mask = np.ones_like(gt_mask, dtype=bool)

    # Precompute distance strata
    distance, strata = compute_distance_strata(gt_mask, inner_radius, outer_radius, valid_mask)
    gt_pixels = int(np.sum(strata['core']))

    # Initialize result arrays
    n = len(thresholds)
    omission_rate = np.zeros(n)
    commission_rate = np.zeros(n)
    producers_accuracy = np.zeros(n)
    users_accuracy = np.zeros(n)
    buffered_users_inner = np.zeros(n)
    buffered_users_outer = np.zeros(n)
    pred_pixels_arr = np.zeros(n, dtype=int)

    for i, thresh in enumerate(thresholds):
        pred_mask = (prob_map >= thresh) & valid_mask

        pred_pixels = int(np.sum(pred_mask))
        pred_pixels_arr[i] = pred_pixels

        tp_core = int(np.sum(pred_mask & strata['core']))
        prod_acc = tp_core / max(gt_pixels, 1)
        user_acc = tp_core / max(pred_pixels, 1)

        pred_within_inner = int(np.sum(pred_mask & (distance <= inner_radius) & valid_mask))
        pred_within_outer = int(np.sum(pred_mask & (distance <= outer_radius) & valid_mask))

        producers_accuracy[i] = prod_acc
        users_accuracy[i] = user_acc
        omission_rate[i] = 1.0 - prod_acc
        commission_rate[i] = 1.0 - user_acc
        buffered_users_inner[i] = pred_within_inner / max(pred_pixels, 1)
        buffered_users_outer[i] = pred_within_outer / max(pred_pixels, 1)

    return {
        'thresholds': thresholds,
        'omission_rate': omission_rate,
        'commission_rate': commission_rate,
        'producers_accuracy': producers_accuracy,
        'users_accuracy': users_accuracy,
        'buffered_users_inner': buffered_users_inner,
        'buffered_users_outer': buffered_users_outer,
        'gt_pixels': gt_pixels,
        'pred_pixels': pred_pixels_arr
    }


def format_audit_markdown(report: Dict[str, Any]) -> str:
    """
    Format audit report as concise human-readable Markdown summary.

    Parameters
    ----------
    report : Dict[str, Any]
        Audit report from audit_binary_predictions or audit_oof_by_fold.

    Returns
    -------
    markdown : str
        Markdown-formatted summary.
    """
    md = []

    # Check if fold-by-fold or single audit
    if 'folds' in report:
        md.append("# OOF Buffer-Stratum & Area-Bias Audit\n")
        md.append(f"**Folds:** {len(report['folds'])}\n")
        md.append(f"**Area Ratio (mean ± std):** {report['area_ratio_mean']:.4f} ± {report['area_ratio_std']:.4f}\n")
        md.append(f"**Map-Area Bias (mean ± std):** {report['map_area_bias_mean']:.4f} ± {report['map_area_bias_std']:.4f}\n")
        md.append("\n## Aggregate Summary\n")
        agg = report['aggregate']
    else:
        md.append("# Buffer-Stratum Audit\n")
        agg = report

    md.append(f"- **Ground-Truth Pixels:** {agg['gt_pixels']}\n")
    md.append(f"- **Predicted Pixels:** {agg['pred_pixels']}\n")
    md.append(f"- **Area Ratio:** {agg['area_ratio']:.4f}\n")
    md.append(f"- **Map-Area Bias:** {agg['map_area_bias']:.4f}\n")
    md.append(f"- **Exact Producer's Accuracy (recall on core):** {agg['exact_producers_accuracy']:.4f}\n")
    md.append(f"- **Exact User's Accuracy (precision on core):** {agg['exact_users_accuracy']:.4f}\n")
    md.append(f"- **Buffered User's Accuracy (inner ≤16px):** {agg['buffered_users_accuracy_inner']:.4f}\n")
    md.append(f"- **Buffered User's Accuracy (outer ≤32px):** {agg['buffered_users_accuracy_outer']:.4f}\n")

    md.append("\n## Stratum Breakdown\n")
    md.append("| Stratum | Pixels | Pred+ | FP Share | Pos Rate |\n")
    md.append("|---------|--------|-------|----------|----------|\n")
    for name in ['core', 'inner_buffer', 'outer_buffer', 'background']:
        s = agg['strata'][name]
        md.append(f"| {name:15} | {s['pixel_count']:6d} | {s['pred_positive_count']:5d} | "
                  f"{s['fp_share']:8.4f} | {s['positive_rate']:8.4f} |\n")

    if 'folds' in report:
        md.append("\n## Per-Fold Details\n")
        for fold_rep in report['folds']:
            md.append(f"\n### Fold {fold_rep['fold']}\n")
            md.append(f"- GT: {fold_rep['gt_pixels']}, Pred: {fold_rep['pred_pixels']}, "
                      f"Ratio: {fold_rep['area_ratio']:.4f}, Bias: {fold_rep['map_area_bias']:.4f}\n")
            md.append(f"- Producer's: {fold_rep['exact_producers_accuracy']:.4f}, "
                      f"User's: {fold_rep['exact_users_accuracy']:.4f}\n")

    return ''.join(md)
