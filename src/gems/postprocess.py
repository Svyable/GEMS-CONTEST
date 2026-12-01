"""Leak-free dual-threshold hysteresis + component pruning for fault segmentation.

Fault lines are thin, continuous linear structures. Dual-threshold hysteresis
keeps weak pixels connected to strong seeds (reduces broken traces), and small
connected-component pruning removes isolated speckles (improves precision).

All tuning uses strict leave-one-fold-out cross-validation: held-out fold labels
never influence their threshold/parameter selection. Adoption requires measured
improvement over single-threshold calibration on the same LOFO protocol.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation
from scipy.ndimage import label as label_components

from gems.calibration import exact_threshold_curve
from gems.metric import distance_weighted_tversky_components


def hysteresis_threshold(
    prob: np.ndarray,
    low: float,
    high: float,
    connectivity: int = 2,
) -> np.ndarray:
    """Apply dual-threshold hysteresis to probability map.

    Pixels >= `high` become seeds; pixels >= `low` connected to a seed are kept.
    Uses 8-connectivity (default) or 4-connectivity for region growing.

    Args:
        prob: 2D probability array in [0, 1]. NaN/nodata pixels stay False.
        low: Lower threshold for connected weak pixels.
        high: Upper threshold for seed pixels.
        connectivity: 1 for 4-connected, 2 for 8-connected (default).

    Returns:
        Binary mask (bool) where True indicates kept pixels.
    """
    if not 0.0 <= low <= 1.0 or not 0.0 <= high <= 1.0:
        raise ValueError("thresholds must be in [0, 1]")
    if low > high:
        raise ValueError("low threshold must be <= high threshold")
    if connectivity not in {1, 2}:
        raise ValueError("connectivity must be 1 (4-connected) or 2 (8-connected)")

    prob = np.asarray(prob, dtype=np.float64)
    if prob.ndim != 2:
        raise ValueError("prob must be a 2D array")

    # Handle NaN/nodata: treat as background
    finite_mask = np.isfinite(prob)
    prob_safe = np.where(finite_mask, prob, 0.0)

    # Strong seeds
    seeds = prob_safe >= high

    # If low == high, return seeds directly (reduces to single threshold)
    if low == high:
        return seeds

    # Weak pixels that could be connected
    weak = prob_safe >= low

    # Iterative dilation from seeds, constrained by weak mask
    # This is a simple hysteresis implementation using binary morphology
    struct = None  # None uses connectivity parameter
    result = seeds.copy()
    
    # Grow seeds into weak regions until convergence
    max_iterations = max(prob.shape)  # Generous upper bound
    for _ in range(max_iterations):
        dilated = binary_dilation(result, structure=struct, iterations=1)
        new_result = dilated & weak
        if np.array_equal(new_result, result):
            break
        result = new_result

    return result


def prune_small_components(
    mask: np.ndarray,
    min_area: int,
    connectivity: int = 2,
) -> np.ndarray:
    """Remove connected components smaller than min_area pixels.

    Args:
        mask: Binary mask (bool or uint8).
        min_area: Minimum component size in pixels. If <= 1, returns mask unchanged.
        connectivity: 1 for 4-connected, 2 for 8-connected (default).

    Returns:
        Binary mask (bool) with small components removed.
    """
    if connectivity not in {1, 2}:
        raise ValueError("connectivity must be 1 (4-connected) or 2 (8-connected)")
    
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError("mask must be a 2D array")

    if min_area <= 1:
        return mask

    # Label connected components
    structure = np.ones((3, 3), dtype=int) if connectivity == 2 else None
    labeled, num_features = label_components(mask, structure=structure)

    if num_features == 0:
        return mask

    # Count pixels in each component
    component_sizes = np.bincount(labeled.ravel())

    # Build mask of components to keep (>= min_area)
    # Component 0 is background, skip it
    keep_components = np.zeros(num_features + 1, dtype=bool)
    keep_components[1:] = component_sizes[1:] >= min_area

    return keep_components[labeled]


def apply_postprocess(
    prob: np.ndarray,
    *,
    low: float,
    high: float,
    min_area: int = 1,
    valid_mask: np.ndarray | None = None,
    connectivity: int = 2,
) -> np.ndarray:
    """Apply hysteresis + component pruning post-processing.

    Args:
        prob: 2D probability array in [0, 1].
        low: Lower threshold for hysteresis.
        high: Upper threshold for hysteresis (seeds).
        min_area: Minimum component size (pixels). If <= 1, no pruning.
        valid_mask: Optional mask of valid pixels. Pixels outside remain False.
        connectivity: 1 for 4-connected, 2 for 8-connected (default).

    Returns:
        Binary mask (bool or uint8) in [0, 1].
    """
    # Apply hysteresis
    result = hysteresis_threshold(prob, low, high, connectivity=connectivity)

    # Apply component pruning
    result = prune_small_components(result, min_area, connectivity=connectivity)

    # Mask to valid region if provided
    if valid_mask is not None:
        valid_mask = np.asarray(valid_mask, dtype=bool)
        result = result & valid_mask

    return result.astype(np.uint8)


def tune_postprocess_on_mask(
    prob: np.ndarray,
    truth: np.ndarray,
    valid_mask: np.ndarray,
    *,
    high_values: tuple[float, ...] = (0.3, 0.4, 0.5, 0.6, 0.7),
    low_ratio_values: tuple[float, ...] = (0.3, 0.5, 0.7, 0.9),
    min_area_values: tuple[int, ...] = (1, 5, 10, 20, 50),
    alpha: float = 0.2,
    beta: float = 0.8,
    radius_pixels: float = 3.0,
    connectivity: int = 2,
) -> tuple[float, float, int, float]:
    """Grid search for optimal (high, low, min_area) on a masked region.

    Searches over `high` × `low_ratio` × `min_area` where `low = high * low_ratio`.
    Uses the exact distance-weighted Tversky metric from gems.metric.

    Args:
        prob: 2D probability array.
        truth: 2D binary ground truth.
        valid_mask: 2D mask of pixels to evaluate (must be True where supervised).
        high_values: Grid of high thresholds to search.
        low_ratio_values: Grid of low/high ratios to search (low = high * ratio).
        min_area_values: Grid of min_area values to search.
        alpha, beta, radius_pixels: Distance-weighted Tversky parameters.
        connectivity: Connectivity for hysteresis and component labeling.

    Returns:
        (best_high, best_low, best_min_area, best_score)
    """
    prob = np.asarray(prob, dtype=np.float64)
    truth = np.asarray(truth, dtype=bool)
    valid_mask = np.asarray(valid_mask, dtype=bool)

    if prob.shape != truth.shape or prob.shape != valid_mask.shape:
        raise ValueError("prob, truth, and valid_mask must have the same shape")
    if not valid_mask.any():
        raise ValueError("valid_mask must contain at least one True pixel")

    best_score = -np.inf
    best_params = (0.5, 0.5, 1)

    for high in high_values:
        for low_ratio in low_ratio_values:
            low = high * low_ratio
            for min_area in min_area_values:
                # Apply post-processing
                pred_binary = apply_postprocess(
                    prob,
                    low=low,
                    high=high,
                    min_area=min_area,
                    valid_mask=valid_mask,
                    connectivity=connectivity,
                )

                # Score with exact distance-weighted Tversky
                components = distance_weighted_tversky_components(
                    pred_binary.astype(np.float64),
                    truth,
                    radius_pixels=radius_pixels,
                    valid_mask=valid_mask,
                )
                score = components.score(alpha=alpha, beta=beta)

                if score > best_score:
                    best_score = score
                    best_params = (high, low, min_area)

    return (*best_params, best_score)


def evaluate_lofo_postprocess(
    prob: np.ndarray,
    truth: np.ndarray,
    fold_map: np.ndarray,
    valid_mask: np.ndarray,
    *,
    high_values: tuple[float, ...] = (0.3, 0.4, 0.5, 0.6, 0.7),
    low_ratio_values: tuple[float, ...] = (0.3, 0.5, 0.7, 0.9),
    min_area_values: tuple[int, ...] = (1, 5, 10, 20, 50),
    alpha: float = 0.2,
    beta: float = 0.8,
    radius_pixels: float = 3.0,
    connectivity: int = 2,
) -> dict:
    """Strict leave-one-fold-out evaluation comparing single-threshold vs post-processing.

    For each fold k:
    1. Tune single threshold on union of other folds (baseline).
    2. Tune (high, low, min_area) on union of other folds (post-processed).
    3. Evaluate both on fold k held-out pixels.

    Args:
        prob: 2D stitched OOF probability array.
        truth: 2D binary ground truth.
        fold_map: 2D fold assignment map (integer fold IDs, -1 for unused).
        valid_mask: 2D mask of valid evaluation pixels.
        high_values, low_ratio_values, min_area_values: Grid search ranges.
        alpha, beta, radius_pixels: Distance-weighted Tversky parameters.
        connectivity: Connectivity for hysteresis and component labeling.

    Returns:
        dict with per-fold results, aggregate statistics, and final tuned parameters.
    """
    prob = np.asarray(prob, dtype=np.float64)
    truth = np.asarray(truth, dtype=bool)
    fold_map = np.asarray(fold_map, dtype=np.int32)
    valid_mask = np.asarray(valid_mask, dtype=bool)

    if not (prob.shape == truth.shape == fold_map.shape == valid_mask.shape):
        raise ValueError("All arrays must have the same shape")

    # Find valid fold IDs
    fold_ids = sorted(int(f) for f in np.unique(fold_map[valid_mask]) if f >= 0)
    if not fold_ids:
        raise ValueError("No valid fold IDs found in fold_map")

    per_fold_results = []

    for k in fold_ids:
        # Define masks for calibration (other folds) and evaluation (fold k)
        cal_mask = valid_mask & (fold_map >= 0) & (fold_map != k)
        eval_mask = valid_mask & (fold_map == k)

        if not cal_mask.any():
            raise ValueError(f"Fold {k}: no calibration pixels")
        if not eval_mask.any():
            raise ValueError(f"Fold {k}: no evaluation pixels")

        # Baseline: single threshold calibrated on other folds
        baseline_curve = exact_threshold_curve(
            prob,
            truth,
            valid_mask=cal_mask,
            alpha=alpha,
            beta=beta,
            radius_pixels=radius_pixels,
        )
        baseline_threshold = baseline_curve.best_threshold

        # Evaluate baseline on fold k
        baseline_pred = (prob >= baseline_threshold).astype(np.float64)
        baseline_comp = distance_weighted_tversky_components(
            baseline_pred,
            truth,
            radius_pixels=radius_pixels,
            valid_mask=eval_mask,
        )
        baseline_score = baseline_comp.score(alpha=alpha, beta=beta)

        # Post-processed: tune (high, low, min_area) on other folds
        best_high, best_low, best_min_area, _cal_score = tune_postprocess_on_mask(
            prob,
            truth,
            cal_mask,
            high_values=high_values,
            low_ratio_values=low_ratio_values,
            min_area_values=min_area_values,
            alpha=alpha,
            beta=beta,
            radius_pixels=radius_pixels,
            connectivity=connectivity,
        )

        # Evaluate post-processed on fold k
        postproc_pred = apply_postprocess(
            prob,
            low=best_low,
            high=best_high,
            min_area=best_min_area,
            valid_mask=eval_mask,
            connectivity=connectivity,
        )
        postproc_comp = distance_weighted_tversky_components(
            postproc_pred.astype(np.float64),
            truth,
            radius_pixels=radius_pixels,
            valid_mask=eval_mask,
        )
        postproc_score = postproc_comp.score(alpha=alpha, beta=beta)

        per_fold_results.append({
            "fold": k,
            "baseline_threshold": float(baseline_threshold),
            "baseline_score": float(baseline_score),
            "postproc_high": float(best_high),
            "postproc_low": float(best_low),
            "postproc_min_area": int(best_min_area),
            "postproc_score": float(postproc_score),
            "delta": float(postproc_score - baseline_score),
            "helped": postproc_score > baseline_score,
        })

    # Aggregate statistics
    baseline_scores = [r["baseline_score"] for r in per_fold_results]
    postproc_scores = [r["postproc_score"] for r in per_fold_results]
    deltas = [r["delta"] for r in per_fold_results]
    helped_folds = sum(r["helped"] for r in per_fold_results)

    # Fit final parameters on all valid folds for production use
    all_folds_mask = valid_mask & (fold_map >= 0)
    final_high, final_low, final_min_area, final_score = tune_postprocess_on_mask(
        prob,
        truth,
        all_folds_mask,
        high_values=high_values,
        low_ratio_values=low_ratio_values,
        min_area_values=min_area_values,
        alpha=alpha,
        beta=beta,
        radius_pixels=radius_pixels,
        connectivity=connectivity,
    )

    return {
        "method": "leave-one-fold-out hysteresis + component pruning",
        "per_fold": per_fold_results,
        "baseline_mean": float(np.mean(baseline_scores)),
        "baseline_std": float(np.std(baseline_scores)),
        "postproc_mean": float(np.mean(postproc_scores)),
        "postproc_std": float(np.std(postproc_scores)),
        "delta_mean": float(np.mean(deltas)),
        "delta_std": float(np.std(deltas)),
        "helped_folds": int(helped_folds),
        "total_folds": len(fold_ids),
        "final_params": {
            "high": float(final_high),
            "low": float(final_low),
            "min_area": int(final_min_area),
            "fit_score": float(final_score),
        },
    }
