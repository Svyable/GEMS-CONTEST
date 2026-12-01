"""Leak-free dual-threshold hysteresis + component pruning for fault segmentation.

Fault lines are thin, continuous linear structures. Dual-threshold hysteresis
keeps weak pixels connected to strong seeds (reduces broken traces), and small
connected-component pruning removes isolated speckles (improves precision).

Oriented ridge NMS then thins the hysteresis mask along the structure-tensor
normal (across-strike). Parallel strands in a relay ramp or horsetail splay stay
separate instead of being glued into one thick blob. An optional one-pixel
courtesy dilation is there so LOFO can compare a pure skeleton with a slightly
thicker trace under the 3-pixel triangular GEMS metric.

All tuning uses strict leave-one-fold-out cross-validation: held-out fold labels
never influence their threshold/parameter selection. Adoption requires measured
improvement over single-threshold calibration on the same LOFO protocol.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter, map_coordinates
from scipy.ndimage import label as label_components

from gems.calibration import exact_threshold_curve
from gems.metric import distance_weighted_tversky, distance_weighted_tversky_components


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


def _nan_filled(prob_map: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return a finite float64 copy and the finite-pixel mask.

    Non-finite samples are replaced by the median of the finite samples so
    Gaussian derivatives and bilinear samples stay finite. An entirely
    non-finite map is filled with zeros.
    """
    prob = np.asarray(prob_map, dtype=np.float64)
    if prob.ndim != 2:
        raise ValueError("prob_map must be a 2D array")
    finite = np.isfinite(prob)
    filled = np.array(prob, dtype=np.float64, copy=True)
    if not finite.all():
        if finite.any():
            filled[~finite] = float(np.median(prob[finite]))
        else:
            filled[~finite] = 0.0
    return np.ascontiguousarray(filled), finite


def _positive_sigma(value: float, name: str) -> float:
    sigma = float(value)
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return sigma


def _nonnegative_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be a non-negative integer")
    number = int(value)
    if number < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return number


def _sample_offsets(half_width: float) -> tuple[float, ...]:
    """Offsets ``1, 2, ...`` up to ``half_width``, always including ``half_width``."""
    if not np.isfinite(half_width) or half_width <= 0:
        raise ValueError("half_width must be finite and positive")
    offsets: list[float] = []
    step = 1.0
    while step < half_width - 1e-9:
        offsets.append(step)
        step += 1.0
    offsets.append(float(half_width))
    return tuple(offsets)


def _disk_structure(radius: int) -> np.ndarray:
    """Euclidean disk. Radius 1 is the 4-connected cross (diagonals are √2)."""
    if radius <= 0:
        return np.ones((1, 1), dtype=bool)
    coords = np.arange(-radius, radius + 1)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    return (yy * yy + xx * xx) <= (radius * radius)


def _dilate_ridge(mask: np.ndarray, radius: int, limit: np.ndarray | None) -> np.ndarray:
    if radius <= 0:
        dilated = mask
    else:
        dilated = binary_dilation(mask, structure=_disk_structure(radius))
    if limit is not None:
        dilated = dilated & limit
    return np.asarray(dilated, dtype=bool)


def estimate_ridge_normal(
    prob_map: np.ndarray,
    grad_sigma: float = 1.5,
    window_sigma: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Unit across-strike normals from the local 2D structure tensor.

    Gaussian derivatives at ``grad_sigma`` form the structure tensor, which is
    integrated with a Gaussian of ``window_sigma``. The returned ``(ny, nx)``
    is the unit eigenvector of the larger eigenvalue: the direction of maximum
    intensity variation, perpendicular to the local fault strike. Sign is
    arbitrary; non-maximum suppression samples both directions.

    NaN samples are median-filled before the derivatives. Where the tensor has
    no energy, or the input is entirely non-finite, the normal is ``(1, 0)``.
    Every returned component is finite and the vectors have unit length.
    """
    grad_sigma = _positive_sigma(grad_sigma, "grad_sigma")
    window_sigma = _positive_sigma(window_sigma, "window_sigma")
    filled, _finite = _nan_filled(prob_map)

    grad_x = gaussian_filter(filled, sigma=grad_sigma, order=(0, 1), mode="reflect")
    grad_y = gaussian_filter(filled, sigma=grad_sigma, order=(1, 0), mode="reflect")
    jxx = gaussian_filter(grad_x * grad_x, sigma=window_sigma, mode="reflect")
    jyy = gaussian_filter(grad_y * grad_y, sigma=window_sigma, mode="reflect")
    jxy = gaussian_filter(grad_x * grad_y, sigma=window_sigma, mode="reflect")

    # φ = ½ atan2(2 Jxy, Jxx - Jyy) is the dominant-eigenvector angle from +x.
    theta = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy)
    nx = np.cos(theta)
    ny = np.sin(theta)
    undefined = (~np.isfinite(theta)) | ((jxx + jyy) <= 1e-12)
    ny = np.where(undefined, 1.0, ny)
    nx = np.where(undefined, 0.0, nx)
    norm = np.sqrt(ny * ny + nx * nx)
    ny = ny / np.maximum(norm, 1e-12)
    nx = nx / np.maximum(norm, 1e-12)
    return ny, nx


def _local_maxima_along_normal(
    filled: np.ndarray,
    ny: np.ndarray,
    nx: np.ndarray,
    half_width: float,
    rel_tol: float,
) -> np.ndarray:
    """True where ``filled`` is a local maximum along ``±(ny, nx)``."""
    if not np.isfinite(rel_tol):
        raise ValueError("rel_tol must be finite")
    height, width = filled.shape
    rows, cols = np.indices((height, width), dtype=np.float64)
    neighbor_max = np.full((height, width), -np.inf, dtype=np.float64)
    for offset in _sample_offsets(half_width):
        for sign in (-1.0, 1.0):
            sample_rows = rows + sign * offset * ny
            sample_cols = cols + sign * offset * nx
            coords = np.stack((sample_rows.ravel(), sample_cols.ravel()), axis=0)
            sampled = map_coordinates(filled, coords, order=1, mode="nearest")
            np.maximum(neighbor_max, sampled.reshape((height, width)), out=neighbor_max)
    return filled >= (neighbor_max - rel_tol)


def oriented_ridge_nms(
    prob_map: np.ndarray,
    mask: np.ndarray | None = None,
    half_width: float = 1.5,
    grad_sigma: float = 1.5,
    window_sigma: float = 3.0,
    redilate_radius: int = 0,
    rel_tol: float = 0.0,
) -> np.ndarray:
    """Suppress pixels that are not ridge crests along the across-strike normal.

    Each pixel is compared with bilinear samples of ``prob_map`` at
    ``±s * (ny, nx)`` for offsets ``s`` of ``1, 2, ...`` and ``half_width``
    (``scipy.ndimage.map_coordinates``, ``order=1``, ``mode="nearest"``).
    The pixel is kept when

        prob_map >= max(neighbor_plus, neighbor_minus) - rel_tol.

    A flat plateau is entirely a local maximum, so a unimodal across-strike
    profile thins to its crest and a flat-topped bar does not. ``rel_tol``
    absorbs ties from interpolation.

    Parameters
    ----------
    mask:
        When given, only pixels inside the mask are candidates and the return
        value is a boolean mask. Courtesy dilation stays inside this mask, so
        two hysteresis components separated by a gap cannot be re-glued.
    redilate_radius:
        ``0`` leaves the one-pixel crest. ``1`` dilates it by a one-pixel disk
        (the 4-connected cross) so LOFO can score a pure skeleton against a
        one-pixel courtesy thickening under the 3-pixel triangular metric.
    Returns
    -------
    np.ndarray
        Boolean crest mask if ``mask`` is provided. Otherwise a float64
        probability map that keeps the original finite values on the crest
        and is zero elsewhere (including originally non-finite pixels).
    """
    radius = _nonnegative_int(redilate_radius, "redilate_radius")
    filled, finite = _nan_filled(prob_map)
    ny, nx = estimate_ridge_normal(
        prob_map, grad_sigma=grad_sigma, window_sigma=window_sigma
    )
    maxima = _local_maxima_along_normal(filled, ny, nx, half_width, rel_tol) & finite

    if mask is not None:
        region = np.asarray(mask, dtype=bool)
        if region.shape != filled.shape:
            raise ValueError("mask must match prob_map shape")
        skeleton = _dilate_ridge(maxima & region, radius, region)
        return skeleton

    if radius > 0:
        # Flat zeros are local maxima. Dilating them would paint the suppressed
        # shoulders back in. Thicken only the positive crest.
        crest = maxima & finite & (filled > 0)
        crest = _dilate_ridge(crest, radius, finite)
    else:
        crest = maxima
    values = np.where(finite, np.asarray(prob_map, dtype=np.float64), 0.0)
    return np.where(crest, values, 0.0)


def postprocess_hysteresis_nms(
    prob_map: np.ndarray,
    t_high: float,
    t_low: float,
    min_area: int = 0,
    use_nms: bool = True,
    half_width: float = 1.5,
    redilate_radius: int = 0,
    *,
    connectivity: int = 2,
    grad_sigma: float = 1.5,
    window_sigma: float = 3.0,
    rel_tol: float = 0.0,
) -> np.ndarray:
    """Hysteresis and min-area pruning, then optional oriented ridge NMS.

    ``use_nms=False`` is exactly :func:`apply_postprocess` with
    ``high=t_high`` and ``low=t_low``. With NMS on, the probability crest is
    thinned inside the hysteresis mask so separated parallel strands stay
    separated. The return value is ``uint8`` in ``{0, 1}``.
    """
    binary = apply_postprocess(
        prob_map,
        low=float(t_low),
        high=float(t_high),
        min_area=int(min_area),
        connectivity=connectivity,
    )
    if not use_nms:
        return binary
    thinned = oriented_ridge_nms(
        prob_map,
        mask=binary.astype(bool),
        half_width=half_width,
        grad_sigma=grad_sigma,
        window_sigma=window_sigma,
        redilate_radius=redilate_radius,
        rel_tol=rel_tol,
    )
    return thinned.astype(np.uint8)


def _coerce_fold_masks(
    fold_masks: np.ndarray | Sequence[np.ndarray],
    shape: tuple[int, int],
    valid_mask: np.ndarray | None,
) -> list[tuple[int, np.ndarray]]:
    """Return ``(fold_id, boolean mask)`` pairs.

    Accepts an integer fold-id map (ids ``>= 0``; negatives are ignored), a
    ``(K, H, W)`` boolean stack, or a sequence of boolean masks.
    """
    if isinstance(fold_masks, np.ndarray) and fold_masks.ndim == 2:
        if fold_masks.shape != shape:
            raise ValueError("fold_masks must match oof_prob shape")
        if fold_masks.dtype == bool:
            raise ValueError(
                "a single boolean fold_masks is ambiguous; pass an integer "
                "fold-id map or a sequence of boolean masks"
            )
        fold_ids = sorted(int(value) for value in np.unique(fold_masks) if int(value) >= 0)
        if not fold_ids:
            raise ValueError("fold_masks contains no fold ids >= 0")
        pairs: list[tuple[int, np.ndarray]] = []
        for fold_id in fold_ids:
            mask = fold_masks == fold_id
            if valid_mask is not None:
                mask = mask & valid_mask
            pairs.append((fold_id, np.asarray(mask, dtype=bool)))
        return pairs

    if isinstance(fold_masks, np.ndarray) and fold_masks.ndim == 3:
        sequence: Sequence[np.ndarray] = [fold_masks[index] for index in range(fold_masks.shape[0])]
    else:
        sequence = list(fold_masks)

    if not sequence:
        raise ValueError("fold_masks is empty")
    pairs = []
    for index, mask in enumerate(sequence):
        mask_array = np.asarray(mask, dtype=bool)
        if mask_array.shape != shape:
            raise ValueError("each fold mask must match oof_prob shape")
        if valid_mask is not None:
            mask_array = mask_array & valid_mask
        pairs.append((index, mask_array))
    return pairs


def _iter_nms_candidates(
    t_high_values: Sequence[float],
    t_low_values: Sequence[float],
    min_area_values: Sequence[int],
    use_nms_values: Sequence[bool],
    half_width_values: Sequence[float],
    redilate_radius_values: Sequence[int],
) -> list[tuple[float, float, int, bool, float | None, int | None]]:
    if not t_high_values or not t_low_values or not min_area_values or not use_nms_values:
        raise ValueError("parameter grids must be non-empty")
    candidates: list[tuple[float, float, int, bool, float | None, int | None]] = []
    for t_high in t_high_values:
        for t_low in t_low_values:
            if float(t_low) > float(t_high) + 1e-12:
                continue
            for min_area in min_area_values:
                for use_nms in use_nms_values:
                    if not use_nms:
                        candidates.append(
                            (float(t_high), float(t_low), int(min_area), False, None, None)
                        )
                        continue
                    if not half_width_values or not redilate_radius_values:
                        raise ValueError("NMS grids must be non-empty when use_nms is searched")
                    for half_width in half_width_values:
                        for radius in redilate_radius_values:
                            candidates.append(
                                (
                                    float(t_high),
                                    float(t_low),
                                    int(min_area),
                                    True,
                                    float(half_width),
                                    int(radius),
                                )
                            )
    if not candidates:
        raise ValueError("no feasible (t_high, t_low) pairs in the search grid")
    return candidates


def _param_record(
    candidate: tuple[float, float, int, bool, float | None, int | None],
    calibration_score: float,
    holdout_score: float | None = None,
) -> dict:
    t_high, t_low, min_area, use_nms, half_width, redilate = candidate
    record = {
        "t_high": float(t_high),
        "t_low": float(t_low),
        "min_area": int(min_area),
        "use_nms": bool(use_nms),
        "half_width": None if half_width is None else float(half_width),
        "redilate_radius": None if redilate is None else int(redilate),
        "calibration_score": float(calibration_score),
    }
    if holdout_score is not None:
        record["holdout_score"] = float(holdout_score)
    return record


def _predict_candidate(
    prob: np.ndarray,
    candidate: tuple[float, float, int, bool, float | None, int | None],
    *,
    connectivity: int,
    maxima_by_width: dict[float, np.ndarray],
    grad_sigma: float,
    window_sigma: float,
    rel_tol: float,
) -> np.ndarray:
    """Apply one grid point. NMS uses precomputed crests so the grid stays cheap.

    The crest cache is exactly :func:`_local_maxima_along_normal` on the same
    normals :func:`oriented_ridge_nms` computes, so the mask matches a direct
    :func:`postprocess_hysteresis_nms` call.
    """
    t_high, t_low, min_area, use_nms, half_width, redilate = candidate
    binary = apply_postprocess(
        prob,
        low=t_low,
        high=t_high,
        min_area=min_area,
        connectivity=connectivity,
    )
    if not use_nms:
        return binary
    assert half_width is not None and redilate is not None
    region = binary.astype(bool)
    skeleton = maxima_by_width[float(half_width)] & region
    skeleton = _dilate_ridge(skeleton, int(redilate), region)
    return skeleton.astype(np.uint8)


def _score_binary(
    prediction: np.ndarray,
    truth: np.ndarray,
    valid_mask: np.ndarray,
    *,
    alpha: float,
    beta: float,
    radius_pixels: float,
) -> float:
    return float(
        distance_weighted_tversky(
            np.asarray(prediction, dtype=np.float64),
            truth,
            alpha=alpha,
            beta=beta,
            radius_pixels=radius_pixels,
            valid_mask=valid_mask,
        )
    )


def _maxima_cache(
    prob: np.ndarray,
    half_width_values: Sequence[float],
    *,
    grad_sigma: float,
    window_sigma: float,
    rel_tol: float,
) -> dict[float, np.ndarray]:
    filled, finite = _nan_filled(prob)
    ny, nx = estimate_ridge_normal(prob, grad_sigma=grad_sigma, window_sigma=window_sigma)
    cache: dict[float, np.ndarray] = {}
    for half_width in half_width_values:
        key = float(half_width)
        if key in cache:
            continue
        cache[key] = (
            _local_maxima_along_normal(filled, ny, nx, key, rel_tol) & finite
        )
    return cache


def _best_candidate(
    prob: np.ndarray,
    truth: np.ndarray,
    calibration_mask: np.ndarray,
    candidates: Sequence[tuple[float, float, int, bool, float | None, int | None]],
    *,
    connectivity: int,
    maxima_by_width: dict[float, np.ndarray],
    grad_sigma: float,
    window_sigma: float,
    rel_tol: float,
    alpha: float,
    beta: float,
    radius_pixels: float,
) -> tuple[tuple[float, float, int, bool, float | None, int | None], float]:
    best_score = -np.inf
    best = candidates[0]
    for candidate in candidates:
        prediction = _predict_candidate(
            prob,
            candidate,
            connectivity=connectivity,
            maxima_by_width=maxima_by_width,
            grad_sigma=grad_sigma,
            window_sigma=window_sigma,
            rel_tol=rel_tol,
        )
        score = _score_binary(
            prediction,
            truth,
            calibration_mask,
            alpha=alpha,
            beta=beta,
            radius_pixels=radius_pixels,
        )
        # Strictly greater: the first grid point wins exact ties, so the
        # selected parameters are a pure function of the calibration labels.
        if score > best_score:
            best_score = score
            best = candidate
    return best, best_score


def fit_lofo_hysteresis_nms(
    oof_prob: np.ndarray,
    y_true: np.ndarray,
    fold_masks: np.ndarray | Sequence[np.ndarray],
    *,
    t_high_values: tuple[float, ...] = (0.4, 0.5, 0.6, 0.7),
    t_low_values: tuple[float, ...] = (0.2, 0.3, 0.4, 0.5),
    min_area_values: tuple[int, ...] = (0, 5, 20),
    use_nms_values: tuple[bool, ...] = (False, True),
    half_width_values: tuple[float, ...] = (1.0, 1.5),
    redilate_radius_values: tuple[int, ...] = (0, 1),
    alpha: float = 0.2,
    beta: float = 0.8,
    radius_pixels: float = 3.0,
    valid_mask: np.ndarray | None = None,
    connectivity: int = 2,
    grad_sigma: float = 1.5,
    window_sigma: float = 3.0,
    rel_tol: float = 0.0,
) -> dict:
    """Strict leave-one-fold-out search over hysteresis and oriented ridge NMS.

    For each fold ``k`` the grid over ``(t_high, t_low, min_area, use_nms,
    half_width, redilate_radius)`` is scored with
    :func:`gems.metric.distance_weighted_tversky` on the union of the other
    folds only. Fold ``k`` labels are not read. The winning parameters are then
    scored once on fold ``k``. ``t_low > t_high`` pairs are skipped. When
    ``use_nms`` is false, ``half_width`` and ``redilate_radius`` are unused and
    recorded as ``None``.

    ``fold_masks`` is an integer fold-id map, a ``(K, H, W)`` boolean stack, or
    a sequence of boolean masks. ``final_params`` is refit on every fold for a
    deployment map and is not itself a held-out score.
    """
    prob = np.asarray(oof_prob, dtype=np.float64)
    truth = np.asarray(y_true, dtype=bool)
    if prob.ndim != 2 or truth.shape != prob.shape:
        raise ValueError("oof_prob and y_true must be same-shape 2D arrays")
    if valid_mask is not None:
        valid = np.asarray(valid_mask, dtype=bool)
        if valid.shape != prob.shape:
            raise ValueError("valid_mask must match oof_prob shape")
    else:
        valid = None

    folds = _coerce_fold_masks(fold_masks, prob.shape, valid)
    if len(folds) < 2:
        raise ValueError("leave-one-fold-out requires at least two folds")
    for fold_id, mask in folds:
        if not mask.any():
            raise ValueError(f"fold {fold_id} has no evaluation pixels")

    candidates = _iter_nms_candidates(
        t_high_values,
        t_low_values,
        min_area_values,
        use_nms_values,
        half_width_values,
        redilate_radius_values,
    )
    needs_nms = any(candidate[3] for candidate in candidates)
    maxima_by_width = (
        _maxima_cache(
            prob,
            half_width_values,
            grad_sigma=grad_sigma,
            window_sigma=window_sigma,
            rel_tol=rel_tol,
        )
        if needs_nms
        else {}
    )
    predict_kwargs = {
        "connectivity": connectivity,
        "maxima_by_width": maxima_by_width,
        "grad_sigma": grad_sigma,
        "window_sigma": window_sigma,
        "rel_tol": rel_tol,
    }
    score_kwargs = {"alpha": alpha, "beta": beta, "radius_pixels": radius_pixels}

    per_fold = []
    for index, (fold_id, eval_mask) in enumerate(folds):
        calibration = np.zeros(prob.shape, dtype=bool)
        for other_index, (_other_id, other_mask) in enumerate(folds):
            if other_index != index:
                calibration |= other_mask
        if not calibration.any():
            raise ValueError(f"fold {fold_id} has no calibration pixels")
        best, calibration_score = _best_candidate(
            prob,
            truth,
            calibration,
            candidates,
            alpha=alpha,
            beta=beta,
            radius_pixels=radius_pixels,
            **predict_kwargs,
        )
        holdout_pred = _predict_candidate(prob, best, **predict_kwargs)
        holdout_score = _score_binary(holdout_pred, truth, eval_mask, **score_kwargs)
        record = _param_record(best, calibration_score, holdout_score)
        record["fold"] = int(fold_id)
        per_fold.append(record)

    all_folds = np.zeros(prob.shape, dtype=bool)
    for _fold_id, mask in folds:
        all_folds |= mask
    final_candidate, final_score = _best_candidate(
        prob,
        truth,
        all_folds,
        candidates,
        alpha=alpha,
        beta=beta,
        radius_pixels=radius_pixels,
        **predict_kwargs,
    )
    final_params = _param_record(final_candidate, final_score)
    final_params["fit_score"] = final_params.pop("calibration_score")

    holdout_scores = [row["holdout_score"] for row in per_fold]
    return {
        "method": "leave-one-fold-out hysteresis + oriented ridge NMS",
        "per_fold": per_fold,
        "holdout_mean": float(np.mean(holdout_scores)),
        "holdout_std": float(np.std(holdout_scores)),
        "n_candidates": len(candidates),
        "final_params": final_params,
    }


def _lofo_raw_threshold(
    prob: np.ndarray,
    truth: np.ndarray,
    folds: Sequence[tuple[int, np.ndarray]],
    *,
    alpha: float,
    beta: float,
    radius_pixels: float,
) -> list[dict]:
    per_fold = []
    finite_pred = np.where(np.isfinite(prob), prob, 0.0)
    for index, (fold_id, eval_mask) in enumerate(folds):
        calibration = np.zeros(prob.shape, dtype=bool)
        for other_index, (_other_id, other_mask) in enumerate(folds):
            if other_index != index:
                calibration |= other_mask
        curve = exact_threshold_curve(
            prob,
            truth,
            valid_mask=calibration,
            alpha=alpha,
            beta=beta,
            radius_pixels=radius_pixels,
        )
        threshold = float(curve.best_threshold)
        prediction = (finite_pred >= threshold).astype(np.float64)
        score = _score_binary(
            prediction,
            truth,
            eval_mask,
            alpha=alpha,
            beta=beta,
            radius_pixels=radius_pixels,
        )
        per_fold.append(
            {
                "fold": int(fold_id),
                "threshold": threshold,
                "holdout_score": float(score),
            }
        )
    return per_fold


def compare_lofo_ridge_methods(
    oof_prob: np.ndarray,
    y_true: np.ndarray,
    fold_masks: np.ndarray | Sequence[np.ndarray],
    *,
    t_high_values: tuple[float, ...] = (0.4, 0.5, 0.6, 0.7),
    t_low_values: tuple[float, ...] = (0.2, 0.3, 0.4, 0.5),
    min_area_values: tuple[int, ...] = (0, 5, 20),
    half_width_values: tuple[float, ...] = (1.0, 1.5),
    redilate_radius_values: tuple[int, ...] = (0, 1),
    alpha: float = 0.2,
    beta: float = 0.8,
    radius_pixels: float = 3.0,
    valid_mask: np.ndarray | None = None,
    connectivity: int = 2,
    grad_sigma: float = 1.5,
    window_sigma: float = 3.0,
    rel_tol: float = 0.0,
) -> dict:
    """LOFO comparison of raw threshold, hysteresis, and hysteresis + ridge NMS.

    Each arm selects its parameters on the other folds and is scored on the
    held-out fold with :func:`gems.metric.distance_weighted_tversky`. Means are
    the unweighted mean of those held-out fold scores.
    """
    shared = {
        "alpha": alpha,
        "beta": beta,
        "radius_pixels": radius_pixels,
        "valid_mask": valid_mask,
        "connectivity": connectivity,
        "grad_sigma": grad_sigma,
        "window_sigma": window_sigma,
        "rel_tol": rel_tol,
    }
    grid = {
        "t_high_values": t_high_values,
        "t_low_values": t_low_values,
        "min_area_values": min_area_values,
    }
    hysteresis = fit_lofo_hysteresis_nms(
        oof_prob,
        y_true,
        fold_masks,
        use_nms_values=(False,),
        half_width_values=half_width_values,
        redilate_radius_values=redilate_radius_values,
        **grid,
        **shared,
    )
    hysteresis_nms = fit_lofo_hysteresis_nms(
        oof_prob,
        y_true,
        fold_masks,
        use_nms_values=(True,),
        half_width_values=half_width_values,
        redilate_radius_values=redilate_radius_values,
        **grid,
        **shared,
    )

    prob = np.asarray(oof_prob, dtype=np.float64)
    truth = np.asarray(y_true, dtype=bool)
    valid = None if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    folds = _coerce_fold_masks(fold_masks, prob.shape, valid)
    raw_folds = _lofo_raw_threshold(
        prob, truth, folds, alpha=alpha, beta=beta, radius_pixels=radius_pixels
    )
    raw_scores = [row["holdout_score"] for row in raw_folds]
    hyst_scores = [row["holdout_score"] for row in hysteresis["per_fold"]]
    nms_scores = [row["holdout_score"] for row in hysteresis_nms["per_fold"]]
    raw_mean = float(np.mean(raw_scores))
    hyst_mean = float(np.mean(hyst_scores))
    nms_mean = float(np.mean(nms_scores))

    per_fold = []
    for raw_row, hyst_row, nms_row in zip(
        raw_folds, hysteresis["per_fold"], hysteresis_nms["per_fold"], strict=True
    ):
        per_fold.append(
            {
                "fold": raw_row["fold"],
                "raw_threshold": raw_row["threshold"],
                "raw_score": raw_row["holdout_score"],
                "hysteresis": hyst_row,
                "hysteresis_nms": nms_row,
                "delta_hysteresis_minus_raw": float(
                    hyst_row["holdout_score"] - raw_row["holdout_score"]
                ),
                "delta_nms_minus_hysteresis": float(
                    nms_row["holdout_score"] - hyst_row["holdout_score"]
                ),
                "delta_nms_minus_raw": float(
                    nms_row["holdout_score"] - raw_row["holdout_score"]
                ),
            }
        )

    return {
        "method": (
            "leave-one-fold-out comparison of raw threshold, hysteresis, "
            "and hysteresis + oriented ridge NMS"
        ),
        "per_fold": per_fold,
        "raw_mean": raw_mean,
        "raw_std": float(np.std(raw_scores)),
        "hysteresis_mean": hyst_mean,
        "hysteresis_std": float(np.std(hyst_scores)),
        "hysteresis_nms_mean": nms_mean,
        "hysteresis_nms_std": float(np.std(nms_scores)),
        "delta_hysteresis_minus_raw": float(hyst_mean - raw_mean),
        "delta_nms_minus_hysteresis": float(nms_mean - hyst_mean),
        "delta_nms_minus_raw": float(nms_mean - raw_mean),
        "final_hysteresis": hysteresis["final_params"],
        "final_hysteresis_nms": hysteresis_nms["final_params"],
    }
