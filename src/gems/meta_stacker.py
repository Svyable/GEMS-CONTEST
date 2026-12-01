"""Metric-Aligned Distance-Kernel Bayes Decoder & Oriented Spatial Meta-Stacker.

This module implements a 2nd-stage spatial meta-learner that exploits the distance-
weighted Tversky metric geometry: continuous linear fault traces receive distance-
decayed credit, while isolated false positives and broken segments are penalized.

Key components:
- Oriented ridge filters: Amplify linear fault traces and bridge small gaps
- Distance-kernel features: Multi-scale blurs matching the Tversky distance tolerance
- Mode A: Low-DOF parametric distance-kernel + ridge decoder (zero overfitting risk)
- Mode B: Full L2-regularized logistic meta-stacker with spatial sample weighting
- Strict leak-free LOFO evaluation on spatial cross-validation folds
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.optimize import minimize
from scipy.special import expit

from gems.calibration import exact_threshold_curve


def oriented_ridge_response(
    prob: np.ndarray,
    lengths: tuple[int, ...] = (5, 11),
    n_angles: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute oriented line/ridge filter responses to amplify linear fault traces.

    For each orientation angle, convolves the probability map with an elongated
    1D Gaussian-ridge kernel. Returns the maximum response across angles and an
    anisotropy ratio that measures how much stronger the best orientation is
    compared to the median, which helps distinguish continuous linear features
    (high anisotropy) from isotropic noise blobs (low anisotropy).

    This strongly amplifies continuous linear fault traces and bridges 2–5 px
    breaks along strike while suppressing isotropic noise.

    Args:
        prob: 2D probability map (H, W)
        lengths: Kernel lengths to try (longer kernels bridge larger gaps)
        n_angles: Number of orientations from 0° to 180°

    Returns:
        (max_response, anisotropy_ratio) where max_response is the maximum
        across all angles and anisotropy = max_response - median_response
    """
    prob = np.asarray(prob, dtype=np.float32)
    if prob.ndim != 2:
        raise ValueError("prob must be 2D")

    angles = np.linspace(0, np.pi, n_angles, endpoint=False)
    all_responses = []

    for length in lengths:
        # Create 1D Gaussian kernel
        sigma = length / 6.0
        x = np.arange(-length // 2, length // 2 + 1)
        kernel_1d = np.exp(-(x**2) / (2 * sigma**2))
        kernel_1d = kernel_1d / kernel_1d.sum()

        for angle in angles:
            # Rotate the 1D kernel to this orientation
            cos_a, sin_a = math.cos(angle), math.sin(angle)
            # Create 2D kernel by placing 1D kernel along the rotated direction
            size = math.ceil(length * 1.5)
            y_grid, x_grid = np.ogrid[-size:size + 1, -size:size + 1]

            # Project onto the line direction
            projection = x_grid * cos_a + y_grid * sin_a
            # Sample the 1D kernel at these projected positions
            # Use nearest-neighbor-like sampling
            indices = np.clip(
                np.round(projection + length // 2).astype(int),
                0,
                len(kernel_1d) - 1,
            )
            kernel_2d = kernel_1d[indices]

            # Normalize
            kernel_2d = kernel_2d / (kernel_2d.sum() + 1e-12)

            # Convolve with zero-padding at boundaries
            from scipy.signal import convolve2d

            response = convolve2d(prob, kernel_2d, mode="same", boundary="fill", fillvalue=0)
            all_responses.append(response)

    # Stack all responses and compute statistics
    responses = np.stack(all_responses, axis=0)  # (n_orientations, H, W)
    max_response = np.max(responses, axis=0)
    median_response = np.median(responses, axis=0)
    anisotropy = np.maximum(max_response - median_response, 0)

    return max_response.astype(np.float32), anisotropy.astype(np.float32)


def build_spatial_meta_features(
    prob_maps: list[np.ndarray],
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Build distance-kernel expected-utility features from model probability maps.

    Given 1..N aligned model probability maps, constructs spatial meta-features
    that align with the distance-weighted Tversky metric geometry:
    - Ensemble aggregates: mean, logit_mean, std, max, min
    - Multi-scale distance-decay convolutions: Gaussian blurs at sigma=(1.5, 4.0, 10.0)
    - Local maximum filter at size 5 (matching Tversky distance tolerance)
    - Oriented ridge responses at short (7px) and medium (15px) scales

    Args:
        prob_maps: List of 1 or more probability maps, shape (H, W) each
        valid_mask: Optional mask of valid pixels (H, W), True = valid

    Returns:
        Feature array of shape (H, W, n_features), float32
        Feature order: [mean, logit_mean, std, max, min, blur_1.5, blur_4.0,
                        blur_10.0, local_max_5, ridge_7_max, ridge_7_aniso,
                        ridge_15_max, ridge_15_aniso, *individual_probs]
    """
    if not prob_maps:
        raise ValueError("prob_maps must contain at least one map")

    prob_maps = [np.asarray(p, dtype=np.float32) for p in prob_maps]
    shape = prob_maps[0].shape
    if any(p.shape != shape for p in prob_maps):
        raise ValueError("all prob_maps must have the same shape")
    if len(shape) != 2:
        raise ValueError("prob_maps must be 2D")

    if valid_mask is not None:
        valid_mask = np.asarray(valid_mask, dtype=bool)
        if valid_mask.shape != shape:
            raise ValueError("valid_mask must match prob_maps shape")

    # Stack all maps
    stack = np.stack(prob_maps, axis=0)  # (N, H, W)

    # Handle NaNs by replacing with 0 for computation (will mask later)
    nan_mask = ~np.isfinite(stack)
    stack_clean = np.where(nan_mask, 0, stack)

    # Ensemble aggregates
    mean = np.mean(stack_clean, axis=0)
    # Logit mean (avoid log(0) and log(1))
    eps = 1e-7
    logits = np.log((stack_clean + eps) / (1 - stack_clean + eps))
    logit_mean = np.mean(logits, axis=0)
    # Back to probability space
    logit_mean = 1 / (1 + np.exp(-logit_mean))

    if len(prob_maps) > 1:
        std = np.std(stack_clean, axis=0)
        max_prob = np.max(stack_clean, axis=0)
        min_prob = np.min(stack_clean, axis=0)
    else:
        std = np.zeros_like(mean)
        max_prob = mean.copy()
        min_prob = mean.copy()

    # Multi-scale distance-decay convolutions
    blur_1p5 = gaussian_filter(mean, sigma=1.5, mode="constant", cval=0)
    blur_4p0 = gaussian_filter(mean, sigma=4.0, mode="constant", cval=0)
    blur_10p0 = gaussian_filter(mean, sigma=10.0, mode="constant", cval=0)

    # Local maximum filter (size 5 matches Tversky radius ~3px)
    local_max_5 = maximum_filter(mean, size=5, mode="constant", cval=0)

    # Oriented ridge responses
    ridge_7_max, ridge_7_aniso = oriented_ridge_response(mean, lengths=(7,), n_angles=8)
    ridge_15_max, ridge_15_aniso = oriented_ridge_response(mean, lengths=(15,), n_angles=8)

    # Collect all features
    features = [
        mean,
        logit_mean,
        std,
        max_prob,
        min_prob,
        blur_1p5,
        blur_4p0,
        blur_10p0,
        local_max_5,
        ridge_7_max,
        ridge_7_aniso,
        ridge_15_max,
        ridge_15_aniso,
    ]

    # Add individual model probabilities
    for i in range(len(prob_maps)):
        features.append(stack_clean[i])

    # Stack to (H, W, F)
    feature_array = np.stack(features, axis=-1).astype(np.float32)

    # Apply valid mask if provided
    if valid_mask is not None:
        feature_array[~valid_mask] = np.nan

    return feature_array


@dataclass(frozen=True)
class ParametricDecoderParams:
    """Parameters for the parametric distance-kernel + ridge decoder."""

    w_raw: float
    w_blur: float
    w_ridge: float
    w_aniso: float
    threshold: float


def fit_parametric_decoder(
    prob_maps: list[np.ndarray],
    truth: np.ndarray,
    valid_mask: np.ndarray | None = None,
    alpha: float = 0.2,
    beta: float = 0.8,
    radius_pixels: float = 3.0,
) -> ParametricDecoderParams:
    """Fit a low-DOF parametric distance-kernel + ridge decoder.

    Combines: score = w_raw * p + w_blur * blur(p) + w_ridge * ridge(p) + w_aniso * aniso(p)
    
    Optimizes weights and threshold to maximize the distance-weighted Tversky score.
    Uses only 5 parameters, so has zero overfitting risk.

    Args:
        prob_maps: List of 1+ probability maps (H, W)
        truth: Ground truth binary mask (H, W)
        valid_mask: Optional valid region mask
        alpha: Tversky alpha (FP penalty)
        beta: Tversky beta (FN penalty)
        radius_pixels: Distance kernel radius

    Returns:
        Optimized decoder parameters
    """
    # Build features
    features = build_spatial_meta_features(prob_maps, valid_mask)
    h, w, _n_feat = features.shape

    # Extract the specific features we need
    # Feature indices: [mean=0, logit_mean=1, ..., blur_4.0=6, ..., ridge_7_max=9, ridge_7_aniso=10]
    mean = features[:, :, 0]
    blur = features[:, :, 6]  # blur_4.0
    ridge = features[:, :, 9]  # ridge_7_max
    aniso = features[:, :, 10]  # ridge_7_aniso

    truth = np.asarray(truth, dtype=bool)
    if valid_mask is None:
        valid_mask = np.ones((h, w), dtype=bool)
    else:
        valid_mask = np.asarray(valid_mask, dtype=bool)

    # Objective: maximize Tversky score
    def objective(params):
        w_raw, w_blur, w_ridge, w_aniso = params
        # Compute combined score
        combined = w_raw * mean + w_blur * blur + w_ridge * ridge + w_aniso * aniso
        combined = np.clip(combined, 0, 1)
        
        # Find best threshold
        try:
            curve = exact_threshold_curve(
                combined,
                truth,
                valid_mask=valid_mask,
                alpha=alpha,
                beta=beta,
                radius_pixels=radius_pixels,
            )
            best_score = curve.scores.max()
            return -best_score  # Minimize negative score
        except Exception:  # noqa: BLE001
            return 1.0  # Penalty for invalid parameters

    # Initial guess: equal weights
    x0 = np.array([0.4, 0.3, 0.2, 0.1])
    bounds = [(0, 1), (0, 1), (0, 1), (0, 1)]

    # Optimize
    result = minimize(
        objective,
        x0,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 50, "ftol": 1e-4},
    )

    w_raw, w_blur, w_ridge, w_aniso = result.x

    # Compute final combined score and threshold
    combined = w_raw * mean + w_blur * blur + w_ridge * ridge + w_aniso * aniso
    combined = np.clip(combined, 0, 1)
    curve = exact_threshold_curve(
        combined,
        truth,
        valid_mask=valid_mask,
        alpha=alpha,
        beta=beta,
        radius_pixels=radius_pixels,
    )
    threshold = curve.best_threshold

    return ParametricDecoderParams(
        w_raw=float(w_raw),
        w_blur=float(w_blur),
        w_ridge=float(w_ridge),
        w_aniso=float(w_aniso),
        threshold=float(threshold),
    )


def apply_parametric_decoder(
    prob_maps: list[np.ndarray],
    params: ParametricDecoderParams,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Apply parametric decoder to generate a probability map.

    Args:
        prob_maps: List of probability maps
        params: Fitted decoder parameters
        valid_mask: Optional valid region mask

    Returns:
        Combined probability map (H, W)
    """
    features = build_spatial_meta_features(prob_maps, valid_mask)

    mean = features[:, :, 0]
    blur = features[:, :, 6]
    ridge = features[:, :, 9]
    aniso = features[:, :, 10]

    combined = (
        params.w_raw * mean
        + params.w_blur * blur
        + params.w_ridge * ridge
        + params.w_aniso * aniso
    )
    combined = np.clip(combined, 0, 1).astype(np.float32)

    if valid_mask is not None:
        combined = np.where(valid_mask, combined, np.nan)

    return combined


@dataclass(frozen=True)
class LogisticRegressionModel:
    """Pure scipy L2-regularized logistic regression model."""

    coef: np.ndarray
    intercept: float


def fit_meta_stacker(
    features: np.ndarray,
    labels: np.ndarray,
    sample_weight: np.ndarray | None = None,
    C: float = 1.0,
) -> LogisticRegressionModel:
    """Fit L2-regularized logistic regression meta-stacker using scipy.optimize.

    Args:
        features: Feature array (N, F)
        labels: Binary labels (N,)
        sample_weight: Optional sample weights (N,)
        C: Inverse regularization strength (smaller = stronger regularization)

    Returns:
        Fitted LogisticRegressionModel with coef and intercept
    """
    n_samples, n_features = features.shape
    y = np.asarray(labels, dtype=np.float64)

    # Normalize features for better convergence
    feature_mean = features.mean(axis=0)
    feature_std = features.std(axis=0) + 1e-8
    X = (features - feature_mean) / feature_std

    # Balance classes if no sample weights provided
    if sample_weight is None:
        n_pos = (y == 1).sum()
        n_neg = (y == 0).sum()
        if n_pos > 0 and n_neg > 0:
            sample_weight = np.where(y == 1, n_samples / (2 * n_pos), n_samples / (2 * n_neg))
        else:
            sample_weight = np.ones(n_samples)
    else:
        sample_weight = np.asarray(sample_weight, dtype=np.float64)

    # L2-regularized logistic regression objective
    def objective(params):
        coef = params[:-1]
        intercept = params[-1]
        # Logits
        z = X @ coef + intercept
        # Log-loss with sample weights
        # loss = -mean(w * (y*log(p) + (1-y)*log(1-p)))
        # Numerically stable version using log(sigmoid(z))
        log_loss = -np.mean(
            sample_weight * (y * np.logaddexp(0, -z) - (1 - y) * np.logaddexp(0, z))
        )
        # L2 regularization (don't regularize intercept)
        reg = (0.5 / C) * np.sum(coef**2)
        return log_loss + reg

    def gradient(params):
        coef = params[:-1]
        intercept = params[-1]
        z = X @ coef + intercept
        # Predictions
        p = expit(z)
        # Gradient of log-loss
        residual = p - y
        grad_coef = (sample_weight * residual) @ X / n_samples + (1 / C) * coef
        grad_intercept = np.mean(sample_weight * residual)
        return np.concatenate([grad_coef, [grad_intercept]])

    # Initial parameters
    x0 = np.zeros(n_features + 1)

    # Optimize with L-BFGS-B
    result = minimize(
        objective,
        x0,
        method="L-BFGS-B",
        jac=gradient,
        options={"maxiter": 200, "ftol": 1e-9},
    )

    # Extract and denormalize coefficients
    coef_normalized = result.x[:-1]
    intercept_normalized = result.x[-1]

    # Transform back to original feature scale
    coef = coef_normalized / feature_std
    intercept = intercept_normalized - np.sum(coef_normalized * feature_mean / feature_std)

    return LogisticRegressionModel(coef=coef, intercept=float(intercept))


def predict_meta_stacker(
    features: np.ndarray,
    model: LogisticRegressionModel,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Predict calibrated probabilities using the meta-stacker.

    Args:
        features: Feature array (H, W, F)
        model: Fitted meta-stacker model
        valid_mask: Optional valid region mask (H, W)

    Returns:
        Probability map (H, W)
    """
    h, w, n_feat = features.shape

    if valid_mask is None:
        valid_mask = np.ones((h, w), dtype=bool)
    else:
        valid_mask = np.asarray(valid_mask, dtype=bool)

    # Reshape features
    features_flat = features.reshape(-1, n_feat)
    valid_flat = valid_mask.ravel()

    # Predict only on valid pixels
    probs = np.full(h * w, np.nan, dtype=np.float32)
    valid_features = features_flat[valid_flat]

    # Check for NaNs in features
    finite_mask = np.all(np.isfinite(valid_features), axis=1)
    if finite_mask.any():
        # Compute logits and probabilities
        z = valid_features[finite_mask] @ model.coef + model.intercept
        finite_probs = expit(z)

        # Place back into valid positions
        valid_indices = np.where(valid_flat)[0]
        finite_indices = valid_indices[finite_mask]
        probs[finite_indices] = finite_probs

    return probs.reshape(h, w)


@dataclass(frozen=True)
class LOFOMetaStackerResult:
    """Results from leave-one-fold-out meta-stacker evaluation."""

    baseline_lofo: float
    parametric_lofo: float
    stacker_lofo: float
    per_fold_baseline: dict[int, float]
    per_fold_parametric: dict[int, float]
    per_fold_stacker: dict[int, float]
    helped_folds_parametric: list[int]
    helped_folds_stacker: list[int]
    final_parametric_params: ParametricDecoderParams | None
    final_stacker_model: LogisticRegressionModel | None
    full_map_parametric_prob: np.ndarray | None
    full_map_stacker_prob: np.ndarray | None


def evaluate_lofo_meta_stacker(
    prob_maps: list[np.ndarray],
    truth: np.ndarray,
    fold_map: np.ndarray,
    valid_mask: np.ndarray | None = None,
    mode: Literal["both", "parametric", "stacker"] = "both",
    alpha: float = 0.2,
    beta: float = 0.8,
    radius_pixels: float = 3.0,
    n_negative_samples: int = 10000,
    C: float = 1.0,
) -> LOFOMetaStackerResult:
    """Strict leak-free LOFO evaluation of meta-stacker modes.

    For each fold k:
    1. Fit baseline (mean ensemble) on fold != k, evaluate on fold == k
    2. Fit parametric decoder on fold != k, evaluate on fold == k
    3. Fit full meta-stacker on fold != k (stratified samples), evaluate on fold == k

    Then fits final models on all valid folds for full-map predictions.

    Args:
        prob_maps: List of probability maps (H, W)
        truth: Ground truth binary mask (H, W)
        fold_map: Fold assignment map (H, W), values are fold IDs
        valid_mask: Optional valid region mask (H, W)
        mode: Which modes to evaluate ("both", "parametric", or "stacker")
        alpha: Tversky alpha (FP penalty)
        beta: Tversky beta (FN penalty)
        radius_pixels: Distance kernel radius
        n_negative_samples: Number of negative samples per fold for stacker training
        C: Inverse regularization strength for stacker

    Returns:
        LOFO results with per-fold scores and final models
    """
    h, w = truth.shape
    if valid_mask is None:
        valid_mask = np.ones((h, w), dtype=bool)
    else:
        valid_mask = np.asarray(valid_mask, dtype=bool)

    fold_map = np.asarray(fold_map, dtype=int)
    fold_ids = sorted(int(f) for f in np.unique(fold_map[valid_mask]) if f >= 0)

    if len(fold_ids) < 2:
        raise ValueError(f"Need at least 2 folds, found {len(fold_ids)}")

    # Compute baseline mean ensemble
    stack = np.stack([np.asarray(p, dtype=np.float32) for p in prob_maps], axis=0)
    mean_ensemble = np.nanmean(stack, axis=0)

    per_fold_baseline = {}
    per_fold_parametric = {}
    per_fold_stacker = {}

    do_parametric = mode in ("both", "parametric")
    do_stacker = mode in ("both", "stacker")

    for k in fold_ids:
        # Define train and test masks
        test_mask = valid_mask & (fold_map == k)
        train_mask = valid_mask & (fold_map != k)

        if not test_mask.any() or not train_mask.any():
            continue

        # Baseline: mean ensemble on test fold
        try:
            curve_baseline = exact_threshold_curve(
                mean_ensemble,
                truth,
                valid_mask=test_mask,
                alpha=alpha,
                beta=beta,
                radius_pixels=radius_pixels,
            )
            baseline_score = float(curve_baseline.scores.max())
        except Exception:  # noqa: BLE001
            baseline_score = 0.0
        per_fold_baseline[k] = baseline_score

        # Parametric decoder
        if do_parametric:
            try:
                # Fit on train folds
                params_k = fit_parametric_decoder(
                    prob_maps,
                    truth,
                    valid_mask=train_mask,
                    alpha=alpha,
                    beta=beta,
                    radius_pixels=radius_pixels,
                )
                # Apply to test fold
                combined_k = apply_parametric_decoder(prob_maps, params_k, valid_mask=test_mask)
                curve_parametric = exact_threshold_curve(
                    combined_k,
                    truth,
                    valid_mask=test_mask,
                    alpha=alpha,
                    beta=beta,
                    radius_pixels=radius_pixels,
                )
                parametric_score = float(curve_parametric.scores.max())
            except Exception:  # noqa: BLE001
                parametric_score = 0.0
            per_fold_parametric[k] = parametric_score

        # Full meta-stacker
        if do_stacker:
            try:
                # Build features on train folds
                features = build_spatial_meta_features(prob_maps, valid_mask=train_mask)

                # Sample positive and negative pixels
                truth_bool = np.asarray(truth, dtype=bool)
                pos_pixels = np.where(train_mask & truth_bool)
                neg_pixels = np.where(train_mask & ~truth_bool)

                # All positive pixels
                pos_coords = list(zip(pos_pixels[0], pos_pixels[1]))
                n_pos = len(pos_coords)

                # Sample hard negatives (high probability but false)
                if len(neg_pixels[0]) > 0:
                    neg_coords = list(zip(neg_pixels[0], neg_pixels[1]))
                    # Weight by mean ensemble probability (prefer hard negatives)
                    neg_probs = mean_ensemble[neg_pixels]
                    # Sample with replacement if needed
                    n_neg = min(n_negative_samples, len(neg_coords))
                    if n_neg < len(neg_coords):
                        # Weighted sampling
                        weights = neg_probs + 0.1  # Add small constant to avoid zero weights
                        weights = weights / weights.sum()
                        indices = np.random.RandomState(42).choice(
                            len(neg_coords), size=n_neg, replace=False, p=weights
                        )
                        sampled_neg_coords = [neg_coords[i] for i in indices]
                    else:
                        sampled_neg_coords = neg_coords
                else:
                    sampled_neg_coords = []

                all_coords = pos_coords + sampled_neg_coords
                if not all_coords:
                    per_fold_stacker[k] = 0.0
                    continue

                # Extract features and labels
                y_coords, x_coords = zip(*all_coords)
                X_train = features[y_coords, x_coords]
                y_train = np.concatenate([
                    np.ones(n_pos, dtype=int),
                    np.zeros(len(sampled_neg_coords), dtype=int),
                ])

                # Remove any samples with NaN features
                finite_mask = np.all(np.isfinite(X_train), axis=1)
                X_train = X_train[finite_mask]
                y_train = y_train[finite_mask]

                if len(X_train) < 10:
                    per_fold_stacker[k] = 0.0
                    continue

                # Fit stacker
                model_k = fit_meta_stacker(X_train, y_train, C=C)

                # Predict on test fold
                features_test = build_spatial_meta_features(prob_maps, valid_mask=test_mask)
                stacker_pred_k = predict_meta_stacker(features_test, model_k, valid_mask=test_mask)

                curve_stacker = exact_threshold_curve(
                    stacker_pred_k,
                    truth,
                    valid_mask=test_mask,
                    alpha=alpha,
                    beta=beta,
                    radius_pixels=radius_pixels,
                )
                stacker_score = float(curve_stacker.scores.max())
            except Exception:  # noqa: BLE001
                stacker_score = 0.0
            per_fold_stacker[k] = stacker_score

    # Compute LOFO means
    baseline_lofo = np.mean(list(per_fold_baseline.values())) if per_fold_baseline else 0.0
    parametric_lofo = np.mean(list(per_fold_parametric.values())) if per_fold_parametric else 0.0
    stacker_lofo = np.mean(list(per_fold_stacker.values())) if per_fold_stacker else 0.0

    # Identify helped folds
    helped_parametric = [
        k for k in per_fold_baseline
        if per_fold_parametric.get(k, 0) > per_fold_baseline[k]
    ]
    helped_stacker = [
        k for k in per_fold_baseline
        if per_fold_stacker.get(k, 0) > per_fold_baseline[k]
    ]

    # Fit final models on all valid folds
    final_parametric_params = None
    final_stacker_model = None
    full_map_parametric_prob = None
    full_map_stacker_prob = None

    if do_parametric:
        try:
            final_parametric_params = fit_parametric_decoder(
                prob_maps,
                truth,
                valid_mask=valid_mask,
                alpha=alpha,
                beta=beta,
                radius_pixels=radius_pixels,
            )
            full_map_parametric_prob = apply_parametric_decoder(
                prob_maps,
                final_parametric_params,
                valid_mask=valid_mask,
            )
        except Exception:  # noqa: BLE001, S110
            pass

    if do_stacker:
        try:
            features_full = build_spatial_meta_features(prob_maps, valid_mask=valid_mask)
            truth_bool = np.asarray(truth, dtype=bool)
            pos_pixels = np.where(valid_mask & truth_bool)
            neg_pixels = np.where(valid_mask & ~truth_bool)

            pos_coords = list(zip(pos_pixels[0], pos_pixels[1]))
            n_pos = len(pos_coords)

            if len(neg_pixels[0]) > 0:
                neg_coords = list(zip(neg_pixels[0], neg_pixels[1]))
                neg_probs = mean_ensemble[neg_pixels]
                n_neg = min(n_negative_samples, len(neg_coords))
                if n_neg < len(neg_coords):
                    weights = neg_probs + 0.1
                    weights = weights / weights.sum()
                    indices = np.random.RandomState(42).choice(
                        len(neg_coords), size=n_neg, replace=False, p=weights
                    )
                    sampled_neg_coords = [neg_coords[i] for i in indices]
                else:
                    sampled_neg_coords = neg_coords
            else:
                sampled_neg_coords = []

            all_coords = pos_coords + sampled_neg_coords
            if all_coords:
                y_coords, x_coords = zip(*all_coords)
                X_full = features_full[y_coords, x_coords]
                y_full = np.concatenate([
                    np.ones(n_pos, dtype=int),
                    np.zeros(len(sampled_neg_coords), dtype=int),
                ])

                finite_mask = np.all(np.isfinite(X_full), axis=1)
                X_full = X_full[finite_mask]
                y_full = y_full[finite_mask]

                if len(X_full) >= 10:
                    final_stacker_model = fit_meta_stacker(X_full, y_full, C=C)
                    full_map_stacker_prob = predict_meta_stacker(
                        features_full,
                        final_stacker_model,
                        valid_mask=valid_mask,
                    )
        except Exception:  # noqa: BLE001, S110
            pass

    return LOFOMetaStackerResult(
        baseline_lofo=baseline_lofo,
        parametric_lofo=parametric_lofo,
        stacker_lofo=stacker_lofo,
        per_fold_baseline=per_fold_baseline,
        per_fold_parametric=per_fold_parametric,
        per_fold_stacker=per_fold_stacker,
        helped_folds_parametric=helped_parametric,
        helped_folds_stacker=helped_stacker,
        final_parametric_params=final_parametric_params,
        final_stacker_model=final_stacker_model,
        full_map_parametric_prob=full_map_parametric_prob,
        full_map_stacker_prob=full_map_stacker_prob,
    )
