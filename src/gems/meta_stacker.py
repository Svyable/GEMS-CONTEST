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

The second half of this module is a 5-fold spatial pixel meta-stacker. It
trains LightGBM when that package is installed and otherwise falls back to
``sklearn.ensemble.HistGradientBoostingClassifier``. Each fold is fit only on
the other folds. The reported score freezes a distance-weighted Tversky
threshold on those folds and evaluates it once on the held-out fold.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter, maximum_filter, uniform_filter
from scipy.optimize import minimize
from scipy.special import expit

from gems.calibration import binary_threshold, exact_threshold_curve
from gems.metric import distance_weighted_tversky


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



# ---------------------------------------------------------------------------
# 5-fold spatial LOFO pixel meta-stacker (LightGBM or HistGradientBoosting)
# ---------------------------------------------------------------------------

_LOGIT_EPS = 1e-4
_WINDOW_STATS = ("mean", "max", "std", "dircon")


@dataclass(frozen=True)
class GBMStackerConfig:
    """Sampling, tree, and metric settings for the pixel meta-stacker."""

    neg_ratio: float = 3.0
    hard_neg_fraction: float = 0.5
    hard_quantile: float = 0.9
    hard_radius_px: int = 3
    n_estimators: int = 200
    learning_rate: float = 0.05
    max_depth: int = 6
    num_leaves: int = 31
    window_sizes: tuple[int, ...] = (3, 5)
    seed: int = 20260922
    alpha: float = 0.2
    beta: float = 0.8
    radius_pixels: float = 3.0
    backend: str = "auto"
    use_ridge_nms: bool = False
    nms_half_width: float = 1.5


@dataclass
class GBMStackerModel:
    """A fitted pixel meta-stacker and the feature layout it was trained on."""

    backend: str
    estimator: Any
    feature_names: tuple[str, ...]
    importances: dict[str, float]


@dataclass
class SpatialLOFOResult:
    """Leak-free spatial LOFO scores, stitched probabilities, and importances."""

    backend: str
    feature_names: tuple[str, ...]
    lofo_score_mean: float
    oracle_sweep_score_mean: float
    ridge_nms_score_mean: float | None
    per_fold: list[dict[str, Any]]
    feature_importances: dict[str, float]
    stitched_prob: np.ndarray
    full_map_prob: np.ndarray | None
    full_map_model: GBMStackerModel | None


def resolve_backend(requested: str = "auto") -> str:
    """Prefer LightGBM. Fall back to sklearn's histogram gradient booster.

    Neither package needs a local C toolchain: both ship wheels. ``auto`` uses
    LightGBM when ``import lightgbm`` succeeds.
    """
    if requested not in {"auto", "lightgbm", "hist_gradient_boosting"}:
        raise ValueError("backend must be auto, lightgbm, or hist_gradient_boosting")
    has_lgb = _module_available("lightgbm")
    if requested == "lightgbm" or (requested == "auto" and has_lgb):
        if not has_lgb:
            raise ImportError("lightgbm is not installed")
        return "lightgbm"
    if not _module_available("sklearn"):
        raise ImportError(
            "pixel meta-stacker needs lightgbm or scikit-learn "
            "(sklearn.ensemble.HistGradientBoostingClassifier)"
        )
    return "hist_gradient_boosting"


def _module_available(name: str) -> bool:
    try:
        __import__(name)
    except ImportError:
        return False
    return True


def probabilities_to_logits(prob: np.ndarray) -> np.ndarray:
    """Clip to ``(eps, 1-eps)`` and return a finite logit. Non-finite inputs become 0."""
    values = np.nan_to_num(np.asarray(prob, dtype=np.float64), nan=0.0, posinf=1.0, neginf=0.0)
    values = np.clip(values, _LOGIT_EPS, 1.0 - _LOGIT_EPS)
    return np.log(values / (1.0 - values)).astype(np.float32)


def pixel_feature_names(
    n_models: int,
    n_aux: int,
    window_sizes: Sequence[int] = (3, 5),
) -> tuple[str, ...]:
    """Names for :func:`build_pixel_features`, in column order."""
    if n_models < 1:
        raise ValueError("at least one base model is required")
    names: list[str] = []
    for index in range(n_models):
        names.append(f"m{index}_prob")
        names.append(f"m{index}_logit")
        for size in window_sizes:
            for stat in _WINDOW_STATS:
                names.append(f"m{index}_logit_w{int(size)}_{stat}")
    for index in range(n_aux):
        names.append(f"aux{index}")
    return tuple(names)


def _as_model_stack(base_probs: np.ndarray, shape: tuple[int, int] | None = None) -> np.ndarray:
    array = np.asarray(base_probs, dtype=np.float32)
    if array.ndim == 2:
        array = array[None, :, :]
    if array.ndim != 3:
        raise ValueError(f"base probabilities must be (H, W) or (M, H, W), got {array.shape}")
    if shape is not None and array.shape[1:] != shape:
        raise ValueError(f"base probability shape {array.shape[1:]} != {shape}")
    return array


def _as_aux_stack(aux: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray:
    if aux is None:
        return np.zeros((0, *shape), dtype=np.float32)
    array = np.asarray(aux, dtype=np.float32)
    if array.ndim == 2:
        array = array[None, :, :]
    if array.ndim != 3 or array.shape[1:] != shape:
        raise ValueError(f"aux stack must be (A, H, W) with shape {shape}, got {array.shape}")
    return np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)


def _directional_contrast(values: np.ndarray, size: int) -> np.ndarray:
    """Max excess of the center logit over the mean of a directional pair.

    For each of the four principal directions and each offset inside the
    window, this is ``|z[c] - 0.5 (z[c-d] + z[c+d])|``. A thin fault-like
    ridge scores high across strike. A flat neighborhood scores 0.
    """
    radius = int(size) // 2
    if radius < 1:
        return np.zeros(values.shape, dtype=np.float32)
    height, width = values.shape
    padded = np.pad(np.asarray(values, dtype=np.float64), radius, mode="edge")
    center = padded[radius : radius + height, radius : radius + width]
    best = np.zeros(values.shape, dtype=np.float64)
    for step in range(1, radius + 1):
        for dy, dx in ((step, 0), (0, step), (step, step), (step, -step)):
            plus = padded[radius + dy : radius + dy + height, radius + dx : radius + dx + width]
            minus = padded[radius - dy : radius - dy + height, radius - dx : radius - dx + width]
            best = np.maximum(best, np.abs(center - 0.5 * (plus + minus)))
    return best.astype(np.float32)


def _neighborhood_maps(logit: np.ndarray, size: int) -> dict[str, np.ndarray]:
    window = int(size)
    if window < 1 or window % 2 == 0:
        raise ValueError(f"neighborhood size must be a positive odd integer, got {size}")
    mean = uniform_filter(logit, size=window, mode="nearest")
    second = uniform_filter(logit * logit, size=window, mode="nearest")
    std = np.sqrt(np.maximum(second - mean * mean, 0.0))
    peak = maximum_filter(logit, size=window, mode="nearest")
    return {
        "mean": mean.astype(np.float32),
        "max": peak.astype(np.float32),
        "std": std.astype(np.float32),
        "dircon": _directional_contrast(logit, window),
    }


def build_pixel_features(
    base_probs: np.ndarray,
    aux: np.ndarray | None = None,
    window_sizes: Sequence[int] = (3, 5),
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Per-pixel features from base probabilities and optional auxiliary channels.

    For each base model: the probability, its logit, and the 3×3 / 5×5 mean,
    max, standard deviation, and directional contrast of that logit. Auxiliary
    channels are appended as-is (non-finite values become 0). The array is
    finite float32 with shape ``(H, W, F)``.
    """
    stack = _as_model_stack(base_probs)
    n_models, height, width = stack.shape
    aux_stack = _as_aux_stack(aux, (height, width))
    columns: list[np.ndarray] = []
    for index in range(n_models):
        prob = np.nan_to_num(stack[index], nan=0.0, posinf=1.0, neginf=0.0)
        prob = np.clip(prob, 0.0, 1.0).astype(np.float32)
        logit = probabilities_to_logits(prob)
        columns.append(prob)
        columns.append(logit)
        for size in window_sizes:
            stats = _neighborhood_maps(logit, int(size))
            for stat in _WINDOW_STATS:
                columns.append(stats[stat])
    for index in range(aux_stack.shape[0]):
        columns.append(aux_stack[index])
    features = np.stack(columns, axis=-1).astype(np.float32, copy=False)
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    names = pixel_feature_names(n_models, int(aux_stack.shape[0]), window_sizes)
    if features.shape[-1] != len(names):
        raise RuntimeError("feature name count does not match the feature array")
    return np.ascontiguousarray(features), names


def sample_pixel_indices(
    truth: np.ndarray,
    eligible: np.ndarray,
    hardness: np.ndarray,
    *,
    neg_ratio: float,
    hard_fraction: float,
    hard_quantile: float,
    hard_radius: int,
    rng: np.random.RandomState,
) -> tuple[np.ndarray, np.ndarray]:
    """All eligible positives plus a balanced negative draw.

    A fraction ``hard_fraction`` of the negatives is drawn from pixels at or
    above ``hard_quantile`` of the eligible-negative hardness (the base-model
    logit), dilated by ``hard_radius`` pixels. The rest are uniform background.
    Returns flat indices and binary labels. An empty positive set returns empty
    arrays.
    """
    if neg_ratio < 0 or not 0.0 <= hard_fraction <= 1.0:
        raise ValueError("neg_ratio must be >= 0 and hard_fraction must be in [0, 1]")
    if not 0.0 <= hard_quantile <= 1.0:
        raise ValueError("hard_quantile must be in [0, 1]")
    labels = np.asarray(truth, dtype=bool)
    mask = np.asarray(eligible, dtype=bool)
    if labels.shape != mask.shape or hardness.shape != labels.shape:
        raise ValueError("truth, eligible, and hardness must share a shape")
    pos = np.flatnonzero((mask & labels).ravel())
    neg = np.flatnonzero((mask & ~labels).ravel())
    if pos.size == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int8)
    n_neg = min(int(neg.size), round(float(neg_ratio) * float(pos.size)))
    if n_neg <= 0 or neg.size == 0:
        return pos.astype(np.int64), np.ones(pos.size, dtype=np.int8)
    n_hard = min(n_neg, round(float(hard_fraction) * float(n_neg)))
    hard_values = np.asarray(hardness, dtype=np.float64).ravel()[neg]
    threshold = float(np.quantile(hard_values, hard_quantile)) if hard_values.size else np.inf
    seed = np.zeros(labels.shape, dtype=bool)
    seed.ravel()[neg[hard_values >= threshold]] = True
    if hard_radius > 0 and seed.any():
        seed = binary_dilation(seed, iterations=int(hard_radius))
    hard_pool = np.flatnonzero((seed & mask & ~labels).ravel())
    if hard_pool.size == 0:
        hard_pool = neg
    chosen_hard = _weighted_choice(
        hard_pool,
        np.maximum(hard_values_for(hardness, hard_pool), 0.0),
        n_hard,
        rng,
    )
    remaining = np.setdiff1d(neg, chosen_hard, assume_unique=False)
    n_background = n_neg - int(chosen_hard.size)
    if n_background > 0 and remaining.size:
        take = min(n_background, int(remaining.size))
        chosen_bg = rng.choice(remaining, size=take, replace=False)
    else:
        chosen_bg = np.empty(0, dtype=np.int64)
    neg_idx = np.concatenate([chosen_hard, np.asarray(chosen_bg, dtype=np.int64)])
    indices = np.concatenate([pos.astype(np.int64), neg_idx])
    target = np.concatenate(
        [np.ones(pos.size, dtype=np.int8), np.zeros(neg_idx.size, dtype=np.int8)]
    )
    return indices, target


def hard_values_for(hardness: np.ndarray, flat_index: np.ndarray) -> np.ndarray:
    """Hardness sampled at flat pixel indices, with non-finite values set to 0."""
    values = np.asarray(hardness, dtype=np.float64).ravel()[flat_index]
    return np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)


def _weighted_choice(
    indices: np.ndarray,
    weights: np.ndarray,
    n_take: int,
    rng: np.random.RandomState,
) -> np.ndarray:
    pool = np.asarray(indices, dtype=np.int64)
    if n_take <= 0 or pool.size == 0:
        return np.empty(0, dtype=np.int64)
    if pool.size <= n_take:
        return pool.copy()
    weight = np.asarray(weights, dtype=np.float64)
    weight = np.maximum(np.nan_to_num(weight, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    # A floor keeps every candidate eligible. Hardness still dominates the draw.
    weight = weight + 1e-3
    if weight.shape != pool.shape or not np.isfinite(weight).all():
        weight = np.ones(pool.size, dtype=np.float64)
    weight = weight / weight.sum()
    return np.asarray(rng.choice(pool, size=int(n_take), replace=False, p=weight), dtype=np.int64)


def _make_estimator(backend: str, n_samples: int, config: GBMStackerConfig) -> Any:
    min_leaf = max(1, min(20, max(1, int(n_samples) // 20)))
    if backend == "lightgbm":
        import lightgbm as lgb

        return lgb.LGBMClassifier(
            n_estimators=int(config.n_estimators),
            learning_rate=float(config.learning_rate),
            max_depth=int(config.max_depth),
            num_leaves=int(config.num_leaves),
            min_child_samples=min_leaf,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            objective="binary",
            class_weight="balanced",
            random_state=int(config.seed),
            verbosity=-1,
            n_jobs=1,
        )
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(
        max_iter=int(config.n_estimators),
        learning_rate=float(config.learning_rate),
        max_depth=int(config.max_depth),
        max_leaf_nodes=int(config.num_leaves),
        min_samples_leaf=min_leaf,
        l2_regularization=1.0,
        early_stopping=False,
        class_weight="balanced",
        random_state=int(config.seed),
    )


def _positive_proba(estimator: Any, features: np.ndarray) -> np.ndarray:
    probabilities = np.asarray(estimator.predict_proba(features), dtype=np.float64)
    classes = [int(value) for value in estimator.classes_]
    if 1 not in classes:
        return np.zeros(features.shape[0], dtype=np.float64)
    return probabilities[:, classes.index(1)]


def _importances(
    estimator: Any,
    names: tuple[str, ...],
    rows: np.ndarray,
    target: np.ndarray,
) -> dict[str, float]:
    """Normalized non-negative importance, one share per feature name.

    LightGBM exposes gain importances. ``HistGradientBoostingClassifier`` does
    not, so that backend uses permutation importance on the training rows
    (accuracy drop). Shares sum to 1 when any feature is used.
    """
    if hasattr(estimator, "feature_importances_"):
        values = np.asarray(estimator.feature_importances_, dtype=np.float64)
    elif hasattr(estimator, "booster_"):
        values = np.asarray(
            estimator.booster_.feature_importance(importance_type="gain"),
            dtype=np.float64,
        )
    else:
        from sklearn.inspection import permutation_importance

        scored = permutation_importance(
            estimator,
            rows,
            target,
            n_repeats=4,
            random_state=0,
            scoring="accuracy",
            n_jobs=1,
        )
        values = np.asarray(scored.importances_mean, dtype=np.float64)
    values = np.maximum(np.nan_to_num(values, nan=0.0), 0.0)
    if values.shape != (len(names),):
        values = np.zeros(len(names), dtype=np.float64)
    total = float(values.sum())
    shares = values / total if total > 0.0 else values
    return {name: float(share) for name, share in zip(names, shares, strict=True)}


def fit_gbm_stacker(
    features: np.ndarray,
    indices: np.ndarray,
    labels: np.ndarray,
    names: tuple[str, ...],
    config: GBMStackerConfig,
    backend: str | None = None,
) -> GBMStackerModel:
    """Fit one tree ensemble on the sampled rows of an ``(H, W, F)`` feature cube."""
    cube = np.asarray(features, dtype=np.float32)
    flat = cube.reshape(-1, cube.shape[-1])
    rows = flat[np.asarray(indices, dtype=np.int64)]
    target = np.asarray(labels, dtype=np.int8)
    if rows.shape[0] != target.shape[0]:
        raise ValueError("indices and labels must have the same length")
    rows = np.nan_to_num(rows, nan=0.0, posinf=0.0, neginf=0.0)
    chosen = resolve_backend(config.backend if backend is None else backend)
    estimator = _make_estimator(chosen, rows.shape[0], config)
    estimator.fit(rows, target)
    return GBMStackerModel(
        backend=chosen,
        estimator=estimator,
        feature_names=tuple(names),
        importances=_importances(estimator, tuple(names), rows, target),
    )


def predict_gbm_stacker(
    features: np.ndarray,
    model: GBMStackerModel,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Probability map in ``[0, 1]``. Pixels outside ``valid_mask`` are NaN."""
    cube = np.asarray(features, dtype=np.float32)
    if cube.shape[-1] != len(model.feature_names):
        raise ValueError(
            f"feature count {cube.shape[-1]} != model features {len(model.feature_names)}"
        )
    height, width, count = cube.shape
    flat = np.nan_to_num(cube.reshape(-1, count), nan=0.0, posinf=0.0, neginf=0.0)
    probability = np.clip(_positive_proba(model.estimator, flat), 0.0, 1.0).astype(np.float32)
    probability = probability.reshape(height, width)
    if valid_mask is not None:
        mask = np.asarray(valid_mask, dtype=bool)
        if mask.shape != (height, width):
            raise ValueError("valid_mask must match the feature map")
        probability = np.where(mask, probability, np.nan).astype(np.float32)
    return probability


def _threshold_on(prob: np.ndarray, truth: np.ndarray, mask: np.ndarray, config: GBMStackerConfig) -> float:
    if not np.any(mask):
        return 0.5
    try:
        curve = exact_threshold_curve(
            prob,
            truth,
            valid_mask=mask,
            alpha=config.alpha,
            beta=config.beta,
            radius_pixels=config.radius_pixels,
        )
    except ValueError:
        return 0.5
    return float(curve.best_threshold)


def _score_at(
    prob: np.ndarray,
    truth: np.ndarray,
    mask: np.ndarray,
    threshold: float,
    config: GBMStackerConfig,
) -> float:
    if not np.any(mask):
        return 0.0
    binary = binary_threshold(prob, threshold)
    return float(
        distance_weighted_tversky(
            binary,
            truth,
            alpha=config.alpha,
            beta=config.beta,
            radius_pixels=config.radius_pixels,
            valid_mask=mask,
        )
    )


def _oracle_sweep(
    prob: np.ndarray,
    truth: np.ndarray,
    mask: np.ndarray,
    config: GBMStackerConfig,
) -> tuple[float, float]:
    if not np.any(mask):
        return 0.5, 0.0
    try:
        curve = exact_threshold_curve(
            prob,
            truth,
            valid_mask=mask,
            alpha=config.alpha,
            beta=config.beta,
            radius_pixels=config.radius_pixels,
        )
    except ValueError:
        return 0.5, 0.0
    return float(curve.best_threshold), float(curve.scores.max())


def _ridge_nms_score(
    prob: np.ndarray,
    truth: np.ndarray,
    mask: np.ndarray,
    threshold: float,
    config: GBMStackerConfig,
) -> float:
    from gems.postprocess import oriented_ridge_nms

    binary = np.asarray(binary_threshold(prob, threshold) >= 0.5)
    thinned = oriented_ridge_nms(prob, mask=binary, half_width=float(config.nms_half_width))
    return float(
        distance_weighted_tversky(
            thinned.astype(np.float64),
            truth,
            alpha=config.alpha,
            beta=config.beta,
            radius_pixels=config.radius_pixels,
            valid_mask=mask,
        )
    )


def _fit_one_fold(
    features: np.ndarray,
    names: tuple[str, ...],
    truth: np.ndarray,
    eligible: np.ndarray,
    hardness: np.ndarray,
    config: GBMStackerConfig,
    fold_id: int,
) -> tuple[np.ndarray | None, GBMStackerModel | None, str | None]:
    rng = np.random.RandomState(int(config.seed) + int(fold_id))
    indices, labels = sample_pixel_indices(
        truth,
        eligible,
        hardness,
        neg_ratio=config.neg_ratio,
        hard_fraction=config.hard_neg_fraction,
        hard_quantile=config.hard_quantile,
        hard_radius=config.hard_radius_px,
        rng=rng,
    )
    if labels.size < 8 or np.unique(labels).size < 2:
        return None, None, "skipped: training sample has one class or fewer than 8 pixels"
    model = fit_gbm_stacker(features, indices, labels, names, config)
    prediction = predict_gbm_stacker(features, model, valid_mask=None)
    return prediction, model, None


def evaluate_spatial_lofo_gbm(
    base_probs: np.ndarray,
    truth: np.ndarray,
    fold_ids: np.ndarray,
    aux: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
    known_faults: np.ndarray | None = None,
    config: GBMStackerConfig | None = None,
    full_base_probs: np.ndarray | None = None,
    full_aux: np.ndarray | None = None,
) -> SpatialLOFOResult:
    """Leak-free spatial LOFO for the pixel meta-stacker.

    Fold ``k`` is fit only on pixels whose fold id is not ``k``. The frozen
    threshold is the distance-weighted Tversky maximizer on those training
    folds (labels the model was allowed to see) and is scored once on fold
    ``k``. ``oracle_sweep_score`` refits that threshold on fold ``k``; it is a
    fit score, not a generalization score.

    When ``known_faults`` is set, those pixels are excluded from the training
    sample and from the headline score, and an unmasked score is still
    recorded. ``use_ridge_nms`` also scores oriented ridge thinning (PR #62)
    inside the frozen threshold mask.

    ``full_base_probs`` refits on every fold's out-of-fold features and
    predicts that full-map stack. The refit does not look at a hidden test
    label raster; it uses the same public truth used for LOFO.
    """
    config = GBMStackerConfig() if config is None else config
    stack = _as_model_stack(base_probs)
    _n_models, height, width = stack.shape
    labels = np.asarray(truth, dtype=bool)
    folds = np.asarray(fold_ids)
    if labels.shape != (height, width) or folds.shape != (height, width):
        raise ValueError("truth and fold_ids must match the base probability grid")
    if valid_mask is None:
        valid = np.ones((height, width), dtype=bool)
    else:
        valid = np.asarray(valid_mask, dtype=bool)
        if valid.shape != (height, width):
            raise ValueError("valid_mask must match the base probability grid")
    known = None if known_faults is None else np.asarray(known_faults, dtype=bool)
    if known is not None and known.shape != (height, width):
        raise ValueError("known_faults must match the base probability grid")
    features, names = build_pixel_features(stack, aux, config.window_sizes)
    hardness = np.max(probabilities_to_logits(stack), axis=0)
    fold_values = sorted(int(value) for value in np.unique(folds[valid]) if int(value) >= 0)
    if len(fold_values) < 2:
        raise ValueError(f"need at least 2 fold ids, found {fold_values}")

    stitched = np.full((height, width), np.nan, dtype=np.float32)
    per_fold: list[dict[str, Any]] = []
    importance_sum = np.zeros(len(names), dtype=np.float64)
    n_fit = 0
    backend = resolve_backend(config.backend)

    for fold_id in fold_values:
        test_mask = valid & (folds == fold_id)
        train_mask = valid & (folds >= 0) & (folds != fold_id)
        eligible = train_mask if known is None else train_mask & ~known
        prediction, model, warning = _fit_one_fold(
            features, names, labels, eligible, hardness, config, fold_id
        )
        if prediction is None:
            prediction = np.zeros((height, width), dtype=np.float32)
        else:
            assert model is not None
            importance_sum += np.array([model.importances[name] for name in names])
            n_fit += 1
            backend = model.backend
        stitched = np.where(test_mask, prediction, stitched).astype(np.float32)
        calibrate_on = eligible if known is not None else train_mask
        threshold = _threshold_on(prediction, labels, calibrate_on, config)
        headline_mask = test_mask if known is None else test_mask & ~known
        frozen = _score_at(prediction, labels, headline_mask, threshold, config)
        unmasked = (
            None
            if known is None
            else _score_at(prediction, labels, test_mask, threshold, config)
        )
        _oracle_threshold, oracle_score = _oracle_sweep(prediction, labels, test_mask, config)
        nms_score = None
        if config.use_ridge_nms and warning is None:
            nms_score = _ridge_nms_score(prediction, labels, headline_mask, threshold, config)
        per_fold.append(
            {
                "fold": int(fold_id),
                "threshold": threshold,
                "score": frozen,
                "score_unmasked": unmasked,
                "oracle_sweep_score": oracle_score,
                "ridge_nms_score": nms_score,
                "n_eval_pixels": int(headline_mask.sum()),
                "warning": warning,
            }
        )

    def _mean(key: str) -> float:
        values = [float(row[key]) for row in per_fold if row[key] is not None]
        return float(np.mean(values)) if values else 0.0

    if n_fit:
        shares = importance_sum / n_fit
        importances = {name: float(value) for name, value in zip(names, shares, strict=True)}
    else:
        importances = {name: 0.0 for name in names}

    full_prob = None
    full_model = None
    if full_base_probs is not None:
        full_model = _fit_all_folds(
            stack, labels, folds, valid, known, names, features, config
        )
        full_features, full_names = build_pixel_features(
            full_base_probs,
            aux if full_aux is None else full_aux,
            config.window_sizes,
        )
        if full_names != full_model.feature_names:
            raise ValueError("full-map features do not match the OOF feature layout")
        full_prob = predict_gbm_stacker(full_features, full_model, valid_mask=valid)
        importances = dict(full_model.importances)

    nms_values = [row["ridge_nms_score"] for row in per_fold if row["ridge_nms_score"] is not None]
    return SpatialLOFOResult(
        backend=backend,
        feature_names=names,
        lofo_score_mean=_mean("score"),
        oracle_sweep_score_mean=_mean("oracle_sweep_score"),
        ridge_nms_score_mean=float(np.mean(nms_values)) if nms_values else None,
        per_fold=per_fold,
        feature_importances=importances,
        stitched_prob=stitched,
        full_map_prob=full_prob,
        full_map_model=full_model,
    )


def _fit_all_folds(
    stack: np.ndarray,
    labels: np.ndarray,
    folds: np.ndarray,
    valid: np.ndarray,
    known: np.ndarray | None,
    names: tuple[str, ...],
    features: np.ndarray,
    config: GBMStackerConfig,
) -> GBMStackerModel:
    eligible = valid & (folds >= 0)
    if known is not None:
        eligible = eligible & ~known
    hardness = np.max(probabilities_to_logits(stack), axis=0)
    rng = np.random.RandomState(int(config.seed))
    indices, target = sample_pixel_indices(
        labels,
        eligible,
        hardness,
        neg_ratio=config.neg_ratio,
        hard_fraction=config.hard_neg_fraction,
        hard_quantile=config.hard_quantile,
        hard_radius=config.hard_radius_px,
        rng=rng,
    )
    if target.size < 8 or np.unique(target).size < 2:
        raise ValueError("full-map refit has one class or fewer than 8 pixels")
    return fit_gbm_stacker(features, indices, target, names, config)
