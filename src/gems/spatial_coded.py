"""Spatial-CODED: Local-Background Residual & Multi-Scale Break-Contrast Features.

Adapts Eric Bullock's CODED (forest degradation via Landsat) and Zhe Zhu's
CCDC / COLD continuous-change logic to geothermal fault detection. Faults appear
as sharp linear discontinuities across gravity, magnetics, elevation, and thermal
layers—not high raw values.

v1 (`build_spatial_coded_features`) subtracts an isotropic Gaussian background,
emits multi-scale z-scores and a Difference of Gaussians, and scores
cross-channel gradient agreement.

v2 (`compute_spatial_coded_v2`) is the spatial analog of Zhu & Woodcock CCDC
(2014) and Zhu et al. COLD (2020):

- two-pass robust local scale with a minimum RMSE floor, so a scarp does not
  set its own noise scale and quiet basins cannot explode into huge z-scores
- strike-aligned flank background, so a linear scarp is compared with the
  hanging wall and footwall rather than with itself
- a multi-channel Mahalanobis χ² break magnitude plus a DEM-only wash score
- k-pixel along-strike confirmation and strike-angle consistency, the spatial
  analog of COLD's consecutive-observation and <45° direction checks
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.stats import chi2 as chi2_dist


def _masked_gaussian(
    values: np.ndarray,
    valid_mask: np.ndarray,
    sigma_pixels: float,
) -> np.ndarray:
    """NaN-safe Gaussian filter using normalized convolution.

    Prevents NaN/nodata border bleed by tracking valid weights.
    Returns zero for pixels without sufficient valid neighborhood.
    """
    finite = valid_mask & np.isfinite(values)
    if sigma_pixels == 0:
        return np.where(finite, values, 0.0).astype(np.float32, copy=False)

    weights = gaussian_filter(
        finite.astype(np.float32),
        sigma=sigma_pixels,
        mode="nearest",
    )
    numerator = gaussian_filter(
        np.where(finite, values, 0.0).astype(np.float32, copy=False),
        sigma=sigma_pixels,
        mode="nearest",
    )
    result = np.zeros_like(numerator, dtype=np.float32)
    np.divide(numerator, weights, out=result, where=weights > 1e-6)
    return result


def _masked_gaussian_std(
    values: np.ndarray,
    valid_mask: np.ndarray,
    sigma_pixels: float,
    local_mean: np.ndarray | None = None,
) -> np.ndarray:
    """NaN-safe Gaussian standard deviation using normalized convolution.

    Args:
        values: Input channel (H, W)
        valid_mask: Valid pixel mask (H, W)
        sigma_pixels: Gaussian kernel sigma
        local_mean: Pre-computed local mean (optional, computed if None)

    Returns:
        Local standard deviation (H, W) as float32
    """
    if local_mean is None:
        local_mean = _masked_gaussian(values, valid_mask, sigma_pixels)

    finite = valid_mask & np.isfinite(values)
    squared_dev = np.where(finite, (values - local_mean) ** 2, 0.0).astype(np.float32)

    weights = gaussian_filter(
        finite.astype(np.float32),
        sigma=sigma_pixels,
        mode="nearest",
    )
    numerator = gaussian_filter(squared_dev, sigma=sigma_pixels, mode="nearest")

    variance = np.zeros_like(numerator, dtype=np.float32)
    np.divide(numerator, weights, out=variance, where=weights > 1e-6)

    return np.sqrt(np.maximum(variance, 0.0))


def local_background_residual(
    channel: np.ndarray,
    sigma: float,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Subtract Gaussian local background to expose structural breaks.

    CODED principle: faults are discontinuities relative to stable background state,
    not absolute high values. Subtracting local mean highlights breaks across
    otherwise smooth geophysical fields.

    Args:
        channel: Single geophysical channel (H, W)
        sigma: Gaussian kernel sigma in pixels (larger = coarser background)
        valid_mask: Optional valid pixel mask (H, W)

    Returns:
        Residual = channel - local_mean (H, W) as float32, finite
    """
    channel = np.asarray(channel, dtype=np.float32)
    if channel.ndim != 2:
        raise ValueError(f"channel must be 2D (H, W), got shape {channel.shape}")

    if valid_mask is None:
        valid_mask = np.ones(channel.shape, dtype=bool)
    else:
        valid_mask = np.asarray(valid_mask, dtype=bool)
        if valid_mask.shape != channel.shape:
            raise ValueError(
                f"valid_mask shape {valid_mask.shape} must match channel {channel.shape}"
            )

    local_mean = _masked_gaussian(channel, valid_mask, sigma)
    residual = channel - local_mean

    finite = valid_mask & np.isfinite(residual)
    return np.where(finite, residual, 0.0).astype(np.float32)


def multiscale_break_contrast(
    channel: np.ndarray,
    sigmas: tuple[float, ...] = (3.0, 9.0, 21.0),
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Normalized local z-score residuals at multiple scales for break detection.

    Classic spatial structural-break statistic: (value - local_mean) / local_std
    High z-scores indicate discontinuities/edges. Multiple scales capture breaks
    at different spatial frequencies (fine edges vs. broad transitions).

    Args:
        channel: Single geophysical channel (H, W)
        sigmas: Tuple of Gaussian kernel sigmas (larger = coarser scale)
        valid_mask: Optional valid pixel mask (H, W)

    Returns:
        Multi-scale z-scores stacked (H, W, len(sigmas)) as float32, clipped [-5, 5]
    """
    channel = np.asarray(channel, dtype=np.float32)
    if channel.ndim != 2:
        raise ValueError(f"channel must be 2D (H, W), got shape {channel.shape}")

    if not sigmas:
        raise ValueError("at least one sigma is required")

    if valid_mask is None:
        valid_mask = np.ones(channel.shape, dtype=bool)
    else:
        valid_mask = np.asarray(valid_mask, dtype=bool)
        if valid_mask.shape != channel.shape:
            raise ValueError(
                f"valid_mask shape {valid_mask.shape} must match channel {channel.shape}"
            )

    results = []
    for sigma in sigmas:
        local_mean = _masked_gaussian(channel, valid_mask, sigma)
        local_std = _masked_gaussian_std(channel, valid_mask, sigma, local_mean)

        z_score = np.zeros_like(channel, dtype=np.float32)
        finite = valid_mask & np.isfinite(channel)
        denominator = local_std + 1e-6  # Prevent division by zero

        np.divide(
            channel - local_mean,
            denominator,
            out=z_score,
            where=finite & (denominator > 1e-6),
        )

        # Gentle clipping for training stability (preserve rank order)
        z_score = np.clip(z_score, -5.0, 5.0)
        results.append(z_score)

    return np.stack(results, axis=-1).astype(np.float32)


def cross_channel_break_agreement(
    stack: np.ndarray,
    sigma: float = 7.0,
    valid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Multi-channel gradient-based break agreement to suppress single-channel confounders.

    Rivers, survey seams, and linear artifacts often appear in only one modality.
    Faults typically produce structural breaks across multiple geophysical channels.
    This computes:
    1. Mean gradient magnitude across channels (overall break strength)
    2. Fraction of channels showing strong simultaneous break (agreement score)

    Args:
        stack: Multi-channel geophysical stack (H, W, C)
        sigma: Gaussian kernel sigma for local z-score computation
        valid_mask: Optional valid pixel mask (H, W)

    Returns:
        Tuple of (mean_gradient_magnitude, break_agreement_fraction)
        Each (H, W) as float32
    """
    stack = np.asarray(stack, dtype=np.float32)
    if stack.ndim != 3:
        raise ValueError(f"stack must be 3D (H, W, C), got shape {stack.shape}")

    height, width, n_channels = stack.shape

    if valid_mask is None:
        valid_mask = np.ones((height, width), dtype=bool)
    else:
        valid_mask = np.asarray(valid_mask, dtype=bool)
        if valid_mask.shape != (height, width):
            raise ValueError(
                f"valid_mask shape {valid_mask.shape} must match stack HW ({height}, {width})"
            )

    # Compute local z-score residual for each channel
    z_residuals = []
    for channel_idx in range(n_channels):
        channel = stack[..., channel_idx]
        local_mean = _masked_gaussian(channel, valid_mask, sigma)
        local_std = _masked_gaussian_std(channel, valid_mask, sigma, local_mean)

        z_score = np.zeros_like(channel, dtype=np.float32)
        finite = valid_mask & np.isfinite(channel)
        denominator = local_std + 1e-6

        np.divide(
            channel - local_mean,
            denominator,
            out=z_score,
            where=finite & (denominator > 1e-6),
        )
        z_residuals.append(z_score)

    z_stack = np.stack(z_residuals, axis=-1)  # (H, W, C)

    # Compute gradient magnitude per channel using central differences
    gradient_mags = []
    for channel_idx in range(n_channels):
        z_chan = z_stack[..., channel_idx]

        # Sobel-like gradient (central difference approximation)
        # dy: vertical gradient
        dy = np.zeros_like(z_chan)
        dy[1:-1, :] = (z_chan[2:, :] - z_chan[:-2, :]) / 2.0
        dy[0, :] = z_chan[1, :] - z_chan[0, :]
        dy[-1, :] = z_chan[-1, :] - z_chan[-2, :]

        # dx: horizontal gradient
        dx = np.zeros_like(z_chan)
        dx[:, 1:-1] = (z_chan[:, 2:] - z_chan[:, :-2]) / 2.0
        dx[:, 0] = z_chan[:, 1] - z_chan[:, 0]
        dx[:, -1] = z_chan[:, -1] - z_chan[:, -2]

        grad_mag = np.sqrt(dx**2 + dy**2)
        gradient_mags.append(grad_mag)

    grad_stack = np.stack(gradient_mags, axis=-1)  # (H, W, C)

    # Mean gradient magnitude across channels (overall break strength)
    mean_grad = np.mean(grad_stack, axis=-1).astype(np.float32)

    # Break agreement: fraction of channels with strong gradient (>75th percentile)
    threshold = np.percentile(grad_stack[valid_mask], 75.0) if valid_mask.any() else 1.0
    strong_break_mask = grad_stack > threshold  # (H, W, C)
    agreement_fraction = np.mean(strong_break_mask.astype(np.float32), axis=-1)

    # Zero out invalid regions
    mean_grad = np.where(valid_mask, mean_grad, 0.0).astype(np.float32)
    agreement_fraction = np.where(valid_mask, agreement_fraction, 0.0).astype(np.float32)

    return mean_grad, agreement_fraction


def build_spatial_coded_features(
    raw_stack: np.ndarray,
    valid_mask: np.ndarray | None = None,
    sigmas: tuple[float, float] = (5.0, 15.0),
) -> np.ndarray:
    """Build complete Spatial-CODED feature set from raw geophysical stack.

    Outputs compact, high-signal derived channels:
    1. Per-channel local z-score residual at primary scale (sigma[0])
    2. Per-channel multi-scale DoG (Difference of Gaussians) residual
    3. Cross-channel break magnitude (mean gradient across channels)
    4. Cross-channel break agreement score (fraction showing strong break)

    Args:
        raw_stack: Raw geophysical stack (H, W, C)
        valid_mask: Optional valid pixel mask (H, W)
        sigmas: Two-scale tuple (fine, coarse) for DoG and z-score computation

    Returns:
        Derived features (H, W, D) where D = C + C + 2
        All float32, finite (no NaN/Inf)
    """
    raw_stack = np.asarray(raw_stack, dtype=np.float32)
    if raw_stack.ndim != 3:
        raise ValueError(f"raw_stack must be 3D (H, W, C), got shape {raw_stack.shape}")

    height, width, n_channels = raw_stack.shape

    if valid_mask is None:
        valid_mask = np.ones((height, width), dtype=bool)
    else:
        valid_mask = np.asarray(valid_mask, dtype=bool)
        if valid_mask.shape != (height, width):
            raise ValueError(
                f"valid_mask shape {valid_mask.shape} must match stack HW ({height}, {width})"
            )

    if len(sigmas) != 2:
        raise ValueError(f"sigmas must contain exactly 2 values, got {len(sigmas)}")

    sigma_fine, sigma_coarse = sigmas

    derived_channels = []

    # 1. Per-channel local z-score residual at primary (fine) scale
    for channel_idx in range(n_channels):
        channel = raw_stack[..., channel_idx]
        local_mean = _masked_gaussian(channel, valid_mask, sigma_fine)
        local_std = _masked_gaussian_std(channel, valid_mask, sigma_fine, local_mean)

        z_score = np.zeros_like(channel, dtype=np.float32)
        finite = valid_mask & np.isfinite(channel)
        denominator = local_std + 1e-6

        np.divide(
            channel - local_mean,
            denominator,
            out=z_score,
            where=finite & (denominator > 1e-6),
        )
        z_score = np.clip(z_score, -5.0, 5.0)
        derived_channels.append(z_score)

    # 2. Per-channel multi-scale DoG (Difference of Gaussians) residual
    for channel_idx in range(n_channels):
        channel = raw_stack[..., channel_idx]
        fine_bg = _masked_gaussian(channel, valid_mask, sigma_fine)
        coarse_bg = _masked_gaussian(channel, valid_mask, sigma_coarse)
        dog = fine_bg - coarse_bg

        finite = valid_mask & np.isfinite(dog)
        dog = np.where(finite, dog, 0.0).astype(np.float32)
        derived_channels.append(dog)

    # 3 & 4. Cross-channel break magnitude and agreement
    mean_grad, agreement = cross_channel_break_agreement(raw_stack, sigma_fine, valid_mask)
    derived_channels.append(mean_grad)
    derived_channels.append(agreement)

    # Stack and ensure finite
    result = np.stack(derived_channels, axis=-1).astype(np.float32)

    # Safety: replace any remaining NaN/Inf with 0.0
    result = np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)

    return result


# Gaussian MAD consistency constant: 1 / Φ^{-1}(0.75).
_MAD_TO_SIGMA = 1.4826

SPATIAL_CODED_V2_STACKER_CHANNELS: tuple[str, ...] = (
    "chi2_break",
    "chi2_prob",
    "strike_confirmed_break",
    "strike_coherence",
    "dem_only_wash_score",
)

SPATIAL_CODED_V2_CORE_CHANNELS: tuple[str, ...] = SPATIAL_CODED_V2_STACKER_CHANNELS + (
    "structure_coherence",
)


def _as_f32(values: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    """Cast to finite float32 and optionally zero invalid pixels."""
    out = np.nan_to_num(np.asarray(values), nan=0.0, posinf=0.0, neginf=0.0)
    out = out.astype(np.float32, copy=False)
    if valid is not None:
        out = np.where(valid, out, np.float32(0.0)).astype(np.float32, copy=False)
    return out


def _normalize_channel_indices(
    channel_indices: Sequence[int] | None,
    n_channels: int,
) -> tuple[int, ...]:
    """Return unique non-negative channel indexes into an (H, W, C) stack."""
    if n_channels < 1:
        raise ValueError("feature_stack must contain at least one channel")
    if channel_indices is None:
        return tuple(range(n_channels))

    normalized: list[int] = []
    for raw in channel_indices:
        index = int(raw)
        if index < 0:
            index += n_channels
        if index < 0 or index >= n_channels:
            raise ValueError(
                f"channel index {raw} is outside [0, {n_channels}) for C={n_channels}"
            )
        normalized.append(index)
    if not normalized:
        raise ValueError("channel_indices must select at least one channel")
    if len(set(normalized)) != len(normalized):
        raise ValueError("channel_indices must be unique")
    return tuple(normalized)


def robust_local_scale(
    channel: np.ndarray,
    sigma: float,
    valid_mask: np.ndarray | None = None,
    *,
    outlier_sigma: float = 2.0,
    min_rmse_quantile: float = 0.10,
    min_rmse_floor: float | None = None,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Two-pass NaN-safe robust local mean and scale.

    Pass 1 estimates an isotropic Gaussian mean and standard deviation. Pixels
    with ``|x - μ| > outlier_sigma * σ`` are the scarp (or other outlier) and
    are dropped so they cannot set their own background. Pass 2 recomputes the
    local mean on the retained pixels and a MAD-scaled scale

        σ = 1.4826 * smooth(|x - μ|)

    using a masked Gaussian as the fast stand-in for a local median. The scale
    is then floored by ``min_rmse_floor`` or, when that is omitted, by the
    ``min_rmse_quantile`` (default p10) of the valid local scales. The floor is
    the spatial analog of CCDC's minimum RMSE: a quiet basin cannot turn
    numerical dust into an enormous z-score.

    Args:
        channel: Single band (H, W).
        sigma: Gaussian window in pixels. Must be finite and positive.
        valid_mask: Optional valid-pixel mask (H, W).
        outlier_sigma: Pass-1 rejection threshold in standard deviations.
        min_rmse_quantile: Quantile of valid local scales used as the floor
            when ``min_rmse_floor`` is omitted.
        min_rmse_floor: Explicit non-negative floor. Overrides the quantile.

    Returns:
        ``(local_mean, local_scale, rmse_floor, clean_mask)``. Mean and scale
        are float32 and finite. ``clean_mask`` is True on the background pixels
        retained for pass 2.
    """
    channel = np.asarray(channel, dtype=np.float32)
    if channel.ndim != 2:
        raise ValueError(f"channel must be 2D (H, W), got shape {channel.shape}")
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be finite and positive")
    if not np.isfinite(outlier_sigma) or outlier_sigma <= 0:
        raise ValueError("outlier_sigma must be finite and positive")
    if not np.isfinite(min_rmse_quantile) or not 0.0 <= float(min_rmse_quantile) <= 1.0:
        raise ValueError("min_rmse_quantile must be in [0, 1]")
    if min_rmse_floor is not None and (not np.isfinite(min_rmse_floor) or min_rmse_floor < 0):
        raise ValueError("min_rmse_floor must be finite and non-negative")

    if valid_mask is None:
        valid_mask = np.ones(channel.shape, dtype=bool)
    else:
        valid_mask = np.asarray(valid_mask, dtype=bool)
        if valid_mask.shape != channel.shape:
            raise ValueError(
                f"valid_mask shape {valid_mask.shape} must match channel {channel.shape}"
            )

    finite = valid_mask & np.isfinite(channel)
    mu1 = _masked_gaussian(channel, finite, float(sigma))
    sigma1 = _masked_gaussian_std(channel, finite, float(sigma), mu1)

    deviation = np.abs(channel - mu1)
    clean = finite & (deviation <= np.float32(outlier_sigma) * sigma1)
    if finite.any() and not clean.any():
        clean = finite.copy()

    clean_weights = gaussian_filter(clean.astype(np.float32), sigma=float(sigma), mode="nearest")
    mu2 = _masked_gaussian(channel, clean, float(sigma))
    trusted = clean_weights > np.float32(1e-3)
    mu2 = np.where(trusted, mu2, mu1).astype(np.float32, copy=False)

    abs_dev = np.abs(channel - mu2).astype(np.float32, copy=False)
    mad = _masked_gaussian(abs_dev, clean, float(sigma))
    # Where the clean neighborhood is empty, fall back to the pass-1 std.
    mad_fallback = sigma1 / np.float32(_MAD_TO_SIGMA)
    mad = np.where(trusted, mad, mad_fallback).astype(np.float32, copy=False)
    scale = (np.float32(_MAD_TO_SIGMA) * mad).astype(np.float32, copy=False)

    if min_rmse_floor is None:
        usable = scale[finite]
        if usable.size == 0:
            floor = 0.0
        else:
            floor = float(np.quantile(usable.astype(np.float64, copy=False), min_rmse_quantile))
    else:
        floor = float(min_rmse_floor)
    if not np.isfinite(floor) or floor < 0.0:
        floor = 0.0

    scale = np.maximum(scale, np.float32(floor))
    scale = np.where(finite, scale, np.float32(0.0)).astype(np.float32, copy=False)
    mu2 = np.where(finite, mu2, np.float32(0.0)).astype(np.float32, copy=False)
    return mu2, scale, floor, clean & finite


def _structure_tensor_strike(
    channels: Sequence[np.ndarray],
    valid_mask: np.ndarray,
    gradient_sigma: float,
    tensor_sigma: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Strike tangent, normal, and coherence from a mean structure tensor.

    The dominant eigenvector is the across-strike normal (direction of the
    strongest gradient). The tangent ``(ty, tx)`` is that normal rotated by
    +90°, which is the along-strike direction used for flank offsets and for
    COLD-style consecutive confirmation.

    Returns:
        strike_angle: normal angle in radians, shape (H, W)
        tangent_y, tangent_x: unit along-strike components
        normal_y, normal_x: unit across-strike components
        coherence: ``(λ1 - λ2) / (λ1 + λ2 + ε)`` in ``[0, 1]``
    """
    height, width = valid_mask.shape
    jxx = np.zeros((height, width), dtype=np.float64)
    jyy = np.zeros((height, width), dtype=np.float64)
    jxy = np.zeros((height, width), dtype=np.float64)

    for channel in channels:
        smoothed = _masked_gaussian(channel, valid_mask, gradient_sigma)
        gradient_y, gradient_x = np.gradient(smoothed.astype(np.float64, copy=False))
        gradient_x = np.where(valid_mask, gradient_x, 0.0)
        gradient_y = np.where(valid_mask, gradient_y, 0.0)
        jxx += _masked_gaussian(gradient_x * gradient_x, valid_mask, tensor_sigma)
        jyy += _masked_gaussian(gradient_y * gradient_y, valid_mask, tensor_sigma)
        jxy += _masked_gaussian(gradient_x * gradient_y, valid_mask, tensor_sigma)

    count = float(len(channels))
    jxx /= count
    jyy /= count
    jxy /= count

    # θ = ½ atan2(2 Jxy, Jxx - Jyy) is the major-eigenvector (gradient) angle.
    strike_angle = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy)
    trace = jxx + jyy
    determinant = jxx * jyy - jxy * jxy
    discriminant = np.maximum(trace * trace - 4.0 * determinant, 0.0)
    root = np.sqrt(discriminant)
    lambda1 = 0.5 * (trace + root)
    lambda2 = 0.5 * (trace - root)
    coherence = (lambda1 - lambda2) / (lambda1 + lambda2 + 1e-6)
    coherence = np.clip(coherence, 0.0, 1.0)

    normal_x = np.cos(strike_angle)
    normal_y = np.sin(strike_angle)
    tangent_x = -normal_y
    tangent_y = normal_x
    # Undirected line: flip the tangent so the field does not randomly reverse.
    sign = np.where(tangent_y < 0.0, -1.0, 1.0)
    sign = np.where((np.abs(tangent_y) < 1e-8) & (tangent_x < 0.0), -1.0, sign)
    tangent_x = tangent_x * sign
    tangent_y = tangent_y * sign
    normal_x = normal_x * sign
    normal_y = normal_y * sign

    return (
        strike_angle.astype(np.float32),
        tangent_y.astype(np.float32),
        tangent_x.astype(np.float32),
        normal_y.astype(np.float32),
        normal_x.astype(np.float32),
        coherence.astype(np.float32),
    )


def _sample_offsets(
    image: np.ndarray,
    tangent_y: np.ndarray,
    tangent_x: np.ndarray,
    offsets: np.ndarray,
    *,
    order: int = 1,
) -> np.ndarray:
    """Sample ``image`` at ``(y, x) + s * (ty, tx)`` for each offset ``s``.

    Returns an array of shape ``(len(offsets), H, W)``.
    """
    height, width = image.shape
    rows, cols = np.meshgrid(
        np.arange(height, dtype=np.float64),
        np.arange(width, dtype=np.float64),
        indexing="ij",
    )
    source = np.ascontiguousarray(image, dtype=np.float64)
    ty = np.asarray(tangent_y, dtype=np.float64)
    tx = np.asarray(tangent_x, dtype=np.float64)
    samples = np.empty((offsets.size, height, width), dtype=np.float32)
    for index, offset in enumerate(offsets):
        sampled = map_coordinates(
            source,
            [rows + float(offset) * ty, cols + float(offset) * tx],
            order=order,
            mode="nearest",
            prefilter=False,
        )
        samples[index] = sampled
    return samples


def _strike_flank_background(
    channel: np.ndarray,
    valid_mask: np.ndarray,
    normal_y: np.ndarray,
    normal_x: np.ndarray,
    offsets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Mean of the two across-strike flanks, excluding the central strip.

    ``offsets`` are positive pixel distances along the normal. The scarp strip
    ``|s| < offsets[0]`` is never sampled, so a linear break is compared with
    the hanging wall and the footwall rather than with itself.

    Returns:
        ``(background, both_flanks_valid)``. Background is 0 where either flank
        has no valid sample; the caller decides the fallback.
    """
    height, width = channel.shape
    values = np.where(valid_mask & np.isfinite(channel), channel, 0.0).astype(np.float64, copy=False)
    mask = valid_mask.astype(np.float64)
    rows, cols = np.meshgrid(
        np.arange(height, dtype=np.float64),
        np.arange(width, dtype=np.float64),
        indexing="ij",
    )
    normal_y = np.asarray(normal_y, dtype=np.float64)
    normal_x = np.asarray(normal_x, dtype=np.float64)

    acc_pos = np.zeros((height, width), dtype=np.float64)
    acc_neg = np.zeros((height, width), dtype=np.float64)
    weight_pos = np.zeros((height, width), dtype=np.float64)
    weight_neg = np.zeros((height, width), dtype=np.float64)

    for offset in offsets:
        distance = float(offset)
        for sign, acc, weight in (
            (1.0, acc_pos, weight_pos),
            (-1.0, acc_neg, weight_neg),
        ):
            sample_rows = rows + sign * distance * normal_y
            sample_cols = cols + sign * distance * normal_x
            sampled = map_coordinates(
                values,
                [sample_rows, sample_cols],
                order=1,
                mode="nearest",
                prefilter=False,
            )
            sampled_mask = map_coordinates(
                mask,
                [sample_rows, sample_cols],
                order=0,
                mode="nearest",
                prefilter=False,
            )
            keep = sampled_mask > 0.5
            acc += sampled * keep
            weight += keep

    pos = np.divide(acc_pos, weight_pos, out=np.zeros_like(acc_pos), where=weight_pos > 0)
    neg = np.divide(acc_neg, weight_neg, out=np.zeros_like(acc_neg), where=weight_neg > 0)
    both = (weight_pos > 0) & (weight_neg > 0)
    background = np.where(both, 0.5 * (pos + neg), 0.0).astype(np.float32, copy=False)
    return background, both


def normalized_dog(
    channel: np.ndarray,
    scale: np.ndarray,
    sigmas: tuple[float, float] = (5.0, 15.0),
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Difference of Gaussians divided by a robust local scale.

    Dividing by the floored scale puts every residual channel in the same
    dimensionless unit, so a quiet basin and a high-amplitude band can share
    a covariance.
    """
    channel = np.asarray(channel, dtype=np.float32)
    if channel.ndim != 2:
        raise ValueError(f"channel must be 2D (H, W), got shape {channel.shape}")
    if len(sigmas) != 2:
        raise ValueError(f"sigmas must contain exactly 2 values, got {len(sigmas)}")
    sigma_fine = float(sigmas[0])
    sigma_coarse = float(sigmas[1])
    if not np.isfinite(sigma_fine) or not np.isfinite(sigma_coarse):
        raise ValueError("sigmas must be finite")
    if sigma_fine <= 0 or sigma_coarse <= 0:
        raise ValueError("sigmas must be positive")

    scale = np.asarray(scale, dtype=np.float32)
    if scale.shape != channel.shape:
        raise ValueError(f"scale shape {scale.shape} must match channel {channel.shape}")

    if valid_mask is None:
        valid_mask = np.ones(channel.shape, dtype=bool)
    else:
        valid_mask = np.asarray(valid_mask, dtype=bool)
        if valid_mask.shape != channel.shape:
            raise ValueError(
                f"valid_mask shape {valid_mask.shape} must match channel {channel.shape}"
            )

    finite = valid_mask & np.isfinite(channel) & np.isfinite(scale)
    fine = _masked_gaussian(channel, finite, sigma_fine)
    coarse = _masked_gaussian(channel, finite, sigma_coarse)
    denom = np.maximum(scale, np.float32(1e-6))
    dog = (fine - coarse) / denom
    return _as_f32(dog, finite)


def _precision_matrix(
    standardized: np.ndarray,
    sample_mask: np.ndarray,
    shrink: float,
    eps: float,
) -> np.ndarray:
    """Inverse of ``(1 - shrink) Σ + shrink diag(Σ) + eps I``."""
    n_channels = standardized.shape[0]
    eye = np.eye(n_channels, dtype=np.float64)
    count = int(np.count_nonzero(sample_mask))
    if count < 2:
        return eye

    samples = np.asarray(standardized[:, sample_mask], dtype=np.float64)
    samples -= samples.mean(axis=1, keepdims=True)
    covariance = (samples @ samples.T) / float(max(count - 1, 1))
    diagonal = np.diag(np.diag(covariance))
    regularized = (1.0 - shrink) * covariance + shrink * diagonal + eps * eye
    regularized = 0.5 * (regularized + regularized.T)
    try:
        precision = np.linalg.inv(regularized)
    except np.linalg.LinAlgError:
        precision = np.linalg.pinv(regularized)
    return 0.5 * (precision + precision.T)


def mahalanobis_chi2(
    standardized: np.ndarray,
    valid_mask: np.ndarray | None = None,
    sample_mask: np.ndarray | None = None,
    *,
    shrink: float = 0.1,
    eps: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-pixel Mahalanobis χ² break magnitude and χ² CDF.

    ``standardized`` is ``Z`` with shape ``(C, H, W)``. The distance is measured
    from the origin (no break), not from the sample mean:

        d² = Σ_ij Z_i (Σ_reg^{-1})_ij Z_j
        Σ_reg = (1 - shrink) Σ + shrink diag(Σ) + eps I

    ``chi2.cdf(d², df=C)`` is the probability a background pixel would have a
    smaller statistic. Both maps are finite float32 and zero outside
    ``valid_mask``.
    """
    standardized = np.asarray(standardized, dtype=np.float32)
    if standardized.ndim != 3:
        raise ValueError(
            f"standardized residuals must be (C, H, W), got shape {standardized.shape}"
        )
    n_channels, height, width = standardized.shape
    if n_channels < 1:
        raise ValueError("at least one residual channel is required")
    if not np.isfinite(shrink) or not 0.0 <= float(shrink) <= 1.0:
        raise ValueError("shrink must be in [0, 1]")
    if not np.isfinite(eps) or eps < 0:
        raise ValueError("eps must be finite and non-negative")

    if valid_mask is None:
        valid_mask = np.ones((height, width), dtype=bool)
    else:
        valid_mask = np.asarray(valid_mask, dtype=bool)
        if valid_mask.shape != (height, width):
            raise ValueError(
                f"valid_mask shape {valid_mask.shape} must match residuals {(height, width)}"
            )
    if sample_mask is None:
        sample_mask = valid_mask
    else:
        sample_mask = np.asarray(sample_mask, dtype=bool)
        if sample_mask.shape != (height, width):
            raise ValueError(
                f"sample_mask shape {sample_mask.shape} must match residuals {(height, width)}"
            )
        sample_mask = sample_mask & valid_mask

    precision = _precision_matrix(standardized, sample_mask, float(shrink), float(eps))
    residuals = np.where(valid_mask, standardized, np.float32(0.0)).astype(np.float64, copy=False)
    whitened = np.einsum("ij,jhw->ihw", precision, residuals)
    d2 = np.einsum("ihw,ihw->hw", residuals, whitened)
    d2 = np.clip(np.maximum(d2, 0.0), 0.0, 1e6)
    probability = np.clip(chi2_dist.cdf(d2, df=n_channels), 0.0, 1.0)
    return _as_f32(d2, valid_mask), _as_f32(probability, valid_mask)


def dem_potential_disagreement(
    dem_z: np.ndarray,
    potential_z: np.ndarray | None = None,
) -> np.ndarray:
    """DEM break that potential fields do not support.

    Drainage and stream-wash scarps move the elevation surface and leave
    gravity and magnetics nearly unchanged. The score is
    ``max(|Z_dem| - RMS(Z_potential), 0)``. It is large on a DEM-only wash and
    collapses where the potential-field residuals agree with the DEM.
    """
    dem_abs = np.abs(np.asarray(dem_z, dtype=np.float32))
    if potential_z is None or np.asarray(potential_z).size == 0:
        potential_rms = np.zeros_like(dem_abs, dtype=np.float32)
    else:
        potential = np.asarray(potential_z, dtype=np.float32)
        if potential.ndim == 2:
            potential = potential[np.newaxis, ...]
        if potential.ndim != 3 or potential.shape[1:] != dem_abs.shape:
            raise ValueError(
                "potential_z must be (P, H, W) matching dem_z of shape "
                f"{dem_abs.shape}, got {potential.shape}"
            )
        potential_rms = np.sqrt(np.mean(np.square(potential), axis=0)).astype(np.float32)
    return _as_f32(np.maximum(dem_abs - potential_rms, np.float32(0.0)))


def along_strike_confirmation(
    break_map: np.ndarray,
    tangent_y: np.ndarray,
    tangent_x: np.ndarray,
    strike_angle: np.ndarray,
    *,
    k: int = 5,
    threshold: float | None = None,
    valid_mask: np.ndarray | None = None,
    threshold_quantile: float = 0.75,
) -> tuple[np.ndarray, np.ndarray]:
    """k-pixel along-strike confirmation and strike-angle consistency.

    COLD confirms a disturbance only when consecutive observations exceed the
    change threshold and the change direction stays within about 45°. The
    spatial analog samples the χ² break map at

        s ∈ {-k//2, ..., +k//2}

    along the local strike tangent ``(ty, tx)`` with ``map_coordinates``.

    The confirmed break is the along-strike mean times the fraction of those
    samples that exceed ``threshold`` (by default the ``threshold_quantile`` of
    the valid break map). An isolated spike contributes one hot sample out of
    k, so both the mean and the fraction collapse. A continuous fault keeps
    every sample hot.

    Strike coherence is the mean of ``cos(2 Δθ)`` at the off-center samples.
    The center sample is omitted because ``cos(0)`` is identically 1 and would
    pin pure noise at ``1/k``. Orientation is π-periodic: the cosine is 1 for
    a parallel tangent, 0 at 45° (the COLD direction gate), and -1 for a
    perpendicular bend. Salt-and-pepper angles average toward 0; a straight
    fault trace stays near 1.

    Returns:
        ``(strike_confirmed_break, strike_coherence)``, both finite float32.
        Coherence is clipped to ``[-1, 1]``.
    """
    break_map = np.asarray(break_map, dtype=np.float32)
    if break_map.ndim != 2:
        raise ValueError(f"break_map must be 2D (H, W), got shape {break_map.shape}")
    tangent_y = np.asarray(tangent_y, dtype=np.float64)
    tangent_x = np.asarray(tangent_x, dtype=np.float64)
    strike_angle = np.asarray(strike_angle, dtype=np.float64)
    for name, array in (
        ("tangent_y", tangent_y),
        ("tangent_x", tangent_x),
        ("strike_angle", strike_angle),
    ):
        if array.shape != break_map.shape:
            raise ValueError(f"{name} shape {array.shape} must match break_map {break_map.shape}")
    if int(k) < 1:
        raise ValueError("k must be >= 1")
    if not np.isfinite(threshold_quantile) or not 0.0 < float(threshold_quantile) < 1.0:
        raise ValueError("threshold_quantile must be in (0, 1)")

    if valid_mask is None:
        valid_mask = np.ones(break_map.shape, dtype=bool)
    else:
        valid_mask = np.asarray(valid_mask, dtype=bool)
        if valid_mask.shape != break_map.shape:
            raise ValueError(
                f"valid_mask shape {valid_mask.shape} must match break_map {break_map.shape}"
            )

    usable = valid_mask & np.isfinite(break_map) & np.isfinite(strike_angle)
    field = np.where(usable, break_map, np.float32(0.0)).astype(np.float32, copy=False)
    if threshold is None:
        values = field[usable]
        resolved_threshold = float(np.quantile(values, threshold_quantile)) if values.size else 0.0
    else:
        resolved_threshold = float(threshold)
    if not np.isfinite(resolved_threshold):
        resolved_threshold = 0.0

    half = int(k) // 2
    offsets = np.arange(-half, half + 1, dtype=np.float64)
    samples = _sample_offsets(field, tangent_y, tangent_x, offsets, order=1)
    valid_samples = (
        _sample_offsets(usable.astype(np.float32), tangent_y, tangent_x, offsets, order=0) > 0.5
    )
    weights = valid_samples.astype(np.float32)
    weight_sum = np.maximum(weights.sum(axis=0), np.float32(1e-6))
    mean_break = (samples * weights).sum(axis=0) / weight_sum
    fraction = np.count_nonzero((samples > resolved_threshold) & valid_samples, axis=0)
    fraction = fraction.astype(np.float32) / weight_sum

    cos_center = np.cos(2.0 * strike_angle).astype(np.float32, copy=False)
    sin_center = np.sin(2.0 * strike_angle).astype(np.float32, copy=False)
    cos_samples = _sample_offsets(cos_center, tangent_y, tangent_x, offsets, order=1)
    sin_samples = _sample_offsets(sin_center, tangent_y, tangent_x, offsets, order=1)
    alignment = cos_samples * cos_center + sin_samples * sin_center
    # Drop the s=0 sample. It is identically 1 and hides neighbor disagreement.
    off_center = (np.abs(offsets) > 0).astype(np.float32)[:, None, None]
    if float(off_center.sum()) == 0.0:
        coherence = np.ones(break_map.shape, dtype=np.float32)
    else:
        neighbor_weights = weights * off_center
        neighbor_sum = np.maximum(neighbor_weights.sum(axis=0), np.float32(1e-6))
        coherence = (alignment * neighbor_weights).sum(axis=0) / neighbor_sum

    confirmed = np.where(usable, mean_break * fraction, np.float32(0.0))
    coherence = np.where(usable, coherence, np.float32(0.0))
    coherence = np.clip(coherence, -1.0, 1.0)
    return _as_f32(confirmed), _as_f32(coherence)


def spatial_coded_v2_stacker_array(features: Mapping[str, np.ndarray]) -> np.ndarray:
    """Compact stacker subset as finite float32 ``(5, H, W)``.

    Channel order is :data:`SPATIAL_CODED_V2_STACKER_CHANNELS`:

    ``chi2_break``, ``chi2_prob``, ``strike_confirmed_break``,
    ``strike_coherence``, ``dem_only_wash_score``.

    ``predict_meta_stacker`` consumes ``(H, W, F)``. Move the channel axis when
    passing this array in:

        ``np.moveaxis(spatial_coded_v2_stacker_array(features), 0, -1)``
    """
    missing = [name for name in SPATIAL_CODED_V2_STACKER_CHANNELS if name not in features]
    if missing:
        raise KeyError("spatial_coded_v2 features missing stacker channels: " + ", ".join(missing))

    planes = [np.asarray(features[name], dtype=np.float32) for name in SPATIAL_CODED_V2_STACKER_CHANNELS]
    shapes = {plane.shape for plane in planes}
    if len(shapes) != 1:
        raise ValueError(f"stacker channels must share one shape, got {sorted(shapes)}")
    stacked = np.stack(planes, axis=0)
    return np.nan_to_num(stacked, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)


def compute_spatial_coded_v2(
    feature_stack: np.ndarray,
    channel_indices: Sequence[int] | None = None,
    valid_mask: np.ndarray | None = None,
    *,
    sigma: float = 5.0,
    sigmas: tuple[float, float] = (5.0, 15.0),
    outlier_sigma: float = 2.0,
    min_rmse_quantile: float = 0.10,
    min_rmse_floor: float | None = None,
    shrink: float = 0.1,
    cov_eps: float = 1e-3,
    cov_z_max: float | None = 4.0,
    flank_offset: float = 3.0,
    flank_samples: int = 4,
    flank_step: float = 1.0,
    confirm_k: int = 5,
    confirm_quantile: float = 0.75,
    strike_channel: int | None = 0,
    tensor_sigma: float | None = None,
    gradient_sigma: float = 1.0,
    dem_index: int = 0,
    potential_indices: Sequence[int] | None = None,
    data_format: str = "HWC",
    as_array: bool = False,
) -> dict[str, Any] | np.ndarray:
    """Spatial-CODED v2 break features for a geophysical stack.

    Input ``feature_stack`` is ``(H, W, C)`` when ``data_format='HWC'`` (the
    layout used by the rest of this package) or ``(C, H, W)`` when
    ``data_format='CHW'``. ``channel_indices``, ``dem_index``,
    ``potential_indices``, and ``strike_channel`` all index that channel axis.
    ``strike_channel=None`` estimates strike from the mean structure tensor of
    the selected channels. The primary elevation / DEM channel is the default
    strike source and the DEM side of the wash score.

    The standardized residual at each selected channel is the coherence-blended
    strike-flank residual divided by the two-pass robust scale. Flat,
    low-coherence neighborhoods fall back to the isotropic robust mean so a
    noisy normal does not invent a break. Those residuals form ``Z`` of shape
    ``(C, H, W)``. The break magnitude is their regularized Mahalanobis χ²
    distance, and COLD-style confirmation is evaluated along strike.

    Covariance is estimated on valid pixels that survive the two-pass
    background mask and ``|Z| <= cov_z_max``. That keeps the scarp from
    inflating Σ, which is the same self-contamination CCDC avoids by measuring
    RMSE on the stable observations. If too few background pixels remain, the
    sample falls back to every valid pixel.

    Args:
        feature_stack: Geophysical cube.
        channel_indices: Channels that enter the joint residual. ``None`` uses
            every channel.
        valid_mask: Optional ``(H, W)`` mask. Non-finite samples are dropped
            even if the mask marks them valid.
        as_array: When True, return the core stack ``(C_out, H, W)`` instead of
            the named dict. Channel order is
            :data:`SPATIAL_CODED_V2_CORE_CHANNELS`.

    Returns:
        A dict of finite float32 arrays, or the core stack when ``as_array``
        is True. Named maps are zero on invalid pixels and contain no NaN or
        Inf. Per-channel products ``dog_norm``, ``robust_z``, ``robust_scale``,
        and ``aniso_residual`` have shape ``(C_selected, H, W)``.

        ``result['stack']`` is ``(C_out, H, W)`` in
        :data:`SPATIAL_CODED_V2_CORE_CHANNELS` order. The five-channel subset
        for an existing meta-stacker is
        :func:`spatial_coded_v2_stacker_array`.
    """
    layout = str(data_format).upper()
    cube = np.asarray(feature_stack, dtype=np.float32)
    if cube.ndim != 3:
        raise ValueError(f"feature_stack must be 3D, got shape {cube.shape}")
    if layout == "CHW":
        cube = np.moveaxis(cube, 0, -1)
    elif layout != "HWC":
        raise ValueError("data_format must be 'HWC' or 'CHW'")

    height, width, n_channels = cube.shape
    selected = _normalize_channel_indices(channel_indices, n_channels)
    dem_indexes = _normalize_channel_indices((dem_index,), n_channels)
    dem_index_resolved = dem_indexes[0]
    if dem_index_resolved not in selected:
        raise ValueError("dem_index must be one of channel_indices")

    if potential_indices is None:
        potential = tuple(index for index in selected if index != dem_index_resolved)
    else:
        potential = _normalize_channel_indices(potential_indices, n_channels)
        if dem_index_resolved in potential:
            raise ValueError("potential_indices must not include dem_index")
        missing_potential = [index for index in potential if index not in selected]
        if missing_potential:
            raise ValueError("potential_indices must be a subset of channel_indices")

    if strike_channel is None:
        strike_indexes = selected
    else:
        strike_indexes = _normalize_channel_indices((strike_channel,), n_channels)
        if strike_indexes[0] not in selected:
            raise ValueError("strike_channel must be one of channel_indices or None")

    if len(sigmas) != 2:
        raise ValueError(f"sigmas must contain exactly 2 values, got {len(sigmas)}")
    if int(flank_samples) < 1:
        raise ValueError("flank_samples must be >= 1")
    if not np.isfinite(flank_offset) or flank_offset <= 0:
        raise ValueError("flank_offset must be finite and positive")
    if not np.isfinite(flank_step) or flank_step <= 0:
        raise ValueError("flank_step must be finite and positive")
    if not np.isfinite(gradient_sigma) or gradient_sigma <= 0:
        raise ValueError("gradient_sigma must be finite and positive")
    if tensor_sigma is None:
        tensor_sigma = float(sigma)
    if not np.isfinite(tensor_sigma) or tensor_sigma <= 0:
        raise ValueError("tensor_sigma must be finite and positive")
    if cov_z_max is not None and (not np.isfinite(cov_z_max) or cov_z_max <= 0):
        raise ValueError("cov_z_max must be finite and positive, or None")

    if valid_mask is None:
        valid_mask = np.ones((height, width), dtype=bool)
    else:
        valid_mask = np.asarray(valid_mask, dtype=bool)
        if valid_mask.shape != (height, width):
            raise ValueError(
                f"valid_mask shape {valid_mask.shape} must match stack HW ({height}, {width})"
            )

    selected_cube = np.stack([cube[..., index] for index in selected], axis=-1)
    joint_ok = valid_mask & np.all(np.isfinite(selected_cube), axis=-1)

    strike_angle, tangent_y, tangent_x, normal_y, normal_x, coherence = _structure_tensor_strike(
        [cube[..., index] for index in strike_indexes],
        joint_ok,
        float(gradient_sigma),
        float(tensor_sigma),
    )
    coherence = _as_f32(coherence, joint_ok)

    flank_offsets = float(flank_offset) + np.arange(int(flank_samples), dtype=np.float64) * float(
        flank_step
    )

    robust_z = np.zeros((len(selected), height, width), dtype=np.float32)
    robust_scale = np.zeros_like(robust_z)
    aniso_residual = np.zeros_like(robust_z)
    dog_norm = np.zeros_like(robust_z)
    clean_masks = np.zeros((len(selected), height, width), dtype=bool)
    floors = np.zeros(len(selected), dtype=np.float32)

    for position, _source_index in enumerate(selected):
        channel = selected_cube[..., position]
        local_mean, scale, floor, clean = robust_local_scale(
            channel,
            sigma,
            joint_ok,
            outlier_sigma=outlier_sigma,
            min_rmse_quantile=min_rmse_quantile,
            min_rmse_floor=min_rmse_floor,
        )
        flank_background, both_flanks = _strike_flank_background(
            channel,
            joint_ok,
            normal_y,
            normal_x,
            flank_offsets,
        )
        pure_background = np.where(both_flanks, flank_background, local_mean)
        # Low structure coherence → the normal is noise, so use the isotropic
        # robust mean. High coherence → trust the hanging-wall / footwall pair.
        background = coherence * pure_background + (np.float32(1.0) - coherence) * local_mean
        residual = channel - background
        pure_residual = channel - pure_background
        standardized = residual / np.maximum(scale, np.float32(1e-6))

        robust_z[position] = _as_f32(standardized, joint_ok)
        robust_scale[position] = _as_f32(scale, joint_ok)
        aniso_residual[position] = _as_f32(pure_residual, joint_ok)
        dog_norm[position] = normalized_dog(channel, scale, sigmas, joint_ok)
        clean_masks[position] = clean
        floors[position] = np.float32(floor)

    background_sample = joint_ok & np.all(clean_masks, axis=0)
    if cov_z_max is not None:
        background_sample = background_sample & (np.max(np.abs(robust_z), axis=0) <= float(cov_z_max))
    min_background = max(32, len(selected) + 2)
    if int(np.count_nonzero(background_sample)) < min_background:
        background_sample = joint_ok

    chi2_break, chi2_prob = mahalanobis_chi2(
        robust_z,
        joint_ok,
        background_sample,
        shrink=shrink,
        eps=cov_eps,
    )

    dem_position = selected.index(dem_index_resolved)
    potential_positions = [selected.index(index) for index in potential]
    potential_z = robust_z[potential_positions] if potential_positions else None
    wash_score = dem_potential_disagreement(robust_z[dem_position], potential_z)
    wash_score = _as_f32(wash_score, joint_ok)

    confirmed, strike_coherence = along_strike_confirmation(
        chi2_break,
        tangent_y,
        tangent_x,
        strike_angle,
        k=int(confirm_k),
        valid_mask=joint_ok,
        threshold_quantile=float(confirm_quantile),
    )

    channels = {
        "chi2_break": chi2_break,
        "chi2_prob": chi2_prob,
        "strike_confirmed_break": confirmed,
        "strike_coherence": strike_coherence,
        "dem_only_wash_score": wash_score,
        "structure_coherence": coherence,
    }
    stack = np.stack([channels[name] for name in SPATIAL_CODED_V2_CORE_CHANNELS], axis=0)
    stack = np.nan_to_num(stack, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
    if as_array:
        return stack

    return {
        **channels,
        "stack": stack,
        "dog_norm": dog_norm,
        "robust_z": robust_z,
        "robust_scale": robust_scale,
        "aniso_residual": aniso_residual,
        "strike_tangent_y": _as_f32(tangent_y, joint_ok),
        "strike_tangent_x": _as_f32(tangent_x, joint_ok),
        "meta": {
            "channel_names": SPATIAL_CODED_V2_CORE_CHANNELS,
            "stacker_channels": SPATIAL_CODED_V2_STACKER_CHANNELS,
            "selected_channels": selected,
            "dem_index": dem_index_resolved,
            "potential_indices": potential,
            "rmse_floors": floors,
            "chi2_df": len(selected),
            "confirm_k": int(confirm_k),
            "shrink": float(shrink),
            "outlier_sigma": float(outlier_sigma),
        },
    }
