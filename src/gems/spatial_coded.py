"""Spatial-CODED: Local-Background Residual & Multi-Scale Break-Contrast Features.

Adapts Eric Bullock's CODED (forest degradation via Landsat) to geothermal fault
detection: faults appear as sharp linear discontinuities/structural breaks across
gravity, magnetics, elevation, and thermal layers—not high raw values.

Key principles:
- Subtract local background state to expose breaks vs. smooth gradients
- Compute normalized contrast (local z-scores) to highlight discontinuities
- Multi-scale analysis captures breaks at different spatial frequencies
- Cross-channel agreement suppresses single-channel confounders (rivers, survey seams)
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter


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
