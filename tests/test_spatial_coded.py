"""Tests for Spatial-CODED local-background residual & multi-scale break-contrast features."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter
from scipy.stats import chi2

from gems.spatial_coded import (
    SPATIAL_CODED_V2_CORE_CHANNELS,
    SPATIAL_CODED_V2_STACKER_CHANNELS,
    along_strike_confirmation,
    build_spatial_coded_features,
    compute_spatial_coded_v2,
    cross_channel_break_agreement,
    local_background_residual,
    multiscale_break_contrast,
    robust_local_scale,
    spatial_coded_v2_stacker_array,
)


def test_local_background_residual_shape_dtype():
    """Local background residual preserves shape and returns float32."""
    channel = np.random.randn(64, 64).astype(np.float32)
    residual = local_background_residual(channel, sigma=5.0)

    assert residual.shape == channel.shape
    assert residual.dtype == np.float32
    assert np.isfinite(residual).all()


def test_local_background_residual_validates_input():
    """Local background residual rejects invalid inputs."""
    # 3D input (should be 2D)
    with pytest.raises(ValueError, match="must be 2D"):
        local_background_residual(np.zeros((10, 10, 3)), sigma=5.0)

    # Mismatched valid_mask shape
    with pytest.raises(ValueError, match="must match channel"):
        local_background_residual(
            np.zeros((10, 10)), sigma=5.0, valid_mask=np.ones((5, 5), dtype=bool)
        )


def test_local_background_residual_nan_safety():
    """NaN/nodata never leaks into output via normalized convolution."""
    channel = np.ones((32, 32), dtype=np.float32)
    channel[10:12, 10:12] = np.nan  # NaN block

    valid_mask = np.isfinite(channel)
    residual = local_background_residual(channel, sigma=3.0, valid_mask=valid_mask)

    # No NaN in output
    assert np.isfinite(residual).all()

    # NaN region should be zero (no valid neighborhood)
    assert residual[10:12, 10:12] == pytest.approx(0.0)


def test_local_background_residual_constant_background():
    """Constant background yields near-zero residual everywhere."""
    channel = np.full((64, 64), 42.0, dtype=np.float32)
    residual = local_background_residual(channel, sigma=5.0)

    # Constant field: residual = value - local_mean = 42 - 42 = 0
    assert np.abs(residual).max() < 1e-5


def test_local_background_residual_step_edge_detection():
    """Step edge produces high residual at discontinuity, near-zero on flat regions."""
    channel = np.zeros((64, 64), dtype=np.float32)
    channel[:, 32:] = 10.0  # Vertical step edge at column 32

    residual = local_background_residual(channel, sigma=3.0)

    # Edge region (columns 30-34) should have high absolute residual
    edge_residual = np.abs(residual[:, 30:35])
    assert edge_residual.max() > 2.0

    # Flat regions far from edge should have near-zero residual
    left_residual = np.abs(residual[:, 5:15])
    right_residual = np.abs(residual[:, 50:60])
    assert left_residual.max() < 1.0
    assert right_residual.max() < 1.0


def test_multiscale_break_contrast_shape_dtype():
    """Multi-scale break contrast stacks z-scores correctly."""
    channel = np.random.randn(64, 64).astype(np.float32)
    sigmas = (3.0, 9.0, 21.0)

    z_scores = multiscale_break_contrast(channel, sigmas=sigmas)

    assert z_scores.shape == (64, 64, len(sigmas))
    assert z_scores.dtype == np.float32
    assert np.isfinite(z_scores).all()


def test_multiscale_break_contrast_validates_input():
    """Multi-scale break contrast rejects invalid inputs."""
    # 3D input (should be 2D)
    with pytest.raises(ValueError, match="must be 2D"):
        multiscale_break_contrast(np.zeros((10, 10, 3)))

    # Empty sigmas
    with pytest.raises(ValueError, match="at least one sigma"):
        multiscale_break_contrast(np.zeros((10, 10)), sigmas=())

    # Mismatched valid_mask shape
    with pytest.raises(ValueError, match="must match channel"):
        multiscale_break_contrast(np.zeros((10, 10)), valid_mask=np.ones((5, 5), dtype=bool))


def test_multiscale_break_contrast_clipping():
    """Z-scores are clipped to [-5, 5] for training stability."""
    channel = np.random.randn(64, 64).astype(np.float32) * 100  # Extreme values
    z_scores = multiscale_break_contrast(channel, sigmas=(5.0,))

    assert z_scores.min() >= -5.0
    assert z_scores.max() <= 5.0


def test_multiscale_break_contrast_step_edge():
    """Step edge produces high z-scores at discontinuity vs. smooth ramp."""
    # Step edge: sharp discontinuity
    step = np.zeros((64, 64), dtype=np.float32)
    step[:, 32:] = 10.0

    # Smooth ramp: gradual gradient (no discontinuity)
    ramp = np.linspace(0, 10, 64, dtype=np.float32)[np.newaxis, :].repeat(64, axis=0)

    z_step = multiscale_break_contrast(step, sigmas=(5.0,))[..., 0]
    z_ramp = multiscale_break_contrast(ramp, sigmas=(5.0,))[..., 0]

    # Step edge region (columns 30-34) has higher z-scores than ramp
    step_edge_max = np.abs(z_step[:, 30:35]).max()
    ramp_center_max = np.abs(z_ramp[:, 30:35]).max()

    assert step_edge_max > 2.0 * ramp_center_max


def test_multiscale_break_contrast_nan_safety():
    """NaN regions produce zero z-scores (no valid neighborhood)."""
    channel = np.random.randn(64, 64).astype(np.float32)
    channel[20:30, 20:30] = np.nan

    valid_mask = np.isfinite(channel)
    z_scores = multiscale_break_contrast(channel, sigmas=(5.0,), valid_mask=valid_mask)

    # NaN block should be zero
    assert z_scores[20:30, 20:30, 0] == pytest.approx(0.0)
    assert np.isfinite(z_scores).all()


def test_cross_channel_break_agreement_shape_dtype():
    """Cross-channel break agreement returns two maps with correct shape."""
    stack = np.random.randn(64, 64, 5).astype(np.float32)
    mean_grad, agreement = cross_channel_break_agreement(stack, sigma=7.0)

    assert mean_grad.shape == (64, 64)
    assert agreement.shape == (64, 64)
    assert mean_grad.dtype == np.float32
    assert agreement.dtype == np.float32
    assert np.isfinite(mean_grad).all()
    assert np.isfinite(agreement).all()


def test_cross_channel_break_agreement_validates_input():
    """Cross-channel break agreement rejects invalid inputs."""
    # 2D input (should be 3D)
    with pytest.raises(ValueError, match="must be 3D"):
        cross_channel_break_agreement(np.zeros((10, 10)))

    # Mismatched valid_mask shape
    with pytest.raises(ValueError, match="must match stack HW"):
        cross_channel_break_agreement(np.zeros((10, 10, 3)), valid_mask=np.ones((5, 5), dtype=bool))


def test_cross_channel_break_agreement_range():
    """Break agreement fraction is in [0, 1]."""
    stack = np.random.randn(64, 64, 5).astype(np.float32)
    _, agreement = cross_channel_break_agreement(stack, sigma=7.0)

    assert agreement.min() >= 0.0
    assert agreement.max() <= 1.0


def test_cross_channel_break_agreement_multi_vs_single_channel_fault():
    """Multi-channel fault has higher agreement than single-channel confounder."""
    stack = np.zeros((64, 64, 4), dtype=np.float32)

    # Multi-channel fault: step edge in ALL channels
    for c in range(4):
        stack[:, 32:, c] = 10.0 * (c + 1)  # Different magnitudes but all present

    # Single-channel confounder: step edge in ONLY channel 0
    stack_single = np.zeros((64, 64, 4), dtype=np.float32)
    stack_single[:, 32:, 0] = 10.0

    _, agreement_multi = cross_channel_break_agreement(stack, sigma=5.0)
    _, agreement_single = cross_channel_break_agreement(stack_single, sigma=5.0)

    # Multi-channel fault: edge region (columns 30-34) has high agreement
    multi_edge_agreement = agreement_multi[:, 30:35].mean()

    # Single-channel confounder: edge region has lower agreement (only 1/4 channels)
    single_edge_agreement = agreement_single[:, 30:35].mean()

    # Multi-channel should have significantly higher agreement
    assert multi_edge_agreement > 1.5 * single_edge_agreement
    assert multi_edge_agreement > 0.5  # Most channels show break


def test_cross_channel_break_agreement_smooth_background():
    """Smooth background has low gradient magnitude and low agreement."""
    # Smooth gradients (no discontinuities)
    stack = np.zeros((64, 64, 3), dtype=np.float32)
    for c in range(3):
        stack[..., c] = np.linspace(0, 10, 64)[np.newaxis, :].repeat(64, axis=0)

    mean_grad, agreement = cross_channel_break_agreement(stack, sigma=5.0)

    # Smooth ramps: low gradient magnitudes
    assert mean_grad.mean() < 0.5

    # Agreement should be relatively uniform (no concentrated breaks)
    # Note: Uniform gradients across channels produce uniform agreement patterns
    assert agreement.std() < 0.5


def test_build_spatial_coded_features_shape_dtype():
    """Build spatial-coded features produces correct output shape and dtype."""
    raw_stack = np.random.randn(64, 64, 8).astype(np.float32)
    derived = build_spatial_coded_features(raw_stack, sigmas=(5.0, 15.0))

    # Output: C z-scores + C DoG + 1 mean_grad + 1 agreement = 2*C + 2
    expected_channels = 2 * 8 + 2
    assert derived.shape == (64, 64, expected_channels)
    assert derived.dtype == np.float32
    assert np.isfinite(derived).all()


def test_build_spatial_coded_features_validates_input():
    """Build spatial-coded features rejects invalid inputs."""
    # 2D input (should be 3D)
    with pytest.raises(ValueError, match="must be 3D"):
        build_spatial_coded_features(np.zeros((10, 10)))

    # Wrong number of sigmas
    with pytest.raises(ValueError, match="must contain exactly 2 values"):
        build_spatial_coded_features(np.zeros((10, 10, 3)), sigmas=(5.0,))

    # Mismatched valid_mask shape
    with pytest.raises(ValueError, match="must match stack HW"):
        build_spatial_coded_features(np.zeros((10, 10, 3)), valid_mask=np.ones((5, 5), dtype=bool))


def test_build_spatial_coded_features_finite_output():
    """Spatial-coded features never produce NaN/Inf, even with NaN input."""
    raw_stack = np.random.randn(64, 64, 4).astype(np.float32)
    raw_stack[20:30, 20:30, 0] = np.nan  # NaN block in first channel
    raw_stack[40:50, 40:50, 2] = np.inf  # Inf block in third channel

    valid_mask = np.all(np.isfinite(raw_stack), axis=-1)
    derived = build_spatial_coded_features(raw_stack, valid_mask=valid_mask, sigmas=(5.0, 15.0))

    # All output must be finite
    assert np.isfinite(derived).all()

    # Invalid regions should be zero
    assert derived[20:30, 20:30, :].max() == pytest.approx(0.0)
    assert derived[40:50, 40:50, :].max() == pytest.approx(0.0)


def test_build_spatial_coded_features_step_edge_sensitivity():
    """Spatial-coded features produce high signal at step edges vs. flat regions."""
    raw_stack = np.zeros((64, 64, 3), dtype=np.float32)

    # Multi-channel step edge at column 32
    for c in range(3):
        raw_stack[:, 32:, c] = 10.0 * (c + 1)

    derived = build_spatial_coded_features(raw_stack, sigmas=(5.0, 15.0))

    # Edge region (columns 30-34) should have high derived signal
    edge_signal = np.abs(derived[:, 30:35, :]).mean()

    # Flat region (columns 5-15) should have low derived signal
    flat_signal = np.abs(derived[:, 5:15, :]).mean()

    # Edge signal should be meaningfully higher than flat background
    # (DoG and agreement channels dilute the z-score edge response)
    assert edge_signal > 2.0 * flat_signal


def test_build_spatial_coded_features_cross_channel_components():
    """Cross-channel agreement and gradient magnitude are last two channels."""
    raw_stack = np.random.randn(32, 32, 3).astype(np.float32)
    derived = build_spatial_coded_features(raw_stack, sigmas=(5.0, 15.0))

    # Last two channels: mean_grad and agreement
    mean_grad = derived[..., -2]
    agreement = derived[..., -1]

    # Mean gradient should be non-negative
    assert mean_grad.min() >= 0.0

    # Agreement should be in [0, 1]
    assert agreement.min() >= 0.0
    assert agreement.max() <= 1.0


def test_build_spatial_coded_features_with_all_valid():
    """Spatial-coded features work correctly when entire mask is valid."""
    raw_stack = np.random.randn(32, 32, 4).astype(np.float32)
    valid_mask = np.ones((32, 32), dtype=bool)

    derived = build_spatial_coded_features(raw_stack, valid_mask=valid_mask, sigmas=(3.0, 9.0))

    assert derived.shape == (32, 32, 2 * 4 + 2)
    assert np.isfinite(derived).all()


def test_build_spatial_coded_features_with_partial_valid():
    """Spatial-coded features handle partial valid masks correctly."""
    raw_stack = np.random.randn(32, 32, 4).astype(np.float32)
    valid_mask = np.ones((32, 32), dtype=bool)
    valid_mask[:10, :10] = False  # Invalid corner

    derived = build_spatial_coded_features(raw_stack, valid_mask=valid_mask, sigmas=(3.0, 9.0))

    # Invalid corner should be zero
    assert derived[:10, :10, :].max() == pytest.approx(0.0)

    # Valid region should have non-zero signal
    assert np.abs(derived[20:30, 20:30, :]).mean() > 0.0


def test_build_spatial_coded_features_regression_no_toggle():
    """Building spatial-coded features does not modify input arrays."""
    raw_stack = np.random.randn(32, 32, 3).astype(np.float32)
    raw_stack_copy = raw_stack.copy()

    build_spatial_coded_features(raw_stack, sigmas=(5.0, 15.0))

    # Input should be unchanged
    assert np.allclose(raw_stack, raw_stack_copy)


def _naive_isotropic_z(channel: np.ndarray, sigma: float) -> np.ndarray:
    """Single-pass Gaussian z-score. The scarp stays inside μ and σ."""
    local_mean = gaussian_filter(channel, sigma=sigma, mode="nearest")
    variance = gaussian_filter((channel - local_mean) ** 2, sigma=sigma, mode="nearest")
    local_std = np.sqrt(np.maximum(variance, 0.0))
    return (channel - local_mean) / (local_std + 1e-6)


def _mean_abs_snr(values: np.ndarray, signal: np.ndarray, background: np.ndarray) -> float:
    signal_level = float(np.mean(np.abs(values[signal])))
    background_level = float(np.mean(np.abs(values[background])))
    return signal_level / (background_level + 1e-6)


def test_robust_local_scale_two_pass_beats_naive_scarp_snr():
    """Two-pass robust scale raises scarp SNR over a single-pass isotropic z-score.

    Pass 1 masks pixels with |x - μ| > 2σ, so the scarp cannot inflate the
    pass-2 MAD scale that normalizes it. A naive Gaussian std includes the
    scarp and shrinks its own z-score.
    """
    rng = np.random.default_rng(7)
    channel = rng.normal(0.0, 0.5, size=(128, 128)).astype(np.float32)
    channel[:, 64] += 12.0
    sigma = 4.0

    local_mean, scale, _floor, clean = robust_local_scale(channel, sigma=sigma)
    robust_z = (channel - local_mean) / (scale + 1e-6)
    naive_z = _naive_isotropic_z(channel, sigma)

    signal = np.zeros(channel.shape, dtype=bool)
    signal[16:112, 64] = True
    background = np.zeros(channel.shape, dtype=bool)
    background[16:112, 10:30] = True

    robust_snr = _mean_abs_snr(robust_z, signal, background)
    naive_snr = _mean_abs_snr(naive_z, signal, background)
    assert robust_snr > 3.0 * naive_snr, f"robust SNR {robust_snr:.2f} vs naive {naive_snr:.2f}"
    # The scarp itself is rejected; the quiet background is retained.
    assert float(clean[signal].mean()) < 0.1
    assert float(clean[background].mean()) > 0.85


def test_robust_local_scale_floor_stops_quiet_basin_explosion():
    """A p10 RMSE floor keeps a tiny quiet-basin bump from becoming a huge z-score."""
    rng = np.random.default_rng(1)
    image = rng.normal(0.0, 1.0, size=(160, 160)).astype(np.float32)
    image[20:50, 20:50] = rng.normal(0.0, 1e-5, size=(30, 30)).astype(np.float32)
    image[35, 35] += 5e-3

    local_mean, scale, floor, clean = robust_local_scale(image, sigma=1.2)
    unfloored_mean, unfloored_scale, unfloored_floor, _ = robust_local_scale(
        image, sigma=1.2, min_rmse_floor=0.0
    )

    floored_z = abs(float(image[35, 35] - local_mean[35, 35])) / float(scale[35, 35])
    raw_scale = max(float(unfloored_scale[35, 35]), 1e-12)
    unfloored_z = abs(float(image[35, 35] - unfloored_mean[35, 35])) / raw_scale

    assert floor > 0.4
    assert unfloored_floor == pytest.approx(0.0, abs=1e-8)
    assert not bool(clean[35, 35])
    assert float(scale[35, 35]) == pytest.approx(floor, rel=1e-5)
    assert floored_z < 0.1
    assert unfloored_z > 100.0


def test_robust_local_scale_constant_field_and_nan_block():
    """A constant field has zero scale, and NaNs stay out of the clean mask."""
    constant = np.full((32, 32), 3.0, dtype=np.float32)
    local_mean, scale, floor, clean = robust_local_scale(constant, sigma=2.0)
    assert np.allclose(local_mean, 3.0, atol=1e-5)
    assert float(scale.max()) < 1e-5
    assert floor == pytest.approx(0.0, abs=1e-6)
    assert clean.all()

    broken = np.ones((24, 24), dtype=np.float32)
    broken[8:12, 8:12] = np.nan
    mask = np.isfinite(broken)
    local_mean, scale, _floor, clean = robust_local_scale(broken, sigma=2.0, valid_mask=mask)
    assert np.isfinite(local_mean).all()
    assert np.isfinite(scale).all()
    assert not clean[8:12, 8:12].any()
    assert local_mean[8:12, 8:12] == pytest.approx(0.0)


def test_strike_flank_residual_ignores_wide_scarp():
    """Flank background keeps the full throw of a plateau that contaminates an isotropic mean."""
    rng = np.random.default_rng(2)
    image = rng.normal(0.0, 0.05, size=(96, 96)).astype(np.float32)
    image[:, 44:51] += 10.0

    derived = compute_spatial_coded_v2(
        image[..., None],
        sigma=3.0,
        sigmas=(2.0, 6.0),
        flank_offset=5.0,
        flank_samples=3,
        tensor_sigma=2.0,
        gradient_sigma=1.0,
    )
    isotropic_mean = gaussian_filter(image, sigma=3.0, mode="nearest")
    aniso = derived["aniso_residual"][0, 30:66, 47]
    isotropic = image[30:66, 47] - isotropic_mean[30:66, 47]

    assert float(aniso.mean()) > 8.0
    assert float(isotropic.mean()) < 5.0
    assert float(aniso.mean()) > 2.0 * float(isotropic.mean())
    assert float(np.abs(derived["strike_tangent_y"][30:66, 44:51]).mean()) > 0.95
    assert float(np.abs(derived["strike_tangent_x"][30:66, 44:51]).mean()) < 0.05


def test_v2_joint_scarp_chi2_exceeds_dem_only_wash():
    """A DEM+gravity+magnetics scarp outscores a DEM-only wash on χ².

    The wash score does the opposite: it stays high where the potential-field
    residual is near zero and collapses where gravity and magnetics agree.
    """
    rng = np.random.default_rng(4)
    stack = rng.normal(0.0, 0.3, size=(128, 128, 3)).astype(np.float32)
    stack[:, 80:82, :] += 8.0  # vertical joint scarp in DEM, gravity, magnetics
    stack[30:32, :, 0] += 8.0  # horizontal DEM-only drainage wash

    derived = compute_spatial_coded_v2(
        stack,
        sigma=4.0,
        sigmas=(3.0, 9.0),
        flank_offset=3.0,
        flank_samples=3,
        tensor_sigma=3.0,
        gradient_sigma=1.0,
        confirm_k=5,
    )

    joint_chi2 = float(derived["chi2_break"][70:110, 80:82].mean())
    wash_chi2 = float(derived["chi2_break"][30:32, 15:55].mean())
    background_chi2 = float(derived["chi2_break"][50:60, 10:25].mean())
    joint_wash = float(derived["dem_only_wash_score"][70:110, 80:82].mean())
    wash_only = float(derived["dem_only_wash_score"][30:32, 15:55].mean())

    assert joint_chi2 > 2.0 * wash_chi2, f"joint {joint_chi2:.1f} vs wash {wash_chi2:.1f}"
    assert joint_chi2 > 20.0 * background_chi2
    assert wash_only > 4.0 * joint_wash, f"wash score {wash_only:.2f} vs joint {joint_wash:.2f}"
    assert float(np.abs(derived["robust_z"][1, 30:32, 15:55]).mean()) < 1.0
    assert float(np.abs(derived["robust_z"][1, 70:110, 80:82]).mean()) > 5.0
    assert float(derived["chi2_prob"][70:110, 80:82].mean()) > 0.99
    assert float(np.abs(derived["strike_tangent_y"][70:110, 80:82]).mean()) > 0.95
    assert float(np.abs(derived["strike_tangent_x"][30:32, 15:55]).mean()) > 0.95

    on_fault = float(derived["strike_confirmed_break"][70:110, 80:82].mean())
    off_fault = float(derived["strike_confirmed_break"][70:110, 60:68].mean())
    assert on_fault > 20.0 * max(off_fault, 1e-6)


def test_along_strike_confirmation_suppresses_spikes():
    """k=5 along-strike confirmation kills a 1-px spike and keeps a straight fault."""
    rng = np.random.default_rng(5)
    break_map = np.zeros((96, 96), dtype=np.float32)
    break_map[:, 40] = 10.0
    break_map[20, 10] = 10.0
    tangent_y = np.ones((96, 96), dtype=np.float64)
    tangent_x = np.zeros((96, 96), dtype=np.float64)
    strike_angle = rng.uniform(-np.pi / 2, np.pi / 2, size=(96, 96))
    strike_angle[:, 40] = 0.3

    confirmed, coherence = along_strike_confirmation(
        break_map,
        tangent_y,
        tangent_x,
        strike_angle,
        k=5,
    )

    line = float(confirmed[:, 40].mean())
    spike = float(confirmed[20, 10])
    assert line == pytest.approx(10.0, abs=1e-4)
    assert spike < 1.0
    assert line > 10.0 * spike
    assert float(coherence[:, 40].mean()) > 0.95
    assert abs(float(coherence[:, 5:15].mean())) < 0.2
    assert np.isfinite(confirmed).all()
    assert np.isfinite(coherence).all()


def test_normalized_dog_is_amplitude_invariant():
    """DoG / robust scale is dimensionless: scaling the field does not change it."""
    rng = np.random.default_rng(3)
    field = np.zeros((96, 96), dtype=np.float32)
    field[:, 48:] = 1.0
    field += rng.normal(0.0, 0.05, size=field.shape).astype(np.float32)
    kwargs = {
        "sigma": 3.0,
        "sigmas": (2.0, 6.0),
        "flank_offset": 2.0,
        "flank_samples": 2,
    }
    low = compute_spatial_coded_v2(field[..., None], **kwargs)
    high = compute_spatial_coded_v2((field * 40.0)[..., None], **kwargs)
    low_peak = float(np.max(np.abs(low["dog_norm"])))
    high_peak = float(np.max(np.abs(high["dog_norm"])))
    assert low_peak > 0.0
    assert high_peak == pytest.approx(low_peak, rel=0.02)


def test_v2_finite_on_nan_and_masked_rasters():
    """Masked NaN/Inf input produces finite maps that are zero on the bad pixels."""
    rng = np.random.default_rng(0)
    stack = rng.normal(size=(48, 48, 3)).astype(np.float32)
    stack[10:20, 12:22, :] = np.nan
    stack[30:34, 8:14, 1] = np.inf
    valid_mask = np.all(np.isfinite(stack), axis=-1)

    derived = compute_spatial_coded_v2(
        stack,
        valid_mask=valid_mask,
        sigma=2.0,
        sigmas=(2.0, 5.0),
    )

    for name, values in derived.items():
        if name == "meta":
            continue
        assert np.isfinite(values).all(), name
    assert float(derived["chi2_break"][10:20, 12:22].max()) == 0.0
    assert float(derived["chi2_break"][30:34, 8:14].max()) == 0.0
    assert float(np.abs(derived["dog_norm"][:, 10:20, 12:22]).max()) == 0.0
    assert derived["stack"].shape == (len(SPATIAL_CODED_V2_CORE_CHANNELS), 48, 48)
    assert derived["dog_norm"].shape == (3, 48, 48)
    assert derived["stack"].dtype == np.float32


def test_v2_stacker_subset_and_channel_order():
    """The stacker helper returns the five named channels as (5, H, W) float32."""
    rng = np.random.default_rng(9)
    stack = rng.normal(size=(32, 32, 3)).astype(np.float32)
    derived = compute_spatial_coded_v2(stack, sigma=2.0, sigmas=(2.0, 5.0))
    stacked = spatial_coded_v2_stacker_array(derived)

    assert stacked.shape == (5, 32, 32)
    assert stacked.dtype == np.float32
    assert np.isfinite(stacked).all()
    for index, name in enumerate(SPATIAL_CODED_V2_STACKER_CHANNELS):
        assert np.allclose(stacked[index], derived[name])
    assert list(SPATIAL_CODED_V2_STACKER_CHANNELS) == [
        "chi2_break",
        "chi2_prob",
        "strike_confirmed_break",
        "strike_coherence",
        "dem_only_wash_score",
    ]
    assert derived["stack"].shape[0] == len(SPATIAL_CODED_V2_CORE_CHANNELS)
    assert float(derived["chi2_prob"].min()) >= 0.0
    assert float(derived["chi2_prob"].max()) <= 1.0
    assert float(derived["strike_coherence"].min()) >= -1.0
    assert float(derived["strike_coherence"].max()) <= 1.0
    assert float(derived["structure_coherence"].min()) >= 0.0
    assert float(derived["structure_coherence"].max()) <= 1.0

    with pytest.raises(KeyError, match="stacker channels"):
        spatial_coded_v2_stacker_array({"chi2_break": np.zeros((4, 4), dtype=np.float32)})


def test_v2_chi2_prob_matches_scipy_cdf():
    """Stored χ² probability is scipy.stats.chi2.cdf of the stored break magnitude."""
    rng = np.random.default_rng(11)
    stack = rng.normal(size=(36, 36, 2)).astype(np.float32)
    derived = compute_spatial_coded_v2(stack, sigma=2.0, sigmas=(2.0, 5.0))
    expected = chi2.cdf(derived["chi2_break"], df=derived["meta"]["chi2_df"])
    assert derived["meta"]["chi2_df"] == 2
    assert np.allclose(derived["chi2_prob"], expected, atol=1e-4)


def test_v2_chw_matches_hwc_and_as_array():
    """CHW input matches HWC, and as_array returns the named core stack."""
    rng = np.random.default_rng(13)
    stack = rng.normal(size=(28, 30, 3)).astype(np.float32)
    hwc = compute_spatial_coded_v2(stack, sigma=2.0, sigmas=(2.0, 4.0))
    chw = compute_spatial_coded_v2(
        np.moveaxis(stack, -1, 0),
        data_format="CHW",
        sigma=2.0,
        sigmas=(2.0, 4.0),
    )
    array = compute_spatial_coded_v2(stack, sigma=2.0, sigmas=(2.0, 4.0), as_array=True)

    assert np.allclose(hwc["chi2_break"], chw["chi2_break"])
    assert np.allclose(hwc["dem_only_wash_score"], chw["dem_only_wash_score"])
    assert array.shape == hwc["stack"].shape
    assert np.allclose(array, hwc["stack"])


def test_v2_does_not_mutate_input():
    """Computing v2 features does not write into the stack or the mask."""
    rng = np.random.default_rng(15)
    stack = rng.normal(size=(24, 24, 3)).astype(np.float32)
    mask = np.ones(stack.shape[:2], dtype=bool)
    mask[:4, :4] = False
    stack_copy = stack.copy()
    mask_copy = mask.copy()

    compute_spatial_coded_v2(stack, valid_mask=mask, sigma=2.0, sigmas=(2.0, 4.0))

    assert np.allclose(stack, stack_copy)
    assert np.array_equal(mask, mask_copy)


def test_v2_validates_input():
    """v2 rejects a bad cube, mask, channel selection, and layout."""
    with pytest.raises(ValueError, match="must be 3D"):
        compute_spatial_coded_v2(np.zeros((8, 8), dtype=np.float32))

    with pytest.raises(ValueError, match="must match stack HW"):
        compute_spatial_coded_v2(
            np.zeros((8, 8, 2), dtype=np.float32),
            valid_mask=np.ones((4, 4), dtype=bool),
        )

    with pytest.raises(ValueError, match="dem_index must be one of channel_indices"):
        compute_spatial_coded_v2(
            np.zeros((8, 8, 3), dtype=np.float32),
            channel_indices=(1, 2),
            dem_index=0,
        )

    with pytest.raises(ValueError, match="data_format"):
        compute_spatial_coded_v2(np.zeros((8, 8, 2), dtype=np.float32), data_format="WHC")
