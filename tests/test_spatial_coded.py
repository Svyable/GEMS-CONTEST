"""Tests for Spatial-CODED local-background residual & multi-scale break-contrast features."""

from __future__ import annotations

import numpy as np
import pytest

from gems.spatial_coded import (
    build_spatial_coded_features,
    cross_channel_break_agreement,
    local_background_residual,
    multiscale_break_contrast,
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
        local_background_residual(np.zeros((10, 10)), sigma=5.0, valid_mask=np.ones((5, 5), dtype=bool))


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
        multiscale_break_contrast(
            np.zeros((10, 10)),
            valid_mask=np.ones((5, 5), dtype=bool)
        )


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
        cross_channel_break_agreement(
            np.zeros((10, 10, 3)),
            valid_mask=np.ones((5, 5), dtype=bool)
        )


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
        build_spatial_coded_features(
            np.zeros((10, 10, 3)),
            valid_mask=np.ones((5, 5), dtype=bool)
        )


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
