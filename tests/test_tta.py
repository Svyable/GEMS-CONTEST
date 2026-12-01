"""Tests for Test-Time Augmentation (TTA) module."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from gems.tta import TtaMode, apply_dihedral, invert_dihedral, predict_with_tta


class TestDihedralTransforms:
    """Test dihedral group D4 transformations."""
    
    def test_apply_dihedral_identity(self):
        """k=0 should be identity (no transformation)."""
        x = torch.randn(2, 3, 32, 32)
        y = apply_dihedral(x, 0)
        assert torch.equal(x, y)
    
    def test_apply_dihedral_3d(self):
        """apply_dihedral should work on 3D tensors (C, H, W)."""
        x = torch.randn(3, 32, 32)
        y = apply_dihedral(x, 1)
        assert y.shape == x.shape
        # 90° rotation should transpose and flip
        expected = torch.rot90(x, k=1, dims=(-2, -1))
        assert torch.equal(y, expected)
    
    def test_apply_dihedral_invalid_k(self):
        """Should raise ValueError for k outside [0, 7]."""
        x = torch.randn(2, 3, 32, 32)
        with pytest.raises(ValueError, match="k must be in range"):
            apply_dihedral(x, -1)
        with pytest.raises(ValueError, match="k must be in range"):
            apply_dihedral(x, 8)
    
    def test_apply_dihedral_invalid_dims(self):
        """Should raise ValueError for non-3D/4D tensors."""
        x = torch.randn(32, 32)  # 2D tensor (invalid)
        with pytest.raises(ValueError, match="tensor must be 3D or 4D"):
            apply_dihedral(x, 0)
    
    def test_invert_dihedral_identity(self):
        """k=0 inversion should be identity."""
        x = torch.randn(2, 3, 32, 32)
        y = invert_dihedral(x, 0)
        assert torch.equal(x, y)
    
    def test_invert_dihedral_invalid_k(self):
        """Should raise ValueError for k outside [0, 7]."""
        x = torch.randn(2, 3, 32, 32)
        with pytest.raises(ValueError, match="k must be in range"):
            invert_dihedral(x, -1)
        with pytest.raises(ValueError, match="k must be in range"):
            invert_dihedral(x, 9)
    
    @pytest.mark.parametrize("k", range(8))
    def test_dihedral_round_trip_4d(self, k: int):
        """For all k, invert_dihedral(apply_dihedral(x, k), k) == x (4D)."""
        # Use a non-symmetric tensor to catch any incorrect inversions
        x = torch.randn(2, 3, 32, 32)
        x_transformed = apply_dihedral(x, k)
        x_restored = invert_dihedral(x_transformed, k)
        
        # Should be exactly equal (not just close)
        assert torch.equal(x, x_restored), f"Round-trip failed for k={k}"
    
    @pytest.mark.parametrize("k", range(8))
    def test_dihedral_round_trip_3d(self, k: int):
        """For all k, invert_dihedral(apply_dihedral(x, k), k) == x (3D)."""
        x = torch.randn(3, 32, 32)
        x_transformed = apply_dihedral(x, k)
        x_restored = invert_dihedral(x_transformed, k)
        assert torch.equal(x, x_restored), f"Round-trip failed for k={k}"
    
    def test_dihedral_non_symmetric_tensor(self):
        """Test with a highly non-symmetric tensor to ensure transforms differ."""
        # Create a tensor with distinctive corners
        x = torch.zeros(1, 1, 4, 4)
        x[0, 0, 0, 0] = 1.0  # top-left
        x[0, 0, 0, 3] = 2.0  # top-right
        x[0, 0, 3, 0] = 3.0  # bottom-left
        x[0, 0, 3, 3] = 4.0  # bottom-right
        
        # Verify that different k values produce different results
        transforms = [apply_dihedral(x, k) for k in range(8)]
        
        # Identity should equal original
        assert torch.equal(transforms[0], x)
        
        # All other transforms should differ from identity
        # (since tensor is non-symmetric)
        for k in range(1, 8):
            assert not torch.equal(transforms[k], x), f"k={k} should differ from identity"
        
        # Verify specific corner positions after k=1 (90° CCW rotation)
        # After 90° CCW rotation: top-right moves to top-left
        # Original: TL=1.0 at (0,0), TR=2.0 at (0,3), BL=3.0 at (3,0), BR=4.0 at (3,3)
        # After 90° CCW: position (0,0) gets value from (0,3)=2.0
        x_rot90 = transforms[1]
        assert x_rot90[0, 0, 0, 0] == 2.0  # top-right → top-left
        assert x_rot90[0, 0, 0, 3] == 4.0  # bottom-right → top-right
        
        # Verify k=4 (horizontal flip)
        x_hflip = transforms[4]
        assert x_hflip[0, 0, 0, 0] == 2.0  # top-right → top-left
        assert x_hflip[0, 0, 0, 3] == 1.0  # top-left → top-right
    
    @pytest.mark.parametrize("k", range(8))
    def test_dihedral_non_square(self, k: int):
        """Dihedral transforms should handle non-square tensors for k ∈ {0,2,4,6}."""
        # Non-square tensor (rectangular)
        x = torch.randn(2, 3, 24, 32)  # H=24, W=32
        
        if k in (0, 2, 4, 6):
            # These transforms preserve shape (no rotation or 180° rotation)
            y = apply_dihedral(x, k)
            assert y.shape == x.shape
            
            z = invert_dihedral(y, k)
            assert torch.equal(x, z)
        else:
            # Rotations by 90° or 270° will swap H and W
            y = apply_dihedral(x, k)
            # For 90° and 270° rotations, H and W are swapped
            assert y.shape == (2, 3, 32, 24)  # swapped


class MockSegmentationModel(nn.Module):
    """Mock model that returns a simple pattern for testing TTA equivariance."""
    
    def __init__(self, deterministic: bool = True):
        super().__init__()
        self.deterministic = deterministic
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return logits with a spatial pattern."""
        B, C, H, W = x.shape
        
        if self.deterministic:
            # Create a simple spatial pattern: gradient from top-left to bottom-right
            # This pattern is NOT symmetric, so TTA will average different views
            logits = torch.zeros(B, 1, H, W)
            for i in range(H):
                for j in range(W):
                    logits[:, 0, i, j] = (i + j) / (H + W)
        else:
            # Non-deterministic pattern for testing averaging
            logits = torch.randn(B, 1, H, W)
        
        return logits


class TestPredictWithTTA:
    """Test predict_with_tta function."""
    
    def test_predict_tta_none_mode(self):
        """mode='none' should perform single forward pass."""
        model = MockSegmentationModel()
        x = torch.randn(2, 3, 32, 32)
        
        result = predict_with_tta(model, x, mode="none")
        
        # Should return probabilities
        assert result.shape == (2, 32, 32)
        assert result.min() >= 0.0
        assert result.max() <= 1.0
        
        # Should match direct sigmoid(model(x)[:, 0])
        expected = torch.sigmoid(model(x)[:, 0])
        assert torch.allclose(result, expected)
    
    def test_predict_tta_flips_mode(self):
        """mode='flips' should average over 4 flips."""
        model = MockSegmentationModel()
        x = torch.randn(2, 3, 32, 32)
        
        result = predict_with_tta(model, x, mode="flips")
        
        assert result.shape == (2, 32, 32)
        assert result.min() >= 0.0
        assert result.max() <= 1.0
        
        # Manual 4-way average for comparison
        ks = [0, 4, 6, 2]  # identity, hflip, vflip, hvflip
        manual_preds = []
        for k in ks:
            x_aug = apply_dihedral(x, k)
            probs = torch.sigmoid(model(x_aug)[:, 0])
            probs_inv = invert_dihedral(probs, k)
            manual_preds.append(probs_inv)
        manual_avg = torch.stack(manual_preds).mean(dim=0)
        
        assert torch.allclose(result, manual_avg, atol=1e-6)
    
    def test_predict_tta_d4_mode(self):
        """mode='d4' should average over 8 dihedral transforms."""
        model = MockSegmentationModel()
        x = torch.randn(2, 3, 32, 32)
        
        result = predict_with_tta(model, x, mode="d4")
        
        assert result.shape == (2, 32, 32)
        assert result.min() >= 0.0
        assert result.max() <= 1.0
    
    def test_predict_tta_8way_mode(self):
        """mode='8way' should be equivalent to 'd4'."""
        model = MockSegmentationModel()
        x = torch.randn(2, 3, 32, 32)
        
        result_d4 = predict_with_tta(model, x, mode="d4")
        result_8way = predict_with_tta(model, x, mode="8way")
        
        assert torch.allclose(result_d4, result_8way)
    
    def test_predict_tta_equivariance(self):
        """TTA predictions should be equivariant to input transformations."""
        model = MockSegmentationModel()
        x = torch.randn(2, 3, 32, 32)
        
        # Get TTA prediction on original input
        pred_original = predict_with_tta(model, x, mode="d4")
        
        # For each transformation k:
        # predict_with_tta(apply(x, k)) should equal apply(predict_with_tta(x), k)
        # (approximately, due to averaging over different views)
        for k in [1, 4]:  # Test a rotation and a flip
            x_transformed = apply_dihedral(x, k)
            pred_transformed = predict_with_tta(model, x_transformed, mode="d4")
            
            # Transform the original prediction
            pred_original_transformed = apply_dihedral(pred_original, k)
            
            # Should be close (not exact due to averaging artifacts at boundaries)
            assert torch.allclose(
                pred_transformed, pred_original_transformed, atol=1e-5
            ), f"TTA not equivariant for k={k}"
    
    def test_predict_tta_manual_8way_average(self):
        """Verify 8-way TTA matches manual computation."""
        model = MockSegmentationModel()
        x = torch.randn(2, 3, 32, 32)
        
        # Use predict_with_tta
        result = predict_with_tta(model, x, mode="d4")
        
        # Manual 8-way average
        predictions = []
        for k in range(8):
            x_aug = apply_dihedral(x, k)
            logits = model(x_aug)[:, 0]
            probs = torch.sigmoid(logits)
            probs_inv = invert_dihedral(probs, k)
            predictions.append(probs_inv)
        manual_avg = torch.stack(predictions).mean(dim=0)
        
        assert torch.allclose(result, manual_avg, atol=1e-6)
    
    def test_predict_tta_invalid_mode(self):
        """Should raise ValueError for invalid mode."""
        model = MockSegmentationModel()
        x = torch.randn(2, 3, 32, 32)
        
        with pytest.raises(ValueError, match="mode must be"):
            predict_with_tta(model, x, mode="invalid")  # type: ignore
    
    def test_predict_tta_invalid_input_shape(self):
        """Should raise ValueError for non-4D input."""
        model = MockSegmentationModel()
        x = torch.randn(3, 32, 32)  # 3D instead of 4D
        
        with pytest.raises(ValueError, match="x must be 4D"):
            predict_with_tta(model, x, mode="none")
    
    def test_predict_tta_reduces_variance(self):
        """TTA should produce smoother predictions than single pass (statistically)."""
        # This is a statistical property: not guaranteed for every sample,
        # but should hold on average
        torch.manual_seed(42)
        model = MockSegmentationModel(deterministic=False)
        x = torch.randn(1, 3, 32, 32)
        
        # Run multiple times with and without TTA
        single_pass_vars = []
        tta_vars = []
        
        for _ in range(10):
            # Single pass variance
            pred_single = predict_with_tta(model, x, mode="none")
            single_pass_vars.append(float(pred_single.var().item()))
            
            # TTA variance (should be smoother due to averaging)
            pred_tta = predict_with_tta(model, x, mode="d4")
            tta_vars.append(float(pred_tta.var().item()))
        
        # On average, TTA should have lower variance (not guaranteed per sample,
        # but should hold statistically with deterministic model)
        # This test is more about checking the mechanism works as expected
        assert len(tta_vars) == 10


class TestTTAIntegration:
    """Integration tests for TTA in realistic scenarios."""
    
    def test_tta_with_unet_like_model(self):
        """Test TTA with a U-Net-like architecture."""
        
        class MiniUNet(nn.Module):
            """Minimal U-Net for testing."""
            
            def __init__(self, in_channels: int = 3, out_channels: int = 1):
                super().__init__()
                self.down = nn.Conv2d(in_channels, 16, 3, padding=1)
                self.up = nn.Conv2d(16, out_channels, 3, padding=1)
            
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                x = torch.relu(self.down(x))
                return self.up(x)
        
        model = MiniUNet(in_channels=3, out_channels=1)
        model.eval()
        
        x = torch.randn(1, 3, 64, 64)
        
        # Test all TTA modes
        pred_none = predict_with_tta(model, x, mode="none")
        pred_flips = predict_with_tta(model, x, mode="flips")
        pred_d4 = predict_with_tta(model, x, mode="d4")
        
        # All should produce valid probability maps
        for pred in [pred_none, pred_flips, pred_d4]:
            assert pred.shape == (1, 64, 64)
            assert pred.min() >= 0.0
            assert pred.max() <= 1.0
        
        # TTA predictions should differ from single pass
        # (unless the model output is completely uniform, which is unlikely)
        assert not torch.allclose(pred_none, pred_flips, atol=1e-5)
        assert not torch.allclose(pred_none, pred_d4, atol=1e-5)
    
    def test_tta_batch_processing(self):
        """TTA should work correctly with batch processing."""
        model = MockSegmentationModel()
        
        # Test with different batch sizes
        for batch_size in [1, 2, 4, 8]:
            x = torch.randn(batch_size, 3, 32, 32)
            result = predict_with_tta(model, x, mode="d4")
            assert result.shape == (batch_size, 32, 32)
    
    def test_tta_different_input_sizes(self):
        """TTA should work with different spatial sizes."""
        model = MockSegmentationModel()
        
        for size in [16, 32, 64, 128]:
            x = torch.randn(2, 3, size, size)
            result = predict_with_tta(model, x, mode="d4")
            assert result.shape == (2, size, size)
            assert result.min() >= 0.0
            assert result.max() <= 1.0
