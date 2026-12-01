"""Tests for model factory family normalization and instantiation."""

from __future__ import annotations

import pytest

from gems.model_factory import SUPPORTED_FAMILIES, build_segmentation_model, normalize_family


class TestFamilyNormalization:
    """Test family name normalization without torch dependencies."""
    
    def test_default_to_unet_when_none(self):
        """Family defaults to 'unet' when None."""
        assert normalize_family(None) == "unet"
    
    def test_lowercase_normalization(self):
        """Family names are normalized to lowercase."""
        assert normalize_family("Unet") == "unet"
        assert normalize_family("UNET") == "unet"
        assert normalize_family("UNet") == "unet"
    
    def test_unetplusplus_aliases(self):
        """UnetPlusPlus accepts multiple aliases."""
        assert normalize_family("unetplusplus") == "unetplusplus"
        assert normalize_family("UnetPlusPlus") == "unetplusplus"
        assert normalize_family("unet++") == "unetplusplus"
        assert normalize_family("UNET++") == "unetplusplus"
        assert normalize_family("unet_plus_plus") == "unetplusplus"
    
    def test_fpn_normalization(self):
        """FPN accepts case variations."""
        assert normalize_family("fpn") == "fpn"
        assert normalize_family("FPN") == "fpn"
        assert normalize_family("Fpn") == "fpn"
    
    def test_manet_normalization(self):
        """MAnet accepts case variations."""
        assert normalize_family("manet") == "manet"
        assert normalize_family("MAnet") == "manet"
        assert normalize_family("MANET") == "manet"
    
    def test_deeplabv3plus_aliases(self):
        """DeepLabV3Plus accepts multiple aliases."""
        assert normalize_family("deeplabv3plus") == "deeplabv3plus"
        assert normalize_family("DeepLabV3Plus") == "deeplabv3plus"
        assert normalize_family("deeplabv3+") == "deeplabv3plus"
        assert normalize_family("DEEPLABV3PLUS") == "deeplabv3plus"
    
    def test_unknown_family_raises_error(self):
        """Unknown family raises ValueError with supported list."""
        with pytest.raises(ValueError, match="Unknown model family 'unknown'"):
            normalize_family("unknown")
        
        with pytest.raises(ValueError, match="Supported families"):
            normalize_family("resnet")
        
        # Verify the error message contains all supported families
        try:
            normalize_family("invalid")
        except ValueError as exc:
            message = str(exc)
            for family in SUPPORTED_FAMILIES:
                assert family in message


class TestModelFactory:
    """Test model instantiation with torch and segmentation_models_pytorch."""
    
    @pytest.fixture(scope="class", autouse=True)
    def require_torch(self):
        """Skip all tests in this class if torch/smp are not available."""
        pytest.importorskip("torch")
        pytest.importorskip("segmentation_models_pytorch")
    
    def test_build_unet_default_family(self):
        """Factory builds Unet when family is None."""
        import segmentation_models_pytorch as smp
        import torch
        
        model = build_segmentation_model(
            family=None,
            encoder_name="resnet18",
            encoder_weights=None,
            in_channels=19,
            classes=1,
        )
        assert isinstance(model, smp.Unet)
        
        # Verify forward pass shape
        batch = torch.randn(2, 19, 64, 64)
        output = model(batch)
        assert output.shape == (2, 1, 64, 64)
    
    def test_build_unet_explicit(self):
        """Factory builds Unet when family is 'unet'."""
        import segmentation_models_pytorch as smp
        import torch
        
        model = build_segmentation_model(
            family="unet",
            encoder_name="resnet18",
            encoder_weights=None,
            in_channels=19,
            classes=1,
        )
        assert isinstance(model, smp.Unet)
        
        batch = torch.randn(2, 19, 64, 64)
        output = model(batch)
        assert output.shape == (2, 1, 64, 64)
    
    def test_build_unetplusplus(self):
        """Factory builds UnetPlusPlus."""
        import segmentation_models_pytorch as smp
        import torch
        
        model = build_segmentation_model(
            family="unetplusplus",
            encoder_name="resnet18",
            encoder_weights=None,
            in_channels=19,
            classes=1,
        )
        assert isinstance(model, smp.UnetPlusPlus)
        
        batch = torch.randn(2, 19, 64, 64)
        output = model(batch)
        assert output.shape == (2, 1, 64, 64)
    
    def test_build_fpn(self):
        """Factory builds FPN."""
        import segmentation_models_pytorch as smp
        import torch
        
        model = build_segmentation_model(
            family="FPN",
            encoder_name="resnet18",
            encoder_weights=None,
            in_channels=19,
            classes=1,
        )
        assert isinstance(model, smp.FPN)
        
        batch = torch.randn(2, 19, 64, 64)
        output = model(batch)
        assert output.shape == (2, 1, 64, 64)
    
    def test_build_manet(self):
        """Factory builds MAnet."""
        import segmentation_models_pytorch as smp
        import torch
        
        model = build_segmentation_model(
            family="MAnet",
            encoder_name="resnet18",
            encoder_weights=None,
            in_channels=19,
            classes=1,
        )
        assert isinstance(model, smp.MAnet)
        
        batch = torch.randn(2, 19, 64, 64)
        output = model(batch)
        assert output.shape == (2, 1, 64, 64)
    
    def test_build_deeplabv3plus(self):
        """Factory builds DeepLabV3Plus."""
        import segmentation_models_pytorch as smp
        import torch
        
        model = build_segmentation_model(
            family="deeplabv3plus",
            encoder_name="resnet18",
            encoder_weights=None,
            in_channels=19,
            classes=1,
        )
        assert isinstance(model, smp.DeepLabV3Plus)
        
        batch = torch.randn(2, 19, 64, 64)
        output = model(batch)
        assert output.shape == (2, 1, 64, 64)
    
    def test_case_insensitive_family(self):
        """Factory handles case-insensitive family names."""
        import segmentation_models_pytorch as smp
        
        for family_str in ["UNET", "Unet", "unet"]:
            model = build_segmentation_model(
                family=family_str,
                encoder_name="resnet18",
                encoder_weights=None,
                in_channels=19,
                classes=1,
            )
            assert isinstance(model, smp.Unet)
    
    def test_unetplusplus_aliases_build(self):
        """Factory accepts UnetPlusPlus aliases."""
        import segmentation_models_pytorch as smp
        
        for alias in ["unet++", "unetplusplus", "UnetPlusPlus"]:
            model = build_segmentation_model(
                family=alias,
                encoder_name="resnet18",
                encoder_weights=None,
                in_channels=19,
                classes=1,
            )
            assert isinstance(model, smp.UnetPlusPlus)
    
    def test_unknown_family_build_raises_error(self):
        """Factory raises ValueError for unknown families."""
        with pytest.raises(ValueError, match="Unknown model family"):
            build_segmentation_model(
                family="unknown_model",
                encoder_name="resnet18",
                encoder_weights=None,
                in_channels=19,
                classes=1,
            )
    
    def test_kwargs_passthrough(self):
        """Factory passes additional kwargs to model constructor."""
        # DeepLabV3Plus accepts decoder-specific kwargs like output_stride
        model = build_segmentation_model(
            family="deeplabv3plus",
            encoder_name="resnet18",
            encoder_weights=None,
            in_channels=19,
            classes=1,
            decoder_channels=128,
        )
        # If kwargs aren't handled, this would raise an error during instantiation
        assert model is not None
