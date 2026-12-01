"""Model factory for creating segmentation models with different decoder families."""

from __future__ import annotations


def create_model(
    family: str,
    encoder: str,
    encoder_weights: str | None,
    in_channels: int,
    classes: int,
):
    """Create a segmentation model from segmentation_models_pytorch.

    Args:
        family: Decoder architecture family (unet, unetplusplus, fpn, manet, deeplabv3plus)
        encoder: Encoder backbone name (e.g., resnet18, tu-convnextv2_tiny)
        encoder_weights: Pretrained weights (e.g., imagenet) or None
        in_channels: Number of input channels
        classes: Number of output classes

    Returns:
        Instantiated segmentation model
    """
    try:
        import segmentation_models_pytorch as smp
    except ImportError as exc:
        raise ImportError(
            "segmentation_models_pytorch is required. "
            "Install with uv sync --extra ml --extra cpu --extra dev."
        ) from exc

    family_map = {
        "unet": smp.Unet,
        "unetplusplus": smp.UnetPlusPlus,
        "fpn": smp.FPN,
        "manet": smp.MAnet,
        "deeplabv3plus": smp.DeepLabV3Plus,
    }

    if family not in family_map:
        raise ValueError(
            f"Unknown model family: {family}. "
            f"Supported families: {', '.join(family_map.keys())}"
        )

    model_class = family_map[family]
    return model_class(
        encoder_name=encoder,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=classes,
    )
