"""Factory for building segmentation_models_pytorch decoders with normalized family names."""

from __future__ import annotations


SUPPORTED_FAMILIES = ("unet", "unetplusplus", "fpn", "manet", "deeplabv3plus")


def normalize_family(family: str | None) -> str:
    """Normalize model family name case-insensitively, defaulting to 'unet'."""
    if family is None:
        return "unet"
    
    # Map common aliases (check before normalization)
    alias_map = {
        "unet": "unet",
        "unetplusplus": "unetplusplus",
        "unet++": "unetplusplus",
        "unet_plus_plus": "unetplusplus",
        "fpn": "fpn",
        "manet": "manet",
        "deeplabv3plus": "deeplabv3plus",
        "deeplabv3+": "deeplabv3plus",
    }
    
    # Try original lowercased first (handles "unet++", "deeplabv3+" etc.)
    lowered = family.lower()
    if lowered in alias_map:
        return alias_map[lowered]
    
    # Try after stripping separators for underscore/hyphen variants
    normalized = lowered.replace("+", "").replace("_", "").replace("-", "")
    if normalized in alias_map:
        return alias_map[normalized]
    
    raise ValueError(
        f"Unknown model family {family!r}. Supported families: {', '.join(SUPPORTED_FAMILIES)}"
    )


def build_segmentation_model(
    family: str | None,
    encoder_name: str,
    encoder_weights: str | None,
    in_channels: int,
    classes: int = 1,
    **kwargs,
):
    """
    Build a segmentation_models_pytorch model by family name.
    
    Args:
        family: Model family name (unet, unetplusplus, fpn, manet, deeplabv3plus).
                Case-insensitive. Defaults to 'unet' when None.
        encoder_name: Encoder backbone name (e.g. 'resnet18', 'efficientnet-b0').
        encoder_weights: Pretrained weights ('imagenet', None, etc.).
        in_channels: Number of input channels.
        classes: Number of output classes (default 1 for binary segmentation).
        **kwargs: Additional model-specific arguments.
    
    Returns:
        Instantiated segmentation_models_pytorch model.
    
    Raises:
        ValueError: If family is not supported.
        ImportError: If segmentation_models_pytorch is not installed.
    """
    try:
        import segmentation_models_pytorch as smp
    except ImportError as exc:
        raise ImportError(
            "segmentation_models_pytorch is required. "
            "Install with: uv sync --extra ml --extra cpu --extra dev"
        ) from exc
    
    normalized = normalize_family(family)
    
    # Map normalized family to smp class
    family_map = {
        "unet": smp.Unet,
        "unetplusplus": smp.UnetPlusPlus,
        "fpn": smp.FPN,
        "manet": smp.MAnet,
        "deeplabv3plus": smp.DeepLabV3Plus,
    }
    
    model_class = family_map[normalized]
    
    return model_class(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=classes,
        **kwargs,
    )
