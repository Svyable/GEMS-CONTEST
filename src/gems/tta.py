"""Test-Time Augmentation for inference with dihedral symmetries.

This module provides optional Test-Time Augmentation (TTA) during inference by
averaging predictions over the 8 symmetries of the dihedral group D4 (4 rotations
× 2 flips). TTA can improve segmentation quality by reducing model variance.

The dihedral group D4 transformations:
    k=0: identity
    k=1: rotate 90° CCW
    k=2: rotate 180°
    k=3: rotate 270° CCW (= 90° CW)
    k=4: horizontal flip
    k=5: horizontal flip + rotate 90° CCW
    k=6: horizontal flip + rotate 180° (= vertical flip)
    k=7: horizontal flip + rotate 270° CCW
"""

from __future__ import annotations

from typing import Literal

import torch
from torch import nn


def apply_dihedral(tensor: torch.Tensor, k: int) -> torch.Tensor:
    """Apply dihedral transformation k ∈ {0..7} to a spatial tensor.
    
    Supports both 4D (B, C, H, W) and 3D (C, H, W) tensors.
    
    Args:
        tensor: Input tensor of shape (B, C, H, W) or (C, H, W).
        k: Dihedral transformation index in range [0, 7].
    
    Returns:
        Transformed tensor with the same shape as input.
    
    Raises:
        ValueError: If k is not in range [0, 7] or tensor is not 3D/4D.
    """
    if k < 0 or k > 7:
        raise ValueError(f"k must be in range [0, 7], got {k}")
    
    if tensor.ndim not in (3, 4):
        raise ValueError(f"tensor must be 3D or 4D, got {tensor.ndim}D")
    
    # Identity: no transformation
    if k == 0:
        return tensor
    
    # Apply flip first if k >= 4 (exploiting the group structure)
    if k >= 4:
        tensor = torch.flip(tensor, dims=[-1])  # horizontal flip
        k = k - 4
    
    # Apply rotation: k now in {0, 1, 2, 3}
    if k == 0:
        return tensor
    elif k == 1:
        # 90° CCW = transpose + flip horizontally
        return torch.rot90(tensor, k=1, dims=(-2, -1))
    elif k == 2:
        # 180° = flip both dimensions
        return torch.rot90(tensor, k=2, dims=(-2, -1))
    elif k == 3:
        # 270° CCW = 90° CW
        return torch.rot90(tensor, k=3, dims=(-2, -1))
    
    return tensor


def invert_dihedral(tensor: torch.Tensor, k: int) -> torch.Tensor:
    """Invert dihedral transformation k to restore the original orientation.
    
    For each k ∈ {0..7}, this function satisfies:
        invert_dihedral(apply_dihedral(x, k), k) == x
    
    Args:
        tensor: Transformed tensor of shape (B, C, H, W) or (C, H, W).
        k: Dihedral transformation index in range [0, 7].
    
    Returns:
        Tensor restored to original orientation.
    
    Raises:
        ValueError: If k is not in range [0, 7] or tensor is not 3D/4D.
    """
    if k < 0 or k > 7:
        raise ValueError(f"k must be in range [0, 7], got {k}")
    
    if tensor.ndim not in (3, 4):
        raise ValueError(f"tensor must be 3D or 4D, got {tensor.ndim}D")
    
    # Identity: no transformation
    if k == 0:
        return tensor
    
    # Inverse of dihedral transformations:
    # For k < 4 (pure rotations): inverse is rotate by -k (or 4-k mod 4)
    # For k >= 4 (flip + rotation): inverse is rotate by -k' then flip,
    # where k' = k - 4
    
    if k < 4:
        # Pure rotation: invert by rotating in opposite direction
        if k == 1:
            return torch.rot90(tensor, k=-1, dims=(-2, -1))  # 90° CW
        elif k == 2:
            return torch.rot90(tensor, k=2, dims=(-2, -1))  # 180° (self-inverse)
        elif k == 3:
            return torch.rot90(tensor, k=1, dims=(-2, -1))  # 270° CW = 90° CCW
    else:
        # Flip + rotation: invert by rotating back then flipping
        k_rot = k - 4
        if k_rot == 1:
            tensor = torch.rot90(tensor, k=-1, dims=(-2, -1))
        elif k_rot == 2:
            tensor = torch.rot90(tensor, k=2, dims=(-2, -1))
        elif k_rot == 3:
            tensor = torch.rot90(tensor, k=1, dims=(-2, -1))
        # Apply flip last
        return torch.flip(tensor, dims=[-1])
    
    return tensor


TtaMode = Literal["none", "flips", "d4", "8way"]


def predict_with_tta(
    model: nn.Module,
    x: torch.Tensor,
    mode: TtaMode = "none",
) -> torch.Tensor:
    """Run inference with optional Test-Time Augmentation.
    
    Args:
        model: PyTorch model that takes (B, C, H, W) and returns (B, 1, H, W) logits.
        x: Input tensor of shape (B, C, H, W).
        mode: TTA mode:
            - "none": Single forward pass (no TTA, default behavior).
            - "flips": 4-way TTA over identity, hflip, vflip, hvflip.
            - "d4" or "8way": 8-way TTA over all dihedral symmetries.
    
    Returns:
        Averaged probabilities of shape (B, H, W) in range [0, 1].
        
        - For "none": returns torch.sigmoid(model(x)[:, 0])
        - For "flips"/"d4"/"8way": returns mean of sigmoid predictions
          over all augmentations after inverting each transformation.
    
    Raises:
        ValueError: If mode is not recognized or x is not 4D.
    """
    if x.ndim != 4:
        raise ValueError(f"x must be 4D (B, C, H, W), got {x.ndim}D")
    
    if mode == "none":
        # No TTA: single forward pass (exact current behavior)
        with torch.no_grad():
            logits = model(x)[:, 0]
        return torch.sigmoid(logits)
    
    elif mode == "flips":
        # 4-way TTA: identity, hflip, vflip, hvflip
        # Corresponds to k ∈ {0, 4, 6, 2}
        ks = [0, 4, 6, 2]  # identity, hflip, vflip (hflip+180), hvflip (180)
    
    elif mode in ("d4", "8way"):
        # 8-way TTA: full dihedral group
        ks = list(range(8))
    
    else:
        raise ValueError(
            f"mode must be 'none', 'flips', 'd4', or '8way', got {mode!r}"
        )
    
    # Accumulate averaged probabilities
    predictions = []
    with torch.no_grad():
        for k in ks:
            # Apply transformation
            x_aug = apply_dihedral(x, k)
            
            # Forward pass
            logits = model(x_aug)[:, 0]
            probs = torch.sigmoid(logits)
            
            # Invert transformation
            probs_inv = invert_dihedral(probs, k)
            predictions.append(probs_inv)
    
    # Average all predictions
    return torch.stack(predictions).mean(dim=0)
