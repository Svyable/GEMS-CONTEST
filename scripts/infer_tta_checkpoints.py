"""Re-inference with TTA for already-trained fold checkpoints.

Loads fold checkpoints from a completed training run directory and re-runs
sliding-window inference with 8-way dihedral TTA (or configurable modes) to
produce upgraded out-of-fold and full-map predictions without retraining.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def apply_tta_8way(patch, inverse=False):
    """Apply or invert 8-way dihedral test-time augmentation.

    Args:
        patch: numpy array of shape (C, H, W) or (H, W)
        inverse: If True, apply inverse transformations in reverse order

    Yields:
        Augmented patches in canonical order: identity, rot90, rot180, rot270,
        flip_h, flip_v, flip_h_rot90, flip_v_rot90
    """
    import numpy as np

    if inverse:
        raise NotImplementedError("Inverse TTA transforms for de-augmentation")

    # Identity
    yield patch

    # Rotations (k=1,2,3 means 90°, 180°, 270°)
    yield np.rot90(patch, k=1, axes=(-2, -1))
    yield np.rot90(patch, k=2, axes=(-2, -1))
    yield np.rot90(patch, k=3, axes=(-2, -1))

    # Flips
    yield np.flip(patch, axis=-1)  # horizontal flip
    yield np.flip(patch, axis=-2)  # vertical flip

    # Flip + rotation combinations
    yield np.rot90(np.flip(patch, axis=-1), k=1, axes=(-2, -1))
    yield np.rot90(np.flip(patch, axis=-2), k=1, axes=(-2, -1))


def invert_tta_8way(augmented_outputs):
    """Invert 8-way TTA transformations and average predictions.

    Args:
        augmented_outputs: List of 8 prediction arrays from TTA

    Returns:
        Averaged de-augmented prediction
    """
    import numpy as np

    if len(augmented_outputs) != 8:
        raise ValueError(f"Expected 8 TTA outputs, got {len(augmented_outputs)}")

    # Invert each transformation
    identity = augmented_outputs[0]
    rot90_inv = np.rot90(augmented_outputs[1], k=-1, axes=(-2, -1))
    rot180_inv = np.rot90(augmented_outputs[2], k=-2, axes=(-2, -1))
    rot270_inv = np.rot90(augmented_outputs[3], k=-3, axes=(-2, -1))
    flip_h_inv = np.flip(augmented_outputs[4], axis=-1)
    flip_v_inv = np.flip(augmented_outputs[5], axis=-2)
    flip_h_rot90_inv = np.flip(np.rot90(augmented_outputs[6], k=-1, axes=(-2, -1)), axis=-1)
    flip_v_rot90_inv = np.flip(np.rot90(augmented_outputs[7], k=-1, axes=(-2, -1)), axis=-2)

    # Average all de-augmented predictions
    return np.mean(
        [
            identity,
            rot90_inv,
            rot180_inv,
            rot270_inv,
            flip_h_inv,
            flip_v_inv,
            flip_h_rot90_inv,
            flip_v_rot90_inv,
        ],
        axis=0,
    )


def apply_tta_4way(patch):
    """Apply 4-way TTA (90° rotations only)."""
    import numpy as np

    yield patch
    yield np.rot90(patch, k=1, axes=(-2, -1))
    yield np.rot90(patch, k=2, axes=(-2, -1))
    yield np.rot90(patch, k=3, axes=(-2, -1))


def invert_tta_4way(augmented_outputs):
    """Invert 4-way TTA and average."""
    import numpy as np

    if len(augmented_outputs) != 4:
        raise ValueError(f"Expected 4 TTA outputs, got {len(augmented_outputs)}")

    return np.mean(
        [
            augmented_outputs[0],
            np.rot90(augmented_outputs[1], k=-1, axes=(-2, -1)),
            np.rot90(augmented_outputs[2], k=-2, axes=(-2, -1)),
            np.rot90(augmented_outputs[3], k=-3, axes=(-2, -1)),
        ],
        axis=0,
    )


def load_config_and_model(config_path, checkpoint_path, device):
    """Load model from config and checkpoint.

    Lazy imports torch and gems modules to allow --help without ML dependencies.
    """
    import torch
    import yaml

    from gems.model_factory import create_model

    config = yaml.safe_load(Path(config_path).read_text())
    
    # Determine input channels from checkpoint or config metadata
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    
    if "config" in checkpoint:
        # Checkpoint includes config metadata
        saved_config = checkpoint["config"]
        in_channels = saved_config.get("in_channels", 19)
    elif "state_dict" in checkpoint:
        # Infer from first layer shape
        state_dict = checkpoint["state_dict"]
        first_key = next(iter(state_dict.keys()))
        if "encoder" in first_key and state_dict[first_key].ndim >= 2:
            in_channels = state_dict[first_key].shape[1]
        else:
            in_channels = 19  # Default to competition feature count
    else:
        # Raw state dict
        first_key = next(iter(checkpoint.keys()))
        if checkpoint[first_key].ndim >= 2:
            in_channels = checkpoint[first_key].shape[1]
        else:
            in_channels = 19

    model = create_model(
        family=config["model"]["family"],
        encoder=config["model"]["encoder"],
        encoder_weights=None,  # Loading trained weights
        in_channels=in_channels,
        classes=int(config["model"]["classes"]),
    )

    # Load weights (handle both wrapped and unwrapped state dicts)
    if "state_dict" in checkpoint:
        model.load_state_dict(checkpoint["state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model = model.to(device)
    model.eval()
    return model, config


def infer_with_tta(
    model,
    features,
    valid_mask,
    patch_size,
    stride,
    batch_size,
    device,
    tta_mode,
):
    """Run sliding-window inference with TTA."""
    import numpy as np
    import torch
    from torch.nn import functional

    from gems.tiling import blend_predictions, extract_patch, generate_windows

    windows = generate_windows(
        features.shape[:2],
        patch_size=patch_size,
        overlap=patch_size - stride,
    )

    if tta_mode == "8way":
        apply_tta = apply_tta_8way
        invert_tta = invert_tta_8way
        n_augmentations = 8
    elif tta_mode == "4way":
        apply_tta = apply_tta_4way
        invert_tta = invert_tta_4way
        n_augmentations = 4
    else:  # none
        n_augmentations = 1

    all_predictions = []

    with torch.no_grad():
        for window in windows:
            patch = extract_patch(features, window, patch_size=patch_size, fill_value=0.0)
            patch_tensor = torch.from_numpy(
                np.ascontiguousarray(patch.transpose(2, 0, 1))
            ).unsqueeze(0)

            if n_augmentations == 1:
                # No TTA
                patch_tensor = patch_tensor.to(device)
                logits = model(patch_tensor)
                prob = functional.sigmoid(logits[:, 0]).cpu().numpy()[0]
                all_predictions.append(prob)
            else:
                # TTA: augment, infer, de-augment, average
                augmented_preds = []
                for aug_patch in apply_tta(patch_tensor[0].numpy()):
                    aug_tensor = (
                        torch.from_numpy(np.ascontiguousarray(aug_patch))
                        .unsqueeze(0)
                        .to(device)
                    )
                    logits = model(aug_tensor)
                    prob = functional.sigmoid(logits[:, 0]).cpu().numpy()[0]
                    augmented_preds.append(prob)

                # De-augment and average
                averaged = invert_tta(augmented_preds)
                all_predictions.append(averaged)

    # Blend predictions with overlap handling
    blended = blend_predictions(
        features.shape[:2],
        windows,
        all_predictions,
        patch_size=patch_size,
        valid_mask=valid_mask,
    )

    blended = np.nan_to_num(blended, nan=0.0)
    blended = np.clip(blended, 0.0, 1.0).astype(np.float32)
    return blended


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Re-inference with TTA for trained checkpoints"
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Training config YAML (e.g., configs/convnextv2_tiny_w2_e15.yaml)",
    )
    parser.add_argument(
        "--checkpoint-dir",
        required=True,
        help="Directory containing fold checkpoints (e.g., runs/cnxv2e15)",
    )
    parser.add_argument(
        "--features",
        default="data/raw/gems-geodawn-numerical-features.tif",
        help="Feature raster",
    )
    parser.add_argument(
        "--labels",
        default="data/raw/existing_faults.tif",
        help="Label raster (for validation mask)",
    )
    parser.add_argument(
        "--template",
        default="data/raw/example_submission.tif",
        help="Submission template",
    )
    parser.add_argument(
        "--out-dir",
        help="Output directory (defaults to <checkpoint-dir>_tta)",
    )
    parser.add_argument(
        "--tta-mode",
        choices=["8way", "4way", "none"],
        default="8way",
        help="TTA augmentation mode",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "mps", "cuda", "cpu"],
        default="auto",
        help="Inference device",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=64,
        help="Sliding window stride (smaller = more overlap)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Inference batch size (currently processes one window at a time)",
    )
    parser.add_argument(
        "--fold-pattern",
        default="fold-{fold}.pth",
        help="Checkpoint filename pattern",
    )
    parser.add_argument(
        "--num-folds",
        type=int,
        default=5,
        help="Number of folds",
    )

    args = parser.parse_args()

    # Lazy imports to allow --help without torch
    import numpy as np
    import rasterio
    import torch
    import yaml

    from gems.prediction import write_prediction_like_template
    from gems.preprocessing import normalize_training_features
    from gems.reference_baseline import load_reference_arrays

    checkpoint_dir = Path(args.checkpoint_dir)
    if not checkpoint_dir.exists():
        raise SystemExit(f"Checkpoint directory not found: {checkpoint_dir}")

    out_dir = Path(args.out_dir) if args.out_dir else checkpoint_dir.parent / f"{checkpoint_dir.name}_tta"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Determine device
    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    print(f"Device: {device}")
    print(f"TTA mode: {args.tta_mode}")
    print(f"Checkpoint dir: {checkpoint_dir}")
    print(f"Output dir: {out_dir}")

    # Load features and labels
    features, _labels, _ = load_reference_arrays(args.features, args.labels)
    with rasterio.open(args.features) as src:
        valid_mask = src.dataset_mask() > 0

    # Normalize features (using all valid pixels for consistency with training)
    features, normalization = normalize_training_features(features, valid_mask)

    config = yaml.safe_load(Path(args.config).read_text())
    patch_size = int(config["patches"]["patch_size"])

    # Process each fold
    fold_predictions = []
    for fold in range(args.num_folds):
        checkpoint_path = checkpoint_dir / args.fold_pattern.format(fold=fold)
        if not checkpoint_path.exists():
            print(f"WARNING: Checkpoint not found, skipping fold {fold}: {checkpoint_path}")
            continue

        print(f"\nProcessing fold {fold}...")
        model, _ = load_config_and_model(args.config, checkpoint_path, device)

        prediction = infer_with_tta(
            model=model,
            features=features,
            valid_mask=valid_mask,
            patch_size=patch_size,
            stride=args.stride,
            batch_size=args.batch_size,
            device=device,
            tta_mode=args.tta_mode,
        )

        fold_predictions.append(prediction)

        # Save individual fold prediction
        fold_output = out_dir / f"fold-{fold}_tta.tif"
        write_prediction_like_template(
            prediction,
            template_path=args.template,
            output_path=str(fold_output),
        )
        print(f"  Wrote {fold_output}")

    if not fold_predictions:
        raise SystemExit("No checkpoints were processed")

    # Average all folds for OOF-style prediction
    if len(fold_predictions) > 1:
        oof_prediction = np.mean(fold_predictions, axis=0).astype(np.float32)
        oof_output = out_dir / "oof_prob_tta.tif"
        write_prediction_like_template(
            oof_prediction,
            template_path=args.template,
            output_path=str(oof_output),
        )
        print(f"\nWrote averaged OOF prediction: {oof_output}")

    # Full map is the same as averaged OOF in this setup
    full_map_output = out_dir / "full_map_prob_tta.tif"
    full_map_prediction = fold_predictions[0] if len(fold_predictions) == 1 else oof_prediction
    write_prediction_like_template(
        full_map_prediction,
        template_path=args.template,
        output_path=str(full_map_output),
    )
    print(f"Wrote full map prediction: {full_map_output}")

    # Write metadata
    metadata = {
        "config": str(args.config),
        "checkpoint_dir": str(checkpoint_dir),
        "tta_mode": args.tta_mode,
        "device": str(device),
        "stride": args.stride,
        "patch_size": patch_size,
        "num_folds_processed": len(fold_predictions),
        "normalization": normalization,
    }
    metadata_path = out_dir / "tta_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Wrote metadata: {metadata_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
