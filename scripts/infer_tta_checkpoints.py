"""Re-inference with TTA for already-trained fold checkpoints.

Loads fold checkpoints from a completed training run directory and re-runs
sliding-window inference with 8-way dihedral TTA (or configurable modes) to
produce upgraded out-of-fold and full-map predictions without retraining.

Uses the existing gems.tta module (merged in PR #51) for dihedral transforms.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_config_and_model(config_path, checkpoint_path, device):
    """Load model from config and checkpoint.

    Lazy imports torch and gems modules to allow --help without ML dependencies.
    """
    import torch
    import yaml

    from gems.model_factory import build_segmentation_model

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

    model = build_segmentation_model(
        family=config["model"]["family"],
        encoder_name=config["model"]["encoder"],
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
    stitch_window=None,
    stitch_min_weight=0.05,
):
    """Run sliding-window inference with TTA using gems.tta module.

    ``stitch_window`` selects the overlap-add weights. ``None`` keeps the
    historical cosine window. ``uniform``, ``hann``, and ``gaussian`` use
    :func:`gems.tta.make_stitch_window`.
    """
    import numpy as np
    import torch

    from gems.tiling import blend_predictions, extract_patch, generate_windows
    from gems.tta import make_stitch_window, predict_with_tta

    windows = generate_windows(
        features.shape[:2],
        patch_size=patch_size,
        overlap=patch_size - stride,
    )

    # Map our CLI tta_mode to gems.tta TtaMode
    if tta_mode == "8way":
        tta_mode_literal = "d4"  # 8-way dihedral = d4 in gems.tta
    elif tta_mode == "4way":
        tta_mode_literal = "flips"  # 4-way flips
    else:
        tta_mode_literal = "none"

    all_predictions = []

    for window in windows:
        patch = extract_patch(features, window, patch_size=patch_size, fill_value=0.0)
        patch_tensor = (
            torch.from_numpy(np.ascontiguousarray(patch.transpose(2, 0, 1)))
            .unsqueeze(0)
            .to(device)
        )

        # Use gems.tta.predict_with_tta which handles augmentation + averaging
        prob = predict_with_tta(model, patch_tensor, mode=tta_mode_literal)
        all_predictions.append(prob.cpu().numpy()[0])

    # Blend predictions with overlap handling. The default cosine window is
    # unchanged unless the caller opts into a Hann or Gaussian stitch.
    if stitch_window is None:
        stitch_weights = None
    elif stitch_window == "uniform":
        stitch_weights = np.ones((patch_size, patch_size), dtype=np.float64)
    elif stitch_window in ("hann", "gaussian"):
        stitch_weights = make_stitch_window(
            patch_size,
            patch_size,
            kind=stitch_window,
            min_weight=stitch_min_weight,
        )
    else:
        raise ValueError(
            "stitch_window must be None, 'uniform', 'hann', or 'gaussian', "
            f"got {stitch_window!r}"
        )
    blended = blend_predictions(
        features.shape[:2],
        windows,
        all_predictions,
        patch_size=patch_size,
        valid_mask=valid_mask,
        weights=stitch_weights,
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
        "--stitch-window",
        choices=["uniform", "hann", "gaussian"],
        default=None,
        help=(
            "Overlap-add window for sliding-window seams. "
            "Omit to keep the existing cosine blend."
        ),
    )
    parser.add_argument(
        "--stitch-min-weight",
        type=float,
        default=0.05,
        help="Floor for hann/gaussian stitch windows (default: 0.05)",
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
            stitch_window=args.stitch_window,
            stitch_min_weight=args.stitch_min_weight,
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
        "stitch_window": args.stitch_window,
        "stitch_min_weight": args.stitch_min_weight,
    }
    metadata_path = out_dir / "tta_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Wrote metadata: {metadata_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
