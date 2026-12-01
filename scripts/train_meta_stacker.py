#!/usr/bin/env python3
"""Train metric-aligned distance-kernel Bayes decoder & oriented spatial meta-stacker.

This script implements a 2nd-stage spatial meta-learner that exploits the distance-
weighted Tversky metric geometry to improve ensemble predictions through:
- Oriented ridge filters that amplify linear fault traces
- Distance-kernel features matching the Tversky tolerance geometry
- Low-DOF parametric decoder (Mode A) or full L2-regularized meta-stacker (Mode B)
- Strict leak-free LOFO evaluation on spatial cross-validation folds

usage:
  train_meta_stacker.py --oof-probs runs/wave1/fold-{k}.tif runs/wave2/fold-{k}.tif \\
      --full-map-probs runs/wave1/full.tif runs/wave2/full.tif \\
      --folds data/processed/cv-spatial-v1.tif \\
      --truth data/raw/existing_faults.tif \\
      --mode both \\
      --out-dir runs/meta-stacker \\
      --out-json runs/meta-stacker/lofo-results.json \\
      --out-tif-parametric runs/meta-stacker/full-parametric.tif \\
      --out-tif-stacker runs/meta-stacker/full-stacker.tif
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import rasterio

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from gems.calibration import binary_threshold, exact_threshold_curve
from gems.data import sha256_file
from gems.meta_stacker import evaluate_lofo_meta_stacker
from gems.submission import validate_submission


def expand_fold_patterns(
    patterns: list[str],
    fold_ids: list[int],
) -> list[list[Path]]:
    """Expand {k} patterns into actual fold file paths.

    Args:
        patterns: List of path patterns with {k} placeholder
        fold_ids: List of fold IDs to expand

    Returns:
        List of [fold_0_paths, fold_1_paths, ...] where each is a list of paths
        from each pattern
    """
    result = []
    for k in fold_ids:
        fold_paths = []
        for pattern in patterns:
            path = Path(pattern.replace("{k}", str(k)))
            if not path.exists():
                raise FileNotFoundError(f"Missing fold file: {path}")
            fold_paths.append(path)
        result.append(fold_paths)
    return result


def load_oof_prob_maps(
    oof_patterns: list[str],
    fold_map: np.ndarray,
    valid_mask: np.ndarray,
    reference_shape: tuple[int, int],
) -> list[np.ndarray]:
    """Load OOF probability maps and stitch them into full maps.

    Args:
        oof_patterns: List of path patterns with {k} placeholder
        fold_map: Fold assignment map (H, W)
        valid_mask: Valid region mask (H, W)
        reference_shape: Expected (height, width)

    Returns:
        List of stitched probability maps, one per pattern
    """
    fold_ids = sorted(int(f) for f in np.unique(fold_map[valid_mask]) if f >= 0)
    fold_paths_list = expand_fold_patterns(oof_patterns, fold_ids)

    n_models = len(oof_patterns)
    h, w = reference_shape

    # Initialize output maps
    stitched_maps = [np.full((h, w), np.nan, dtype=np.float32) for _ in range(n_models)]

    # Stitch each fold
    for k, fold_paths in zip(fold_ids, fold_paths_list):
        fold_mask = fold_map == k
        for model_idx, path in enumerate(fold_paths):
            with rasterio.open(path) as src:
                fold_probs = src.read(1).astype(np.float32)
                if fold_probs.shape != (h, w):
                    raise ValueError(f"Shape mismatch: {path} has {fold_probs.shape}, expected {(h, w)}")
                # Only copy where this fold applies
                stitched_maps[model_idx] = np.where(
                    fold_mask,
                    fold_probs,
                    stitched_maps[model_idx],
                )

    return stitched_maps


def save_probability_map(
    prob_map: np.ndarray,
    output_path: Path,
    profile: dict,
    valid_mask: np.ndarray | None = None,
) -> None:
    """Save a probability map as a GeoTIFF.

    Args:
        prob_map: Probability map (H, W)
        output_path: Output file path
        profile: Rasterio profile dict
        valid_mask: Optional valid region mask
    """
    if valid_mask is not None:
        prob_map = np.where(valid_mask, prob_map, np.nan)

    profile = profile.copy()
    profile.update(dtype="float32", count=1, nodata=np.nan)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(prob_map.astype(np.float32), 1)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--oof-probs",
        nargs="+",
        required=True,
        help="OOF probability map patterns with {k} placeholder (e.g., runs/wave1/fold-{k}.tif)",
    )
    parser.add_argument(
        "--full-map-probs",
        nargs="+",
        help="Full-map probability rasters (optional, same order as --oof-probs)",
    )
    parser.add_argument(
        "--folds",
        required=True,
        help="Fold map GeoTIFF with integer fold IDs",
    )
    parser.add_argument(
        "--truth",
        required=True,
        help="Ground truth binary fault mask",
    )
    parser.add_argument(
        "--mode",
        choices=["both", "parametric", "stacker"],
        default="both",
        help="Meta-stacker mode: parametric (low-DOF), stacker (full), or both",
    )
    parser.add_argument(
        "--out-dir",
        required=True,
        help="Output directory for results",
    )
    parser.add_argument(
        "--out-json",
        help="Output JSON file for LOFO results",
    )
    parser.add_argument(
        "--out-tif-parametric",
        help="Output GeoTIFF for parametric decoder full-map probability",
    )
    parser.add_argument(
        "--out-tif-stacker",
        help="Output GeoTIFF for meta-stacker full-map probability",
    )
    parser.add_argument(
        "--out-tif-parametric-binary",
        help="Output binary GeoTIFF for parametric decoder (thresholded)",
    )
    parser.add_argument(
        "--out-tif-stacker-binary",
        help="Output binary GeoTIFF for meta-stacker (thresholded)",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.2,
        help="Tversky alpha (FP penalty)",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=0.8,
        help="Tversky beta (FN penalty)",
    )
    parser.add_argument(
        "--radius-pixels",
        type=float,
        default=3.0,
        help="Distance kernel radius in pixels",
    )
    parser.add_argument(
        "--C",
        type=float,
        default=1.0,
        help="Inverse regularization strength for meta-stacker (smaller = stronger regularization)",
    )
    parser.add_argument(
        "--n-negative-samples",
        type=int,
        default=10000,
        help="Number of negative samples per fold for meta-stacker training",
    )
    parser.add_argument(
        "--validate-submission",
        action="store_true",
        help="Validate binary outputs against submission template",
    )
    parser.add_argument(
        "--template",
        help="Submission template GeoTIFF for validation",
    )

    args = parser.parse_args()

    # Load ground truth and fold map
    with rasterio.open(args.truth) as src:
        truth = src.read(1) > 0
        valid_mask = src.dataset_mask() > 0
        profile = src.profile

    with rasterio.open(args.folds) as src:
        fold_map = src.read(1).astype(np.int16)

    h, w = truth.shape

    # Load OOF probability maps
    print(f"Loading {len(args.oof_probs)} OOF probability map patterns...")
    oof_prob_maps = load_oof_prob_maps(
        args.oof_probs,
        fold_map,
        valid_mask,
        reference_shape=(h, w),
    )

    # Run LOFO evaluation
    print(f"Running LOFO evaluation with mode={args.mode}...")
    result = evaluate_lofo_meta_stacker(
        prob_maps=oof_prob_maps,
        truth=truth,
        fold_map=fold_map,
        valid_mask=valid_mask,
        mode=args.mode,  # type: ignore
        alpha=args.alpha,
        beta=args.beta,
        radius_pixels=args.radius_pixels,
        n_negative_samples=args.n_negative_samples,
        C=args.C,
    )

    # Print results
    print("\n" + "=" * 80)
    print("LOFO Meta-Stacker Results")
    print("=" * 80)
    print(f"Baseline (mean ensemble) LOFO:  {result.baseline_lofo:.6f}")
    if args.mode in ("both", "parametric"):
        print(f"Parametric decoder LOFO:        {result.parametric_lofo:.6f}")
        delta_p = result.parametric_lofo - result.baseline_lofo
        print(f"  Δ vs baseline:                 {delta_p:+.6f}")
        print(f"  Helped folds:                  {result.helped_folds_parametric}")
    if args.mode in ("both", "stacker"):
        print(f"Full meta-stacker LOFO:         {result.stacker_lofo:.6f}")
        delta_s = result.stacker_lofo - result.baseline_lofo
        print(f"  Δ vs baseline:                 {delta_s:+.6f}")
        print(f"  Helped folds:                  {result.helped_folds_stacker}")
    print("=" * 80)

    # Save JSON results
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "schema_version": 1,
        "method": "metric-aligned distance-kernel Bayes decoder & oriented spatial meta-stacker",
        "mode": args.mode,
        "lofo_scores": {
            "baseline_mean_ensemble": result.baseline_lofo,
            "parametric_decoder": result.parametric_lofo if args.mode in ("both", "parametric") else None,
            "meta_stacker": result.stacker_lofo if args.mode in ("both", "stacker") else None,
        },
        "per_fold_scores": {
            "baseline": result.per_fold_baseline,
            "parametric": result.per_fold_parametric if args.mode in ("both", "parametric") else {},
            "stacker": result.per_fold_stacker if args.mode in ("both", "stacker") else {},
        },
        "helped_folds": {
            "parametric": result.helped_folds_parametric if args.mode in ("both", "parametric") else [],
            "stacker": result.helped_folds_stacker if args.mode in ("both", "stacker") else [],
        },
        "parametric_params": (
            {
                "w_raw": result.final_parametric_params.w_raw,
                "w_blur": result.final_parametric_params.w_blur,
                "w_ridge": result.final_parametric_params.w_ridge,
                "w_aniso": result.final_parametric_params.w_aniso,
                "threshold": result.final_parametric_params.threshold,
            }
            if result.final_parametric_params is not None
            else None
        ),
        "hyperparameters": {
            "alpha": args.alpha,
            "beta": args.beta,
            "radius_pixels": args.radius_pixels,
            "C": args.C,
            "n_negative_samples": args.n_negative_samples,
        },
        "inputs": {
            "oof_probs": args.oof_probs,
            "full_map_probs": args.full_map_probs,
            "folds": args.folds,
            "truth": args.truth,
        },
    }

    out_json = Path(args.out_json) if args.out_json else out_dir / "lofo-results.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved LOFO results to {out_json}")

    # Save full-map probability maps if requested
    saved_outputs = []

    if args.out_tif_parametric and result.full_map_parametric_prob is not None:
        out_path = Path(args.out_tif_parametric)
        save_probability_map(result.full_map_parametric_prob, out_path, profile, valid_mask)
        saved_outputs.append(("parametric_prob", out_path))
        print(f"Saved parametric decoder probability map to {out_path}")

    if args.out_tif_stacker and result.full_map_stacker_prob is not None:
        out_path = Path(args.out_tif_stacker)
        save_probability_map(result.full_map_stacker_prob, out_path, profile, valid_mask)
        saved_outputs.append(("stacker_prob", out_path))
        print(f"Saved meta-stacker probability map to {out_path}")

    # Threshold and save binary outputs if requested
    if args.out_tif_parametric_binary and result.full_map_parametric_prob is not None:
        out_path = Path(args.out_tif_parametric_binary)
        # Compute best threshold on full map
        curve = exact_threshold_curve(
            result.full_map_parametric_prob,
            truth,
            valid_mask=valid_mask,
            alpha=args.alpha,
            beta=args.beta,
            radius_pixels=args.radius_pixels,
        )
        best_threshold = curve.best_threshold
        binary_map = binary_threshold(result.full_map_parametric_prob, best_threshold)
        save_probability_map(binary_map, out_path, profile, valid_mask)
        saved_outputs.append(("parametric_binary", out_path))
        print(f"Saved parametric decoder binary map to {out_path} (threshold={best_threshold:.4f})")

        # Validate submission if requested
        if args.validate_submission:
            if not args.template:
                print("WARNING: --template required for submission validation")
            else:
                report = validate_submission(out_path, args.template)
                if report.ok:
                    print("  ✓ Submission validation passed")
                else:
                    print("  ✗ Submission validation failed:")
                    for error in report.errors:
                        print(f"    ERROR: {error}")

    if args.out_tif_stacker_binary and result.full_map_stacker_prob is not None:
        out_path = Path(args.out_tif_stacker_binary)
        # Compute best threshold on full map
        curve = exact_threshold_curve(
            result.full_map_stacker_prob,
            truth,
            valid_mask=valid_mask,
            alpha=args.alpha,
            beta=args.beta,
            radius_pixels=args.radius_pixels,
        )
        best_threshold = curve.best_threshold
        binary_map = binary_threshold(result.full_map_stacker_prob, best_threshold)
        save_probability_map(binary_map, out_path, profile, valid_mask)
        saved_outputs.append(("stacker_binary", out_path))
        print(f"Saved meta-stacker binary map to {out_path} (threshold={best_threshold:.4f})")

        # Validate submission if requested
        if args.validate_submission:
            if not args.template:
                print("WARNING: --template required for submission validation")
            else:
                report = validate_submission(out_path, args.template)
                if report.ok:
                    print("  ✓ Submission validation passed")
                else:
                    print("  ✗ Submission validation failed:")
                    for error in report.errors:
                        print(f"    ERROR: {error}")

    # Add output paths and checksums to summary
    summary["outputs"] = {
        name: {"path": str(path), "sha256": sha256_file(path)}
        for name, path in saved_outputs
    }

    # Update JSON with output info
    out_json.write_text(json.dumps(summary, indent=2) + "\n")

    print("\nMeta-stacker training complete!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
