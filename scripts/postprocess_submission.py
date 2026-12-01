#!/usr/bin/env python3
"""Post-process OOF predictions with hysteresis + component pruning.

Performs strict leave-one-fold-out evaluation comparing single-threshold
calibration against dual-threshold hysteresis + small-component pruning.
Optionally writes post-processed full-map GeoTIFF validated against template.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import rasterio

from gems.data import raster_alignment_errors, sha256_file
from gems.postprocess import apply_postprocess, evaluate_lofo_postprocess
from gems.submission import validate_submission


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Post-process predictions with leak-free LOFO hysteresis evaluation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Evaluate OOF with auto-detected truth and folds:
  %(prog)s --oof-prob run/oof.tif --out-json run/postprocess-report.json

  # Full workflow with custom paths and full-map output:
  %(prog)s --oof-prob run/oof.tif \\
           --full-map-prob run/full-map.tif \\
           --folds data/processed/cv-spatial-v1.tif \\
           --truth data/raw/existing_faults.tif \\
           --out-json run/postprocess-report.json \\
           --out-tif run/full-map-postprocessed.tif
""",
    )
    parser.add_argument(
        "--oof-prob",
        required=True,
        help="Stitched OOF probability raster (each pixel predicted by holdout model)",
    )
    parser.add_argument(
        "--full-map-prob",
        help="Full-map probability raster to post-process for submission (optional)",
    )
    parser.add_argument(
        "--folds",
        default="data/processed/cv-spatial-v1.tif",
        help="Spatial fold map (default: %(default)s)",
    )
    parser.add_argument(
        "--truth",
        default="data/raw/existing_faults.tif",
        help="Ground truth labels (default: %(default)s)",
    )
    parser.add_argument(
        "--template",
        help="Submission template for validation (default: same as --truth)",
    )
    parser.add_argument(
        "--out-json",
        required=True,
        help="Output JSON report with LOFO comparison",
    )
    parser.add_argument(
        "--out-tif",
        help="Output post-processed full-map GeoTIFF (requires --full-map-prob)",
    )
    parser.add_argument(
        "--connectivity",
        type=int,
        default=2,
        choices=[1, 2],
        help="Connectivity: 1=4-connected, 2=8-connected (default: %(default)s)",
    )

    args = parser.parse_args()

    # Validate input paths
    oof_path = Path(args.oof_prob)
    if not oof_path.exists():
        print(f"Error: OOF probability file not found: {oof_path}", file=sys.stderr)
        return 1

    truth_path = Path(args.truth)
    if not truth_path.exists():
        print(f"Error: Truth file not found: {truth_path}", file=sys.stderr)
        return 1

    fold_path = Path(args.folds)
    if not fold_path.exists():
        print(f"Error: Fold map not found: {fold_path}", file=sys.stderr)
        return 1

    # Check full-map if provided
    full_map_path = None
    if args.full_map_prob:
        full_map_path = Path(args.full_map_prob)
        if not full_map_path.exists():
            print(f"Error: Full-map probability file not found: {full_map_path}", file=sys.stderr)
            return 1

    # Require --out-tif only when --full-map-prob is provided
    if args.out_tif and not full_map_path:
        print("Error: --out-tif requires --full-map-prob", file=sys.stderr)
        return 1

    # Template defaults to truth
    template_path = Path(args.template) if args.template else truth_path

    # Load arrays
    print(f"Loading OOF probabilities: {oof_path}")
    with rasterio.open(oof_path) as src:
        oof_prob = src.read(1).astype(np.float32)
        oof_valid = src.dataset_mask() > 0

    print(f"Loading truth: {truth_path}")
    errors = raster_alignment_errors(truth_path, oof_path)
    if errors:
        print(f"Error: Truth/OOF alignment mismatch: {'; '.join(errors)}", file=sys.stderr)
        return 1

    with rasterio.open(truth_path) as src:
        truth = (src.read(1) == 1).astype(bool)
        truth_valid = src.dataset_mask() > 0

    print(f"Loading fold map: {fold_path}")
    errors = raster_alignment_errors(truth_path, fold_path)
    if errors:
        print(f"Error: Truth/fold map alignment mismatch: {'; '.join(errors)}", file=sys.stderr)
        return 1

    with rasterio.open(fold_path) as src:
        fold_map = src.read(1).astype(np.int32)

    # Valid evaluation mask: truth-valid AND oof-valid AND finite OOF probs
    valid_mask = truth_valid & oof_valid & np.isfinite(oof_prob)

    # Run LOFO evaluation
    print("Running leave-one-fold-out evaluation...")
    report = evaluate_lofo_postprocess(
        oof_prob,
        truth,
        fold_map,
        valid_mask,
        connectivity=args.connectivity,
    )

    # Add metadata
    report["inputs"] = {
        "oof_prob": str(oof_path),
        "truth": str(truth_path),
        "folds": str(fold_path),
        "oof_prob_sha256": sha256_file(oof_path),
        "truth_sha256": sha256_file(truth_path),
        "folds_sha256": sha256_file(fold_path),
    }
    report["connectivity"] = args.connectivity

    # Write JSON report
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, sort_keys=False, allow_nan=False) + "\n")
    print(f"\nReport written to: {out_json}")

    # Print summary
    print("\n" + "=" * 70)
    print("LOFO Evaluation Summary")
    print("=" * 70)
    print(f"Baseline (single threshold):  {report['baseline_mean']:.6f} ± {report['baseline_std']:.6f}")
    print(f"Post-processed (hysteresis):  {report['postproc_mean']:.6f} ± {report['postproc_std']:.6f}")
    print(f"Delta (mean improvement):     {report['delta_mean']:+.6f}")
    print(f"Folds helped:                 {report['helped_folds']}/{report['total_folds']}")
    print()
    print("Final tuned parameters (all folds):")
    print(f"  high threshold:  {report['final_params']['high']:.4f}")
    print(f"  low threshold:   {report['final_params']['low']:.4f}")
    print(f"  min component:   {report['final_params']['min_area']} pixels")
    print(f"  fit score:       {report['final_params']['fit_score']:.6f}")
    print("=" * 70)

    # Process full-map if provided
    if full_map_path and args.out_tif:
        print(f"\nLoading full-map probabilities: {full_map_path}")
        errors = raster_alignment_errors(truth_path, full_map_path)
        if errors:
            print(
                f"Warning: Truth/full-map alignment mismatch: {'; '.join(errors)}",
                file=sys.stderr,
            )

        with rasterio.open(full_map_path) as src:
            full_prob = src.read(1).astype(np.float32)
            full_profile = src.profile.copy()
            full_valid = src.dataset_mask() > 0

        # Apply post-processing with final tuned parameters
        final_params = report["final_params"]
        print("Applying post-processing to full map...")
        postprocessed = apply_postprocess(
            full_prob,
            low=final_params["low"],
            high=final_params["high"],
            min_area=final_params["min_area"],
            valid_mask=full_valid,
            connectivity=args.connectivity,
        )

        # Convert to float32 probability and preserve nodata convention
        output = np.where(full_valid, postprocessed.astype(np.float32), np.nan)

        # Write output GeoTIFF
        out_tif = Path(args.out_tif)
        out_tif.parent.mkdir(parents=True, exist_ok=True)

        out_profile = full_profile.copy()
        out_profile.update(
            dtype="float32",
            count=1,
            nodata=np.nan,
            compress="deflate",
        )

        with rasterio.open(out_tif, "w", **out_profile) as dst:
            dst.write(output, 1)

        print(f"Post-processed full map written to: {out_tif}")

        # Validate against template
        print(f"Validating submission against template: {template_path}")
        validation = validate_submission(out_tif, template_path)

        if validation.ok:
            print("✓ Validation passed")
            if validation.warnings:
                print("Warnings:")
                for warning in validation.warnings:
                    print(f"  - {warning}")
        else:
            print("✗ Validation failed", file=sys.stderr)
            for error in validation.errors:
                print(f"  ERROR: {error}", file=sys.stderr)
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
