#!/usr/bin/env python3
"""
OOF Buffer-Stratum & Map-Area-Bias Error Audit CLI.

Stratifies OOF predictions into Core/Inner Buffer/Outer Buffer/Far Background
and computes Producer's/User's accuracy, map-area bias, and fold prevalence.

Supports both .tif (via rasterio, lazy import) and .npy inputs.

Usage:
    python scripts/audit_oof_errors.py \\
        --oof runs/exp-001/oof-probs.tif \\
        --gt data/raw/existing_faults.tif \\
        --folds data/processed/cv-spatial-v1.tif \\
        --threshold 0.5 \\
        --inner-radius 16 \\
        --outer-radius 32 \\
        --out-json runs/exp-001/oof-audit.json \\
        --out-md runs/exp-001/oof-audit.md
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from gems.error_audit import (
    audit_binary_predictions,
    audit_oof_by_fold,
    format_audit_markdown,
    sweep_omission_commission,
)


def load_raster_lazy(path: Path) -> np.ndarray:
    """
    Load raster from .tif (via rasterio, lazy import) or .npy.

    Parameters
    ----------
    path : Path
        Path to .tif or .npy file.

    Returns
    -------
    data : np.ndarray
        Loaded raster.
    """
    if path.suffix in ['.tif', '.tiff']:
        # Lazy import rasterio (not in base requirements)
        try:
            import rasterio
        except ImportError:
            print("ERROR: rasterio not installed. Install with: pip install rasterio", file=sys.stderr)
            sys.exit(1)

        with rasterio.open(path) as src:
            data = src.read(1)
        return data
    elif path.suffix == '.npy':
        return np.load(path)
    else:
        raise ValueError(f"Unsupported file extension: {path.suffix}. Use .tif or .npy.")


def main():
    parser = argparse.ArgumentParser(
        description="OOF buffer-stratum & map-area-bias error audit",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument('--oof', type=Path, required=True,
                        help='OOF probability map (.tif or .npy, float [0,1])')
    parser.add_argument('--gt', type=Path, required=True,
                        help='Ground-truth fault mask (.tif or .npy, bool or 0/1)')
    parser.add_argument('--folds', type=Path, default=None,
                        help='Fold map (.tif or .npy, int, 0-indexed, -1=invalid). '
                             'If not provided, single global audit is performed.')
    parser.add_argument('--threshold', type=float, default=0.5,
                        help='Binary threshold for predictions')
    parser.add_argument('--inner-radius', type=int, default=16,
                        help='Inner buffer radius in pixels')
    parser.add_argument('--outer-radius', type=int, default=32,
                        help='Outer buffer radius in pixels')
    parser.add_argument('--valid-mask', type=Path, default=None,
                        help='Valid study region mask (.tif or .npy, bool or 0/1). '
                             'If not provided, all pixels are considered valid.')
    parser.add_argument('--out-json', type=Path, default=None,
                        help='Output JSON audit report')
    parser.add_argument('--out-md', type=Path, default=None,
                        help='Output Markdown summary')
    parser.add_argument('--threshold-sweep', action='store_true',
                        help='Also compute omission/commission curves (thresholds 0.0 to 1.0, step 0.01)')

    args = parser.parse_args()

    # Load inputs
    print(f"Loading OOF probabilities from {args.oof}...")
    prob_map = load_raster_lazy(args.oof)

    print(f"Loading ground truth from {args.gt}...")
    gt_mask = load_raster_lazy(args.gt).astype(bool)

    fold_map = None
    if args.folds:
        print(f"Loading fold map from {args.folds}...")
        fold_map = load_raster_lazy(args.folds).astype(int)

    valid_mask = None
    if args.valid_mask:
        print(f"Loading valid mask from {args.valid_mask}...")
        valid_mask = load_raster_lazy(args.valid_mask).astype(bool)

    # Run audit
    if fold_map is not None:
        print(f"Running fold-by-fold audit (threshold={args.threshold}, "
              f"inner={args.inner_radius}px, outer={args.outer_radius}px)...")
        report = audit_oof_by_fold(
            prob_map, gt_mask, fold_map,
            threshold=args.threshold,
            valid_mask=valid_mask,
            inner_radius=args.inner_radius,
            outer_radius=args.outer_radius
        )
    else:
        print(f"Running global audit (threshold={args.threshold}, "
              f"inner={args.inner_radius}px, outer={args.outer_radius}px)...")
        pred_mask = prob_map >= args.threshold
        report = audit_binary_predictions(
            pred_mask, gt_mask,
            valid_mask=valid_mask,
            inner_radius=args.inner_radius,
            outer_radius=args.outer_radius
        )

    # Optionally sweep thresholds
    if args.threshold_sweep:
        print("Computing omission/commission curves...")
        thresholds = np.arange(0.0, 1.01, 0.01)
        curves = sweep_omission_commission(
            prob_map, gt_mask, thresholds,
            valid_mask=valid_mask,
            inner_radius=args.inner_radius,
            outer_radius=args.outer_radius
        )
        # Convert numpy arrays to lists for JSON serialization
        curves_serializable = {
            k: (v.tolist() if isinstance(v, np.ndarray) else v)
            for k, v in curves.items()
        }
        report['omission_commission_curves'] = curves_serializable

    # Write JSON
    if args.out_json:
        print(f"Writing JSON report to {args.out_json}...")
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_json, 'w') as f:
            json.dump(report, f, indent=2)

    # Write Markdown
    if args.out_md:
        print(f"Writing Markdown summary to {args.out_md}...")
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        md = format_audit_markdown(report)
        with open(args.out_md, 'w') as f:
            f.write(md)

    # Print summary to stdout
    print("\n" + "="*60)
    print(format_audit_markdown(report))
    print("="*60)

    print("\nAudit complete!")


if __name__ == '__main__':
    main()
