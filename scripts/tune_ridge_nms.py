#!/usr/bin/env python3
"""Leave-one-fold-out comparison of threshold, hysteresis, and oriented ridge NMS.

Compares three post-processors on stitched out-of-fold probabilities:

* a single global threshold (exact distance-weighted Tversky curve)
* dual-threshold hysteresis plus small-component pruning
* that hysteresis mask thinned by structure-tensor ridge NMS

Parameters for each held-out fold are chosen only on the other folds. The
report is a JSON summary of held-out scores, not a leaderboard submission.

Examples:
  python scripts/tune_ridge_nms.py \\
      --oof-prob runs/exp/oof.npy \\
      --labels data/raw/existing_faults.npy \\
      --folds data/processed/cv-spatial-v1.npy \\
      --out-json runs/exp/ridge-nms.json

  python scripts/tune_ridge_nms.py \\
      --oof-prob runs/exp/oof.tif \\
      --labels data/raw/existing_faults.tif \\
      --folds data/processed/cv-spatial-v1.tif \\
      --out-json runs/exp/ridge-nms.json \\
      --t-high 0.4 0.6 --t-low 0.3 0.5 --min-area 0 10
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from gems.data import sha256_file
from gems.postprocess import compare_lofo_ridge_methods


def load_raster(path: Path) -> np.ndarray:
    """Load one band from ``.npy`` or ``.tif``/``.tiff`` (rasterio, lazy import)."""
    suffix = path.suffix.lower()
    if suffix in {".tif", ".tiff"}:
        try:
            import rasterio
        except ImportError:
            print(
                "ERROR: rasterio is required to read GeoTIFF inputs.",
                file=sys.stderr,
            )
            raise SystemExit(1) from None
        with rasterio.open(path) as src:
            return src.read(1)
    if suffix == ".npy":
        return np.load(path)
    raise ValueError(f"Unsupported raster extension {suffix!r}. Use .npy, .tif, or .tiff.")


def _as_labels(array: np.ndarray) -> np.ndarray:
    """Fault pixels are exactly 1, matching the other submission post-process CLIs."""
    return np.asarray(array) == 1


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "LOFO comparison of raw threshold vs hysteresis vs hysteresis "
            "+ oriented ridge NMS"
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--oof-prob", type=Path, required=True, help="OOF probability raster")
    parser.add_argument("--labels", type=Path, required=True, help="Binary fault labels (1 = fault)")
    parser.add_argument(
        "--folds",
        type=Path,
        required=True,
        help="Integer fold-id raster. Negative ids are ignored.",
    )
    parser.add_argument(
        "--valid-mask",
        type=Path,
        default=None,
        help="Optional evaluation mask (nonzero = valid). Intersected with finite OOF pixels.",
    )
    parser.add_argument("--out-json", type=Path, required=True, help="Summary JSON path")
    parser.add_argument("--t-high", type=float, nargs="+", default=[0.4, 0.5, 0.6, 0.7])
    parser.add_argument("--t-low", type=float, nargs="+", default=[0.2, 0.3, 0.4, 0.5])
    parser.add_argument("--min-area", type=int, nargs="+", default=[0, 5, 20])
    parser.add_argument("--half-width", type=float, nargs="+", default=[1.0, 1.5])
    parser.add_argument("--redilate-radius", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--alpha", type=float, default=0.2)
    parser.add_argument("--beta", type=float, default=0.8)
    parser.add_argument("--radius-pixels", type=float, default=3.0)
    parser.add_argument("--connectivity", type=int, choices=(1, 2), default=2)
    parser.add_argument("--grad-sigma", type=float, default=1.5)
    parser.add_argument("--window-sigma", type=float, default=3.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    for label, path in (
        ("OOF probabilities", args.oof_prob),
        ("labels", args.labels),
        ("folds", args.folds),
    ):
        if not path.exists():
            print(f"Error: {label} not found: {path}", file=sys.stderr)
            return 1
    if args.valid_mask is not None and not args.valid_mask.exists():
        print(f"Error: valid mask not found: {args.valid_mask}", file=sys.stderr)
        return 1

    print(f"Loading OOF probabilities: {args.oof_prob}")
    oof_prob = np.asarray(load_raster(args.oof_prob), dtype=np.float64)
    print(f"Loading labels: {args.labels}")
    labels = _as_labels(load_raster(args.labels))
    print(f"Loading folds: {args.folds}")
    folds = np.asarray(load_raster(args.folds), dtype=np.int32)
    if oof_prob.shape != labels.shape or oof_prob.shape != folds.shape:
        print(
            "Error: oof-prob, labels, and folds must have the same shape, "
            f"got {oof_prob.shape}, {labels.shape}, {folds.shape}",
            file=sys.stderr,
        )
        return 1

    valid = np.isfinite(oof_prob)
    if args.valid_mask is not None:
        print(f"Loading valid mask: {args.valid_mask}")
        extra = np.asarray(load_raster(args.valid_mask))
        if extra.shape != oof_prob.shape:
            print(
                f"Error: valid mask shape {extra.shape} != {oof_prob.shape}",
                file=sys.stderr,
            )
            return 1
        valid &= extra != 0
    if not valid.any():
        print("Error: valid mask is empty", file=sys.stderr)
        return 1

    print("Running leave-one-fold-out comparison...")
    report = compare_lofo_ridge_methods(
        oof_prob,
        labels,
        folds,
        t_high_values=tuple(args.t_high),
        t_low_values=tuple(args.t_low),
        min_area_values=tuple(args.min_area),
        half_width_values=tuple(args.half_width),
        redilate_radius_values=tuple(args.redilate_radius),
        alpha=args.alpha,
        beta=args.beta,
        radius_pixels=args.radius_pixels,
        valid_mask=valid,
        connectivity=args.connectivity,
        grad_sigma=args.grad_sigma,
        window_sigma=args.window_sigma,
    )
    report["inputs"] = {
        "oof_prob": str(args.oof_prob),
        "labels": str(args.labels),
        "folds": str(args.folds),
        "valid_mask": None if args.valid_mask is None else str(args.valid_mask),
        "oof_prob_sha256": sha256_file(args.oof_prob),
        "labels_sha256": sha256_file(args.labels),
        "folds_sha256": sha256_file(args.folds),
        "shape": list(oof_prob.shape),
    }
    report["grid"] = {
        "t_high": list(args.t_high),
        "t_low": list(args.t_low),
        "min_area": list(args.min_area),
        "half_width": list(args.half_width),
        "redilate_radius": list(args.redilate_radius),
        "alpha": args.alpha,
        "beta": args.beta,
        "radius_pixels": args.radius_pixels,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Report written to: {args.out_json}")
    print(
        f"raw threshold:     {report['raw_mean']:.6f} ± {report['raw_std']:.6f}\n"
        f"hysteresis:        {report['hysteresis_mean']:.6f} ± {report['hysteresis_std']:.6f}\n"
        f"hysteresis + NMS:  {report['hysteresis_nms_mean']:.6f} ± "
        f"{report['hysteresis_nms_std']:.6f}\n"
        f"delta NMS - raw:   {report['delta_nms_minus_raw']:+.6f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
