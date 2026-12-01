#!/usr/bin/env python3
"""Fit one binary threshold on spatial OOF folds and apply it to the full map.

This is the final-submission step for the LOFO-threshold decision (s21 in the
experiment log): the spatial CV of the *same* config the full map was trained
with supplies five out-of-fold probability rasters. The threshold maximizes
the mean exact fit score over all five folds (the all-folds analogue of
``scripts/queue/lofo_calibrate_view.py``, which fits on four and scores the
fifth), using the same candidate set: a 0.001 grid plus each fold's own exact
best threshold. The full-map raster is then binarized with the ``>=``
convention; NaN stays NaN outside the valid region.

The honest evidence for thresholding is the LOFO file, not the fit scores
written here. Read ``RUN_DIR/scores/lofo-spatial.json`` (calibrated vs raw)
before choosing a thresholded submission.

usage:
  finalize_threshold.py --run-dir runs/X --fold-map data/processed/cv-spatial-v1.tif \
      --truth data/raw/existing_faults.tif --full-map submissions/full.tif \
      --output submissions/full-thr.tif --output-json runs/X/final-threshold.json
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

from gems.calibration import ThresholdCurve, binary_threshold, exact_threshold_curve
from gems.data import sha256_file

GRID = np.round(np.arange(0.0, 1.0005, 0.001), 6)


def score_at(curve: ThresholdCurve, threshold: float) -> float:
    """Exact fit score of ``pred >= threshold`` read off a descending curve."""
    th = curve.thresholds
    idx = np.searchsorted(-th, -threshold, side="right") - 1
    if idx < 0:
        return float(curve.scores[0])
    return float(curve.scores[idx])


def select_threshold(curves: dict[int, ThresholdCurve]) -> tuple[float, float]:
    """Return (threshold, mean fit score) maximizing the mean over every fold."""
    if not curves:
        raise ValueError("need at least one fold curve")
    cands = np.unique(np.concatenate([GRID, [c.best_threshold for c in curves.values()]]))
    cands = cands[np.isfinite(cands) & (cands >= 0)]
    means = np.array([np.mean([score_at(c, t) for c in curves.values()]) for t in cands])
    best = int(np.argmax(means))
    return float(cands[best]), float(means[best])


def apply_threshold(full_map: np.ndarray, threshold: float, valid: np.ndarray) -> np.ndarray:
    """Binarize inside ``valid``; refuse a degenerate (empty or full) result."""
    out = binary_threshold(full_map, threshold).astype(np.float32)
    inside = out[valid & np.isfinite(out)]
    if inside.size == 0:
        raise ValueError("full map has no finite values inside the valid region")
    positives = int(inside.sum())
    if positives == 0 or positives == inside.size:
        raise ValueError(
            f"threshold {threshold} makes the map constant inside the valid region "
            f"({positives} of {inside.size} pixels positive); refusing a degenerate submission"
        )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", required=True, help="spatial CV run with fold-{k}.tif")
    parser.add_argument("--fold-map", required=True)
    parser.add_argument("--truth", required=True)
    parser.add_argument("--full-map", required=True, help="train-on-all probability raster")
    parser.add_argument("--output", required=True)
    parser.add_argument("--output-json", required=True)
    args = parser.parse_args()

    run = Path(args.run_dir)
    with rasterio.open(args.truth) as src:
        gt = src.read(1) > 0
        valid = src.dataset_mask() > 0
    with rasterio.open(args.fold_map) as src:
        folds = src.read(1).astype(np.int16)
    ids = sorted(int(v) for v in np.unique(folds[valid]) if v >= 0)
    if len(ids) < 2:
        raise SystemExit(f"fold map has {len(ids)} spatial folds; need at least 2")

    curves: dict[int, ThresholdCurve] = {}
    for k in ids:
        path = run / f"fold-{k}.tif"
        if not path.exists():
            raise SystemExit(f"missing fold prediction {path}")
        with rasterio.open(path) as src:
            pred = src.read(1).astype(np.float64)
        mask = valid & (folds == k) & np.isfinite(pred)
        curves[k] = exact_threshold_curve(pred, gt, valid_mask=mask)

    threshold, fit_mean = select_threshold(curves)

    with rasterio.open(args.full_map) as src:
        full = src.read(1).astype(np.float64)
        profile = src.profile
    if full.shape != gt.shape:
        raise SystemExit(f"full map shape {full.shape} != truth shape {gt.shape}")
    out = apply_threshold(full, threshold, valid)

    profile.update(dtype="float32", count=1, nodata=np.nan)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(args.output, "w", **profile) as dst:
        dst.write(out, 1)

    inside = out[valid & np.isfinite(out)]
    summary = {
        "schema_version": 1,
        "method": "all-folds exact threshold: maximize mean exact_threshold_curve fit "
        "over every spatial fold (0.001 grid + per-fold best); apply with >=",
        "threshold": threshold,
        "fit_mean_all_folds": fit_mean,
        "fit_note": "fit scores, not held-out evidence; see scores/lofo-spatial.json",
        "per_fold_fit_at_threshold": {str(k): score_at(c, threshold) for k, c in curves.items()},
        "per_fold_best_threshold": {str(k): c.best_threshold for k, c in curves.items()},
        "positive_fraction_in_valid": float(inside.mean()),
        "inputs": {
            "run_dir": str(run),
            "fold_map_sha256": sha256_file(args.fold_map),
            "full_map_sha256": sha256_file(args.full_map),
        },
        "output": {"path": args.output, "sha256": sha256_file(args.output)},
    }
    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_json).write_text(json.dumps(summary, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: summary[k]
                for k in ("threshold", "fit_mean_all_folds", "positive_fraction_in_valid")
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
