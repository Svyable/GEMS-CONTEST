#!/usr/bin/env python3
"""Build a clean, leak-free multi-model ensemble for GEMS final submission.

Takes 2-8 candidate models (each with OOF spatial folds + full-map GeoTIFF),
combines them using mean/weighted/logit_mean blending, and outputs:
  - Continuous blended full-map GeoTIFF
  - Binary thresholded GeoTIFF (using all-folds exact threshold on OOF)
  - Summary JSON with per-model and per-blend LOFO scores, weights, hashes

Weighted blending uses LOFO (leave-one-fold-out) weight fitting with L2
regularization toward equal weights to prevent winner-take-all collapse.
Threshold is calibrated on all five folds' OOF predictions to prevent leakage.

``--blend-mode {prob,logit,power,rank}`` is an opt-in path that fits simplex
weights in :mod:`gems.ensemble_blend`. ``--calibrate-temp`` additionally
fits a per-model logit temperature. Omitting both flags keeps the legacy
``--modes`` behavior unchanged.

Usage:
  finalize_ensemble.py \
    --model name=r18e20,oof=runs/r18e20-spatial-b16,full=submissions/final-r18e20.tif \
    --model name=r50e30,oof=runs/r50e30-spatial-b8,full=submissions/final-r50e30.tif \
    --fold-map data/processed/cv-spatial-v1.tif \
    --truth data/raw/existing_faults.tif \
    --modes mean weighted logit_mean \
    --out-prefix submissions/final-ens4 \
    --min-weight 0.1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import rasterio
from scipy.optimize import minimize

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from gems.calibration import exact_threshold_curve
from gems.data import sha256_file
from gems.ensemble import EnsembleMember, load_fold_predictions
from gems.ensemble_blend import apply_blend, fit_lofo_blend
from gems.submission import validate_submission

# Default parameters matching score_cv.py
ALPHA = 0.2
BETA = 0.8
RADIUS_PIXELS = 3.0
GRID = np.round(np.arange(0.0, 1.0005, 0.001), 6)


def parse_model_spec(spec: str) -> tuple[str, str, str]:
    """Parse 'name=X,oof=Y,full=Z' into (name, oof_dir, full_path)."""
    parts = {}
    for token in spec.split(","):
        if "=" not in token:
            raise ValueError(f"model spec must have key=value pairs: {spec}")
        key, value = token.split("=", 1)
        parts[key.strip()] = value.strip()
    
    if "name" not in parts or "oof" not in parts or "full" not in parts:
        raise ValueError(f"model spec must have name, oof, and full: {spec}")
    
    return parts["name"], parts["oof"], parts["full"]


def load_model(
    name: str, oof_dir: str, fold_ids: list[int], reference_path: str
) -> tuple[EnsembleMember, str]:
    """Load OOF predictions and full-map GeoTIFF for one model."""
    oof_path = Path(oof_dir)
    if not oof_path.exists():
        raise FileNotFoundError(f"OOF directory not found: {oof_dir}")
    
    # Load fold predictions using pattern
    pattern = oof_path / "fold-{fold}.tif"
    fold_predictions = load_fold_predictions(str(pattern), fold_ids, reference_path=reference_path)
    
    return EnsembleMember(name, fold_predictions)


def blend_mean(predictions: list[np.ndarray]) -> np.ndarray:
    """Equal-weight arithmetic mean."""
    return np.mean(predictions, axis=0)


def blend_logit_mean(predictions: list[np.ndarray], eps: float = 1e-7) -> np.ndarray:
    """Equal-weight average in clipped logit space, then sigmoid."""
    logits = []
    for pred in predictions:
        # Clip to avoid log(0) or log(1)
        clipped = np.clip(pred, eps, 1.0 - eps)
        logits.append(np.log(clipped / (1.0 - clipped)))
    
    mean_logit = np.mean(logits, axis=0)
    # Sigmoid
    return 1.0 / (1.0 + np.exp(-mean_logit))


def blend_weighted(
    predictions: list[np.ndarray], weights: np.ndarray
) -> np.ndarray:
    """Weighted combination."""
    result = np.zeros_like(predictions[0], dtype=np.float64)
    for i, pred in enumerate(predictions):
        result += weights[i] * pred
    return result


def fit_lofo_weights_regularized(
    members: list[EnsembleMember],
    fold_ids: list[int],
    truth: np.ndarray,
    fold_map: np.ndarray,
    valid_mask: np.ndarray,
    l2_lambda: float = 1.0,
    min_weight: float = 0.0,
) -> dict[int, np.ndarray]:
    """Fit LOFO weights with L2 regularization toward equal weights.
    
    For each fold k, fits weights on all other folds (j != k) to maximize
    the mean score, with L2 penalty toward equal weights to prevent collapse.
    """
    n_members = len(members)
    if n_members == 1:
        return {fold: np.array([1.0]) for fold in fold_ids}
    
    equal_weights = np.ones(n_members) / n_members
    lofo_weights = {}
    
    for target_fold in fold_ids:
        other_folds = [f for f in fold_ids if f != target_fold]
        if not other_folds:
            lofo_weights[target_fold] = equal_weights.copy()
            continue
        
        def objective(w: np.ndarray, folds_to_score: list[int]) -> float:
            """Negative mean score + L2 penalty toward equal weights."""
            # Normalize to simplex
            w_norm = np.abs(w) / (np.abs(w).sum() + 1e-12)
            
            # Compute scores on other folds
            scores = []
            for fold in folds_to_score:
                mask = valid_mask & (fold_map == fold)
                if not mask.any():
                    continue
                
                # Weighted blend
                predictions = [
                    np.asarray(m.fold_predictions[fold], dtype=np.float64)
                    for m in members
                ]
                blended = blend_weighted(predictions, w_norm)
                
                # Score with exact threshold curve
                curve = exact_threshold_curve(
                    blended,
                    truth,
                    valid_mask=mask,
                    alpha=ALPHA,
                    beta=BETA,
                    radius_pixels=RADIUS_PIXELS,
                )
                scores.append(curve.scores.max())
            
            mean_score = np.mean(scores) if scores else 0.0
            
            # L2 penalty toward equal weights
            penalty = l2_lambda * np.sum((w_norm - equal_weights) ** 2)
            
            # Return negative (we minimize, but want to maximize score)
            return -mean_score + penalty
        
        # Optimize with simplex constraint and optional min_weight bound
        bounds = [(min_weight, 1.0)] * n_members if min_weight > 0 else [(0, 1)] * n_members
        constraints = {"type": "eq", "fun": lambda w: np.abs(w).sum() - 1.0}
        
        result = minimize(
            objective,
            x0=equal_weights,
            args=(other_folds,),
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 100},
        )
        
        if result.success:
            w = np.abs(result.x)
            w = w / w.sum()  # Normalize
            lofo_weights[target_fold] = w
        else:
            # Fallback to equal weights
            lofo_weights[target_fold] = equal_weights.copy()
    
    return lofo_weights


def score_oof_lofo(
    members: list[EnsembleMember],
    fold_ids: list[int],
    truth: np.ndarray,
    fold_map: np.ndarray,
    valid_mask: np.ndarray,
    mode: str,
    weights_per_fold: dict[int, np.ndarray] | None = None,
) -> dict:
    """Score OOF predictions using LOFO evaluation (fold k scored with weights fit on other folds)."""
    fold_scores = {}
    
    for fold in fold_ids:
        mask = valid_mask & (fold_map == fold)
        if not mask.any():
            continue
        
        predictions = [
            np.asarray(m.fold_predictions[fold], dtype=np.float64)
            for m in members
        ]
        
        if mode == "mean":
            blended = blend_mean(predictions)
        elif mode == "logit_mean":
            blended = blend_logit_mean(predictions)
        elif mode == "weighted":
            if weights_per_fold is None:
                raise ValueError("weights required for mode='weighted'")
            blended = blend_weighted(predictions, weights_per_fold[fold])
        else:
            raise ValueError(f"unknown mode: {mode}")
        
        # Score with exact threshold curve
        curve = exact_threshold_curve(
            blended,
            truth,
            valid_mask=mask,
            alpha=ALPHA,
            beta=BETA,
            radius_pixels=RADIUS_PIXELS,
        )
        
        fold_scores[fold] = {
            "raw_score": float(curve.scores.max()),
            "threshold": float(curve.best_threshold),
        }
    
    scores = [v["raw_score"] for v in fold_scores.values()]
    return {
        "per_fold": fold_scores,
        "mean": float(np.mean(scores)),
        "std": float(np.std(scores)),
    }


def select_all_folds_threshold(
    members: list[EnsembleMember],
    fold_ids: list[int],
    truth: np.ndarray,
    fold_map: np.ndarray,
    valid_mask: np.ndarray,
    mode: str,
    weights_per_fold: dict[int, np.ndarray] | None = None,
) -> tuple[float, float]:
    """Find threshold maximizing mean score over all folds (same logic as finalize_threshold.py)."""
    curves = {}
    
    for fold in fold_ids:
        mask = valid_mask & (fold_map == fold)
        if not mask.any():
            continue
        
        predictions = [
            np.asarray(m.fold_predictions[fold], dtype=np.float64)
            for m in members
        ]
        
        if mode == "mean":
            blended = blend_mean(predictions)
        elif mode == "logit_mean":
            blended = blend_logit_mean(predictions)
        elif mode == "weighted":
            blended = blend_weighted(predictions, weights_per_fold[fold])
        else:
            raise ValueError(f"unknown mode: {mode}")
        
        curves[fold] = exact_threshold_curve(
            blended,
            truth,
            valid_mask=mask,
            alpha=ALPHA,
            beta=BETA,
            radius_pixels=RADIUS_PIXELS,
        )
    
    # Same threshold selection as finalize_threshold.py
    if not curves:
        raise ValueError("no valid folds for threshold calibration")
    
    # Candidates: 0.001 grid + each fold's best threshold
    cands = np.unique(np.concatenate([GRID, [c.best_threshold for c in curves.values()]]))
    cands = cands[np.isfinite(cands) & (cands >= 0)]
    
    # Score each candidate and pick best mean
    def score_at(curve, threshold):
        th = curve.thresholds
        idx = np.searchsorted(-th, -threshold, side="right") - 1
        if idx < 0:
            return float(curve.scores[0])
        return float(curve.scores[idx])
    
    means = np.array([np.mean([score_at(c, t) for c in curves.values()]) for t in cands])
    best_idx = int(np.argmax(means))
    
    return float(cands[best_idx]), float(means[best_idx])


def apply_binary_threshold(full_map: np.ndarray, threshold: float, valid: np.ndarray) -> np.ndarray:
    """Binarize with >= convention; refuse degenerate result."""
    out = (full_map >= threshold).astype(np.float32)
    out[~valid] = np.nan
    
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


def sha256_array(data: np.ndarray) -> str:
    """Compute SHA256 of numpy array."""
    return hashlib.sha256(data.tobytes()).hexdigest()


def _stitch_oof(member: EnsembleMember, fold_ids: list[int], fold_map: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Paste each fold's OOF probabilities onto the pixels that fold owns."""
    canvas = np.zeros(fold_map.shape, dtype=np.float64)
    for fold in fold_ids:
        mask = valid & (fold_map == fold)
        prediction = np.asarray(member.fold_predictions[fold], dtype=np.float64)
        if prediction.shape != fold_map.shape:
            raise ValueError(f"{member.name} fold {fold} shape does not match the fold map")
        canvas[mask] = prediction[mask]
    return canvas


def _finalize_lofo_blend(
    args: argparse.Namespace,
    members: list[EnsembleMember],
    model_specs: list[tuple[str, str, str]],
    full_maps: dict[str, np.ndarray],
    fold_ids: list[int],
    truth: np.ndarray,
    fold_map: np.ndarray,
    valid: np.ndarray,
    profile: dict,
) -> int:
    """Score and write one opt-in LOFO blend. Legacy ``--modes`` is not used."""
    if args.calibrate_temp and args.blend_mode != "logit":
        print("error: --calibrate-temp requires --blend-mode logit", file=sys.stderr)
        return 1

    print(f"\n=== LOFO blend mode: {args.blend_mode} ===")
    try:
        oof = np.stack(
            [_stitch_oof(member, fold_ids, fold_map, valid) for member in members],
            axis=0,
        )
        fold_masks = [(valid & (fold_map == fold)) for fold in fold_ids]
        fitted = fit_lofo_blend(
            oof,
            truth,
            fold_masks,
            mode=args.blend_mode,
            calibrate_temperature=bool(args.calibrate_temp),
            power=args.blend_power,
            alpha=ALPHA,
            beta=BETA,
            radius_pixels=RADIUS_PIXELS,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(
        f"OOF LOFO score: {fitted.mean_score:.6f} ± {fitted.std_score:.6f} "
        f"(aggregate {fitted.aggregate_oof_score:.6f})"
    )
    names = [member.name for member in members]
    print(
        "Full-data weights: "
        + ", ".join(f"{name}={weight:.3f}" for name, weight in zip(names, fitted.full_data_weights, strict=True))
    )
    if args.blend_mode == "logit":
        print(
            "Full-data temperatures: "
            + ", ".join(
                f"{name}={temp:.3f}" for name, temp in zip(names, fitted.full_data_temperatures, strict=True)
            )
        )
    print(f"Full-data threshold: {fitted.full_data_threshold:.4f}")

    full_stack = []
    for member in members:
        raster = np.array(full_maps[member.name], dtype=np.float64, copy=True)
        raster[~valid] = 0.0
        full_stack.append(raster)
    temperatures = fitted.full_data_temperatures if args.blend_mode == "logit" else None
    blended_full = apply_blend(
        np.stack(full_stack, axis=0),
        fitted.full_data_weights,
        mode=args.blend_mode,
        temperatures=temperatures,
        power=args.blend_power,
    )
    blended_full = np.clip(blended_full, 0.0, 1.0).astype(np.float32)
    blended_full[~valid] = np.nan
    threshold = float(fitted.full_data_threshold)
    try:
        thresholded_full = apply_binary_threshold(blended_full, threshold, valid)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    continuous_path = str(out_prefix) + ".tif"
    thresholded_path = str(out_prefix) + "-thr.tif"
    summary_path = str(out_prefix) + "-summary.json"
    profile.update(dtype="float32", count=1, nodata=np.nan, compress="deflate")

    print(f"\nWriting {continuous_path}...")
    with rasterio.open(continuous_path, "w", **profile) as dst:
        dst.write(blended_full, 1)
    print(f"Writing {thresholded_path}...")
    with rasterio.open(thresholded_path, "w", **profile) as dst:
        dst.write(thresholded_full, 1)

    print("\nValidating outputs...")
    for path in [continuous_path, thresholded_path]:
        report = validate_submission(path, args.truth)
        for warning in report.warnings:
            print(f"  {Path(path).name} WARNING: {warning}")
        for error in report.errors:
            print(f"  {Path(path).name} ERROR: {error}")
        if report.ok:
            print(f"  {Path(path).name} OK")
        else:
            print(f"  {Path(path).name} FAILED validation", file=sys.stderr)
            return 1

    inside = blended_full[valid & np.isfinite(blended_full)]
    inside_thr = thresholded_full[valid & np.isfinite(thresholded_full)]
    per_fold = {
        str(fold_ids[index]): {
            "raw_score": fold.score,
            "threshold": fold.threshold,
            "weights": fold.weights.tolist(),
            "temperatures": fold.temperatures.tolist(),
        }
        for index, fold in enumerate(fitted.folds)
    }
    summary = {
        "schema_version": 1,
        "best_mode": args.blend_mode,
        "models": [
            {"name": member.name, "oof_dir": oof_dir, "full_map": full_path}
            for member, (_, oof_dir, full_path) in zip(members, model_specs, strict=True)
        ],
        "per_mode_results": {
            args.blend_mode: {
                "mode": args.blend_mode,
                "oof_lofo": {
                    "per_fold": per_fold,
                    "mean": fitted.mean_score,
                    "std": fitted.std_score,
                },
                "threshold": threshold,
                "threshold_fit_mean": fitted.full_data_score,
                "aggregate_oof_score": fitted.aggregate_oof_score,
                "weights_per_fold": {
                    str(fold_ids[index]): fold.weights.tolist() for index, fold in enumerate(fitted.folds)
                },
                "full_data_weights": fitted.full_data_weights.tolist(),
                "full_data_temperatures": fitted.full_data_temperatures.tolist(),
                "calibrate_temperature": fitted.calibrate_temperature,
                "power": fitted.power,
            }
        },
        "lofo": {
            "mode": args.blend_mode,
            "mean": fitted.mean_score,
            "std": fitted.std_score,
            "aggregate_oof_score": fitted.aggregate_oof_score,
            "full_data_weights": fitted.full_data_weights.tolist(),
            "full_data_temperatures": fitted.full_data_temperatures.tolist(),
            "full_data_threshold": threshold,
            "full_data_score": fitted.full_data_score,
        },
        "threshold": threshold,
        "positive_fraction_in_valid": float(inside_thr.mean()),
        "continuous_range": [float(inside.min()), float(inside.max())],
        "inputs": {
            "fold_map_sha256": sha256_file(args.fold_map),
            "truth_sha256": sha256_file(args.truth),
            "model_full_maps_sha256": {
                name: sha256_file(full_path) for name, _, full_path in model_specs
            },
        },
        "outputs": {
            "continuous": {"path": continuous_path, "sha256": sha256_file(continuous_path)},
            "thresholded": {"path": thresholded_path, "sha256": sha256_file(thresholded_path)},
        },
    }
    print(f"\nWriting {summary_path}...")
    with open(summary_path, "w") as handle:
        json.dump(summary, handle, indent=2)
    print("\n=== Summary ===")
    print(f"Best mode: {args.blend_mode}")
    print(f"OOF LOFO score: {fitted.mean_score:.6f}")
    print(f"Threshold: {threshold:.4f}")
    print(f"Positive fraction: {summary['positive_fraction_in_valid']:.4f}")
    print(
        "Continuous range: "
        f"[{summary['continuous_range'][0]:.4f}, {summary['continuous_range'][1]:.4f}]"
    )
    print(f"Outputs: {continuous_path}, {thresholded_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--model",
        action="append",
        dest="models",
        required=True,
        help="Model spec: name=X,oof=Y,full=Z (repeatable, 2-8 models)",
    )
    parser.add_argument(
        "--fold-map",
        default="data/processed/cv-spatial-v1.tif",
        help="Fold assignment raster",
    )
    parser.add_argument(
        "--truth",
        default="data/raw/existing_faults.tif",
        help="Ground truth raster",
    )
    parser.add_argument(
        "--valid",
        help="Optional valid mask raster (defaults to truth's dataset_mask)",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["mean", "weighted", "logit_mean"],
        default=["mean"],
        help="Blending modes to evaluate (default: mean)",
    )
    parser.add_argument(
        "--blend-mode",
        choices=["prob", "logit", "power", "rank"],
        default=None,
        help=(
            "Opt-in LOFO blend (prob, logit, power, or rank). "
            "Omit to keep the legacy --modes path unchanged."
        ),
    )
    parser.add_argument(
        "--calibrate-temp",
        action="store_true",
        help="With --blend-mode logit, fit a per-model temperature on the other folds.",
    )
    parser.add_argument(
        "--blend-power",
        type=float,
        default=1.0,
        help="Exponent gamma for --blend-mode power (default: 1, matching prob).",
    )
    parser.add_argument(
        "--min-weight",
        type=float,
        default=0.0,
        help="Minimum weight per model for weighted mode (default: 0.0)",
    )
    parser.add_argument(
        "--l2-lambda",
        type=float,
        default=1.0,
        help="L2 regularization strength toward equal weights (default: 1.0)",
    )
    parser.add_argument(
        "--out-prefix",
        required=True,
        help="Output path prefix, e.g. submissions/final-ens4",
    )
    args = parser.parse_args()
    
    # Parse model specs
    if not args.models or len(args.models) < 2:
        print("error: at least 2 models required", file=sys.stderr)
        return 1
    if len(args.models) > 8:
        print("error: at most 8 models supported", file=sys.stderr)
        return 1
    if args.calibrate_temp and args.blend_mode != "logit":
        print("error: --calibrate-temp requires --blend-mode logit", file=sys.stderr)
        return 1

    model_specs = []
    for spec in args.models:
        try:
            model_specs.append(parse_model_spec(spec))
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
    
    # Load truth and fold map
    with rasterio.open(args.truth) as truth_src:
        truth = truth_src.read(1) > 0
        if args.valid:
            with rasterio.open(args.valid) as valid_src:
                valid = valid_src.read(1) > 0
        else:
            valid = truth_src.dataset_mask() > 0
        profile = truth_src.profile
        
        with rasterio.open(args.fold_map) as fold_src:
            if (fold_src.height, fold_src.width) != (truth_src.height, truth_src.width):
                print("error: fold-map shape mismatch", file=sys.stderr)
                return 1
            fold_map = fold_src.read(1).astype(np.int16)
    
    fold_ids = sorted(int(v) for v in np.unique(fold_map[valid]) if v >= 0)
    if len(fold_ids) < 2:
        print(f"error: need at least 2 folds, found {len(fold_ids)}", file=sys.stderr)
        return 1
    
    print(f"Found {len(fold_ids)} folds: {fold_ids}")
    
    # Load models
    members = []
    full_maps = {}
    for name, oof_dir, full_path in model_specs:
        print(f"Loading model '{name}'...")
        try:
            member = load_model(name, oof_dir, fold_ids, args.truth)
            members.append(member)
            
            # Load full map
            with rasterio.open(full_path) as src:
                if (src.height, src.width) != (truth.shape[0], truth.shape[1]):
                    raise ValueError(f"full-map shape mismatch: {full_path}")
                full_maps[name] = src.read(1).astype(np.float64)
            
        except (FileNotFoundError, ValueError, OSError) as e:
            print(f"error loading model '{name}': {e}", file=sys.stderr)
            return 1
    
    print(f"Loaded {len(members)} models")

    if args.blend_mode:
        return _finalize_lofo_blend(
            args,
            members,
            model_specs,
            full_maps,
            fold_ids,
            truth,
            fold_map,
            valid,
            profile,
        )

    # Evaluate each mode
    results = {}
    best_mode = None
    best_score = -np.inf
    
    for mode in args.modes:
        print(f"\n=== Evaluating mode: {mode} ===")
        
        weights_per_fold = None
        if mode == "weighted":
            print("Fitting LOFO weights with L2 regularization...")
            weights_per_fold = fit_lofo_weights_regularized(
                members,
                fold_ids,
                truth,
                fold_map,
                valid,
                l2_lambda=args.l2_lambda,
                min_weight=args.min_weight,
            )
            for fold in fold_ids:
                w = weights_per_fold[fold]
                print(f"  Fold {fold}: {', '.join(f'{m.name}={w[i]:.3f}' for i, m in enumerate(members))}")
        
        # Score OOF with LOFO
        oof_scores = score_oof_lofo(
            members, fold_ids, truth, fold_map, valid, mode, weights_per_fold
        )
        print(f"OOF LOFO score: {oof_scores['mean']:.6f} ± {oof_scores['std']:.6f}")
        
        # Find all-folds threshold
        threshold, fit_mean = select_all_folds_threshold(
            members, fold_ids, truth, fold_map, valid, mode, weights_per_fold
        )
        print(f"All-folds threshold: {threshold:.4f} (fit mean: {fit_mean:.6f})")
        
        results[mode] = {
            "mode": mode,
            "oof_lofo": oof_scores,
            "threshold": threshold,
            "threshold_fit_mean": fit_mean,
            "weights_per_fold": {
                str(k): v.tolist() for k, v in weights_per_fold.items()
            } if weights_per_fold else None,
        }
        
        if oof_scores["mean"] > best_score:
            best_score = oof_scores["mean"]
            best_mode = mode
    
    print(f"\n=== Best mode: {best_mode} (score: {best_score:.6f}) ===")
    
    # Build full-map blend with best mode
    print("\nBlending full maps...")
    best_result = results[best_mode]
    full_predictions = [full_maps[m.name] for m in members]
    
    if best_mode == "mean":
        blended_full = blend_mean(full_predictions)
    elif best_mode == "logit_mean":
        blended_full = blend_logit_mean(full_predictions)
    elif best_mode == "weighted":
        # For full map, use mean of LOFO weights (no single fold to target)
        all_weights = np.array([best_result["weights_per_fold"][str(f)] for f in fold_ids])
        mean_weights = all_weights.mean(axis=0)
        print(f"Full-map weights (mean of LOFO): {', '.join(f'{m.name}={mean_weights[i]:.3f}' for i, m in enumerate(members))}")
        blended_full = blend_weighted(full_predictions, mean_weights)
    
    blended_full = np.clip(blended_full, 0.0, 1.0).astype(np.float32)
    blended_full[~valid] = np.nan
    
    # Apply threshold
    threshold = best_result["threshold"]
    thresholded_full = apply_binary_threshold(blended_full, threshold, valid)
    
    # Write outputs
    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    
    continuous_path = str(out_prefix) + ".tif"
    thresholded_path = str(out_prefix) + "-thr.tif"
    summary_path = str(out_prefix) + "-summary.json"
    
    profile.update(dtype="float32", count=1, nodata=np.nan, compress="deflate")
    
    print(f"\nWriting {continuous_path}...")
    with rasterio.open(continuous_path, "w", **profile) as dst:
        dst.write(blended_full, 1)
    
    print(f"Writing {thresholded_path}...")
    with rasterio.open(thresholded_path, "w", **profile) as dst:
        dst.write(thresholded_full, 1)
    
    # Validate outputs
    print("\nValidating outputs...")
    for path in [continuous_path, thresholded_path]:
        report = validate_submission(path, args.truth)
        for warning in report.warnings:
            print(f"  {Path(path).name} WARNING: {warning}")
        for error in report.errors:
            print(f"  {Path(path).name} ERROR: {error}")
        if report.ok:
            print(f"  {Path(path).name} OK")
        else:
            print(f"  {Path(path).name} FAILED validation", file=sys.stderr)
            return 1
    
    # Compute summary
    inside = blended_full[valid & np.isfinite(blended_full)]
    inside_thr = thresholded_full[valid & np.isfinite(thresholded_full)]
    
    summary = {
        "schema_version": 1,
        "best_mode": best_mode,
        "models": [
            {"name": m.name, "oof_dir": oof_dir, "full_map": full_path}
            for m, (_, oof_dir, full_path) in zip(members, model_specs)
        ],
        "per_mode_results": results,
        "threshold": threshold,
        "positive_fraction_in_valid": float(inside_thr.mean()),
        "continuous_range": [float(inside.min()), float(inside.max())],
        "inputs": {
            "fold_map_sha256": sha256_file(args.fold_map),
            "truth_sha256": sha256_file(args.truth),
            "model_full_maps_sha256": {
                name: sha256_file(full_path)
                for name, _, full_path in model_specs
            },
        },
        "outputs": {
            "continuous": {
                "path": continuous_path,
                "sha256": sha256_file(continuous_path),
            },
            "thresholded": {
                "path": thresholded_path,
                "sha256": sha256_file(thresholded_path),
            },
        },
    }
    
    print(f"\nWriting {summary_path}...")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    
    print("\n=== Summary ===")
    print(f"Best mode: {best_mode}")
    print(f"OOF LOFO score: {best_score:.6f}")
    print(f"Threshold: {threshold:.4f}")
    print(f"Positive fraction: {summary['positive_fraction_in_valid']:.4f}")
    print(f"Continuous range: [{summary['continuous_range'][0]:.4f}, {summary['continuous_range'][1]:.4f}]")
    print(f"Outputs: {continuous_path}, {thresholded_path}")
    
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
