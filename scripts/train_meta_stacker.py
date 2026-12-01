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

  train_meta_stacker.py --oof-tifs runs/oof_a.tif runs/oof_b.tif \\
      --aux-npy outputs/lidar.npy outputs/macrostrat.npy outputs/ridges.npy outputs/comcat.npy \\
      --folds data/processed/cv-spatial-v1.tif \\
      --truth data/raw/existing_faults.tif \\
      --full-map-preds runs/full_a.tif runs/full_b.tif \\
      --out-tif runs/meta/full.tif \\
      --out-json runs/meta/metrics.json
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
from gems.meta_stacker import (
    GBMStackerConfig,
    evaluate_lofo_meta_stacker,
    evaluate_spatial_lofo_gbm,
)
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


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--oof-probs",
        nargs="+",
        help="Distance-kernel mode: OOF probability patterns with {k} (runs/wave1/fold-{k}.tif)",
    )
    parser.add_argument(
        "--oof-tifs",
        nargs="+",
        help="GBM mode: stitched OOF probability GeoTIFFs, or patterns containing {k}",
    )
    parser.add_argument(
        "--oof-npz",
        nargs="+",
        help="GBM mode: npz files with array 'probs' (M,H,W) or 'prob' (H,W)",
    )
    parser.add_argument(
        "--aux-npy",
        nargs="+",
        help="Optional auxiliary prior stacks (.npy, (H,W) or (C,H,W))",
    )
    parser.add_argument(
        "--aux-tif",
        nargs="+",
        help="Optional auxiliary prior stacks (GeoTIFF, one channel per band)",
    )
    parser.add_argument(
        "--known-faults-tif",
        help="Optional known-fault mask. Those pixels are dropped from training and from the headline score.",
    )
    parser.add_argument(
        "--ridge-nms",
        action="store_true",
        help="Also score oriented ridge NMS inside the frozen threshold mask",
    )
    parser.add_argument("--neg-ratio", type=float, default=3.0, help="Negatives per positive pixel")
    parser.add_argument(
        "--hard-neg-fraction",
        type=float,
        default=0.5,
        help="Fraction of negatives drawn from high-logit false positives",
    )
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20260922)
    parser.add_argument(
        "--backend",
        choices=["auto", "lightgbm", "hist_gradient_boosting"],
        default="auto",
        help="auto uses LightGBM when installed, else sklearn HistGradientBoosting",
    )
    parser.add_argument(
        "--full-map-preds",
        nargs="+",
        help="Full-map base rasters (same count and order as the OOF models) for a submission GeoTIFF",
    )
    parser.add_argument(
        "--out-tif",
        help="GBM mode: float32 probability GeoTIFF (full-map preds if given, else stitched LOFO)",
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
        help="Output directory for the distance-kernel meta-stacker",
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
        help="Submission template GeoTIFF for validation and for the GBM probability grid",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    gbm = bool(args.oof_npz or args.oof_tifs)
    if gbm and args.oof_probs:
        parser.error("pass either --oof-probs or --oof-npz/--oof-tifs, not both")
    if gbm:
        return run_gbm_cli(args, parser)
    if not args.oof_probs:
        parser.error("provide --oof-probs or --oof-npz/--oof-tifs")
    if not args.out_dir:
        parser.error("--out-dir is required with --oof-probs")
    return run_distance_kernel(args)


def run_distance_kernel(args: argparse.Namespace) -> int:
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


def run_gbm_cli(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    """5-fold spatial LOFO LightGBM / HistGradientBoosting pixel meta-stacker."""
    if args.neg_ratio < 0:
        parser.error("--neg-ratio must be >= 0")
    if not 0.0 <= args.hard_neg_fraction <= 1.0:
        parser.error("--hard-neg-fraction must be in [0, 1]")
    if args.n_estimators < 1:
        parser.error("--n-estimators must be >= 1")
    if not args.out_json and not args.out_dir:
        parser.error("provide --out-json or --out-dir")

    truth, truth_valid, profile = _read_mask(args.truth)
    with rasterio.open(args.folds) as src:
        fold_map = src.read(1).astype(np.int32)
    if fold_map.shape != truth.shape:
        parser.error("--folds shape does not match --truth")
    valid = truth_valid
    if args.template:
        _template, template_valid, template_profile = _read_mask(args.template)
        if template_valid.shape != truth.shape:
            parser.error("--template shape does not match --truth")
        valid = valid & template_valid
        profile = template_profile

    base = _load_gbm_base(args, fold_map, truth.shape, parser)
    aux = _load_aux(args, truth.shape, parser)
    known = None
    if args.known_faults_tif:
        known_raw, _known_valid, _known_profile = _read_mask(args.known_faults_tif)
        if known_raw.shape != truth.shape:
            parser.error("--known-faults-tif shape does not match --truth")
        known = known_raw

    full_base = None
    if args.full_map_preds:
        full_base = _load_plain_stack(args.full_map_preds, truth.shape, parser, "full-map")
        if full_base.shape[0] != base.shape[0]:
            parser.error("--full-map-preds count must match the number of OOF models")
        if not args.out_tif:
            parser.error("--out-tif is required with --full-map-preds")

    config = GBMStackerConfig(
        neg_ratio=args.neg_ratio,
        hard_neg_fraction=args.hard_neg_fraction,
        n_estimators=args.n_estimators,
        learning_rate=args.learning_rate,
        max_depth=args.max_depth,
        seed=args.seed,
        alpha=args.alpha,
        beta=args.beta,
        radius_pixels=args.radius_pixels,
        backend=args.backend,
        use_ridge_nms=bool(args.ridge_nms),
    )
    result = evaluate_spatial_lofo_gbm(
        base,
        truth,
        fold_map,
        aux=aux,
        valid_mask=valid,
        known_faults=known,
        config=config,
        full_base_probs=full_base,
    )
    out_json = Path(args.out_json) if args.out_json else Path(args.out_dir) / "gbm-lofo.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "schema_version": 1,
        "method": "spatial-lofo-lightgbm-histgradientboosting",
        "backend": result.backend,
        "leakage": (
            "Each fold is fit only on the other folds. lofo_score_mean freezes the "
            "distance-weighted Tversky threshold on those folds and scores it once on "
            "the held-out fold. oracle_sweep_score_mean refits the threshold on the "
            "held-out fold and is a fit score."
        ),
        "metric": {
            "alpha": args.alpha,
            "beta": args.beta,
            "radius_pixels": args.radius_pixels,
        },
        "lofo_score_mean": result.lofo_score_mean,
        "oracle_sweep_score_mean": result.oracle_sweep_score_mean,
        "ridge_nms_score_mean": result.ridge_nms_score_mean,
        "known_faults_applied": known is not None,
        "per_fold": result.per_fold,
        "feature_names": list(result.feature_names),
        "feature_importances": result.feature_importances,
        "hyperparameters": {
            "neg_ratio": args.neg_ratio,
            "hard_neg_fraction": args.hard_neg_fraction,
            "n_estimators": args.n_estimators,
            "learning_rate": args.learning_rate,
            "max_depth": args.max_depth,
            "seed": args.seed,
            "backend": args.backend,
            "ridge_nms": bool(args.ridge_nms),
        },
    }
    prob_to_write = result.full_map_prob if result.full_map_prob is not None else result.stitched_prob
    if args.out_tif:
        out_tif = Path(args.out_tif)
        save_probability_map(prob_to_write, out_tif, profile, valid)
        summary["outputs"] = {"probability": {"path": str(out_tif), "sha256": sha256_file(out_tif)}}
        print(f"wrote {out_tif}")
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"backend={result.backend} lofo_score={result.lofo_score_mean:.4f} "
        f"oracle_sweep={result.oracle_sweep_score_mean:.4f} json={out_json}"
    )
    return 0


def _read_mask(path: str) -> tuple[np.ndarray, np.ndarray, dict]:
    with rasterio.open(path) as src:
        array = src.read(1)
        valid = src.dataset_mask() > 0
        nodata = src.nodata
        profile = src.profile.copy()
    values = np.asarray(array)
    if nodata is not None and np.isfinite(nodata):
        valid = valid & ~np.isclose(values.astype(np.float64), float(nodata))
    mask = np.asarray(values) > 0
    return mask, valid, profile


def _load_gbm_base(args, fold_map, shape, parser) -> np.ndarray:
    arrays: list[np.ndarray] = []
    if args.oof_tifs:
        for pattern in args.oof_tifs:
            if "{k}" in pattern:
                arrays.append(_stitch_pattern(pattern, fold_map, shape))
            else:
                band, _profile = _read_float(pattern, shape, parser)
                arrays.append(band)
    if args.oof_npz:
        for path in args.oof_npz:
            with np.load(path) as data:
                if "probs" in data.files:
                    probs = np.asarray(data["probs"], dtype=np.float32)
                elif "prob" in data.files:
                    probs = np.asarray(data["prob"], dtype=np.float32)
                else:
                    parser.error(f"{path} must contain 'probs' or 'prob'")
            if probs.ndim == 2:
                probs = probs[None, :, :]
            if probs.ndim != 3 or probs.shape[1:] != shape:
                parser.error(f"{path} shape {probs.shape} does not match the truth grid {shape}")
            for index in range(probs.shape[0]):
                arrays.append(probs[index])
    if not arrays:
        parser.error("no OOF probability maps were loaded")
    return np.stack(arrays, axis=0).astype(np.float32)


def _stitch_pattern(pattern: str, fold_map: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    fold_ids = sorted(int(value) for value in np.unique(fold_map) if int(value) >= 0)
    stitched = np.full(shape, np.nan, dtype=np.float32)
    for fold_id in fold_ids:
        path = Path(pattern.replace("{k}", str(fold_id)))
        if not path.is_file():
            raise SystemExit(f"missing fold file: {path}")
        with rasterio.open(path) as src:
            band = src.read(1).astype(np.float32)
        if band.shape != shape:
            raise SystemExit(f"{path} shape {band.shape} != {shape}")
        stitched = np.where(fold_map == fold_id, band, stitched)
    return stitched


def _read_float(path: str, shape: tuple[int, int], parser) -> tuple[np.ndarray, dict]:
    with rasterio.open(path) as src:
        band = src.read(1).astype(np.float32)
        profile = src.profile.copy()
        nodata = src.nodata
    if band.shape != shape:
        parser.error(f"{path} shape {band.shape} != {shape}")
    if nodata is not None and np.isfinite(nodata):
        band = np.where(np.isclose(band, float(nodata)), np.nan, band)
    return band, profile


def _load_plain_stack(paths: list[str], shape, parser, label: str) -> np.ndarray:
    bands = []
    for path in paths:
        band, _profile = _read_float(path, shape, parser)
        bands.append(band)
    if not bands:
        parser.error(f"no {label} rasters were loaded")
    return np.stack(bands, axis=0).astype(np.float32)


def _load_aux(args, shape, parser) -> np.ndarray | None:
    channels: list[np.ndarray] = []
    if args.aux_npy:
        for path in args.aux_npy:
            array = np.load(path)
            array = np.asarray(array, dtype=np.float32)
            if array.ndim == 2:
                array = array[None, :, :]
            if array.ndim != 3 or array.shape[1:] != shape:
                parser.error(f"{path} shape {array.shape} does not match the truth grid {shape}")
            for index in range(array.shape[0]):
                channels.append(array[index])
    if args.aux_tif:
        for path in args.aux_tif:
            with rasterio.open(path) as src:
                if (src.height, src.width) != shape:
                    parser.error(f"{path} shape {(src.height, src.width)} != {shape}")
                for band in range(1, src.count + 1):
                    channels.append(src.read(band).astype(np.float32))
    if not channels:
        return None
    return np.stack(channels, axis=0)


if __name__ == "__main__":
    raise SystemExit(main())
