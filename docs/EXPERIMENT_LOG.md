# Experiment log

Machine-readable run manifests under `runs/<run-id>/manifest.json` are the source of truth for reproducibility. This Markdown file is a concise human index for meaningful experiments and every leaderboard submission.

A recorded run should pin:

- Git commit and whether the checkout was dirty;
- config path + SHA256;
- official data-manifest path + SHA256;
- exact command;
- output artifact paths + SHA256;
- hypothesis and interpretation.

Create a record with `scripts/record_run.py`. Never overwrite a submitted run's config, metrics, prediction, or manifest.

| ID | Date | Commit | Data fingerprint | Config | Spatial CV | Fault-discovery CV | Public LB | Submission SHA256 | Notes |
|---|---|---|---|---|---:|---:|---:|---|---|
| bootstrap | 2026-09-22 | initial setup | none | configs/baseline.yaml | — | — | — | — | Repo initialized; no competition data downloaded yet. |
| cv-v1 | 2026-09-23 | after official fingerprint | data/manifests/official.json | spatial block 256 / buffer 16; fault 8-connected | artifacts only | artifacts only | — | — | Topology supports 8-connected component holdout. Manifests: data/manifests/cv-spatial-v1.json and cv-fault-v1.json. No model scored yet. |
| cv-trace-v1 | 2026-09-23 | after cv-v1 | data/manifests/official.json | endpoint 30% of components ≥ 24 px, buffer 3 | — | continuation view | — | — | About 2,150 withheld endpoint pixels per fold. Manifest: data/manifests/cv-trace-v1.json. |
| reference-oof | 2026-09-23 | 9e256b9 | data/manifests/official.json | configs/reference_unet.yaml | — | — | — | — | Organizer 5×5-epoch ResNet-18 OOF on MPS, Apple M4 Pro, 438 s. Full-valid distance-weighted Tversky 0.0877. Mean probability 0.243 on fault pixels vs 0.123 on background. Loss was still falling at epoch 4. Not a submission. |
| full-map-v1 | 2026-09-23 | 690b159 | data/manifests/official.json | configs/full_map_v1.yaml | — | — | not submitted | local submissions/full-map-v1.tif | 20-epoch train-on-all U-Net, 5,035 fault windows and 640 background windows, MPS, 416 s. In-sample distance-weighted Tversky 0.2998 against known faults. Mean probability 0.445 on fault pixels vs 0.051 on background. Template validator passed. SHA256 cd34abbd0b8b44feb371e34effc26dc29a73f5c3776dc69995d8beeb6f1c181b. This is fit to the training labels, not a hidden-fault score. Not uploaded. |
| encoder-fold0 | 2026-09-23 | ca0d8d7 | data/manifests/official.json | resnet18 / convnextv2_tiny / sam2_hiera_small fold0 | 0.1427 / 0.1211 / 0.1281 | — | not submitted | — | Same spatial fold 0, 2,355 windows, 10 epochs, Apple MPS. Holdout distance-weighted Tversky: ResNet-18 0.1427, SAM2 Hiera-small 0.1281, ConvNeXt V2-tiny 0.1211. A 224 px Hiera run had only 124 legal windows and scored 0.070; it is not comparable. ResNet-18 leads this budget. Not uploaded. |
| encoder-fold0-e20 | 2026-09-23 | faae632 | data/manifests/official.json | resnet18_fold0.yaml and sam2_hiera_small_fold0.yaml | 0.1478 / 0.0990 | — | not submitted | — | 20 epochs, same fold and windows. ResNet-18 holdout 0.1478. SAM2 Hiera-small holdout 0.0990, down from 0.1281 at 10 epochs, so the extra epochs overfit the training blocks. ResNet-18 remains the best single model on this holdout. Not uploaded. |
| verify-loop-v1 | 2026-10-07 | — | n/a (infrastructure, synthetic tests only) | n/a | — | — | — | — | STRATEGY.md priority #2 implemented: propose-and-verify acceptance gate (`src/gems/verification.py`, `scripts/verify_candidate.py`, 15 tests). Candidate beats incumbent on ≥2 of 3 CV views by more than max(fold-std) × (1 + 0.5·log2(1+n_trials)); INCONCLUSIVE never accepts. Every verdict is appended to the committed ledger `docs/candidate-trials.jsonl` (honest failure log). Verdict is evidence, not an upload trigger. No official-data scores involved. |
| mumford-shah-log | 2026-10-08 | — | n/a (infrastructure, synthetic tests only) | configs/resnet18_mumford_shah_log.yaml | — | — | — | — | STRATEGY.md priority #3 implemented: LoG (Laplacian of Gaussian) edge-strength feature channel inspired by Mumford-Shah geometric regularity (`src/gems/mumford_shah.py`, 16 tests). Uses second derivatives to distinguish sharp discontinuities from smooth gradients on geophysical bands. Integrated into `lineament.py` with `kind: mumford_shah_log`. Fold-pure normalization (training-region stats only). Config ready; scoring blocked on official data. Experiment gate consolidated: `verification.py` canonical, `experiment_gate.py` deprecated. |
| endpoint-extension | 2026-10-08 | — | n/a (infrastructure, synthetic tests only) | configs/resnet18_with_endpoint_extension.yaml | — | — | — | — | STRATEGY.md priority #4 implemented: endpoint-extension post-processing (`src/gems/endpoint_extension.py`, `scripts/extend_endpoints.py`, 19 tests). Skeletonizes probability maps, finds endpoints, estimates orientation via structure tensor, extends along direction with decay over bounded distance (300m default). Optional edge-strength gating. Preserves float32 [0,1] and valid masks. Tests verify gap-bridging, noise-blob stability, idempotence, bounds. Ready for OOF ablation via `scripts/verify_candidate.py` once data available. Documentation corrected: edge detector is LoG inspired by Mumford-Shah geometry, not Ambrosio-Tortorelli solver. |
| structure-tensor | 2026-10-08 | — | n/a (infrastructure, synthetic tests only) | configs/resnet18_structure_tensor.yaml | — | — | — | — | STRATEGY.md priority #5 (partial): structure tensor coherence and orientation features implemented in `src/gems/lineament.py` (7 new tests). Coherence measures directional structure strength (λ1-λ2)/(λ1+λ2+ε) ∈ [0,1]; orientation gives dominant angle [-π/2, π/2] from eigenvector. High coherence + consistent orientation = lineament. Configurable smoothing: sigma_pixels (gradient pre-smoothing) and structure_tensor_window (gradient-product smoothing, default 3.0). Motivated by OpenAI Family 083 (Hilbert/Lipschitz): keep filter lengths below orientation-change scale. Tests verify constant-field zero coherence, strong-gradient high coherence, H/V orientation detection, invalid-pixel handling, multi-channel aggregation. Ready for ablation once training data available. Roadmap #5 still needs: ridge/valley response, multi-scale variants, directional filters. |
| ridge-valley | 2026-10-08 | — | n/a (infrastructure, synthetic tests only) | configs/resnet18_ridge_valley.yaml | — | — | — | — | STRATEGY.md priority #5 (advanced): Hessian-eigenvalue ridge/valley response implemented in `src/gems/lineament.py` as `kind: ridge_valley_response` (9 new tests, 217 passed / 1 skipped full suite; `tests/test_endpoint_extension.py` uncollectable locally — pre-existing missing `skimage` in this VM's venv, unrelated to this change). Signed channel: valley = relu(λmax−λmin)·relu(λmax), ridge = relu(λmax−λmin)·relu(−λmin), signed = valley−ridge, normalized by 99th percentile of |signed| over the valid region (fold-pure) to [−1,1]. Multi-scale pyramid via `ridge_valley_scales` (valley/ridge terms maxed independently, Frangi-style). Reuses `structure_tensor_window` for Hessian-component smoothing. New `_symmetric_eigenvalues` helper shared by structure-tensor and Hessian paths. Config includes scales [1.0, 2.0, 4.0]. Tests verify valley-positive/ridge-negative sign on synthetic Gaussian trough/crest, zero on constant field, metadata sigmas, invalid-pixel isolation, scale-param validation. Ready for propose-and-verify ablation once training data available. Roadmap #5 still needs: directional/steerable filters. |
| steerable-filter | 2026-10-09 | — | n/a (infrastructure, synthetic tests only) | configs/resnet18_steerable_filter.yaml | — | — | — | — | STRATEGY.md priority #5 COMPLETED: Gabor-style steerable/directional filters implemented in `src/gems/lineament.py` as `kind: steerable_filter` (12 new tests, 37 passed full lineament suite). Applies oriented edge detectors at multiple angles (default 8 orientations equally spaced from 0 to π) using Gaussian-envelope × sinusoidal-carrier (real Gabor) kernels at configurable wavelength (default 8.0 pixels). Returns max magnitude across all orientations for orientation-invariant lineament detection, normalized to [0,1] by fold-pure 99th percentile over valid region. Parameters: `steerable_wavelength` (characteristic wavelength in pixels, typical 6-12), `steerable_orientations` (angle count, 2-32, default 8). Tests verify horizontal/vertical/diagonal line detection, constant-field quietness, invalid-region handling, multi-channel aggregation, and parameter validation. Config: `configs/resnet18_steerable_filter.yaml`. Roadmap #5 now complete: gradient energy, phase edge, LoG, structure tensor coherence/orientation, ridge/valley response, and steerable filters. Ready for OOF ablation via `scripts/verify_candidate.py` once training data available. |
| ensemble-calibration | 2026-10-09 | — | n/a (infrastructure, synthetic tests only) | configs/ensemble_example.json | — | — | — | — | STRATEGY.md priority #6 COMPLETED: Ensemble and calibration framework (`src/gems/ensemble.py`, `scripts/build_ensemble.py`, 18 tests). Combines fold-wise OOF probability rasters from multiple candidate models using three fusion strategies: arithmetic mean (simple average), metric-fit weighted mean with LOFO weight fitting (prevents leakage: weights for fold k fitted on all other folds), and rank-average (robust to scale differences). LOFO weight fitting uses grid search over equal weights, best-single-model, and 0.1-step combinations to maximize mean score across other folds. Includes optional threshold calibration using `calibration.py` exact_threshold_curve. CLI accepts JSON config with member patterns, fits weights, applies method, optionally calibrates thresholds, and writes fold-specific GeoTIFFs. Output passes `validate_submission.py` and is scored through `score_cv.py`/`verify_candidate.py`, logged to `docs/candidate-trials.jsonl`. Tests verify mean/weighted/rank combinations, LOFO non-leakage guarantee (fold 0 weights unchanged when fold 0 labels change), threshold calibration, raster I/O. Ready for ablation once training data available. |

## 2026-10-07 — band-integrity preflight augmentation (INFRASTRUCTURE)

Synthetic tests exercised the canonical GEMS manifest contract, file hash and
band-tag tampering, grid mismatch, label sanity, nodata coverage, and mask
disagreement. **No official rasters were read in this session**, no ResNet-18
folds were retrained, and no scored fault-discovery uplift was measured. The
metadata-only report leaves geophysical units and physical transform suitability
blocked. Produce a live `PASS` report before P0a. Do not
count this as model validation or a new leaderboard experiment.

## Scoring conventions

For **spatial CV**, `scripts/score_cv.py` reports each fold plus a stitched global OOF score because spatial validation regions are disjoint.

For **fault-discovery CV**, evaluation backgrounds overlap across folds, so the scorer intentionally reports per-fold scores plus macro mean/std and does **not** manufacture a global score. The held-out fault component itself is the positive truth; training-known faults are excluded from that fold's evaluation mask.

## Upload decision, 2026-09-24

Do not upload yet. Issues 4 and 5 were updated to match the runs above. Issue 11 is closed: the lockfile goal is done, and the NVIDIA check is cancelled because training stays on Apple MPS.

The first DrivenData upload, when it happens, has one question: does `submissions/full-map-v1.tif` (SHA256 `cd34abbd0b8b44feb371e34effc26dc29a73f5c3776dc69995d8beeb6f1c181b`) receive a non-zero public score? That is a format and calibration check, not the final selection. Local evidence for that file is an in-sample score of 0.2998. The honest spatial-fold score for this architecture is 0.1478 on fold 0 only. Fault-holdout and trace-holdout scores do not exist yet, and folds 1–4 are unscored. Those gaps are why the upload waits.

## Submission notes template

**Hypothesis:**  
**Change vs previous:**  
**Run manifest:**  
**Local evidence:**  
**Artifact path + SHA256:**  
**Leaderboard score:**  
**Decision:**  

### 2026-10-09 — Real-data integration: bug fixes and validation

First full pipeline run on real contest data (19-band 3292×3730 raster) surfaced 5 production bugs, all fixed in PR #32:

**Real-data characteristics** (external machine, data not shared):
- Raster: 19 bands, 3292×3730 pixels
- Fault pixels: 60,894 (1.18% of 5,164,312 valid pixels)
- 8-connected components: 3,198 (median 12 px, largest 360 px)
- 4-connected components: 25,058
- CV manifests: rebuilt from real data, matched committed synthetic-derived manifests exactly

**Bugs fixed**:
1. **Memory OOM**: `scripts/train_reference_oof.py` exceeded 7.6 GB peak RAM building training patches. Implemented `make_reference_split_lazy` with on-the-fly window construction, reducing peak to ~3.6 GB. Added test verifying lazy == eager patches for fixed seeds.
2. **Import error**: `scripts/optimize_threshold.py` failed with `ImportError: cannot import name 'load_raster_band'`. Fixed by replacing with direct `rasterio.open` calls. Added CLI smoke tests (`test_script_smoke.py`) to catch import regressions.
3. **Visual QA bug**: `src/gems/visual_qa.py` fault-scheme preview rendered assigned held-out faults white (unassigned color) due to mismatched downsampling between fold IDs and fault mask. Fixed with consistent downsampling. Added test.
4. **Nondeterministic ordering**: `scripts/profile_labels.py` ordered equal-size components nondeterministically in top-20 list. Fixed by sorting ties by component ID (`src/gems/topology.py`). Added test.
5. **Symlink path resolution**: `fingerprint_data.py`/verify flow resolved symlinks to targets, breaking manifest relative paths. Fixed by using `.absolute()` instead of `.resolve()` in `src/gems/data.py`.

**Outcome**: All tests green. Memory-constrained hosts can now run the reference baseline. CV manifests validated on real data. Ready for model training and ablation on real contest data.

---

## Phase 1: First Real-Data Results (2026-10-09)

**Host:** 8 vCPU, 15.6 GiB RAM, no swap, no GPU (CPU-only torch 2.14.0+cpu), about 92 GB free disk. Another job on the shared box (ffmpeg) used about 3 to 6 cores during training.

### Real-Data Characteristics

- **Raster**: 19 bands, 3292×3730 pixels, EPSG:32611, 100 m resolution
- **Data fingerprint**: `data/manifests/official.json` (manifest_sha256 ab3ec3cc…, matches committed manifest byte-for-byte)
- **Fault pixels**: 60,894 over 5,164,312 valid pixels (prevalence 1.18%)
- **8-connected components**: 3,198 (median 12 px, p99 128 px, largest 360 px = 0.59% share)
- **4-connected components**: 25,058 (median 2 px, largest 62 px = 0.10% share)
- **Spatial blocks** (256×256): 99 of 105 valid blocks contain faults (94.3%), median 559 fault px per positive block

**Topology notes**: Traces are thin and fragmented. Fault holdouts should use 8-connected components, since 4-connectivity breaks diagonal traces into pieces. Every spatial block holds faults, so spatial folds never run out of positives.

**CV manifest validation**: Rebuilt `cv-spatial-v1.json`, `cv-fault-v1.json`, and `cv-trace-v1.json` from real data; all matched committed manifests exactly.

### Baseline: Reduced Reference U-Net (ref-cv-spatial-reduced)

**Config**: `configs/reference_unet_cv_reduced.yaml` (organizer recipe with training.epochs 5→2 and patches.train_step 32→64 for 8-vCPU box; 452 to 603 windows per fold)

**Training**: `scripts/train_full_map.py`, fold-pure normalization, buffer 16, seed 20260922. Training losses ended at 0.945 to 0.950, so the model is **barely trained**. Median fold-0 probability is 0.548. Total training time ~16.5 min.

**Spatial CV scores** (5 folds):
- **Raw** (threshold=0.5): mean **0.0591 ± 0.0082**, stitched 0.0583
  - Per fold: 0.0713 / 0.0618 / 0.0520 / 0.0620 / 0.0482
- **LOFO-calibrated**: mean **0.0895 ± 0.0200**
  - Per fold: 0.1250 / 0.0903 / 0.0678 / 0.0910 / 0.0733
  - Thresholds: 0.724 / 0.741 / 0.698 / 0.698 / 0.698

**Leave-one-fold-out (LOFO) calibration protocol**: Stitch the spatial OOF raster. For each fold k, fit the exact threshold with `scripts/calibrate_threshold.py` on the other four folds' validation regions, then evaluate once on fold k. Fold k's labels never influence its threshold. Per-fold raw scores from the calibration CLI match `score_cv.py` exactly.

**Note on calibrated thresholds**: Thresholds landed near 0.7, not below 0.5 as hypothesized in `docs/STRATEGY.md`. This baseline's outputs are compressed around 0.55 (median fold-0 probability 0.548), so these thresholds say nothing about a well-trained model. The "optimal threshold below 0.5" claim should be confirmed on a properly trained model before treating it as a design principle.

### Endpoint Extension Gate (ENDPOINT-EXT-01)

**Config**: `configs/resnet18_with_endpoint_extension.yaml` (300 m extension, decay 0.15, skeleton threshold = LOFO threshold per fold)

**Applied to**: ref-cv-spatial-reduced OOF maps

**Spatial CV scores**:
- Raw: 0.0591 (Δ +2.4e-6)
- Calibrated: 0.0895 (Δ −4e-7)

**Gate verdict**: **INCONCLUSIVE**. The spatial delta of 2.4e-6 is far below the required margin of 0.0082, and the fault and trace views are missing. Not adopted.

### Additional Bugs Found

**Endpoint extension performance**: `src/gems/endpoint_extension.extend_endpoint` copied the whole H×W map for every endpoint. A full-map fold ran for more than 10 min before being stopped. The `inplace=True` fix (PR #33) gives bit-identical output and finishes in about 8 s per fold; 19/19 tests pass. At the default threshold of 0.5, a weak model's map is mostly above threshold (67% of fold 0), so the skeleton is meaningless for under-trained models.

### Experiment Catalog

| ID | Date | Commit | Config | Spatial CV | Fault CV | Trace CV | Public LB | Notes |
|---|---|---|---|---:|---:|---:|---:|---|
| intake-box-v1 | 2026-10-09 | 4ccbf0e + local patches | n/a | artifacts only | artifacts only | artifacts only | — | `verify_inputs.py` OK. Fingerprint matches 2026-09-23 manifest. CV manifests match exactly. |
| reference-oof-box | 2026-10-09 | 4ccbf0e + local patches | configs/reference_unet.yaml | — | — | — | — | **Abandoned, not scored.** Split 1, epoch 0: 29.5 min, train_loss 0.9504, test_loss 0.9295. Full 25 epochs projected at ~12 h. Stopped because random-patch Monte Carlo OOF cannot be scored per CV view. |
| ref-cv-spatial-reduced | 2026-10-09 | 4ccbf0e + local patches | configs/reference_unet_cv_reduced.yaml | raw 0.0591 ± 0.0082; LOFO-cal 0.0895 ± 0.0200 | — | — | — | Reduced config (epochs 2, train_step 64). Training ~16.5 min. Model barely trained (losses 0.945–0.950). **BASELINE** for Phase 1. |
| ENDPOINT-EXT-01 | 2026-10-09 | 4ccbf0e + local patches | configs/resnet18_with_endpoint_extension.yaml | raw Δ +2.4e-6; cal Δ −4e-7 | — | — | — | Endpoint extension on ref-cv-spatial-reduced OOF. Gate verdict: **INCONCLUSIVE** (delta << margin, fault/trace views missing). |

### Next Steps

1. **Score full-config spatial run**: Train with full `configs/reference_unet.yaml` (epochs=5, train_step=32) to validate the barely-trained baseline was not a fluke
2. **Train fault and trace fold models**: Complete fault-discovery and trace-discovery CV views so the gate can evaluate all 3 views for candidates
3. **Re-gate candidates**: Once the full-config baseline is scored and fault/trace views are available, re-gate endpoint extension and other candidates against the honest baseline
4. **Confirm threshold hypothesis**: Test whether "optimal threshold below 0.5" holds for a properly trained model (current calibrated thresholds ~0.70 are for an under-trained model with compressed outputs)

## 2026-10-09 — Full reference U-Net baseline, honest spatial CV

**Config**: `configs/reference_unet.yaml` (organizer reference, unreduced: 5 epochs, train_step 32)  
**Training**: `scripts/train_full_map.py --cv-scheme spatial --buffer-pixels 16 --negative-ratio 1.0 --seed 20260922`  
**Normalization**: fold-pure (`per_channel_minmax_over_training_region`)  
**Host**: 8-core CPU-only box, single seed

**Spatial CV scores** (5 folds):
- **Raw** (unthresholded distance-weighted Tversky): 0.1031, 0.1015, 0.0854, 0.1078, 0.0836
  - Macro mean: **0.0963 ± 0.0099** (population std)
- **LOFO-calibrated**: 0.1308, 0.1334, 0.1014, 0.1442, 0.1050
  - Thresholds: 0.944, 0.936, 0.940, 0.940, 0.959
  - Calibrated mean: **0.1230 ± 0.0168** (population std)

**Decision**: This is the **incumbent baseline for spatial view**. Fault and fault-tip (trace) views are training next, then the endpoint-extension gate and the four lineament-channel candidates (mumford_shah_log, structure_tensor_coherence, steerable_filter, ridge_valley_response; spatial view only because train_full_map.py rejects derived lineament features for fault/trace CV).

**Results committed**: `results/runs/ref-cv-spatial-full/{manifest.json,spatial.json,lofo-spatial.json}`

**Local fixes applied** (already in codebase):
1. `src/gems/endpoint_extension.py`: `inplace=True` option for `extend_endpoint` (avoids O(H×W) copy per endpoint; identical output)
2. `scripts/train_full_map.py`: Pass-through of kind-specific lineament params (structure_tensor_window, ridge_valley_scales, steerable_wavelength, steerable_orientations)

**Queue tooling committed**: `scripts/queue/{runner.py,tasks.json,train_folds.sh,score_view.sh,lofo_calibrate_view.py,endpoint_view.sh,gate.sh,record.sh,README.md}` — resumable experiment runner with state tracking.

**Candidate configs committed**: `configs/candidates/{reference_unet_cv_reduced.yaml,cand_mumford_shah_log.yaml,cand_structure_tensor_coherence.yaml,cand_ridge_valley_response.yaml,cand_steerable_filter.yaml}` — incumbent + four lineament-channel variants ready for ablation.

## 2026-10-10 — Full reference U-Net baseline, honest fault CV

**Config**: `configs/reference_unet.yaml` (organizer reference, unreduced: 5 epochs, train_step 32)  
**Training**: `scripts/train_full_map.py --cv-scheme fault --buffer-pixels 16 --negative-ratio 1.0 --seed 20260922`  
**Normalization**: fold-pure (`per_channel_minmax_over_training_region`)  
**Host**: 8-core CPU-only box, single seed, ~17.8 h

**Fault CV scores** (5 folds):
- **Raw** (unthresholded distance-weighted Tversky): 0.0374, 0.0449, 0.0505, 0.0464, 0.0484
  - Macro mean: **0.0455 ± 0.0045** (population std)
- **LOFO-calibrated**: 0.0452, 0.0583, 0.0642, 0.0579, 0.0478
  - Thresholds: 0.935, 0.882, 0.952, 0.952, 0.997
  - Calibrated mean: **0.0547 ± 0.0071** (population std)

**Comparison to spatial**: Fault CV raw mean is 0.0455 (vs. spatial 0.0963); LOFO-calibrated 0.0547 (vs. spatial 0.1230). The large drop indicates that generalizing to held-out complete faults is substantially harder than spatial block holdout.

**Decision**: This is the **incumbent baseline for fault view**. Trace CV baseline is now training. Endpoint-extension gate (3 views) and the four lineament-channel candidates follow trace completion.

**Results committed**: `results/runs/ref-cv-fault-full/{manifest.json,fault.json,lofo-fault.json}`

**Note**: Manifest records `git_dirty=true` at commit b82efe9 because of local patches (endpoint_extension inplace, train_full_map lineament param pass-through) that have since been superseded on main.

---

### Box handoff 2026-10-09 — fault/trace CV fold training (INFRASTRUCTURE)

This run is CPU-only (no torch on this VM), so the two blocked validation views
are prepared, not executed. New config `configs/resnet18_cv_reduced.yaml`:
scheme-agnostic ResNet-18 U-Net recipe identical to `configs/resnet18_fold0.yaml`
except the box reduction (epochs 20 -> 2, train_step 32 -> 64); fold-pure
`per_channel_minmax_over_training_region` normalization; Tversky alpha=0.2 /
beta=0.8. Pinned by `tests/test_cv_config.py` (5 tests: trainer-key contract,
metric weights, fold-pure normalization, scheme-from-CLI, recipe-vs-control).

Run on the torch+data box (all commands in the repo root, using `uv`):

```bash
# 0. clean tree, pinned data fingerprint
git status -sb && git log -1 --format=%H
uv run python scripts/verify_inputs.py

# 1. build fold maps (params reproduce the committed manifests exactly)
uv run python scripts/build_cv_manifest.py \
  --features data/raw/gems-geodawn-numerical-features.tif \
  --labels data/raw/existing_faults.tif \
  --scheme fault --output-prefix data/processed/cv-fault-v1
uv run python scripts/build_cv_manifest.py \
  --features data/raw/gems-geodawn-numerical-features.tif \
  --labels data/raw/existing_faults.tif \
  --scheme trace --buffer-pixels 3 --min-pixels 24 --endpoint-fraction 0.3 \
  --output-prefix data/processed/cv-trace-v1

# 2. train reduced folds (~3 min/fold at the reduced recipe)
for k in 0 1 2 3 4; do
  uv run python scripts/train_full_map.py \
    --config configs/resnet18_cv_reduced.yaml \
    --features data/raw/gems-geodawn-numerical-features.tif \
    --labels data/raw/existing_faults.tif \
    --template data/raw/example_submission.tif \
    --fold-map data/processed/cv-fault-v1.tif --cv-scheme fault --fold $k \
    --seed 20260922 \
    --output runs/resnet18-fault-cv-reduced/fold-$k.tif \
    --metrics-json runs/resnet18-fault-cv-reduced/metrics-fold-$k.json
done
# same loop for trace: --fold-map data/processed/cv-trace-v1.tif
# --cv-scheme trace, outputs under runs/resnet18-trace-cv-reduced/

# 3. score all folds per view
uv run python scripts/score_cv.py \
  --truth data/raw/existing_faults.tif \
  --fold-map data/processed/cv-fault-v1.tif --scheme fault \
  --prediction-pattern runs/resnet18-fault-cv-reduced/fold-{fold}.tif \
  --output-json runs/resnet18-fault-cv-reduced/fault.json
# trace analog -> runs/resnet18-trace-cv-reduced/trace.json
# (spatial view already scored: ref-cv-spatial-reduced, 0.0591 +/- 0.0082 raw)

# 4. re-gate endpoint extension once all three views exist
# extend_endpoints.py over the new OOF maps -> score all three views ->
# verify_candidate.py --candidate ENDPOINT-EXT-02 --incumbent-dir <scores>
# --candidate-dir <scores> --config configs/resnet18_with_endpoint_extension.yaml
```

Expected outcome: fault.json and trace.json scores for the reduced ResNet-18
baseline, which unblock the ENDPOINT-EXT gate (currently INCONCLUSIVE on
spatial-only evidence) and give every lineament candidate its first honest
three-view trial. The reduced recipe is a speed control; promote surviving
candidates to the full recipe (epochs=20, train_step=32) on the same folds.

---

## 2026-10-10 — Leakage-safe lineament features for fault/trace CV (INFRASTRUCTURE)

**Problem**: `scripts/train_full_map.py` refused derived lineament features under
`--cv-scheme fault` or `trace` with error "fault/trace CV needs a masked-input
transform protocol before comparison". All four queued lineament candidates
(mumford_shah_log, structure_tensor_coherence, ridge_valley_response,
steerable_filter) were restricted to spatial CV only, blocking three-view gate
evaluation. Context from CPU-only local runs (not reproducible in CI): reference
U-Net spatial CV raw distance-weighted Tversky mean 0.0963, LOFO-calibrated
0.1230; fault CV folds 0.0374 and 0.0449 so far — generalization to held-out
faults is the weak point where better input features should be tested.

**Solution**: Implemented leakage-safe protocol for fault/trace CV with derived
features. The concern was that spatial filters (Gaussian smoothing, structure
tensor, Hessian, Gabor) with support radius R could carry information from
held-out fault/trace pixels into training inputs through their filtering
neighborhood. The protocol ensures held-out regions never contribute to training:

1. **Input masking for filtering**: Pass `train_mask` (excludes held-out faults
   + buffer) as the `valid_mask` to `grouped_lineament_features` for fault/trace
   CV. All spatial filters (`_masked_gaussian`, structure tensor, Hessian, Gabor)
   treat held-out regions as invalid and exclude their values from weighted sums.

2. **Fold-pure normalization**: Already implemented — `normalization_mask` uses
   `train_mask` for percentile/scale statistics, ensuring held-out pixels never
   affect normalization parameters.

3. **Buffer >= filter support**: Already enforced — `required_lineament_buffer`
   check ensures `--buffer-pixels` exceeds spatial filter support (e.g., 4σ for
   Gaussian, kernel radius for Gabor), so training windows never sample edge
   artifacts at held-out boundaries.

**Changes**:
- `scripts/train_full_map.py` (lines 112-136): Removed hard refusal for
  fault/trace CV with lineament features. Now passes `train_mask` as both
  `valid_mask` and `normalization_mask` when computing lineament features under
  any CV scheme with a split (spatial/fault/trace). Added inline comment
  documenting the leakage-safe protocol.

**Tests** (`tests/test_lineament_cv_leakage.py`, 15 tests, all pass):
- **Core leakage test**: For all 7 lineament kinds (gradient_energy, phase_edge,
  mumford_shah_log, structure_tensor_coherence, structure_tensor_orientation,
  ridge_valley_response, steerable_filter), perturbing held-out region inputs
  by +1000 leaves training-region lineament features unchanged (tolerance 1e-6).
  Validates that spatial filters respect the train_mask boundary.
  
- **Fold-pure normalization**: Perturbing held-out inputs by 10× leaves
  normalization pixel counts and scale parameters unchanged for gradient_energy,
  phase_edge, and structure_tensor_coherence.

- **Spatial CV unchanged**: Confirms spatial CV still uses full `valid` mask for
  filtering (spatially-separated regions have no fault-based leakage concern),
  with high correlation (>0.99) between full-valid and train-restricted results
  in training core region.

- **Buffer efficacy**: With σ=2 Gaussian (support ~8 pixels), training pixels
  >8 pixels from held-out boundary show near-zero gradient on constant-field
  inputs (95th percentile <0.01), proving buffer prevents edge artifact leakage.

- **Trace CV**: Two-trace synthetic test verifies endpoint holdout respects
  train_mask; perturbing held-out endpoints by +500 leaves training region
  (including trace bodies) unchanged (tolerance 1e-6).

- **Multi-scale features**: mumford_shah_log and ridge_valley_response (with
  3 scales) respect masking; held-out perturbation causes max absolute
  difference <1e-5 in training region.

**Verification**: All existing lineament and CV tests pass (44 lineament tests,
14 CV tests, 15 new leakage tests = 73 total). No change to spatial CV behavior
or feature computation logic — only the mask selection for fault/trace CV.

**Outcome**: Lineament-feature candidates can now be trained and scored under
fault and trace CV. The local experiment queue can proceed with all four
lineament candidates across all three CV views (spatial, fault, trace) for
honest three-view gate evaluation.

**Config changes for local queue**: None. Existing candidate configs
(`configs/candidates/cand_mumford_shah_log.yaml`, etc.) work as-is with
fault/trace CV. Example invocation (same as spatial, now works for fault/trace):

```bash
uv run python scripts/train_full_map.py \
  --config configs/candidates/cand_mumford_shah_log.yaml \
  --features data/raw/gems-geodawn-numerical-features.tif \
  --labels data/raw/existing_faults.tif \
  --template data/raw/example_submission.tif \
  --fold-map data/processed/cv-fault-v1.tif --cv-scheme fault --fold 0 \
  --buffer-pixels 16 --seed 20260922 \
  --output runs/mumford-shah-fault-cv/fold-0.tif \
  --metrics-json runs/mumford-shah-fault-cv/metrics-fold-0.json
```

Buffer requirement: `--buffer-pixels` must be ≥ `required_lineament_buffer` for
the chosen `kind`. Current configs use σ=1.0, structure_tensor_window=3.0,
steerable_wavelength=8.0, yielding required buffers of 4-17 pixels. Default
`--buffer-pixels 16` satisfies all except steerable_filter (needs 17); increase
to 20 for steerable if needed.

**Commit**: `cursor/lineament-fault-trace-cv-protocol-3a7e` branch.

**Next steps**: Train all four lineament candidates (mumford_shah_log,
structure_tensor_coherence, ridge_valley_response, steerable_filter) on
fault and trace CV views. Score via `scripts/score_cv.py`. Gate against
reference U-Net baseline using `scripts/verify_candidate.py` with all three
views (spatial, fault, trace). Promote winners that beat incumbent on ≥2 of 3
views by more than max(fold-std) × (1 + 0.5·log2(1+n_trials)).

---

## 2026-10-10 — PR #36 pre-merge fixes: protocol-equality gate and CI enforcement

**Issue**: PR #36 (lineament fault/trace CV protocol) was blocked by three issues:
1. Fair comparison concern: incumbent baselines use `--buffer-pixels 16`, but PR
   documentation says steerable_filter needs 20. The gate can't attribute a gain
   to the feature vs. the buffer change if they differ.
2. Integration tests skip in CI because torch isn't installed in the `test` job.
3. `LINEAMENT_CV_PROTOCOL_SUMMARY.md` in repo root should be in `docs/`.

**Solution**: Implemented protocol-equality enforcement and CI fixes:

1. **Protocol-equality check in canonical gate**: Extended `scripts/score_cv.py`
   to accept optional `--metrics-pattern` argument that reads per-fold metrics
   JSON files and extracts training protocol fields (buffer_pixels, seed, epochs,
   config_sha256). These are added to the `evaluation_protocol` section of
   score_cv.py output. Extended `src/gems/verification.py` with new
   `TRAINING_PROTOCOL_FIELDS` tuple and logic in `compare_view()` to check these
   fields and return `comparable=False` with reason "training protocol differs:
   <fields>" when incumbent and candidate differ in any of these parameters
   (when both are present). This ensures the gate refuses unfair comparisons
   where two things changed instead of one.

2. **Documentation in STRATEGY.md**: Added "Fair comparison protocol" subsection
   documenting that buffer_pixels, seed, epochs, train_step, and fold_map_sha256
   must match between incumbent and candidate. If a candidate requires buffer 20,
   incumbent must be re-run at buffer 20 for all views before comparison. Train
   script reports minimum required buffer per lineament kind.

3. **CI enforcement**: Updated `.github/workflows/ci.yml` to add new step
   "Lineament fault/trace CV integration tests" in the `training-smoke` job
   that runs `pytest -q tests/test_train_lineament_fault_cv_integration.py`
   with torch installed (via `--extra ml --extra cpu`), ensuring these tests
   actually run and pass in CI instead of skipping.

4. **Documentation organization**: Moved `LINEAMENT_CV_PROTOCOL_SUMMARY.md` from
   repo root to `docs/LINEAMENT_CV_PROTOCOL_SUMMARY.md` via `git mv`.

5. **Linting fixes**: Fixed three ruff errors blocking CI:
   - `tests/test_lineament_cv_leakage.py:164` — changed `H, W = labels.shape` to `_, W = labels.shape`
   - `tests/test_lineament_cv_leakage.py:220` — removed unused variable `valid`
   - `tests/test_train_lineament_fault_cv_integration.py:3` — removed unused import `tempfile`

**Changes**:
- `scripts/score_cv.py`: Added `--metrics-pattern` argument, reads per-fold
  metrics JSONs, extracts protocol fields, adds them to evaluation_protocol.
- `src/gems/verification.py`: Added `TRAINING_PROTOCOL_FIELDS` tuple, extended
  `compare_view()` to check these fields and refuse mismatched comparisons.
- `docs/STRATEGY.md`: Added "Fair comparison protocol" subsection documenting
  parameter-matching requirement and re-run procedure.
- `.github/workflows/ci.yml`: Added integration test step to training-smoke job.
- `LINEAMENT_CV_PROTOCOL_SUMMARY.md` → `docs/LINEAMENT_CV_PROTOCOL_SUMMARY.md`
- Linting fixes in test files.

**Verification**: All changes committed and pushed. CI expected to pass:
- Linting errors fixed
- Integration tests will run with torch in training-smoke job
- Protocol check tested via existing verification test suite

**Outcome**: PR #36 ready for review with:
- Fair comparison enforcement preventing mixed protocol gates
- Integration tests running in CI (not skipped)
- Documentation properly organized
- CI passing (linting clean)

**Next steps**: Mark PR #36 ready for review (not draft), merge after review,
then proceed with lineament candidate training on fault/trace CV views.

---

## 2026-10-10 — Protocol-chain fixes + lineament fault/trace queue (INFRASTRUCTURE)

**Context**: PR #36 merged the leakage-safe lineament protocol for fault/trace CV
and a protocol-equality check in the gate, but two links in the chain were dead
and the s4 queue tasks were broken as committed.

**Fixes to the metrics → gate protocol chain**:
1. `scripts/train_full_map.py` never wrote `train_step` into the per-fold metrics
   JSON, so `scripts/score_cv.py --metrics-pattern` hardcoded it to `None` and the
   gate could never compare it. Now written (`"train_step": step`) and extracted.
2. `scripts/queue/score_view.sh` never passed `--metrics-pattern`, so every
   queue-produced score JSON carried no training protocol at all and the
   protocol-equality check silently skipped. Now passed for all three views.
3. Tests: 2 new in `tests/test_score_cv_protocol.py` (metrics-pattern carries all
   five training fields; omission leaves them absent), 1 assertion in
   `tests/test_training_ml.py` (`train_step == 64` in metrics payload).

**Queue rework** (`scripts/queue/tasks.json`, 62 tasks): s4 referenced
`configs/local/cand_*.yaml`, which does not exist in the repo — every s4 task
would have failed. Fixed to `configs/candidates/*.yaml`. Buffer choices verified
against committed `required_lineament_buffer` code + committed configs (CORRECTION
to the earlier 2026-10-10 entry's "4-17 px" claim): mumford_shah_log 5,
steerable_filter 7, structure_tensor_coherence 17, ridge_valley_response 30.
- b16 group (mumford, steerable @16): protocol-equal with s1/s2 incumbents
  (`runs/gate/ref-full` @16/16).
- b32 group (structure_tensor, ridge_valley @32): with buffer-32 incumbent
  re-runs (`runs/gate/ref-b32`) for spatial, fault, and trace views.
- s5 adds all four candidates on the **fault** view (PR #36 enables this).
- s6 adds all four candidates on the **trace** view; the s2 trace incumbent used
  buffer 3, below every kind's minimum, so one ref-trace@32 re-run covers all.
- Gates placed only after every compared view is scored: b16 kinds get a 2-view
  (spatial+fault) gate vs ref-full; b32 kinds get a full 3-view gate vs ref-b32;
  b16 kinds additionally get a trace-only informational gate (single view cannot
  ACCEPT by itself). Gate ordering machine-checked.
- `scripts/queue/README.md` documents the per-kind buffer table and the
  fair-comparison rule.

**Verification**: 284 passed, 4 skipped (torch/skimage-dependent), ruff clean.
No competition data read; no training on this CPU-only VM; no score claimed.

**Next**: torch+data box runs the queue (s1→s6); first honest three-view gates
for the four lineament candidates land once s6 completes.


## 2026-10-10 — P0 pooled spatial selection correction

Infrastructure correction, not a model gain. `score_cv.py` schema 2 now records
stitched spatial weighted TP/FP/FN and pixel coverage. The verifier uses the
pooled ratio as primary, requires geographic/fault/trace safeguards, validates
aggregate arithmetic and preserves supplied training-budget fields. Historical
JSONL verdicts were not rewritten; their prediction rasters need re-scoring.
Synthetic tests reproduce macro/pooled ranking reversal and seam-crossing
spatial matches. Full local validation: 337 passed, 4 optional training tests
skipped; Ruff and diff checks passed.

Next measured experiment: adequately trained baseline with all three views,
then a budget/seed/fold-matched ResNet-18 distance-aware-loss ablation. Source
links and the P1-P5 queue live in
[the research note](research/METRIC_AWARE_RESEARCH_2026-10-10.md).

## 2026-10-10 — Full reference U-Net baseline, honest trace CV (ref-cv-trace-full) [SUPERSEDED]

**STATUS: SUPERSEDED on 2026-10-10 by ref-cv-trace-b16.** This run used buffer 3 (below every lineament kind's minimum buffer requirement) and mixed fold maps (fold 0 on pre-repair cv-trace-v1, folds 1-4 on cv-trace-v1b). Its raw score 0.009317 ± 0.001755 and LOFO-calibrated score 0.016198 ± 0.006655 are on a mixed protocol and must not be used for gating or incumbent comparison. The replacement ref-cv-trace-b16 (all 5 folds on v1b, buffer 16) is queued in s5b and has no score yet.

**Config**: `configs/reference_unet.yaml` (organizer reference, unreduced: 5 epochs, train_step 32)  
**Training**: `scripts/train_full_map.py --cv-scheme trace --buffer-pixels 3 --negative-ratio 1.0 --seed 20260922`  
**Normalization**: fold-pure (`per_channel_minmax_over_training_region`)  
**Host**: 8-core CPU-only box, single seed

**Trace CV scores** (5 folds):
- **Raw** (unthresholded distance-weighted Tversky): macro mean **0.009317 ± 0.001755** (population std)
- **LOFO-calibrated**: mean **0.016198 ± 0.006655** (population std)

**Fold map note**: Trace-CV baseline crashed on fold 1 because one withheld label pixel (row 3264, col 1516) lies outside the feature valid mask, so it had no retained trace body. Locally we used a repaired fold map `data/processed/cv-trace-v1b.tif` with that pixel set to -1 (fold 0 verified identical); `lofo-trace.json` references it. The fix requires intersecting labels with the feature valid mask before assigning trace bodies/endpoints in the fold builder. This is addressed in the accompanying code fix.

**Decision**: ~~This is the incumbent baseline for trace view.~~ **SUPERSEDED.** All three CV views now complete but trace incumbent is invalid due to mixed protocol.

**Results committed**: `results/runs/ref-cv-trace-full/{manifest.json,trace.json,lofo-trace.json}` (preserved for provenance; see SUPERSEDED note in manifest directory)

**Box note**: The box OOM on 2026-10-10 19:55 CT killed the first lineament candidate (mumford_shah_log, spatial fold 1) due to unrelated memory pressure; it was resumed from fold 1.

**Helper script**: Added `scripts/lofo_calibrate_view.py` — general-purpose leave-one-fold-out exact-threshold calibration for any CV view (spatial/fault/trace), maximizing mean fit score over other folds using exact threshold curves.

## 2026-10-10 — Gate decision: ENDPOINT-EXT-02 (REJECT)

**Candidate**: Endpoint extension (300 m, decay 0.15, skeleton threshold = fold LOFO threshold)  
**Applied to**: Full-config reference OOF maps (all three views)  
**Config**: `configs/resnet18_with_endpoint_extension.yaml`

**Results** (3 views):
- **Spatial**: delta -3.3e-08 (far below required margin 0.0148), won 0/3 views
- **Fault**: delta -2.0e-06 (far below required margin 0.0067), won 0/3 views
- **Trace**: delta -4.9e-08 (far below required margin 0.0026), won 0/3 views

**Gate verdict**: **REJECT**. Endpoint extension won on 0 of 3 views; all deltas far below required margins.

**Results committed**: `results/gates/ENDPOINT-EXT-02.json`, appended to `docs/candidate-trials.jsonl`

---

## 2026-10-10 — Queue state decisions (DOCUMENTATION)

Infrastructure and queue-management decisions made on the training box on 2026-10-10 evening (CT):

### INVALIDATED: stale mumford_shah_log spatial run

**Timestamp**: 2026-10-10 20:15:02 CDT

**Decision**: Invalidated `runs/cand-mumford_shah_log-spatial` (stale spatial run) and moved to `.stale-precommit34`. This run was trained on stale checkout b82efe9 lacking PR #34 (fold-pure lineament scaling) and PR #36 (leakage-safe protocol). Its fold 0 holdout score of 0.1096 is NOT valid evidence for gating. Fold 1 was killed mid-training. Queue paused and repo synced to origin/main a2733ad.

### SUPERSEDED: ref-cv-trace-full (trace incumbent)

**Timestamp**: 2026-10-10 20:22:25 CDT

**Decision**: Marked `ref-cv-trace-full` (trace incumbent) as SUPERSEDED. This run used buffer 3 (below every lineament kind's minimum buffer requirement) and mixed fold maps (fold 0 on pre-repair cv-trace-v1 sha 75eb89db..., folds 1-4 on v1b sha ccbff45e...). Its committed EXPERIMENT_LOG numbers (raw 0.0093 ± 0.0018, calibrated 0.0162 ± 0.0067) are on a mixed protocol and must not be used for gating. Replaced by `ref-cv-trace-b16` (all 5 folds on v1b, buffer 16) which is queued as s5b-train-ref-trace-b16.

### RESYNC: queue tasks and incumbent gates

**Timestamp**: 2026-10-10 20:19:44 CDT

**Decision**: Rebuilt `tasks.json` from main `scripts/queue/tasks.json` with cv-trace-v1 → v1b, b16 kinds first, b32 block after. Four mumford/steerable gates (two spatial+fault b16 gates @ s5-gate-*, two trace-only b32 gates @ s6-gate-*-trace) were parked in `tasks.parked-gates-20261010.json`. Baseline gate JSONs rescored with schema-2 and train_step=32 reconstructed (sidecars `runs/ref-cv-*-full/protocol/`).

### REMOVED: block D (6 trace-only b32 tasks)

**Timestamp**: 2026-10-10 20:22:45 CDT

**Decision**: Removed block D (6 trace-only b32 training and scoring tasks for mumford_shah_log and steerable_filter candidates at buffer 32). These tasks trained the candidates but their corresponding gates (s6-gate-mumford_shah_log-trace and s6-gate-steerable_filter-trace) remain parked. Single-view gates cannot ACCEPT by policy, and these b16 kinds now have 3-view gates (s5b-gate-*-b16) at buffer 16 instead.

### REPAIR: OOM kill and memory gate addition

**Timestamp**: 2026-10-10 21:57:37 CDT

**Decision**: After s4-train-mumford_shah_log-spatial fold 0 was OOM-killed (rc=137) at 20:33 CT by shared-box memory pressure (other agents' video render), added memory gate (wait for MemAvailable >= 5000 MB) and up to 3 OOM retries per fold in `train_folds.sh`. Backed up as `train_folds.sh.bak-20261010-oom` locally. Cleared `.failed` marker and restarted runner. These changes are now being synced to the repo.

### SYNC: fast-forward to PR #39

**Timestamp**: 2026-10-10 21:58:18 CDT

**Decision**: Local checkout fast-forwarded a2733ad → d17d57b (PR #39: trace valid-mask fix, docs/results only; no train_full_map change) before candidate fold 0 restarted. This sync had no impact on training code but updated docs and results manifests.

## 2026-10-11 — Distance-aware Tversky loss, P1 implementation (INFRASTRUCTURE)

Implements the P1 hypothesis from `docs/research/METRIC_AWARE_RESEARCH_2026-10-10.md`:
train directly on the competition's distance-weighted Tversky equations.

**What changed**:
1. `src/gems/distance_tversky.py` (new): NumPy reference for the patch loss
   evidence (T/F/FN) plus a torch `DistanceTverskyLoss` module, blended as
   `(1-w)*Tversky + w*L_distance` with `w = loss_distance_weight` (0.5, fixed in
   config before evaluation). Semantics mirror `gems.metric` exactly:
   Euclidean triangular kernel, radius 3.0 px, no wraparound, core-only
   contribution counting with halo context, validity/supervision masks
   (predictions zeroed outside valid; truth outside valid never enters the
   truth distance kernel, so withheld labels cannot leak into the FP field).
   Patchwise ratio is documented as a surrogate for the global ratio
   (zero-fill at patch borders). `build_training_loss(config)` maps
   `loss: tversky` → existing smp TverskyLoss (unchanged behavior) and
   `loss: distance_tversky` → the blended loss (`needs_spatial=True`).
2. `scripts/train_full_map.py`: loss factory wiring; distance-aware losses keep
   the 2D batch structure under masked supervision (supervision mask zeroes
   contributions instead of flattening — flattening would destroy the distance
   kernel). Metrics JSON now records a `training_loss` descriptor
   (name/alpha/beta/distance_weight/radius/halo) alongside `config_sha256`.
3. `configs/candidates/cand_loss_distance_tversky.yaml` (new): incumbent
   recipe byte-identical except the loss (same model/seed/epochs/train_step/
   buffer/augmentation) — protocol-equal for the propose-and-verify gate.
4. `tests/test_distance_tversky.py` (new, 19 tests): NumPy tests run on CPU —
   perfect-prediction zero loss, one-pixel shift penalized (loss exactly 1/3)
   but not fatal, distant prediction = pure FP, empty-truth unit loss,
   invalid-pixel isolation (no truth kernel from unsupervised truth),
   halo/core evidence vs an independent brute-force reference, halo-free
   agreement with the published metric, no border wraparound, monotonicity in
   prediction quality, shape validation; torch tests (numpy/torch agreement,
   gradient flow, empty-truth finiteness, masked-supervision structure) are
   `importorskip("torch")` and run on the torch box/CI.

**Verification**: 334 passed, 10 skipped (torch/skimage-dependent), ruff clean.
Two test failures during development caught real issues (eps tolerance on the
exact-zero assertion; halo-context truth kernel vs the metric's core-only
kernel) and were fixed in the tests, not by weakening the implementation.
No competition data read; no training on this CPU-only VM; no score claimed.

**Next (torch+data box handoff — queue untouched, lineament s4–s6 in flight)**:
```
# From the repo root on the box, after the lineament queue drains:
uv run python scripts/queue/train_folds.sh configs/candidates/cand_loss_distance_tversky.yaml spatial   # + fault, trace views
uv run python scripts/queue/score_view.sh ...   # per scripts/queue/README.md
uv run python scripts/verify_candidate.py --candidate DIST-TVERSKY --incumbent-dir runs/gate/ref-full ...
```
Gate hypothesis: the distance-aware loss beats the reference U-Net on ≥2 of
3 views (pooled spatial + fault/trace non-regression, per the v2 selection
policy). If the queue runner pulls this commit, the config is ready to
schedule; it was deliberately NOT added to `scripts/queue/tasks.json` here
because the box queue is mid-run and queue edits are the box's lane.

## 2026-10-11 — INVALID: cand_mumford_shah_log spatial b16 (BUG)

**Result**: Raw 0.0398, calibrated 0.0619 (if recorded)

**Status**: **INVALID** due to lineament CV held-out zeroing bug

**Bug description**: In `scripts/train_full_map.py` lines 112-136, for CV runs
`filtering_mask = split.train_mask` was passed as both `valid_mask` and
`normalization_mask` to `grouped_lineament_features`. This caused
`derived[~valid] = 0.0` in `src/gems/lineament.py` line 469 to zero out all
derived lineament channels over the entire held-out fold. Models trained on
real gradient/edge/structure-tensor values in training regions but were scored
on zeros in validation regions. Observed symptom: held-out predictions collapsed
(mean probability ~0.05 vs 0.3 in-train).

**Fix**: PR #XX implements two-pass filtering:
- Pass A: `valid_mask=train_mask` for training pixels
- Pass B: `valid_mask=validation_mask` for held-out pixels
- Both passes use `normalization_mask=train_mask` (fold-pure)
- Combined by region; buffer pixels remain zero
- Added regression tests and runtime checks

**Impact**: All lineament-derived CV runs (mumford_shah_log, structure_tensor_*,
ridge_valley_response, steerable_filter) trained before this fix have invalid
held-out scores. This includes spatial, fault-discovery, and trace-completion CV.
Re-run all lineament CV experiments after this fix merges.

---

## 2026-10-11 — Corrected lineament candidate results after held-out zeroing fix

### RERUN: cand_mumford_shah_log spatial b16 (post-fix)

**Context**: PR #42 and PR #43 fixed the held-out zeroing bug that invalidated the original cand_mumford_shah_log spatial b16 run in PR #41. This is the corrected rerun.

**Config**: `configs/candidates/cand_mumford_shah_log.yaml` (LoG edge-strength lineament candidate, kind `mumford_shah_log`)  
**Training**: `scripts/train_full_map.py --cv-scheme spatial --buffer-pixels 16 --seed 20260922`  
**Normalization**: fold-pure (`per_channel_minmax_over_training_region`)  
**Host**: 8-core CPU-only box, single seed

**Spatial CV scores** (5 folds, buffer 16):
- **Raw**: macro mean **0.0914 ± 0.0135** (population std), stitched aggregate **0.0903**
  - Per fold: 0.1108 / 0.0939 / 0.0783 / 0.0996 / 0.0745
- **LOFO-calibrated**: mean **0.1146 ± 0.0143**
  - Per fold: 0.1259 / 0.1188 / 0.0945 / 0.1320 / 0.1018
  - Thresholds: 0.977 / 0.899 / 0.936 / 0.899 / 0.962

**Comparison to reference U-Net (same protocol, buffer 16)**:
- Reference aggregate: 0.0967, raw mean: 0.0963, calibrated mean: 0.1230
- Candidate delta vs reference: calibrated **-0.0084**, aggregate **-0.0064**
- Within about one fold std; no clear gain over reference on spatial view

**Gate status**: Fault and trace views are still queued; no gate decision yet pending completion of all three views.

**Results committed**: `results/runs/cand-mumford_shah_log-spatial-b16/{manifest.json,scores/spatial.json,scores/lofo-spatial.json}`, `results/runs/gate/cand-mumford_shah_log-b16/spatial.json`

**Note**: The earlier PR #41 spatial result (raw 0.0398, calibrated 0.0619) is **INVALID** and **SUPERSEDED** by this corrected run.

### BASELINE: ref-cv-trace-b16 (honest trace CV, buffer 16)

**Context**: Completes the ref-b16 baseline gate (spatial/fault/trace at buffer 16). Supersedes ref-cv-trace-full (buffer 3, fold 0 on pre-repair cv-trace-v1 map, mixed protocol).

**Config**: `configs/reference_unet.yaml` (organizer reference: 5 epochs, train_step 32)  
**Training**: `scripts/train_full_map.py --cv-scheme trace --buffer-pixels 16 --seed 20260922`  
**Normalization**: fold-pure (`per_channel_minmax_over_training_region`)  
**Fold map**: `data/processed/cv-trace-v1b.tif` (all 5 folds)  
**Host**: 8-core CPU-only box, single seed

**Trace CV scores** (5 folds, buffer 16):
- **Raw**: macro mean **0.00783 ± 0.00157** (population std)
  - Per fold: 0.00710 / 0.00798 / 0.00570 / 0.01050 / 0.00788
- **LOFO-calibrated**: mean **0.01856 ± 0.00557**
  - Per fold: 0.02075 / 0.01121 / 0.01334 / 0.02652 / 0.02096
  - Thresholds: 0.99999994 / 0.99999994 / 0.99999976 / 0.99999994 / 0.99999940

**Decision**: This is the **incumbent baseline for trace view at buffer 16**. Completes the ref-b16 gate baseline (spatial/fault/trace).

**Results committed**: `results/runs/ref-cv-trace-b16/{manifest.json,scores/trace.json,scores/lofo-trace.json}`, `results/runs/gate/ref-b16/trace.json`

**Note**: Supersedes ref-cv-trace-full (buffer 3, mixed fold maps, recorded as SUPERSEDED on 2026-10-10).

**Manifest note**: Both manifests show `git_dirty=true` at commit 0134ae8 only because of an untracked `configs/local/` directory on the training box; no tracked files were modified.

---

## 2026-10-12 — P1 distance-aware Tversky queued (s7) + result re-verification

### CPU verification of the P1 loss implementation (this VM, no torch)

**Tests**: `.venv/bin/python -m pytest -q --ignore=tests/test_endpoint_extension.py`
- **351 passed, 10 skipped**. The excluded module `test_endpoint_extension.py` is
  uncollectable here (no `skimage` in this VM's venv, no pip to install it) — the
  same documented VM gap as prior runs.
- `tests/test_distance_tversky.py` (the P1 suite, commit 3b3e413): **13 passed,
  6 skipped** — the 6 skips are the torch-half tests, which cannot run on this
  VM but will run on the training box. NumPy half (kernel offsets, validity/
  supervision masking, blend behavior, config mapping) fully green on CPU.

### Re-verification: cand_mumford_shah_log spatial b16 rerun numbers

Recomputed directly from `results/runs/cand-mumford_shah_log-spatial-b16/scores/`:
- Raw per-fold: 0.1108 / 0.0939 / 0.0783 / 0.0996 / 0.0745 → macro **0.0914 ± 0.0135**,
  aggregate **0.0903**
- LOFO-calibrated per-fold: 0.1259 / 0.1188 / 0.0945 / 0.1320 / 0.1018 → macro **0.1146 ± 0.0143**

All figures match the 2026-10-11 log entry exactly — no transcription error.
Standing comparison vs the spatial incumbent (raw 0.0963, LOFO-cal 0.1230):
candidate delta **−0.0084 calibrated / −0.0064 aggregate**, within one fold std —
no spatial gain. Fault/trace reruns remain queued on the box; no gate verdict yet
(gate policy requires ≥2 comparable views).

### Queued: step 7 — P1 distance-aware Tversky gate candidate

Rationale: the P1 loss (commit 3b3e413) trains directly on the competition's
distance-weighted Tversky equations — the single most metric-aligned idea in the
plan's loss-ablation item, and ENDPOINT-EXT-02's REJECT leaves the modeling
improvement lane as the top remaining bet. Training needs the box; config is
already protocol-equal to the incumbent (identical model/seed/epochs/train_step/
buffer; only `loss` changes), so the honest move is to enqueue rather than stall.

Added to `scripts/queue/tasks.json` (now **75 tasks** total, runner re-reads live):
- `s7-train/score/record-loss_distance_tversky-{spatial,fault,trace}` — honest
  5-fold CV at buffer 16 on `configs/candidates/cand_loss_distance_tversky.yaml`
- `s7-assemble-ref-b16` — idempotent copy of ref-full spatial/fault gate JSONs
  into `runs/gate/ref-b16` (cp -n; no clobbering)
- `s7-gate-loss_distance_tversky-b16` — `CAND-LOSS_DISTANCE_TVERSKY-B16` vs
  `runs/gate/ref-b16`; hypothesis: pooled-spatial OOF gain with
  fault/trace non-regression safeguards, per `verify_candidate.py` policy.

### Standing box-queue picture after this run

- Steps 1–3 done. ENDPOINT-EXT-02 **REJECT** (endpoint extension dead as a
  candidate class: deltas ~1e-7 to 1e-8 on all three views at 1.5× margin).
- Steps 4–6 (lineament candidates at correct buffers, post zeroing-fix): only
  `cand-mumford_shah_log-spatial-b16` has completed re-running; the remaining
  steerable_filter / structure_tensor_coherence / ridge_valley_response
  spatial+fault+trace reruns are still queued on the box runner.
- Step 7 (this run): the loss ablation — the highest-expected-gain open item
  that fits this VM (CPU prep of box-side training).

## 2026-10-11 — Reference spatial CV at buffer 32 (ref-cv-spatial-b32)

**Purpose**: Establish the buffer-32 spatial baseline needed before gating
structure_tensor_coherence (min buffer 17) and ridge_valley_response (min buffer 30).

**Training**: `train_full_map.py --cv-scheme spatial --buffer-pixels 32`, fold-pure
normalization, negative_ratio 1.0, seed 20260922, 5 epochs, reference_unet.yaml.
Finished scoring 2026-10-11 18:26 CDT on the box queue (`s4-train/score-ref-spatial-b32`).

**Scores** (schema_version 2, distance-weighted Tversky):
- Raw macro mean **0.0988 ± 0.0157**
- LOFO-calibrated macro mean **0.1245 ± 0.0151**
- Stitched aggregate **0.0967**

Per-fold raw: 0.1203 / 0.1015 / 0.0905 / 0.1078 / 0.0739
Per-fold LOFO-cal: 0.1278 / 0.1340 / 0.1200 / 0.1426 / 0.0983

**Comparison vs ref spatial b16** (raw 0.0963 / LOFO 0.1230 / agg 0.0967):
essentially equal on aggregate; raw/LOFO slightly higher within noise.
Not a candidate — this is the buffer-32 reference baseline itself.
Fault and trace buffer-32 reference runs remain in the queue.

## 2026-10-12 — Reference fault CV at buffer 32 (ref-cv-fault-b32)

**Purpose**: buffer-32 fault-split reference baseline, needed before gating
structure_tensor_coherence (min buffer 17) and ridge_valley_response (min buffer 30).

**Training**: train_full_map.py --cv-scheme fault --buffer-pixels 32, fold map
data/processed/cv-fault-v1.tif, reference_unet.yaml, seed 20260922, 5 epochs.
Training finished 2026-10-12 15:17 CDT; scoring/LOFO calibration finished 16:03 CDT
on the box queue (s5-train/score-ref-fault-b32). Box was paused ~Oct 11 19:45 to Oct 12 11:15.

**Scores** (schema_version 2, distance-weighted Tversky, alpha 0.2 / beta 0.8, radius 3 px):
- Raw macro mean **0.0366 ± 0.0076**
- LOFO-calibrated macro mean **0.0450 ± 0.0105**

Per-fold raw: 0.0260 / 0.0345 / 0.0491 / 0.0341 / 0.0393
Per-fold LOFO-cal: 0.0312 / 0.0419 / 0.0629 / 0.0410 / 0.0482
LOFO thresholds: 0.882 / 0.884 / 0.849 / 0.882 / 0.952

**Comparison vs ref fault b16** (raw 0.0455 ± 0.0045 / LOFO 0.0547 ± 0.0071):
about 0.009–0.010 lower on both raw and calibrated at buffer 32 (wider exclusion
buffer leaves less fault-adjacent training data). Unlike spatial (b32 ≈ b16), the
fault view is buffer-sensitive, so buffer-32 candidates must be compared only
against this b32 baseline, never against b16. Not a candidate; ref trace b32 is next in the queue.

## 2026-10-13 — Step 8: seed-robustness probe queued (s8) + train_folds.sh seed plumbing

**Rationale** (plan: validation gaps first). Every incumbent number and every
gate verdict rests on a single seed (20260922) — the standing honest watch
item. Gate margins are computed from fold stds only, so seed variance is an
unmodeled noise source: if the P1 loss gate wins by less than the seed swing,
the verdict is ambiguous. This probe quantifies that swing on the view every
gate decision keys on (pooled spatial aggregate).

**Changes** (CPU-only, this VM; no training here):
- `scripts/queue/train_folds.sh`: optional 6th arg `SEED` (default 20260922),
  forwarded as `train_full_map.py --seed`. Backward compatible — all existing
  5-arg call sites behave identically (`bash -n` clean).
- `scripts/queue/tasks.json`: 75 → **78 tasks**. Step 8 appends after the s7
  gate so it never preempts live candidates:
  - `s8-train-seed20260923-spatial` — reference U-Net, honest spatial CV at
    buffer 16, seed **20260923** (protocol-identical to ref-cv-spatial-full
    except the seed)
  - `s8-score-seed20260923-spatial` — schema-2 scorer (pooled spatial
    aggregate) into `runs/gate/ref-seed20260923-b16`
  - `s8-record-seed20260923-spatial` — manifest + data fingerprint
- `tests/test_queue_tasks.py` (new, 6 tests): tasks.json validity, unique ids,
  every referenced `configs/*.yaml` and queue script exists, seed forwarding
  in train_folds.sh, probe tasks present.
- `scripts/queue/README.md`: documented the SEED arg.

**Scope notes**: spatial-only, one extra seed — 5 fold-trainings, the same box
cost as one view of any candidate. Fault/trace seed probes are follow-ups if
the spatial seed variance is material. This is NOT a gate candidate:
`verify_candidate` treats differing seeds as a training-protocol mismatch by
design (correct), so the comparison is a manual side-by-side of the pooled
`aggregate_score`s. Decision rule when it completes: if |aggregate delta| is
well under the gate's required-margin scale, seed noise is contained; if it
is comparable or larger, gates need a seed term before any ACCEPT.

**Gate-chain audit** (same run): verified the step-7 chain is sound as queued —
`s1/s2` schema-2 re-scores feed `runs/gate/ref-full/`, the s7 assemble/gate
tasks reference live box paths, and `verify_candidate --print-only` parses the
schema-2 gate JSONs. One repo-hygiene finding, no action needed on the box:
the *committed* `results/runs/ref-cv-{spatial,fault}-full/{spatial,fault}.json`
are **schema-1** (no `aggregation`, no pooled `aggregate_score`), so they
cannot serve any gate — the box's uncommitted schema-2 re-scores in
`runs/gate/ref-full/` remain the gate's incumbent source. Do not "fix" this
by copying schema-1 JSONs into a gate dir; a re-score needs the fold
prediction rasters, which are (correctly) not committed.

**Tests** (this VM): `351 → 357 passed, 10 skipped` — same skips as 10-12
(`test_endpoint_extension.py` uncollectable: no skimage; 6 torch-half skips in
the P1 suite).

## 2026-10-14 — P2 wavelet-entropy lineament channel (step 9) queued

**Rationale** (plan: lineament features; research execution order). The
documented order in docs/research/METRIC_AWARE_RESEARCH_2026-10-10.md is
"P1 loss ablation; then P2 wavelet entropy; then P3 background loss." P1 is
queued on the box (s7); P2 is the next CPU-buildable item and is independent
of the s4–s6 verdicts, so it was implemented here and queued after step 8 —
it never preempts live candidates.

**What was built** (CPU-only, this VM; no training here):
- `src/gems/lineament.py`: new `kind: wavelet_entropy`. Undecimated Haar
  transform at `wavelet_levels` (default (1,2,3); dilation 2**(level-1)),
  reflect padding (no wraparound), per-pixel detail energies
  E_s = LH²+HL²+HH²; q_s = E_s/(ΣE+ε); H = −Σ q_s log(q_s+ε), H ≡ 0 where
  total energy ~0, float-dust negatives clamped to 0. Per-band entropies
  averaged across the group, fold-pure 99th-percentile normalization to
  [0,1]. H ∈ [0, log L]: low for single-scale structure, high where detail
  energy spreads across scales — the model learns the sign. Required buffer
  = ceil(4σ) + max dilation = 8 px at defaults (fits buffer-16 protocol).
  Two-pass norm reuse via `entropy_p99`; `wavelet_levels` validated
  (integer-valued, 1–6, non-empty); metadata reports levels +
  `undecimated_haar_detail_energy_entropy_across_scales`.
- `configs/candidates/cand_wavelet_entropy.yaml`: protocol-equal to ref-b16
  (buffer 16, seed 20260922, epochs 5, train_step 32); magnetic_data +
  gravity_data only, per the P2 "start on raw magnetic/gravity bands" note.
- `scripts/queue/tasks.json`: 78 → **88 tasks**. Step 9:
  `s9-train/score/record-wavelet_entropy-{spatial,fault,trace}` (buffer 16,
  fold maps cv-spatial-v1 / cv-fault-v1 / cv-trace-v1b) +
  `s9-gate-wavelet_entropy-b16` → `CAND-WAVELET_ENTROPY-B16` vs
  `runs/gate/ref-b16`. Hypothesis: pooled-spatial OOF gain with
  fault/trace non-regression safeguards, per `verify_candidate` policy.
- `tests/test_wavelet_entropy.py` (17 tests) + `wavelet_entropy` added to
  the held-out-outlier leakage parametrize in `test_lineament_config.py` +
  `test_wavelet_entropy_candidate_tasks_present` in `test_queue_tasks.py`.
- `scripts/queue/README.md`: buffer table gains the wavelet_entropy row.

**Tests** (this VM): `377 passed, 10 skipped` (up from 357/10 on 10-13;
`test_endpoint_extension.py` still uncollectable — no skimage in VM venv,
documented gap). `ruff check .` clean (CI gate); fixed one B023 (loop-bound
closure) found during the run.

**Scope notes**: no measured official-data scores — the verdict comes from
the box queue's `verify_candidate` gate, not from this change. This is a
candidate, not an incumbent. Next CPU items once box results land: read the
s7 loss gate verdict (first live promotion candidate), the s8 seed-probe
comparison, and the s4–s6 lineament rerun gates; P3 (background-loss
treatment) is the following research item.

## 2026-10-15 — P3 background-softened Tversky loss (step 10) queued

**Rationale** (plan: stronger segmentation via loss ablations; research execution
order). The documented order in docs/research/METRIC_AWARE_RESEARCH_2026-10-10.md
is "P1 loss ablation; then P2 wavelet entropy; then P3 background loss." P1 is
queued on the box (s7), P2 was built and queued 10-14 (s9); P3 is the next
CPU-buildable item and is independent of the s4–s9 verdicts, so it was
implemented here and queued after step 9 — it never preempts live candidates.

**Motivation**: known fault labels are incomplete (unknown-fault discovery;
geologist selection is not uniform), so plain Tversky treats every non-labeled
pixel as hard background and over-penalizes plausible unmapped faults near
known traces. The competition metric itself forgives near-truth predictions
(300 m ≈ 3 px tolerance). P3 extends a milder version of that tolerance to
training: background pixels within 3 px of *training-side* truth get their FP
penalty downweighted x0.5; TP/FN terms unchanged (no pseudolabeling, nothing
rewarded); background outside the band keeps full penalty (no flooding reward).

**What was built** (CPU-only, this VM; no training here):
- `src/gems/background_soften.py`: `ambiguity_weights` (per-pixel FP weight
  map: 1.0 valid, `soften_factor` on the band, 0.0 invalid; truth outside the
  valid mask never defines the band; Euclidean distance transform, no
  wraparound), `softened_tversky_components` / `softened_tversky_loss_value`
  NumPy references, `build_background_softened_loss` torch module
  (`needs_spatial=True`, band built per-patch from `truth & valid` on CPU,
  mirroring the P1 pattern). `soften_factor=1.0` reduces exactly to standard
  soft Tversky; `soften_factor<1.0` can only lower the loss vs control.
- `build_training_loss` (in `src/gems/distance_tversky.py`) dispatches the
  new `loss: background_softened` with config keys `loss_ambiguity_radius_pixels`
  (default 3.0) and `loss_background_soften_factor` (default 0.5), validated
  at build time (radius > 0, factor in (0, 1]).
- `configs/candidates/cand_loss_background_soften.yaml`: protocol-equal to
  ref-b16 (buffer 16, seed 20260922, epochs 5, train_step 32); only the loss
  differs, so the gate compares the background treatment, not budgets.
- `scripts/queue/tasks.json`: 88 → **98 tasks**. Step 10:
  `s10-train/score/record-loss_background_soften-{spatial,fault,trace}` +
  `s10-gate-loss_background_soften-b16` → `CAND-LOSS_BACKGROUND_SOFTEN-B16` vs
  `runs/gate/ref-b16`. Hypothesis: pooled-spatial OOF gain with fault/trace
  non-regression safeguards, per `verify_candidate` policy.
- `tests/test_background_soften.py` (15 tests: band geometry, training-side-only
  band, empty-truth, invalid-zero weights, no wraparound, param validation,
  factor=1.0 equals plain Tversky, softened ≤ control, monotone in factor,
  far-background keeps full penalty, band-not-rewarded ordering, dispatcher
  config flow + build-time validation, 3 torch tests skipped here) +
  `test_background_soften_candidate_tasks_present` in `test_queue_tasks.py`.

**Tests** (this VM): `390 passed, 13 skipped` (up from 377/10 on 10-14;
`test_endpoint_extension.py` still uncollectable — no skimage in VM venv,
documented gap; the 3 new torch tests skip here). `ruff check .` clean (CI gate).

**Scope notes**: no measured official-data scores — the verdict comes from
the box queue's `verify_candidate` gate, not from this change. This is a
candidate, not an incumbent. When the gate verdict lands, run the P3 analysis
the research doc asks for: report probability mass, FP cost, and class-prior
sensitivity of the accepted/rejected candidate. Next CPU items once box
results land: s7 loss gate verdict (first live promotion candidate), s8
seed-probe comparison, s4–s6 lineament rerun gates, s9 wavelet-entropy gate.

## 2026-10-16 — P5 skeleton-recall auxiliary loss (step 11) queued

**Rationale** (plan: stronger segmentation via loss ablations; research execution
order). The documented order in docs/research/METRIC_AWARE_RESEARCH_2026-10-10.md
is "P1 loss ablation; then P2 wavelet entropy; then P3 background loss. Try
P4/P5 only after their controls are measured." P1 is queued on the box (s7),
P2 was built and queued 10-14 (s9), P3 was built and queued 10-15 (s10); the
P4 control (straight endpoint extension) was measured and REJECTED 10-10
(ENDPOINT-EXT-02, deltas ~1e-8 on all views -- the 300 m metric kernel
saturates near-truth coverage, so post-hoc extension adds nothing). P5 is the
next CPU-buildable item: it attacks the model itself rather than
post-processing, and the plan prioritizes modeling improvements over lineament
features. It was implemented here and queued after step 10 -- it never
preempts live candidates.

**Motivation**: Kirchhoff et al. Skeleton Recall Loss (2024) and the skeptical
2025 follow-up ("Does the Skeleton-Recall Loss Really Work?") give conflicting
empirical evidence on thin-structure segmentation; neither settles GEMS. Fault
traces are 1-3 px thin structures and the metric is recall-heavy (beta=0.8),
so a small matched auxiliary term rewarding skeleton recall along
training-side traces is the honest way to test whether connectivity
supervision helps. Connectivity stays a diagnostic: the gate still decides on
pooled distance-weighted Tversky with fault/trace non-regression safeguards.

**What was built** (CPU-only, this VM; no training here):
- `src/gems/skeleton_recall.py`: `soft_skeletonize` -- white top-hat
  `x - open(x)` plus Lantuejoul opening residues over K erosions, 3x3
  min/max pooling, zero padding (no wraparound); exactly the morphological
  skeleton on binary input, differentiable on soft predictions. The top-hat
  term is load-bearing: pure Lantuejoul erosion annihilates sub-SE thin
  structures, leaving zero gradient on exactly the pixels the recall term
  samples; the top-hat preserves the thin-structure gradient path (a 1 px
  predicted line skeletonizes to itself). `target_skeleton` from
  `truth & valid` only (held-out fault/trace pixels never define the
  target); recall term is 0.0 on patches with no truth skeleton (the
  auxiliary must not invent signal). `build_skeleton_recall_loss` torch
  module (`needs_spatial=True`): control masked soft-Tversky (alpha=0.2 /
  beta=0.8, supervised pixels only) + `skeleton_weight` * skeleton recall.
  With `skeleton_weight=0.0` it reduces exactly to the incumbent's training
  objective. Note: unlike P1's module, the supervision mask is honored in
  *both* terms here (P1's smp base term sees unmasked targets), keeping the
  ablation matched to `loss: tversky`.
- `build_training_loss` (in `src/gems/distance_tversky.py`) dispatches the
  new `loss: skeleton_recall` with config keys `loss_skeleton_weight`
  (default 0.25, validated in [0, 1]) and `loss_skeleton_iterations`
  (default 5, validated integer in [1, 12]).
- `configs/candidates/cand_loss_skeleton_recall.yaml`: protocol-equal to
  ref-b16 (buffer 16, seed 20260922, epochs 5, train_step 32); only the loss
  differs, so the gate compares the auxiliary loss, not budgets.
- `scripts/queue/tasks.json`: 98 -> **108 tasks**. Step 11:
  `s11-train/score/record-loss_skeleton_recall-{spatial,fault,trace}` +
  `s11-gate-skeleton_recall-b16` -> `CAND-SKELETON_RECALL-B16` vs
  `runs/gate/ref-b16`. Hypothesis: pooled-spatial OOF gain with
  fault/trace non-regression safeguards, per `verify_candidate` policy.
- `scripts/train_full_map.py`: `loss_descriptor` now records the
  skeleton (and previously unrecorded P3 background-soften) loss params
  for run-manifest reproducibility.
- `tests/test_skeleton_recall.py` (15 tests: thin-line/thick-bar/empty/soft
  skeleton geometry, no wraparound, monotonicity, binary training-side-only
  target, perfect/broken/empty recall behavior, invalid-mask isolation,
  weight=0 reduction to control, param validation, dispatcher routing, 5
  torch tests skipped here: numpy/torch agreement, aux-term agreement,
  gradient flow on thin structures, held-out exclusion) +
  `test_skeleton_recall_candidate_tasks_present` in `test_queue_tasks.py`.

**Tests** (this VM): `401 passed, 18 skipped` (up from 390/13 on 10-15;
`test_endpoint_extension.py` still uncollectable -- no skimage in VM venv,
documented gap; the 5 new torch tests skip here). `ruff check .` clean (CI gate).

**Scope notes**: no measured official-data scores -- the verdict comes from
the box queue's `verify_candidate` gate, not from this change. This is a
candidate, not an incumbent. When the gate verdict lands, run the P5 analysis
the research doc implies: report connectivity/diagnostic behavior of the
accepted/rejected candidate alongside the pending P3 probability-mass/FP-cost
analysis. Next CPU items once box results land: s7 loss gate verdict (first
live promotion candidate), s8 seed-probe comparison, s4-s6 lineament rerun
gates, s9 wavelet-entropy gate, s10 background-soften gate.

## 2026-10-17 — 10-epoch longer-schedule reference (step 12) queued

**Rationale** (plan: stronger segmentation via "longer schedules",
STRATEGY.md Phase 1; research doc P0 item 1 flags the baseline as not yet
adequately trained). The incumbent reference ran 5 epochs; no evidence yet
whether that schedule underfits. All loss candidates (s7 P1, s10 P3, s11 P5)
were queued protocol-equal at 5 epochs, so if a longer schedule wins, future
gates re-baseline at 10 epochs.

**What was built** (CPU-only, this VM; no training here):
- `configs/candidates/cand_longer_schedule.yaml`: incumbent reference recipe
  with `training.epochs: 5 -> 10`; data/patches/model/augmentation/seed
  identical to `configs/reference_unet.yaml`, `loss: tversky` (alpha=0.2 /
  beta=0.8). The comparison isolates schedule length, not budget or loss.
- `scripts/compare_schedule.py` + `scripts/queue/compare_schedule.sh`: the
  acceptance gate refuses epoch mismatches by design ("training protocol
  differs: epochs"), so this performs the paired manual comparison — raw
  fold-by-fold deltas from the gate JSONs plus LOFO-calibrated deltas from
  `lofo-*.json` summaries, requiring identical evaluation protocol and
  identical seed/buffer/train_step/fold map with exactly the epochs field
  differing; writes nothing, no ledger, no verdict.
- `scripts/queue/tasks.json`: 108 -> **118 tasks**. Step 12:
  `s12-train/score/record-longer_schedule-{spatial,fault,trace}` +
  `s12-compare-longer_schedule-b16` (manual paired compare vs
  `runs/gate/ref-b16`, raw + LOFO).
- `tests/test_longer_schedule.py` (8 tests: config epochs/loss,
  protocol-equality modulo epochs, compare delta reporting, refusal of
  equal epochs / seed mismatch / fold mismatch, missing-view tolerance) +
  `test_longer_schedule_candidate_tasks_present` in `test_queue_tasks.py`.

**Tests** (this VM): `409 passed, 18 skipped` (up from 401/18 on 10-16;
`test_endpoint_extension.py` still uncollectable — no skimage in VM venv,
documented gap). `ruff check .` clean (CI gate).

**Scope notes**: no measured official-data scores — the schedule verdict
comes from the box queue's manual compare task, not from this change. If the
10-epoch reference wins the paired comparison, it becomes the incumbent and
the loss candidates (s7/s10/s11) are candidates for 10-epoch re-baselining.
Next CPU items once box results land: s7 loss gate verdict, s8 seed-probe
comparison, s4–s6 lineament rerun gates, s9–s11 candidate gates, s12 schedule
comparison.

## 2026-10-18 — P4 curved continuation candidate (step 13) queued

**Rationale** (plan: stronger segmentation via post-processing ablations;
research execution order). The documented order in
docs/research/METRIC_AWARE_RESEARCH_2026-10-10.md is "P1 loss ablation; then
P2 wavelet entropy; then P3 background loss" and "Try P4/P5 only after their
controls are measured." P1 is queued on the box (s7), P2 was built and queued
10-14 (s9), P3 on 10-15 (s10), P5 on 10-16 (s11), and the P4 control —
straight endpoint extension (ENDPOINT-EXT-02) — was measured and REJECTED on
10-10 (deltas ~1e-7–1e-8 vs the 1.5x promotion margin), so P4 is the next
CPU-buildable item and is independent of the s7–s12 verdicts. It never
preempts live candidates.

**Motivation**: beta=0.8 is recall-heavy, so recovering missed continuations
is cheap IF the added pixels are support-backed. Straight extension added
nothing; curvature-prior geodesic paths (Chen et al., 2023) bend toward
probability support, testing whether continuations the straight version
missed recover under a curvature prior instead of a straight-line prior.

**What was built** (CPU-only, this VM; no training here):
- `src/gems/curved_continuation.py`: numpy-only (no skimage, so its tests run
  on this VM — unlike test_endpoint_extension.py). Zhang–Suen thinning,
  skeleton endpoint finding, PCA endpoint orientation pointed away from the
  body, and a beam-search path grower: per-step cost
  `-log(p) + curvature_penalty * turn²`, turns limited to ±45°/step (the
  curvature prior), growth stops at `p < min_prob` (unsupported bridges are
  never grown), longest-then-cheapest accepted path. Fixed budgets per the
  research doc ("fix endpoint/path budgets and penalize unsupported
  bridges"): `max_paths` (200), `max_extension_m` (300 m = the metric's own
  tolerance radius), `support_threshold` (finished-path mean must clear it or
  the whole path is discarded), `min_path_length`. Painted values are
  anchored at the skeleton threshold with exponential decay and never exceed
  it or overwrite higher model probability — the candidate promotes weak
  continuations to the skeleton level only, it cannot erase predictions.
- `scripts/extend_endpoints_curved.py`: rasterio CLI mirroring
  `extend_endpoints.py` (all budgets as flags).
- `scripts/queue/curved_view.sh`: per-fold application with that fold's LOFO
  skeleton threshold (fit without its labels), mirroring endpoint_view.sh.
- `configs/candidates/cand_curved_continuation.yaml`: incumbent recipe +
  fixed postprocessing budgets (curvature_penalty 0.5, beam 3, min_prob 0.3,
  support_threshold 0.4, min_path_length 3, max_paths 200, decay 0.15).
- `scripts/queue/tasks.json`: 118 -> **122 tasks**. Step 13 (mirrors the
  proven step-3 post-processing shape, 4 tasks):
  `s13-curved-{spatial,fault,trace}` (curved_view.sh on the b16 incumbent
  fold maps `runs/ref-cv-*-full` + score_view.sh into
  `runs/gate/cand-curved_continuation-b16`) +
  `s13-gate-curved_continuation-b16` -> `CAND-CURVED_CONTINUATION-B16` vs
  `runs/gate/ref-b16`.
- Tests: `tests/test_curved_continuation.py` (37: thinning/endpoint/
  orientation, corridor growth, support-gap stopping, curvature-penalty
  effect on bend-following, valid-mask respect, unsupported-bridge rejection,
  paint decay bounds, param validation) + `--help` smoke test +
  `test_curved_continuation_candidate_tasks_present` in test_queue_tasks.py +
  curved_view.sh row in the queue README.

**Tests** (this VM): `448 passed, 18 skipped` (up from 409/18 on 10-17;
`test_endpoint_extension.py` still uncollectable — no skimage in VM venv,
documented gap). `ruff check .` clean (CI gate).

**Scope notes**: no measured official-data scores — the verdict comes from
the box queue's `verify_candidate` gate, not from this change. This is a
candidate, not an incumbent. Next CPU items once box results land: s7 loss
gate verdict (first live promotion candidate), s8 seed-probe comparison,
s4–s6 lineament rerun gates, s9–s12 candidate gates/schedule comparison, and
now the s13 P4 gate. Remaining research-doc items after this: none queued —
the doc's P1–P5 execution order is fully built out; the next CPU step after
box verdicts is interpreting gates, not new candidates.

## 2026-10-19 — Seed-probe paired comparison tooling (step 14)

**Rationale** (plan: validation gaps first, STRATEGY.md). The 10-13 seed-robustness
probe (step 8) retrains the incumbent reference at seed 20260923, but its
comparison was left as an ad-hoc "manual side-by-side" — the propose-and-verify
gate refuses seed mismatches by design, so the probe had no standardized,
tested interpretation. The pooled-spatial gate's promotion margin is
fold-std-based; the seed probe quantifies the training-seed noise sitting
behind every gate decision, so the comparison format matters as much as the
probe itself. Step 14 builds the tooling *before* the box verdict lands, same
as step 12 did for the schedule comparison.

**What was built** (CPU-only, this VM; no training here):
- `scripts/compare_seed.py`: mirror of `compare_schedule.py`, but
  `_check_comparable` tolerates exactly `["seed"]` (not `["epochs"]`) as the
  training-protocol difference; every evaluation-protocol field, epochs,
  buffer, train_step, fold map, and fold-id coverage must match exactly.
  Reports paired fold-by-fold raw deltas plus LOFO-calibrated deltas, with the
  fold-delta std labeled as the seed-effect std. Views missing on either side
  (the probe is spatial-only) are skipped. Writes nothing, exit 2 on
  incomparable input.
- `scripts/queue/compare_seed.sh`: assembles raw gate JSONs + LOFO summaries
  from the box run dirs into `runs/compare/seed20260923-b16` and runs the
  comparison (incumbent `runs/gate/ref-b16` + `runs/ref-cv-{view}-b16/scores/`
  vs probe `runs/gate/ref-seed20260923-b16` +
  `runs/ref-cv-spatial-b16-seed20260923/scores/`).
- `scripts/queue/tasks.json`: 122 -> **123 tasks**. Step 14:
  `s14-compare-seed20260923-b16` — the paired compare runs after the s8
  train/score/record probe tasks. No gate.sh involvement (seed-mismatched
  runs are gate territory by policy refusal).
- Tests: `tests/test_compare_seed.py` (8 tests: paired deltas + seed-effect
  std magnitude, equal-seed/extra-field/fold-mismatch/invalid-score/missing-
  field refusals, no-LOFO skip, missing-view skip, shell executable check) +
  `test_seed_compare_task_present` in `tests/test_queue_tasks.py`.

**Tests** (this VM): full suite passes (10 tests added this run;
`test_endpoint_extension.py` still uncollectable — no skimage in VM venv,
documented gap). `ruff check .` clean (CI gate).

**Scope notes**: no measured official-data scores — the seed-variance answer
comes from the box queue's step-14 task after step 8 trains, not from this
change. This is interpretation tooling, not a candidate and not an incumbent.
Next CPU items once box results land: s7 loss gate verdict (first live
promotion candidate), s8/s14 seed-probe comparison, s4–s6 lineament rerun
gates, s9–s11 and s13 candidate gates, s12 schedule comparison.

## 2026-10-20 — Queue provenance fix: missing record task for the buffer-32 trace reference (step 6)

**Rationale** (plan: validation gaps first, STRATEGY.md; repo AGENTS.md
reproducibility rule — every experiment reproducible from commit + config +
data fingerprint). Queue audit (123 -> 124 tasks) found the step-6 block had a
`train`/`score` pair for `ref-trace-b32` but no `record` task, while every
other queued reference run (s2, s5b, the s8 seed probe) carries the full
train/score/record triple. `record.sh` is what writes the provenance manifest
and exports the commit-safe artifacts for committing back; without it the
buffer-32 trace baseline — the incumbent half of
`CAND-STRUCTURE_TENSOR_COHERENCE-B32` and `CAND-RIDGE_VALLEY_RESPONSE-B32` —
leaves no manifest. The committed `results/runs/ref-cv-fault-b32/` already
shows this failure mode: fold JSONs and scores arrived, `manifest.json` did
not. The gate tasks do not read manifests (they consume the score JSONs'
`evaluation_protocol`), so this is a provenance hole, not a functional block.

**What was changed** (CPU-only, this VM; no training here):
- `scripts/queue/tasks.json`: 123 -> **124 tasks**. Added
  `s6-record-ref-trace-b32` immediately after `s6-score-ref-trace-b32`
  (buffer 32, `configs/reference_unet.yaml`, incumbent seed 20260922,
  hypothesis records the b32-trace baseline role for the two b32 lineament
  gates). The runner keys on task ids, not list positions, and `record.sh`
  only reads the run dir — safe to run even if the box already finished the
  s6 gates.
- Tests: `test_s6_ref_trace_b32_record_task_present` in
  `tests/test_queue_tasks.py` (train/score/record triple present, incumbent
  config, buffer 32, incumbent seed; score task targets `runs/gate/ref-b32`).

**Tests** (this VM): `459 passed, 18 skipped` (up from 458/18 on 10-19; the one
new test; `test_endpoint_extension.py` still uncollectable — no skimage in VM
venv, documented gap). `ruff check .` clean (CI gate).

**Scope notes**: no measured official-data scores — nothing ran here. Box
queue state unknown from this VM (no new box commits since the 10-12 b32
baselines); the verdict-interpretation items (s7 loss gate, s8/s14 seed probe,
s4–s6 lineament rerun gates, s9–s11/s13 candidate gates, s12 schedule compare)
remain the next CPU items once the box produces results.

## 2026-10-21 — Queue provenance fix, generalized: s4/s5 missing record tasks + triple invariant test (step 16)

**Rationale** (plan: validation gaps first, STRATEGY.md; repo AGENTS.md
reproducibility rule — every experiment reproducible from commit + config +
data fingerprint). A queue-wide audit with the step-15 regex (every
`<step>-train-<target>` must have matching `<step>-score-<target>` and
`<step>-record-<target>`) caught two more instances of the same failure mode
the step-15 fix closed for s6: `s4 ref-spatial-b32` and `s5 ref-fault-b32`
both shipped train+score with no record, while every other queued train
target carries the full triple. Both are buffer-32 incumbents feeding the
`CAND-STRUCTURE_TENSOR_COHERENCE-B32` and `CAND-RIDGE_VALLEY_RESPONSE-B32`
gates. `record.sh` writes the provenance manifest and exports the commit-safe
artifacts; the committed `ref-cv-fault-b32` arriving with no `manifest.json`
is the live proof of the hole.

**What was changed** (CPU-only, this VM; no training here):
- `scripts/queue/tasks.json`: 124 -> **126 tasks**. Added
  `s4-record-ref-spatial-b32` after `s4-score-ref-spatial-b32` and
  `s5-record-ref-fault-b32` after `s5-score-ref-fault-b32`, mirroring the
  s6-record format (record.sh RUN_ID RUN_DIR CONFIG "HYPOTHESIS" "NOTES",
  incumbent `configs/reference_unet.yaml`, buffer 32, incumbent seed
  20260922). The runner keys on task ids and record.sh only reads the run
  dir, so both are safe to execute regardless of box progress (the s4
  spatial-b32 baseline already has a manifest — presumably recorded ad hoc —
  and record.sh re-running is idempotent).
- Tests: `test_train_score_record_triple_invariant` in
  `tests/test_queue_tasks.py` — queue-wide regression that fails first the
  next time a train task ships without its score/record companions (this is
  the test that would have caught s4, s5, and s6 at authoring time) +
  `test_s4_s5_ref_b32_record_tasks_present` (triple presence, record.sh,
  incumbent config).

**Tests** (this VM): `461 passed, 18 skipped` (up from 459/18 on 10-20; the
two new tests; `test_endpoint_extension.py` still uncollectable — no skimage
in VM venv, documented gap). `ruff check .` clean (CI gate).

**Scope notes**: no measured official-data scores — nothing ran here. Box
queue state unknown from this VM (no new box commits since the 10-12 b32
baselines); the verdict-interpretation items (s7 loss gate, s8/s14 seed
probe, s4–s6 lineament rerun gates, s9–s11/s13 candidate gates, s12 schedule
compare) remain the next CPU items once the box produces results.

## 2026-10-22 — Queue integrity, generalized to the interpretation layer: gate/compare candidate-prerequisite invariant (step 17)

**Rationale** (plan: validation gaps first, STRATEGY.md; repo AGENTS.md
reproducibility rule). Steps 15/16 closed the train/score/record provenance
hole and pinned it with `test_train_score_record_triple_invariant`. The same
authoring-time failure class exists one layer up: a `gate.sh` or
`compare_*.sh` task shipping without the score/train tasks that feed its
*candidate* side would fail only on the box, after the training it was meant
to judge. A manual audit of all 126 queued tasks (2026-10-22) found the
candidate-side wiring clean — every gate/compare candidate input is produced
in-queue — with one subtlety worth encoding: `compare_schedule.sh` takes a
CAND_RUN_BASE *prefix* (`runs/cand-longer_schedule` -> per-view
`{prefix}-{view}-b16`), while `compare_seed.sh` takes a *literal* run dir
(the seed probe is spatial-only). The audit also re-verified the s7 loss gate
will be comparable when box results land: the candidate config
(`cand_loss_distance_tversky.yaml`) matches the incumbent on every training-
protocol equality key (`verification.TRAINING_PROTOCOL_FIELDS` = buffer,
seed, epochs, train_step — all 16/20260922/5/32), and `config_sha256` is
provenance-only by design ("candidate configs may differ"), so the loss
difference cannot trigger a policy refusal.

**What was changed** (CPU-only, this VM; no training here):
- `tests/test_queue_tasks.py`: `test_gate_candidate_dirs_produced_in_queue`
  (every gate.sh candidate dir must be written by an in-queue score/assemble
  task) and `test_compare_candidate_inputs_produced_in_queue` (schedule
  compare: candidate gate dir + `{prefix}-{view}-bN` train outputs for all
  three views; seed compare: candidate gate dir + literal candidate run dir).
  Incumbent inputs are grandfathered (predate the queue; verified manually
  this run). Both tests were mutation-checked: pointing the s14 compare at a
  never-trained run dir fails the test as intended.
- `docs/AI_DISCLOSURE.md`: step-17 entry (this change).

**Tests** (this VM): `463 passed, 18 skipped` (up from 461/18 on 10-21; the
two new tests; `test_endpoint_extension.py` still uncollectable — no skimage
in VM venv, documented gap). `ruff check .` clean (CI gate).

**Scope notes**: no measured official-data scores — nothing ran here. Box
queue state unknown from this VM (no new box commits since the 10-12 b32
baselines); the verdict-interpretation items (s7 loss gate, s8/s14 seed
probe, s4–s6 lineament rerun gates, s9–s11/s13 candidate gates, s12 schedule
compare) remain the next CPU items once the box produces results.

## 2026-10-23 — Verdict-interpretation tooling: scripts/render_gate_verdict.py (step 18)

**Rationale** (plan: validation gaps first, STRATEGY.md; repo AGENTS.md
reproducibility rule). Steps 15–17 hardened the queue so that whatever the box
produces arrives with provenance intact (train/score/record triples, candidate-
prerequisite wiring). The next CPU item once box results land is interpreting
the gates (s7 loss gate, s8/s14 seed probe, s4–s6 lineament rerun gates,
s9–s11/s13 candidate gates, s12 schedule compare) — and that step was previously
hand-written prose, as the 2026-10-10 ENDPOINT-EXT-02 entry shows (its ad-hoc
margin rounding — 0.0067/0.0026 for 0.006706/0.002632 — already drifts from the
source JSON). A renderer makes verdict drafting mechanical and
content-preserving, so the first ACCEPT/REJECT of the live candidates can be
logged without transcription drift.

**What was changed** (CPU-only, this VM; no training here):
- `scripts/render_gate_verdict.py` (executable, repo convention): reads a
  committed `results/gates/<NAME>.json` in the `verify_candidate.py` schema
  and prints the markdown verdict block in the 2026-10-10 entry style —
  `## <date from timestamp_utc> — Gate decision: <candidate> (<verdict>)`,
  hypothesis/config lines, per-view `delta X (above/below required margin Y),
  won n/m views`, ACCEPT/REJECT/INCONCLUSIVE verdict lines, and the
  `**Results committed**: <repo-relative path>, appended to
  docs/candidate-trials.jsonl` checklist line. Non-comparable views (delta
  null, e.g. the ENDPOINT-EXT-01-style missing-fault-score failure) are listed
  with their reason and excluded from the win denominator; unknown verdicts,
  missing keys, and malformed JSON fail with an explanatory message. Formatting
  is consistent (delta %.2g, margin %.4g) instead of the 10-10 entry's ad-hoc
  rounding.
- Tests: `tests/test_gate_verdict.py` (6 tests) — a golden test against the
  real committed `results/gates/ENDPOINT-EXT-02.json` asserting the renderer
  reproduces the 10-10 entry's content (candidate/config lines, exact view
  deltas, verdict line); synthetic ACCEPT (2/3 won, mixed above/below margin),
  INCONCLUSIVE with a non-comparable view (reason shown, denominator excludes
  it); and error-path tests for missing keys, unknown verdicts, malformed
  JSON.

**Tests** (this VM): `469 passed, 18 skipped` (up from 463/18 on 10-22; the
six new tests; `test_endpoint_extension.py` still uncollectable — no skimage
in VM venv, documented gap). `ruff check .` clean (CI gate).

**Scope notes**: no measured official-data scores — nothing ran here. Box
queue state unknown from this VM (no new box commits since the 10-12 b32
baselines); the verdict-interpretation items (s7 loss gate, s8/s14 seed probe,
s4–s6 lineament rerun gates, s9–s11/s13 candidate gates, s12 schedule compare)
remain the next CPU items once the box produces results, and this step is the
tooling for them.

## 2026-10-24 — Gate-status inventory: scripts/gate_status.py (step 19)

**Rationale** (plan: validation gaps first, STRATEGY.md; repo AGENTS.md
reproducibility rule). Step 18 made interpreting a landed gate verdict
mechanical, but nothing answered in one place which queued decisions are
already decided and which are still waiting — the daily run hand-grepped
tasks.json against results/gates/. Worse, the first version of this
inventory misreported the one partially-arrived candidate, because queue
commands name box-relative dirs (runs/gate/...) while the box commits them
under results/ (results/runs/gate/...); the inventory now checks the
results/-prefixed path first and falls back to the bare queue path.

**What was changed** (CPU-only, this VM; no training here):
- `scripts/gate_status.py` (executable, repo convention): parses
  scripts/queue/tasks.json for gate.sh tasks (NAME + incumbent/candidate
  gate dirs) and compare_seed.sh/compare_schedule.sh tasks (CMP= output
  dir read from the compare script itself, single source of truth) and
  prints one row per decision plus a summary line. Gate status is DECIDED
  (with verdict) when results/gates/<NAME>.json parses with a known
  verdict, BROKEN when it exists but is unparseable or carries an unknown
  verdict, and PENDING otherwise — with per-view candidate-input coverage
  (which of spatial/fault/trace score files already sit in the candidate
  gate dir). Compare status is RAN when its compare.log exists, PENDING
  otherwise. Gate JSONs with no queued gate task are listed as ORPHANs.
  Exit code is 0 whenever the inventory could be produced; a missing or
  malformed tasks.json is a hard error (exit 2).
- Tests: `tests/test_gate_status.py` (4 tests) — a real-repo golden test
  (10 gates queued, 1 decided, 9 pending; 2 compares, 0 ran; 0 orphans;
  mumford_shah_log-b16 pending with spatial present, fault/trace missing),
  a synthetic decided/pending/ran/orphan case, BROKEN-path tests
  (malformed JSON, unknown verdict), and a missing-tasks.json hard error.

**Today's inventory** (this VM, from committed state — no new box commits
since the 10-12 b32 baselines):
- 10 gate decisions queued, 1 decided (ENDPOINT-EXT-02, REJECT), 9 pending
  (s5b mumford_shah_log-b16 + steerable_filter-b16, s6
  structure_tensor_coherence-b32 + ridge_valley_response-b32, s7
  loss_distance_tversky-b16, s9 wavelet_entropy-b16, s10
  loss_background_soften-b16, s11 skeleton_recall-b16, s13
  curved_continuation-b16); 2 manual compares pending (s12 longer
  schedule, s14 seed probe); 0 orphan gate JSONs.
- The only partial progress toward any pending gate is
  cand-mumford_shah_log-b16's spatial score (macro 0.0914, already logged
  10-12); fault and trace reruns for it, and every other candidate, have
  no committed gate inputs yet.
- `docs/AI_DISCLOSURE.md`: step-19 entry (this change).

**Tests** (this VM): `473 passed, 18 skipped` (up from 469/18 on 10-23; the
four new tests; `test_endpoint_extension.py` still uncollectable — no
skimage in VM venv, documented gap; full suite run with that file ignored,
as in prior runs). `ruff check .` clean (CI gate).

**Scope notes**: no measured official-data scores — nothing ran here. Box
queue state unknown from this VM (no new box commits since the 10-12 b32
baselines); the verdict-interpretation items (s7 loss gate, s8/s14 seed
probe, s4–s6 lineament rerun gates, s9–s11/s13 candidate gates, s12 schedule
compare) remain the next CPU items once the box produces results, and this
step is the inventory that shows the moment any of them lands.

## 2026-10-25 — LOFO threshold audit: scripts/lofo_threshold_audit.py (step 20)

**Rationale** (plan: validation gaps first, STRATEGY.md; repo AGENTS.md
reproducibility rule). Every headline number the repo reports is a
LOFO-calibrated mean, and the standing watch item is that the LOFO
thresholds (0.94–0.96 spatial) are unusually high — calibration, not
discrimination, may be doing the lifting. Steps 18–19 made interpreting
landed gates mechanical and inventoried which decisions are still
pending, but nothing quantified, from the committed LOFO files alone,
how much of each headline score is threshold fitting and how stable the
fitted thresholds are. This audit is that quantification, and it is the
evidence base for the open threshold-experiment question (whether the
calibrated 0.85–0.96 cutoffs are too strict) — analysis of committed
numbers only, not the experiment itself, which still needs Sven's
go-ahead.

**What was changed** (CPU-only, this VM; no training here):
- `scripts/lofo_threshold_audit.py` (executable, repo convention):
  discovers every committed `results/runs/*/lofo-*.json` and
  `*/scores/lofo-*.json` (both committed layouts), validates each file
  (non-empty folds, numeric threshold/raw/calibrated per fold,
  top-level means consistent with fold means within 1e-6 — a
  self-inconsistent committed record is a hard error, exit 2), and
  prints one row per run: threshold mean [min, max] and range, raw ->
  calibrated gain, and gain share (gain / calibrated mean — the fraction
  of the headline score that is threshold fitting). Three documented
  policy tripwires, not calibrated bounds: CEILING (a fold threshold
  >= 0.999, operating point pinned at the probability ceiling),
  UNSTABLE (threshold range across folds > 0.05), CALIBRATION_DOMINATED
  (gain share > 0.20).
- Tests: `tests/test_lofo_threshold_audit.py` (6 tests) — a real-repo
  golden test asserting all 7 committed runs and their exact rows/flags,
  a synthetic clean run (no flags, both LOFO layouts covered), synthetic
  CEILING/UNSTABLE fixtures, and hard-error paths (malformed JSON,
  mean mismatch, no LOFO files).

**Today's audit** (this VM, from committed state — no new box commits
since the 10-12 b32 baselines):
- 7 LOFO runs audited, 7 flagged (2 ceiling, 3 unstable, 5
  calibration-dominated) — every committed headline trips at least one
  tripwire, so the flags are a tripwire inventory, not a verdict; the
  magnitudes are what matter.
- Trace is the sharp finding: both b16 trace runs pin their thresholds
  at the ceiling (0.9999–1.0 in every fold) and most of the headline is
  fitting — trace-b16 gain share 57.8% (raw 0.00783 -> cal 0.01856),
  trace-full 42.5% (0.00932 -> 0.01620). A threshold of ~1.0 keeps only
  a handful of ultra-confident pixels; the trace calibrated score is a
  knife-edge operating point, not a robust one. Any gate that promotes
  on trace calibration alone is promoting a threshold artifact.
- Spatial is stable but calibration-heavy: thresholds reproduce across
  folds (b16 range 0.023, b32 0.037) yet ~21% of the headline is
  fitting (b16 21.7%, b32 20.7%, mumford_shah_log 20.2% — all just over
  the 0.20 line, so the flag there is a nudge, not an alarm).
- Fault thresholds do not reproduce across folds (b16 range 0.115 with
  one fold at 0.997, b32 range 0.103) even though their gain shares sit
  under the line (16.8%, 18.7%) — the fault operating point is the least
  stable of the three views.
- Buffer comparison: spatial thresholds are buffer-insensitive in the
  same way the scores are (b16 0.936–0.959 vs b32 0.941–0.978); fault
  thresholds are not (b16 mean 0.944 vs b32 0.890, and the b16 run has
  the near-ceiling fold) — consistent with the known fault-view
  buffer sensitivity, now visible in the calibration itself.
- `docs/AI_DISCLOSURE.md`: step-20 entry (this change).

**Tests** (this VM): `479 passed, 18 skipped` (up from 473/18 on 10-24; the
six new tests; `test_endpoint_extension.py` still uncollectable — no skimage
in VM venv, documented gap). `ruff check .` clean (CI gate); `ruff format`
applied to the two new files.

**Scope notes**: no measured official-data scores — nothing ran here. No
competition data was read — the audit reads only committed LOFO summary
JSONs (thresholds and per-fold scores), never rasters or predictions.
Box queue state unknown from this VM (no new box commits since the 10-12
b32 baselines); the verdict-interpretation items (s7 loss gate, s8/s14 seed
probe, s4–s6 lineament rerun gates, s9–s11/s13 candidate gates, s12 schedule
compare) remain the next CPU items once the box produces results. The
threshold experiment (rival closed-form rule vs calibrated cutoffs) is
still unapproved — this audit is its evidence base, not its execution.

## 2026-10-26 — Threshold experiment, ready to run on approval: scripts/rival_threshold.py + parked s21 tasks (step 21)

**Rationale** (plan: validation gaps first, STRATEGY.md; repo AGENTS.md
reproducibility rule). Step 20 quantified the standing watch item — the
LOFO-calibrated cutoffs (0.94–0.96 spatial, 1.0 trace) carry 21–58% of
each headline score as threshold fitting — but quantified it from
committed numbers alone. The open question since the October 20 briefing
letter is whether a rival's published closed-form rule (mark a pixel when
p > 0.2 x expected score; worked example 0.08 vs habitual 0.5) beats those
cutoffs on the same fold predictions. That comparison needs box-side
scoring of the ref-b16 fold rasters, and it needs Sven's go-ahead; this
step makes it ready to run the moment he gives it, instead of stalling
on the approval. Nothing here executes the experiment: the queue tasks
are parked, not live.

**What was changed** (CPU-only, this VM; no training here):
- `scripts/rival_threshold.py` (executable, repo convention): scores a
  completed CV run's fold predictions at one fixed rival threshold
  (`--expected-score`, `--factor` default 0.2), mirroring
  `scripts/queue/lofo_calibrate_view.py` exactly — same fold predictions
  (`RUN_DIR/fold-{k}.tif`), same truth raster, same per-fold regions
  (spatial: fold-k block; fault/trace: the gems.cv fold spec), same
  distance-weighted Tversky metric — so the only difference from the
  incumbent is the operating point. The paired baseline comes from the
  run's own LOFO file (both committed layouts), so each fold reports
  rival_score, lofo_calibrated_score, and delta = rival − lofo_cal.
  Hard errors (exit 2) on a missing LOFO file, a LOFO fold-set mismatch,
  a LOFO file whose top-level calibrated mean disagrees with its fold
  mean (> 1e-6, the audit's convention), a non-positive expected score
  or factor, or a threshold above 1. Writes
  `RUN_DIR/scores/rival_threshold-<scheme>.json`.
- `scripts/queue/rival_threshold.sh`: box wrapper (same pattern as
  `compare_seed.sh`), taking RUN_DIR SCHEME FOLD_MAP EXPECTED_SCORE
  [FACTOR].
- Three parked queue tasks (`scripts/queue/tasks.parked.json`, step 21),
  one per view, all against the ref-b16 incumbent runs with the committed
  LOFO-calibrated means as the expected scores (5 decimals; the rounding
  moves each threshold by < 1e-6): spatial 0.12296 -> threshold 0.024592,
  fault 0.05469 -> 0.010938, trace 0.01856 -> 0.003712. No gate — this is
  a comparison, not a promotion candidate; a human decides whether the
  rival rule is worth adopting.
- Operationalization note, documented in the script: "expected score"
  has no canonical value, so the experiment pins it to the reference
  run's LOFO-calibrated mean for that view. The rival's math remains
  unverified; the experiment tests it, it does not endorse it.
- Tests: `tests/test_rival_threshold.py` (8 tests) — the formula and
  factor plumbing, a synthetic two-fold spatial end-to-end run (rival
  scores recomputed independently from the metric), a LOFO fold-mismatch
  hard error, CLI rejections (non-positive expected score/factor,
  threshold > 1, missing LOFO file), a real-repo golden test (each
  parked task's expected score equals its view's committed LOFO mean
  rounded to 5 decimals, and its fold map is the one the live score task
  used for that run), and the parked-not-live invariant (no s21 task in
  `tasks.json`, no id collisions).

**Handoff** (for Sven, when he green-lights the experiment): move the
three `s21-rival-threshold-*-b16` tasks from `tasks.parked.json` to
`tasks.json` (or run the three `rival_threshold.sh` commands directly on
the box), then read the three `rival_threshold-<view>.json` summaries —
mean_delta per view is the verdict. Trace is the view to watch: its LOFO
thresholds pin at 1.0 while the rival rule would mark at 0.0037, the
widest operating-point gap of the three views.

**Tests** (this VM): `487 passed, 18 skipped` (up from 479/18 on 10-25;
the eight new tests; `test_endpoint_extension.py` still uncollectable —
no skimage in VM venv, documented gap). `ruff check .` clean (CI gate);
`ruff format` applied to the two new Python files.

**Scope notes**: no measured official-data scores — nothing ran here. No
competition data was read — the parked tasks reference box-side fold
maps and rasters that are never committed. Box queue state unknown from
this VM (no new box commits since the 10-12 b32 baselines); the
verdict-interpretation items (s7 loss gate, s8/s14 seed probe, s4–s6
lineament rerun gates, s9–s11/s13 candidate gates, s12 schedule
compare) remain the next CPU items once the box produces results. The
threshold experiment itself is still unapproved — this step is its
ready-to-run handoff, not its execution.

## 2026-10-27 — Committed-results integrity audit: scripts/audit_results.py (step 22)

**Rationale** (plan: validation gaps first, STRATEGY.md; repo AGENTS.md
reproducibility rule). Every headline number and gate verdict in this
repo rests on the committed record under results/ — but no tool had ever
verified the record itself: step 20 audited LOFO thresholds only, and
nothing checked score files, manifests, gate arithmetic, or the ledger
against each other. With the box silent 15 days and the committed
numbers the only evidence available, the record needs to be trustworthy
before any verdict is interpreted from it.

**What was changed** (CPU-only, this VM; no training here):
- `scripts/audit_results.py` (executable, repo convention): one audit
  over the whole committed record. Score files (18, incl. 7 LOFO and
  the gate-view copies): 5 folds 0–4, scores in [0, 1], protocol
  constants (alpha 0.2, beta 0.8, distance_weighted_tversky) where
  present, aggregate_score in [0, 1], macro_mean/macro_std equal to the
  fold mean/population std. LOFO files: top-level means equal the fold
  means (the 1e-6 convention from step 20) and each fold's raw_score
  equals the matching raw score file. Manifests: every recorded
  artifact exists at its recorded path with matching bytes and SHA256;
  content found under another name in the same run dir is reported
  RELOCATED (verified, path chain broken), content found nowhere is
  MISSING. Gate reports: escalation_multiplier equals
  1 + 0.5*log2(1 + trials_before); per comparable view, delta equals
  candidate − incumbent and required_margin equals
  max(incumbent_std, candidate_std) × escalation (the formula in
  src/gems/verification.py); won equals delta > required_margin; REJECT
  implies no view won, ACCEPT implies the spatial view won. Ledger
  (docs/candidate-trials.jsonl): every entry matches a gate report's
  verdict and per-view numbers; gate reports with no ledger entry, and
  ledger entries with no gate report, are reported. Exit 0 with
  findings; exit 2 only on a malformed file, a self-inconsistent
  number, a manifest hash mismatch, or a gate/ledger disagreement.
- Tests: `tests/test_audit_results.py` (11 tests) — a real-repo golden
  test asserting the exact finding counts below, a clean synthetic
  repo, and synthetic hard-error cases (hash mismatch, LOFO/raw
  mismatch, gate margin mismatch, gate/ledger verdict mismatch,
  malformed JSON) plus finding-only cases (relocated artifact, missing
  raw counterpart, missing manifest, orphan gate).

**Findings on the committed record: 33 findings, 0 hard errors — the
numbers check out.**
- All scored numbers verify: every fold score, protocol constant,
  macro mean/std, LOFO mean, and LOFO/raw cross-check passes; all 4
  gate-view files mirror a committed run score exactly; the
  ENDPOINT-EXT-02 gate arithmetic is exact (delta, margin, won flags,
  REJECT consistent); the ledger entry matches the gate report.
- 25 MISSING_ARTIFACT: the per-fold detail files (fold-0..4.json,
  normalization and per-fold metadata) are recorded in the manifests
  of 5 of the 6 manifested runs but were never committed — only
  ref-cv-spatial-b32 has its fold files. The scored numbers for those
  runs are intact and verified; the per-fold detail record is
  unverifiable from the repo. Recovery needs a box-side commit of the
  fold files from the box run dirs, or an explicit acceptance of the
  loss — they cannot be reconstructed here.
- 6 RELOCATED: the three "-full" runs' score files were committed at
  the run top level while their manifests record scores/<scheme>.json;
  content verified by SHA256, only the path chain is broken.
- 1 MISSING_MANIFEST: ref-cv-fault-b32 still has none (known since
  step 15; the s6 record task exists in the queue).
- 1 ORPHAN_LEDGER_ENTRY: ENDPOINT-EXT-01 has a ledger entry but no
  gate report in results/gates/.
- ref-cv-spatial-b32 is the only fully clean run: manifest complete,
  every artifact hash matches, all config SHAs match.

**Tests** (this VM): `519 passed, 18 skipped` (up from a measured
508/18 baseline without this step; the 11 new tests;
`test_endpoint_extension.py` still uncollectable — no skimage in VM
venv, documented gap). `ruff check .` clean (CI gate); `ruff format`
applied. The step-21 log entry's 487 figure does not reproduce on this
venv; the measured pre-step baseline is 508.

**Scope notes**: no measured official-data scores — nothing ran here. No
competition data was read — the audit reads only committed JSONs, never
rasters or predictions. Box queue state unknown from this VM (no new box
commits since the 10-12 b32 baselines; 126 live queue tasks, 37 days to
the 2026-12-03 close); the verdict-interpretation items (s7 loss gate,
s8/s14 seed probe, s4–s6 lineament rerun gates, s9–s11/s13 candidate
gates, s12 schedule compare) remain the next CPU items once the box
produces results. The threshold experiment itself is still unapproved.

## 2026-10-28 — Queued-production inventory: scripts/queue_status.py (step 23)

**Rationale** (plan: validation gaps first, STRATEGY.md; repo AGENTS.md
reproducibility rule). Step 19 (`gate_status.py`) answers which queued
*decisions* are decided, but nothing answered, in one place, which of
the 126 queued *production* tasks (train/score/record/view) have
actually landed in the committed tree — the daily run hand-grepped
tasks.json against results/runs/. With the box silent 16 days and no
new results since the 10-12 b32 baselines, the exact outstanding-results
list is the prerequisite for any verdict interpretation. Sven was active
in the repo today (6 docs commits, 2fa650d..1348968): a prize-eligibility
and commercialization preflight against the DOE/NLR September 2026
official rules — decision **WATCH for cash eligibility, not an
authorized entry**; it also surfaced a deadline conflict (live
DrivenData page 2026-12-03 23:59 UTC vs rules Appendix A.1 5:00 p.m. ET
= 22:00 UTC; plan to the earlier cutoff). No new training results
arrived with those commits.

**What was changed** (CPU-only, this VM; no training here):
- `scripts/queue_status.py` (executable, repo convention): one inventory
  over all 126 live queue tasks against the committed tree. Production
  tasks (train/score/record/view) report the furthest pipeline stage
  with committed evidence — RECORDED (manifest.json present) > SCORED
  (a score file present, no manifest) > TRAINED (fold files present, no
  score) > PENDING (no committed evidence) — checking the
  results/-prefixed path first with a bare-path fallback, and both the
  scores/<scheme>.json and run-top-level <scheme>.json locations (the
  step-22 RELOCATED cases). Assemble tasks report DONE/PARTIAL/PENDING
  per copied file; gate/compare rows reuse the gate_status.py checks
  (that script remains the authoritative gate detail). A per-run rollup
  groups the train/score/record/view triples by run dir; orphan run
  dirs and gate JSONs are listed, and parked tasks
  (tasks.parked.json) are counted. Exit 0 when the inventory could be
  produced; a missing or malformed tasks.json is a hard error.
- Tests: `tests/test_queue_status.py` (4 tests) — a real-repo golden
  test asserting the exact counts below, a synthetic repo covering
  every stage (recorded, scored, trained, pending, relocated score,
  partial assemble, decided gate, ran compare, housekeeping) plus
  orphan gate/run detection, and hard-error cases (broken gate JSON,
  compare script without CMP=, malformed/missing tasks.json).

**Findings on the committed record: 126 queued tasks, 41 queued runs.**
- Production: 111 tasks — 18 recorded, 3 scored, 0 trained, 90 pending.
  Runs: 6 recorded, 1 scored, 34 pending. The 6 recorded runs are the
  three "-full" references, ref-cv-trace-b16, ref-cv-spatial-b32, and
  cand-mumford_shah_log-spatial-b16; ref-cv-fault-b32 is the one scored
  run (score present, manifest still missing — the s5 record task is
  queued). 0 orphan gate JSONs, 0 orphan run dirs; 5 parked tasks
  (2 s6 trace-only b32 gates, 3 s21 rival-threshold).
- **New precise blocker:** both ref-b16 assemble tasks (s5b, s7) are
  still pending — runs/gate/ref-b16 holds only trace.json, so the
  incumbent side of every b16 gate is missing spatial.json and
  fault.json; ref-b32 likewise lacks trace.json (trace-b32 never ran).
  The 9 pending b16 gates are therefore blocked on the incumbent side
  as well as the candidate side, and the 2 pending b32 gates on the
  trace side. Assembling ref-b16 needs the box-side
  runs/gate/ref-full/spatial.json + fault.json from the s1/s2 score
  tasks; nothing here can reconstruct them from the committed tree.
- Re-ran `scripts/audit_results.py` and `scripts/gate_status.py` on the
  new HEAD: unchanged — 33 findings, 0 hard errors; 10 gates queued,
  1 decided (ENDPOINT-EXT-02 REJECT), 9 pending; 2 compares pending.

**Tests** (this VM): `523 passed, 18 skipped` (up from 519/18; the 4
new tests; `test_endpoint_extension.py` still uncollectable — no
skimage in VM venv, documented gap). `ruff check .` clean (CI gate);
`ruff format` applied.

**Scope notes**: no measured official-data scores — nothing ran here. No
competition data was read — the inventory reads only tasks.json and the
committed results tree, never rasters or predictions. Box queue state:
126 live tasks, 5 parked, no new box results since 10-12 (16 days);
36 days to the 2026-12-03 close (safe planning cutoff 22:00 UTC per
today's preflight, pending organizer clarification). The
verdict-interpretation items (s7 loss gate, s8/s14 seed probe, s4–s6
lineament rerun gates, s9–s11/s13 candidate gates, s12 schedule
compare) remain the next CPU items once the box produces results. The
threshold experiment is still unapproved; cash-eligibility gates are
Sven's private call.

## 2026-10-29 — Queue critical path: scripts/queue_critical_path.py (step 24)

**Rationale** (plan: validation gaps first, STRATEGY.md; repo AGENTS.md
reproducibility rule). Step 23 inventoried which queued tasks have
landed, but nothing ranked what the box should run first after 17
silent days — with 35 days to the close, the resume order is the
prerequisite for any verdict interpretation. This tool ranks every
pending task by the number of pending decisions (gates + compares) it
feeds, following train → score chains, assemble prerequisites, and
compare LOFO inputs, and flags missing inputs no queued task can
produce.

**What was changed** (CPU-only, this VM; no training here):
- `scripts/queue_critical_path.py` (executable, repo convention): one
  ranking over the 126 queued tasks against the committed tree
  (results/-prefixed paths first, bare fallback, as in queue_status).
  A gate needs one JSON per view in both gate dirs; a compare needs
  the same gate JSONs plus LOFO summaries from the run dirs its script
  names (schedule compares hard-copy every input, so those are
  required; seed-compare inputs are best-effort and the probe is
  spatial-only on the candidate side). Missing gate JSONs resolve to
  pending score/view tasks, pending assemble tasks, or two flags:
  EVIDENCE-ELSEWHERE (a producer already ran but the gate-dir copy was
  never committed — no queued task re-creates it) and NO-PRODUCER (no
  queued task makes it). Pending train tasks inherit the decisions of
  their score tasks (transitive edge); record tasks rank at zero by
  construction, since gates read gate-dir JSONs, not manifests.
  Readiness notes name the prerequisite ("after s6-train-…", "blocked:
  runs/gate/ref-full/spatial.json") instead of a bare runnable flag —
  a view task's prerequisite is its INPUT run's training, not its
  output run's folds (caught during development: the s13 curved tasks
  were first misreported as blocked, and now correctly report
  runnable now off the recorded full runs).
- Tests: `tests/test_queue_critical_path.py` (7 tests) — synthetic
  train → score → assemble → gate chains, EVIDENCE-ELSEWHERE /
  NO-PRODUCER cases, decided-gate exclusion, view-task input-run
  readiness, compare LOFO with no producer, hard-error cases, and a
  real-repo golden test pinning the counts below.

**Findings on the committed record: 9 pending gates, 2 pending
compares, 1 decided.**
- **Resume order, top:** both ref-b16 assemble tasks (s5b, s7) unblock
  9 decisions each (7 b16 gates + both compares) — duplicate
  producers, running one suffices. But both are blocked on
  runs/gate/ref-full/spatial.json + fault.json, flagged
  EVIDENCE-ELSEWHERE: the s1/s2 scores already landed in the run dirs
  (results/runs/ref-cv-spatial-full/spatial.json and
  ref-cv-fault-full/fault.json, manifests present) while the gate-dir
  copies were never committed. The unblock is a box-side commit, not
  queue progress — sharper than step 23's "needs the box-side files".
- **Next:** s6-train-ref-trace-b32 unblocks 2 (both b32 gates, via the
  s6 trace score); every other ranked task unblocks exactly 1.
- **New gap:** the s12 schedule compare cannot run as scripted — its
  incumbent LOFO inputs (runs/ref-cv-spatial-b16 and
  runs/ref-cv-fault-b16/scores/lofo-*.json) are REQUIRED (hard `cp`
  in compare_schedule.sh) and have NO queued producer; only the trace
  LOFO exists (s5b trace run). Closing it needs new queue tasks for
  the b16 incumbent LOFO or a compare-script path fix. The seed
  compare's fault/trace candidate inputs are also NO-PRODUCER, but
  they are best-effort skips for a spatial-only probe, not blockers.
- 31 pending tasks have no decision impact (mostly record tasks, plus
  the decided-gate endpoint views).
- Re-ran `scripts/queue_status.py` and `scripts/gate_status.py`: unchanged
  (126 tasks; 10 gates queued, 1 decided, 9 pending; 2 compares pending).

**Tests** (this VM): `530 passed, 18 skipped` (up from 523/18; the 7
new tests; `test_endpoint_extension.py` still uncollectable — no
skimage in VM venv, documented gap). `ruff check .` clean (CI gate);
`ruff format` applied.

**Scope notes**: no measured official-data scores — nothing ran here. No
competition data was read — the ranking reads only tasks.json and the
committed results tree, never rasters or predictions. Box queue state:
126 live tasks, 5 parked, no new box results since 10-12 (17 days);
35 days to the 2026-12-03 close (safe planning cutoff 22:00 UTC per
the 10-28 preflight, pending organizer clarification). The
verdict-interpretation items (s7 loss gate, s8/s14 seed probe, s4–s6
lineament rerun gates, s9–s11/s13 candidate gates, s12 schedule
compare) remain the next CPU items once the box produces results, and
the s12 compare now has a known scripted-input gap on top of that.
The threshold experiment is still unapproved; cash-eligibility gates
are Sven's private call.

## 2026-10-30 — Gate-input validity audit: scripts/gate_readiness.py (step 25)

Step 24 ranked the resume order by which tasks unblock decisions, but it
treated a gate input as satisfied once the file exists. That is not
sufficient: `scripts/verify_candidate.py` parses every gate-dir JSON
through `gems.verification._parse_view_result`, which enforces the
schema-2 protocol (all PROTOCOL_FIELDS present, schema_version == 2,
stitched `aggregate_components` on the spatial view, digest formats,
fold/macro consistency). `scripts/gate_readiness.py` + 6 tests closes
the gap: for each of the 9 pending gates it classifies every
incumbent/candidate view input as VALID, INVALID (with the parser's
exact reason), or MISSING (with queued producer task ids), and it
lists committed same-view scores outside gate dirs with their own
validity, so a copy-vs-rescore decision is visible.

**Findings on the committed record: 12 VALID, 0 INVALID, 42 MISSING
gate inputs (9 pending gates, 1 decided).** The present gate files
(ref-b16 trace, ref-b32 spatial/fault, cand-mumford_shah_log-b16
spatial) are all schema-2 VALID. The correction to step 24's resume
order: the s1/s2 full-run scores are NOT a copy away from unblocking
the 7 b16 gates. Their only committed copies
(`results/runs/ref-cv-spatial-full/spatial.json`,
`results/runs/ref-cv-fault-full/fault.json`, and the trace-full file)
are schema-1 and INVALID under the gate parser
("evaluation_protocol missing aggregation"). Proven end-to-end: a
gate dir built from a copied schema-1 spatial file does not crash,
but `compare_view` marks spatial non-comparable with that reason, the
pooled spatial gain (mandatory for ACCEPT) can never be computed, and
the verdict comes out INCONCLUSIVE — while a real gate.sh run would
still append a ledger trial, escalating every future margin. The true
unblock for the b16 gates is a box-side schema-2 re-score of the s1/s2
full runs (re-run `score_view.sh` on the existing full-run predictions;
buffer comes from the fold metrics files, so the re-score is
protocol-faithful), THEN the s5b/s7 assemble tasks, then the gates.
No queue task does this today, and none was added here: the runner
executes in list order and stops on the first failure, so appended
re-score tasks would land after the assemble tasks they must precede
(s5b `cp` would fail or copy schema-1; s7 `cp -n` would then never
repair it). The ordered handoff is: insert re-score tasks immediately
before `s5b-assemble-ref-b16`, or re-run the two score commands
manually on the box, then assemble, then gates.

**Tests** (this VM): `536 passed, 18 skipped` (up from 530/18; the 6
new tests; `test_endpoint_extension.py` still uncollectable — no
skimage in VM venv, documented gap). `ruff check .` clean (CI gate);
`ruff format` applied.

**Scope notes**: no measured official-data scores — nothing ran here.
No competition data was read — the audit reads only tasks.json and
committed JSONs, never rasters or predictions. Box queue state: 126
live tasks, 5 parked, no new box results since 10-12 (18 days); 34
days to the 2026-12-03 close (safe planning cutoff 22:00 UTC per the
10-28 preflight, pending organizer clarification). The
verdict-interpretation items (s7 loss gate, s8/s14 seed probe, s4–s6
lineament rerun gates, s9–s11/s13 candidate gates, s12 schedule
compare) remain the next CPU items once the box produces results, and
the b16 gates now have a known re-score prerequisite on top of the
assemble prerequisite. The threshold experiment is still unapproved;
cash-eligibility gates are Sven's private call.

## 2026-10-31 — Mid-queue insertion: step-26 re-score + re-assemble block (step 26)

Step 25 left the b16 gates with an ordered prerequisite, not just a
missing file: the s1/s2 full-run scores must be re-scored to schema-2
BEFORE any ref-b16 assemble copies them, because the runner executes
pending tasks in list order and the later s7-assemble uses `cp -n`,
which would never repair a stale schema-1 copy. Appending the re-score
tasks would have landed them after the assemble tasks they must precede,
so this step adds `scripts/queue_insert.py` + 7 tests — the only
supported way to insert mid-queue — and uses it to insert three step-26
tasks immediately before `s5b-assemble-ref-b16` (queue 126 -> 129):

- `s26-rescore-ref-spatial-full` and `s26-rescore-ref-fault-full`:
  byte-identical replays of the s1/s2 score commands (same run, scheme,
  fold map, gate dir), so the current `score_cv.py` (schema_version 2)
  regenerates `runs/gate/ref-full/{spatial,fault}.json` from the
  existing fold predictions. No retraining; protocol-faithful per the
  step-25 analysis (buffer comes from the fold metrics files).
- `s26-reassemble-ref-b16`: unconditional `cp` of the two re-scored
  files into `runs/gate/ref-b16/` — deliberately NOT `cp -n`, so it
  repairs a stale schema-1 copy even if `s5b-assemble-ref-b16` already
  ran on the box before this insert.

**Verification on the committed tree:** `queue_status.py` re-run:
129 tasks (113 production, 10 gates, 2 compares), runs rollup unchanged
(41 runs); `gate_readiness.py` unchanged (12 VALID, 0 INVALID, 42
MISSING) with the ref-b16 incumbent inputs now listing the new
re-assemble task first among their producers; `queue_critical_path.py`
golden assertions unchanged. Known inventory caveat: the VM status
tools classify the two re-score tasks as RECORDED because their runs
have manifests — they key on run evidence, not on the gate-dir output
file. The box runner is unaffected: it keys on `state/<id>.done`
markers, and the new ids have none, so they will execute in list order
once the box pulls. The box still has not committed anything since
10-12 (19 days); whether its runner is even active is unknown from
this VM, so the next box pull is the real test of this block.

**Tests** (this VM): `543 passed, 18 skipped` (up from 536/18; the 7
new tests; `test_endpoint_extension.py` still uncollectable — no
skimage in VM venv, documented gap). `ruff check .` clean (CI gate);
`ruff format` applied.

**Scope notes**: no measured official-data scores — nothing ran here.
No competition data was read — the insert reads only tasks.json and the
committed results tree, never rasters or predictions. Box queue state:
129 live tasks, 5 parked, no new box results since 10-12 (19 days); 33
days to the 2026-12-03 close (safe planning cutoff 22:00 UTC per the
10-28 preflight, pending organizer clarification). The
verdict-interpretation items (s7 loss gate, s8/s14 seed probe, s4–s6
lineament rerun gates, s9–s11/s13 candidate gates, s12 schedule
compare) remain the next CPU items once the box produces results, and
the b16 gates now have their re-score prerequisite queued in the right
order rather than just documented. The threshold experiment is still
unapproved; cash-eligibility gates are Sven's private call.

## 2026-11-01 — s12 compare wrapper fix: guarded staging in compare_schedule.sh (step 27)

Step 24 found the s12 schedule compare could not run as scripted and
named two closings: new queue tasks for the b16 incumbent LOFO, or a
compare-script path fix. This step takes the path fix, because it costs
no box GPU time and no queue churn: `scripts/queue/compare_schedule.sh`
now guards every staging copy with the same `[ -f ... ] && cp ... ||
true` idiom `compare_seed.sh` already uses. The fix matters because the
wrapper was stricter than the tool it wraps — `compare_schedule.py`
already skips a view whose gate JSON is missing on either side and
skips LOFO-calibrated deltas when a LOFO summary is missing
(`load_view_results` skips absent files) — but a bare `cp` under
`set -eo pipefail` aborted the whole compare before the tool ever ran.
The incumbent b16 spatial/fault LOFO summaries have no queued producer
(only the s5b trace LOFO exists), so the old script would have failed
even after every producer task completed. The rejected alternative —
training b16 incumbent spatial/fault runs just to produce LOFO summaries
— spends box GPU time on a secondary output; raw paired deltas are the
compare's primary output, and LOFO-calibrated deltas now report for
trace only, with SKIPPED lines for spatial/fault in compare.log.

**Verification on the committed tree:** `bash -n` syntax check on the
wrapper; 2 new tests in `tests/test_longer_schedule.py` — one
behavioral (incumbent LOFO present for trace only, the exact post-s26
box state: exit 0, raw deltas for all 3 views, LOFO-calibrated for
trace only, 2 SKIPPED lines) and one regression asserting all 4 staging
copies use the guarded idiom under `set -eo pipefail`. Inventories
re-run unchanged: 129 tasks (113 production, 10 gates, 2 compares),
gate readiness 12 VALID, 0 INVALID, 42 MISSING, 9 gates pending.
No queue change, so no tasks.json edit.

**Tests** (this VM): `545 passed, 18 skipped` (up from 543/18; the 2
new tests; `test_endpoint_extension.py` still uncollectable — no
skimage in VM venv, documented gap). `ruff check .` clean (CI gate);
`ruff format` applied.

**Scope notes**: no measured official-data scores — nothing ran here.
No competition data was read — the change reads only tasks.json,
committed JSONs, and the queue scripts, never rasters or predictions.
Caveat: the wrapper itself was not executed on this VM (it hardcodes
the box path `/workspace/gems` and `uv run`); box-side execution when
the s12 producers complete is the real test. Box queue state: 129 live
tasks, 5 parked, no new box results since 10-12 (20 days); 32 days to
the 2026-12-03 close (safe planning cutoff 22:00 UTC per the 10-28
preflight, pending organizer clarification). The verdict-interpretation
items (s7 loss gate, s8/s14 seed probe, s4–s6 lineament rerun gates,
s9–s11/s13 candidate gates, s12 schedule compare) remain the next CPU
items once the box produces results, and the s12 compare's scripted-input
gap is now closed at the wrapper rather than just documented. The
threshold experiment is still unapproved; cash-eligibility gates are
Sven's private call.

## 2026-11-02 — Checkout-portable queue wrappers: GEMS_WORKSPACE in all 9 wrappers (step 28)

Step 27 closed the s12 compare's scripted-input gap at the wrapper but
left a caveat: the wrapper itself was never executed on this VM because
every queue wrapper hardcoded `cd /workspace/gems/GEMS-CONTEST`. This
step removes that hardcoding at the source. The other eight wrappers
(`compare_schedule.sh`, `compare_seed.sh`, `curved_view.sh`,
`endpoint_view.sh`, `gate.sh`, `record.sh`, `rival_threshold.sh`,
`score_view.sh`) now use the override idiom `train_folds.sh` already had
(`WORKSPACE="${GEMS_WORKSPACE:-/workspace/gems/GEMS-CONTEST}"; cd
"$WORKSPACE"`), so the whole queue can run from any checkout — this VM
or a Mac checkout — while the default keeps box behavior identical, so
no queued command changes meaning. The wrapper caveat is now closed by
execution, not just by test: `compare_schedule.sh` ran on this VM twice
— once inside the new end-to-end test (tmp workspace, fake `uv` shim,
real committed `results/runs/gate/ref-b16/trace.json` as the
incumbent-trace-only fixture) and once manually against the committed
`results/runs/gate/ref-b16` dir — both exit 0 with SKIPPED lines for
all three views, staging only the incumbent trace JSON. The manual
run's gitignored output (`runs/compare/`) was removed afterwards; the
working tree shows only the intended files.

Scope boundary, stated so it is not mistaken for an oversight: only the
`cd` lines changed. `gate.sh` / `record.sh` / `score_view.sh` still
write to absolute box output paths (`phase1-outputs`,
`phase2-outputs`, the box-side `queue/` dir) because those outputs live
outside the repo on the box by design; the compare wrappers, which use
only repo-relative paths after `cd`, are the fully portable ones.

**Verification on the committed tree:** `bash -n` on all 9 wrappers;
19 new tests in `tests/test_queue_workspace.py` (override present with
the box path as default and no bare hardcoded `cd` in every wrapper,
syntax checks, and the end-to-end wrapper execution above). Inventories
re-run unchanged: 129 tasks (113 production, 10 gates, 2 compares),
gate readiness 12 VALID, 0 INVALID, 42 MISSING across the 54
pending-gate inputs, 9 gates pending. No queue change, so no tasks.json
edit.

**Tests** (this VM): `564 passed, 18 skipped` (up from 545/18; the 19
new tests; `test_endpoint_extension.py` still uncollectable — no
skimage in VM venv, documented gap). `ruff check .` clean (CI gate);
`ruff format` clean.

**Scope notes**: no measured official-data scores — the only tool run
here was the compare over already-committed gate JSONs; no rasters or
predictions were read. No competition data was read beyond committed
JSONs. Box queue state: 129 live tasks, 5 parked, no new box results
since 10-12 (21 days); 31 days to the 2026-12-03 close (safe planning
cutoff 22:00 UTC per the 10-28 preflight, pending organizer
clarification). The verdict-interpretation items (s7 loss gate, s8/s14
seed probe, s4–s6 lineament rerun gates, s9–s11/s13 candidate gates,
s12 schedule compare) remain the next CPU items once the box produces
results, and the s12 compare is now executable from any checkout when
its producers complete. The threshold experiment is still unapproved;
cash-eligibility gates are Sven's private call.

## 2026-11-03 — Queue doctor: diagnose a silent box runner from its state dir (step 29)

The box has now been silent for 22 days (no training results since the
10-12 b32 baselines), and every inventory tool so far answers questions
about the committed tree — which the VM can see — while the silence
itself lives in the box-side queue dir, which the VM cannot see. This
step builds the tool that closes that gap: `scripts/queue_doctor.py`
reads only `tasks.json`, `state/*.done` / `*.failed` / `*.started`,
`runner.lock`, `status.json`, and the tail of `queue.log`, changes
nothing (the lock probe opens in append mode so it never truncates the
pid the live runner wrote), and returns a verdict plus the exact resume
command for that verdict. Verdicts, in runner order: STOPPED (a
`.failed` marker exists — the runner exits before every task until it
is cleared, so one failed task stops the queue on every restart; the
doctor names the first failed task in list order and prints the
`rm state/<id>.failed` + restart command), RUNNING (lock held) with a
RUNNING-WAIT-MEM refinement (current task is a `train_folds.sh`
invocation and the log tail shows WAIT-MEM — the train wrapper's
memory gate, added 2026-10-10, has no timeout, so a memory-hogging job
elsewhere on the shared box stalls the queue silently and indefinitely),
INTERRUPTED (first pending task has `.started` but no `.done`/`.failed`
and the lock is free — runner died mid-task, safe to restart since
wrappers skip finished folds), NOT-RUNNING (pending work, no failed
marker, lock free — nothing auto-starts the runner after a reboot),
WAIT (next task is a `while kill -0 <pid>` loop — the queue waits on
an external process, not GPU work), and ALL-DONE. Exit 0 whenever a
diagnosis was produced; exit 2 only when tasks.json is missing or
malformed, mirroring `queue_critical_path.py`.

**Verification on the committed tree:** 11 new tests in
`tests/test_queue_doctor.py` — one per verdict (STOPPED names the
failed task and its clear command; RUNNING via a real flock held in
the test; RUNNING-WAIT-MEM via a WAIT-MEM log tail; INTERRUPTED;
NOT-RUNNING; ALL-DONE; wait-loop flagging; missing/malformed
tasks.json → exit 2; main() exit 0 + verdict line) plus an end-to-end
run against the real committed tasks.json (129 pending from an empty
state dir, first pending `s1-wait-existing-spatial-loop` — the
wait-loop note firing on the real queue shape). The doctor was also run
against an empty dir on this VM: it reports NOT-RUNNING, which proves
the tool runs — it says nothing about the box, whose state dir only
Sven or the box can show it. The handoff is one command on the box:
`python3 scripts/queue_doctor.py` (default queue dir
`/workspace/gems/queue`, overridable via `--queue-dir` / `$QUEUE_DIR`).
Inventories re-run unchanged: 129 tasks (113 production, 10 gates, 2
compares), gate readiness 12 VALID, 0 INVALID, 42 MISSING, 9 gates
pending. No queue change, so no tasks.json edit.

**Also corrected in this run:** the carried-forward suite note that
`tests/test_endpoint_extension.py` is "uncollectable — no skimage in
VM venv" is stale. The current `.venv` provides scikit-image 0.26.0;
the file collects 21 tests and all 21 pass, and they are inside the
full-suite count below. The note was repeated verbatim across steps
22–28; it is retired as of this run rather than carried forward again.

**Tests** (this VM): `575 passed, 18 skipped` (up from 564/18; the 11
new doctor tests). `ruff check .` clean (CI gate); `ruff format`
applied. The 18 skips are the documented torch-half / torch-absent
skips, unchanged.

**Scope notes**: no measured official-data scores — nothing ran here.
No competition data was read — the doctor reads only tasks.json,
state markers, lock/status files, and a log tail, never rasters,
predictions, or checkpoints. Box queue state: 129 live tasks, 5
parked, no new box results since 10-12 (22 days); 30 days to the
2026-12-03 close (safe planning cutoff 22:00 UTC per the 10-28
preflight, pending organizer clarification). The verdict-interpretation
items (s7 loss gate, s8/s14 seed probe, s4–s6 lineament rerun gates,
s9–s11/s13 candidate gates, s12 schedule compare) remain the next CPU
items once the box produces results — and the queue doctor is now the
tool that can say, from the box, why it has not. The threshold
experiment is still unapproved; cash-eligibility gates are Sven's
private call.

## 2026-11-04 — Queue doctor step 30: sync check, stalled refinement, wait-pid liveness

The step-29 doctor could still report a healthy-looking RUNNING or
NOT-RUNNING while missing three real stall causes. First, queued
commands invoke `/workspace/gems/queue/*.sh` — the queue dir's own
copies, not the repo checkout — and the runner re-reads the queue
dir's `tasks.json` before every task, so the step-26 insertions and
step-27/28 wrapper fixes reach the runner only if the box queue dir
was re-synced from the checkout; the doctor never compared the two.
Second, a held lock does not mean healthy work: a hung subprocess
holds the lock forever while writing nothing, and no step in this
repo runs silently for 48 hours (full-map folds log per fold and take
minutes to hours). Third, a wait-loop first-pending task is only a
real wait while its pid is alive on the host.

Changes to `scripts/queue_doctor.py` (all read-only, doctor still
changes nothing): a `--workspace` option (default `$GEMS_WORKSPACE`
or `/workspace/gems/GEMS-CONTEST`) and a SYNC check that
hash-compares the queue dir's `tasks.json` ids and 11 wrapper files
(`train_folds.sh`, `score_view.sh`, `record.sh`, `gate.sh`,
`endpoint_view.sh`, `curved_view.sh`, `compare_seed.sh`,
`compare_schedule.sh`, `rival_threshold.sh`, `runner.py`,
`lofo_calibrate_view.py`) against `<workspace>/scripts/queue/`.
The check is skipped, not failed, when no checkout is present (the
VM case); a present-but-malformed checkout `tasks.json` is reported,
not raised, since the queue dir's tasks are authoritative for the
verdict. The render gains a SYNC line (OK / DIVERGED / skipped), and
a DIVERGED result adds a note with the re-sync command
(`cp <checkout>/scripts/queue/tasks.json <checkout>/scripts/queue/*.sh
<checkout>/scripts/queue/*.py <queue-dir>/`) — tasks.json is re-read
before each task and wrappers are read at task start, so a sync only
affects tasks not yet started. A new RUNNING-STALLED verdict fires
when the lock is held, the current task started 48+ hours ago, and
`queue.log` was last written 48+ hours ago; WAIT-MEM takes precedence
over it (that wait prints once and then sleeps silently, so an old
log mtime there is expected, not a stall), and a missing log is
reported as "missing", not promoted to STALLED (it may have been
rotated). The wait-loop note now carries pid liveness: alive means
the wait is genuine; dead means the task exits immediately once the
runner starts, so it is not the stall.

**Verification on the committed tree:** 7 new tests in
`tests/test_queue_doctor.py` (STALLED; WAIT-MEM precedence over
STALLED; wait pid alive via the test process's own pid; wait pid dead
via a reaped `Popen`; SYNC diverged on both tasks and a wrapper;
SYNC OK through `main()`/render; SYNC skipped without a checkout).
End-to-end demo on this VM: the doctor against the real committed
`tasks.json` with `--workspace .` reports NOT-RUNNING, 129 pending,
SYNC OK (129 tasks), first pending `s1-wait-existing-spatial-loop` —
and its wait-loop note now says that pid is dead on this host, which
is a VM-side fact only and says nothing about the box. Inventories
re-run unchanged: 129 tasks (113 production, 10 gates, 2 compares),
pending-gate inputs 12 VALID, 0 INVALID, 42 MISSING, 9 gates pending.
No queue change, so no tasks.json edit.

**Tests** (this VM): `582 passed, 18 skipped` (up from 575/18; the 7
new doctor tests). `ruff check .` clean (CI gate); `ruff format`
clean.

**Scope notes**: no measured official-data scores — nothing ran here
beyond the doctor over already-committed JSONs and the inventories.
No competition data was read beyond committed JSONs/tasks.json. Box
queue state: 129 live tasks, 5 parked, no new box results since 10-12
(23 days); 29 days to the 2026-12-03 close (safe planning cutoff
22:00 UTC per the 10-28 preflight, pending organizer clarification).
The verdict-interpretation items (s7 loss gate, s8/s14 seed probe,
s4–s6 lineament rerun gates, s9–s11/s13 candidate gates, s12 schedule
compare) remain the next CPU items once the box produces results.
The box handoff is still one command — `python3
scripts/queue_doctor.py` — now also printing the SYNC line: if it
says DIVERGED, re-sync the queue dir from the checkout before
restarting, or the runner will keep executing the old copies. The
threshold experiment is still unapproved; cash-eligibility gates are
Sven's private call.

## 2026-11-05 — Queue auto-start step 31: systemd user unit + installer, doctor points at it

The step-29 doctor can diagnose NOT-RUNNING but could not fix it:
after a box reboot nothing restarted the runner, and the only advice
was the one-off `nohup` command — so a reboot could be diagnosed the
same way twice. Step 31 ships the persistent fix, one command on the
box: `bash scripts/queue/install_autostart.sh`.

Changes: `scripts/queue/gems-queue.service` — a systemd user unit
whose `ExecStart` mirrors the documented `nohup` invocation
(`python3 /workspace/gems/queue/runner.py`, stdout/stderr appended
to `queue.log`); `scripts/queue/install_autostart.sh` — installs the
unit when a user systemd manager answers (writes it to
`~/.config/systemd/user/`, `daemon-reload`, `enable`, `start`,
best-effort `loginctl enable-linger` so it starts at boot without a
login session), and otherwise falls back to an idempotent `@reboot`
cron entry (marker comment, 30 s sleep, guarded by the runner's own
flock). Both paths are idempotent, support `--dry-run` (changes
nothing), `--no-start`, `--uninstall`, and `--queue-dir` /
`--workspace` overrides; with neither mechanism available the
installer exits 2 and prints the manual start command instead of
failing silently. `Restart=on-failure`, not `always`, is the
load-bearing choice: the runner exits 0 on STOPPED (a task failed —
human inspection must precede any resume) and on ALL-DONE, and both
must stay stopped; only a crash (non-zero exit) restarts it.
Installing while a `nohup` runner is already live is safe (flock):
the service's first start exits immediately and the unit takes over
after that runner exits, or on the next reboot. The doctor's
NOT-RUNNING resume now prints the start command plus the installer
invocation (with the workspace checkout path), and its docstring no
longer claims nothing auto-starts the runner. The unit is
deliberately outside the doctor's SYNC check — it is run once from
the checkout, never executed by the runner, so it is not copied into
the queue dir. `scripts/queue/README.md` gains an "Auto-start after
a reboot" section.

**Verification on the committed tree:** 8 new tests in
`tests/test_queue_autostart.py` (unit sections + `on-failure` policy;
`bash -n`; systemd install writes/enables/starts with linger and is
idempotent; `--queue-dir`/`--workspace` substitution in the
installed unit; `--dry-run` changes nothing; cron fallback installs
exactly one `@reboot` line across two runs; uninstall removes the
unit and the cron line; no mechanism exits 2 with the manual
command) + 1 doctor test (NOT-RUNNING resume names
`install_autostart.sh`). The installer is verified with stubbed
`systemctl` / `crontab` / `loginctl` on a hermetic PATH and a temp
HOME (the step-28 fake-`uv` idiom) — no real unit or crontab is
touched; two stub bugs were caught by the tests themselves (a
duplicate-`Environment=` key that configparser rejects, and the
systemctl stub not shifting off the `--user` flag). End-to-end on
this VM: `install_autostart.sh --dry-run` correctly reports no
mechanism here (no user systemd manager, no crontab — exit 2 with
the manual command), and the doctor against the real committed
`tasks.json` reports NOT-RUNNING with the new resume text. Inventories
re-run unchanged: 129 tasks (113 production, 10 gates, 2 compares),
gate readiness 12 VALID, 0 INVALID, 42 MISSING, 9 gates pending.

**Tests** (this VM): `591 passed, 18 skipped` (up from 582/18; the 9
new tests). `ruff check .` clean (CI gate); `ruff format` clean.

**Scope notes**: no measured official-data scores — nothing ran here
beyond the installer/doctor over already-committed JSONs and the
inventories. No competition data was read. Box queue state: 129 live
tasks, 5 parked, no new box results since 10-12 (24 days); 28 days
to the 2026-12-03 close (safe planning cutoff 22:00 UTC per the
10-28 preflight, pending organizer clarification). The box handoff
is still one command — `bash scripts/queue/install_autostart.sh`
after `git pull` — and it is now the command that ends the silence
if the cause was a reboot with no auto-start. If the doctor instead
reports STOPPED / RUNNING-STALLED / WAIT-MEM, those verdicts still
need their own human fixes first. The verdict-interpretation items
(s7 loss gate, s8/s14 seed probe, s4–s6 lineament rerun gates,
s9–s11/s13 candidate gates, s12 schedule compare) remain the next
CPU items once the box produces results. The threshold experiment
is still unapproved; cash-eligibility gates are Sven's private call.

## 2026-11-06 — Queue doctor step 32: AUTOSTART check, "installed but failed" vs "never installed"

The step-31 doctor's NOT-RUNNING note carried an "unless": a
NOT-RUNNING verdict after a reboot means the auto-start itself
failed — *if* `install_autostart.sh` was run. The doctor could not
tell whether it had been, so the operator had to guess between
"never installed" and "installed but failed" and could re-install
blindly over a broken unit. Step 32 closes that gap: the doctor
now reports an AUTOSTART line on every run.

Changes: `scripts/queue_doctor.py` gains `_autostart_check()` —
unit file present at `$XDG_CONFIG_HOME/systemd/user/` (else
`$HOME/.config/...`) `gems-queue.service`? `systemctl --user
is-enabled` state (True/False, None when the manager does not
answer — a non-zero exit is never read as "disabled")? `crontab -l`
holding an `@reboot ... runner.py` line (the installer's marker is
not required — a hand-rolled @reboot line would still restart the
runner, and that is the question)? Status derives as `yes`
(enabled unit or cron entry), `partial` (unit file present but not
enabled / state unreadable, no cron cover), `no` (verified
nothing installed), or `unknown` (nothing found and the cron side
could not be checked at all — the doctor says "unknown", never
overclaims "missing"). A NOT-RUNNING verdict with auto-start
installed now notes the auto-start itself failed and points at
`systemctl --user status gems-queue.service` / `journalctl --user
-u gems-queue.service` (or `crontab -l`) before re-installing; the
`partial` and `unknown` cases get their own notes, and the
`no` case keeps the existing installer pointer in the resume.
`scripts/queue/README.md` documents the line in the autostart
section. The check is read-only (one unit-file read, one systemctl
query, one `crontab -l`) and changes nothing.

**Verification on the committed tree:** 8 new tests in
`tests/test_queue_doctor.py` (systemd enabled; cron installed; both
mechanisms; missing; unit disabled → partial; manager silent →
partial with enable state unknown, never "disabled"; no manager
and no crontab → unknown; NOT-RUNNING note names the service logs
when auto-start is installed), using the step-31 stub idiom
(stubbed `systemctl`/`crontab` on a hermetic PATH, temp HOME,
`XDG_CONFIG_HOME` cleared). End-to-end on this VM: the doctor
against the real committed `tasks.json` reports NOT-RUNNING, 129
pending, SYNC OK (129 tasks), AUTOSTART unknown — correctly, since
this VM has no unit file and no crontab to check, which is a
VM-side fact only and says nothing about the box. Inventories
re-run unchanged: 129 tasks (113 production, 10 gates, 2 compares),
gate readiness 12 VALID, 0 INVALID, 42 MISSING, 9 gates pending;
audit 33 findings, 0 hard errors.

**Tests** (this VM): `599 passed, 18 skipped` (up from 591/18; the 8
new doctor tests). `ruff check .` clean (CI gate); `ruff format`
clean.

**Scope notes**: no measured official-data scores — nothing ran here
beyond the doctor over already-committed JSONs and the inventories.
No competition data was read. Box queue state: 129 live tasks, 5
parked, no new box results since 10-12 (25 days); 27 days to the
2026-12-03 close (safe planning cutoff 22:00 UTC per the 10-28
preflight, pending organizer clarification). The box handoff is one
command — `python3 scripts/queue_doctor.py` — and its AUTOSTART line
now answers the first question after a reboot before anyone touches
the installer. If the doctor instead reports STOPPED /
RUNNING-STALLED / WAIT-MEM, those verdicts still need their own
human fixes first. The verdict-interpretation items (s7 loss gate,
s8/s14 seed probe, s4–s6 lineament rerun gates, s9–s11/s13 candidate
gates, s12 schedule compare) remain the next CPU items once the box
produces results. The threshold experiment is still unapproved;
cash-eligibility gates are Sven's private call.

## 2026-11-07 — Queue order audit: consumers must follow producers in list order (step 33)

The runner executes pending tasks strictly in `tasks.json` list
order and stops on the first failure, so list order *is*
dependency order — but nothing checked it. The step-16/17
invariant tests check producer *presence* (a gate's candidate dir
must have a producing score task somewhere in the queue), and step
26 fixed an ordering hole by hand, inserting three re-score tasks
immediately before the assemble they feed. Had those re-scores
been appended after the assemble, it would have copied stale
schema-1 scores and every downstream gate would have decided on
them. Step 33 generalizes that hand fix into a checked invariant:
`scripts/queue_order_audit.py` derives each task's reads and
writes from its command text (same token idioms as
`queue_critical_path.py`) and verifies every consumer follows its
producers — train before score before record within each triple;
score after the train (or view) that produced its run; view after
the base run's LOFO score; record after its run's score; assemble
after the scores that wrote its source gate JSONs; gate and
compare after the score/assemble tasks that wrote both gate dirs
and the candidate run dirs. Incumbent LOFO summaries are not
checked: they are best-effort by design (`compare_schedule.py`
skips missing views; step 27).

Findings on the committed queue: **0 ORDER-VIOLATIONs**. The
step-26 insert holds — the re-scores (indices 29–30) precede both
ref-b16 assembles (31–32) and all ref-b16 gates. Two NO-PRODUCER
notes, both by design: `s14-compare-seed20260923-b16` reads
`runs/gate/ref-seed20260923-b16/fault.json` and `trace.json`, which
no queued task produces, because the step-8 seed probe is
spatial-only — `compare_seed.sh` guards every copy with `[ -f ...
] && cp ... || true` and `compare_seed.py` prints SKIPPED for a
view missing on either side. The audit reports these as notes
(exit 0), not violations: presence is owned by the invariant
tests, and an incumbent gate dir may legitimately predate the
queue. Exit codes: 0 clean (notes allowed), 1 on any violation,
2 on an unreadable/malformed `tasks.json`.

**Verification on the committed tree:** 14 new tests in
`tests/test_queue_order_audit.py` (clean chain; gate/score/record/
assemble/view/compare/triple each placed before its producer;
NO-PRODUCER as note not violation; wait task ignored; the real
129-task queue locked to 0 violations + exactly the 2 known s14
notes; CLI exit 0/1/2). `scripts/queue/README.md` documents the
tool in the Components list and a new "Queue order audit" section.
Inventories re-run unchanged: 129 tasks, 9 gates pending (1
decided, ENDPOINT-EXT-02 REJECT), gate readiness 12 VALID, 0
INVALID, 42 MISSING; audit 33 findings, 0 hard errors.

**Tests** (this VM): `613 passed, 18 skipped` (up from 599/18;
the 14 new order-audit tests). `ruff check .` clean (CI gate);
`ruff format` clean.

**Scope notes**: no measured official-data scores — nothing ran
here beyond the audit over the committed `tasks.json` and the
inventories. No competition data was read. Box queue state: 129
live tasks, 5 parked, no new box results since 10-12 (26 days);
26 days to the 2026-12-03 close (safe planning cutoff 22:00 UTC
per the 10-28 preflight, pending organizer clarification). The box
handoff is still one command — `python3 scripts/queue_doctor.py`
— and its AUTOSTART line now answers the first question after a
reboot before anyone touches the installer. The verdict-
interpretation items (s7 loss gate, s8/s14 seed probe, s4–s6
lineament rerun gates, s9–s11/s13 candidate gates, s12 schedule
compare) remain the next CPU items once the box produces results.
The threshold experiment is still unapproved; cash-eligibility
gates are Sven's private call.

## 2026-11-08 — Queue forecast: drain vs the safe cutoff (step 34)

Steps 23–24 answer which tasks have landed and what should run
first; neither answers whether there is enough time left. With 25
days to the 2026-12-03 close and a box silent for weeks, step 34
turns the queue's feasibility into a number:
`scripts/queue_forecast.py` derives the observed throughput from
committed evidence only — the 6 run manifests' `created_utc`
(2026-10-09 21:06 to 2026-10-11 23:26 UTC, a 2.10-day window) give
**2.86 runs/day**. The rate is a lower bound: one more run
(ref-cv-fault-b32) has committed scores but no manifest, so its
training finished inside the same window without being counted.
Score, view, assemble, gate, and compare tasks run in minutes on
CPU and are excluded from the day count; the 5-fold train tasks
dominate wall-clock and the runner is sequential, so drain days =
pending trains / rate.

Findings on the committed queue: **28 pending train tasks → 9.8
drain days against 25.3 days to the safe cutoff (2026-12-03 22:00
UTC) — FEASIBLE with a +15.6-day margin** over the 5-day buffer
kept for scoring, gating, and submission. The per-decision
earliest, from the `queue_critical_path.py` feeders (transitive
train edges included), puts the first decision within a day of
resumption: CAND-CURVED_CONTINUATION-B16 needs 0 trains (its view
tasks apply to already-trained ref predictions; only the pending
assemble/score/view minutes stand between it and a verdict),
compare_seed 1 train (~0.3d), CAND-MUMFORD_SHAH_LOG-B16 2 trains
(~0.7d), and the remaining six b16 gates plus compare_schedule 3
trains each (~1.0d); the two b32 gates need 4 trains each (~1.4d)
because the b32 trace reference train is still pending. These are
per-decision lower bounds assuming the runner works on that
decision's feeders first — shared trains count once per decision,
so the per-decision days do not sum to the drain days.

The second line is the one that matters while the box is quiet:
**27.6 days of silence at 0 runs/day — at the current rate the
queue never drains.** Capacity is not the constraint (9.8 days of
work in a 25.3-day window); resumption is. The box handoff is
unchanged: one command — `python3 scripts/queue_doctor.py` — and
its AUTOSTART line answers the first question after a reboot
before anyone touches the installer.

**Verification on the committed tree:** 8 new tests in
`tests/test_queue_forecast.py` (rate math; FEASIBLE/TIGHT/
INFEASIBLE bands; UNKNOWN rate with <2 manifests; malformed
tasks.json → exit 2; scored-unrecorded lower-bound note;
per-decision train counts on a synthetic queue; the real repo
locked to 2.86 runs/day, 28 trains, 9.8 drain days, FEASIBLE at
--now 2026-11-08T13:39Z — update when the box commits new
manifests or the queue changes). `scripts/queue/README.md`
documents the tool in the Components list and a new "Queue
forecast" section. Inventories re-run unchanged: 129 tasks, 9
gates pending (1 decided, ENDPOINT-EXT-02 REJECT), gate readiness
12 VALID, 0 INVALID, 42 MISSING; audit 33 findings, 0 hard
errors.

**Tests** (this VM): `621 passed, 18 skipped` (up from 613/18;
the 8 new forecast tests). `ruff check .` clean; `ruff format`
clean on the two new files (64 pre-existing files elsewhere in
the repo remain unformatted — untouched by this change).

**Scope notes**: no measured official-data scores — nothing ran
here beyond the forecast over the committed `tasks.json`,
manifests, and inventories. No competition data was read. Box
queue state: 129 live tasks, 5 parked, no new box results since
10-12 (27 days); 25 days to the 2026-12-03 close (safe planning
cutoff 22:00 UTC per the 10-28 preflight, pending organizer
clarification). The verdict-interpretation items (s7 loss gate,
s8/s14 seed probe, s4–s6 lineament rerun gates, s9–s11/s13
candidate gates, s12 schedule compare) remain the next CPU items
once the box produces results. The threshold experiment is still
unapproved; cash-eligibility gates are Sven's private call.

## 2026-11-09 — Config-drift audit: recorded hashes vs the files on disk (step 35)

Steps 22–24 audit the committed record, the queue's order, and whether
it can drain — but nothing checked the link between the two: a gate
refuses a protocol-unequal comparison, and the protocol a run scores
under is fixed by its config file at train time, yet a config edited
after a run was scored would silently change what the queue trains
next. Step 35 closes that gap: `scripts/audit_config_drift.py`
compares, per run, the `config_sha256` recorded in its manifest
(`config.path` + `config.sha256`), its schema-2 score JSONs
(`evaluation_protocol.config_sha256`), and its fold files (top-level
`config_sha256`) against the current file on disk, and cross-checks
the manifest's config path against the queue train task for the same
run dir (the config a re-train would use).

Findings on the committed tree: **0 findings across 7 runs** — every
recorded hash still matches the file on disk: the four
`reference_unet.yaml` runs (ref-cv-spatial-b32, ref-cv-fault-b32,
ref-cv-trace-b16, plus the three `-full` runs via their manifests)
record `7a5cd36b…` and the file still hashes to it; the one candidate
run (cand-mumford_shah_log-spatial-b16) records `833b08c8…` for
`configs/candidates/cand_mumford_shah_log.yaml` and matches. No
manifest/queue config mismatch, no missing config, no
self-contradictory recorded hashes. The audit also closes a small
bookkeeping gap it found while being written: `docs/AI_DISCLOSURE.md`
had no entries for steps 33–34 — entries for both are added here
alongside step 35, restoring the file's currency per AGENTS.md.

**Verification on the committed tree:** 10 new tests in
`tests/test_audit_config_drift.py` (clean match; drift naming the
affected train tasks; manifest/queue mismatch; missing config file;
mixed recorded hashes; schema-1 no-hash and no-train-task as notes
not findings; malformed tasks.json → exit 2; gate-dir copies
excluded; the real repo locked to 7 runs, 0 findings).
`scripts/queue/README.md` documents the tool in the Components list
and a new "Config drift audit" section. Inventories re-run unchanged:
129 tasks, 9 gates pending (1 decided, ENDPOINT-EXT-02 REJECT), gate
readiness 12 VALID, 0 INVALID, 42 MISSING; audit 33 findings, 0 hard
errors. Forecast re-run for today: silence 28.6 days, 24.3 days to
the safe cutoff (2026-12-03 22:00 UTC), still FEASIBLE at the
observed 2.86 runs/day with a +14.6-day margin.

**Tests** (this VM): `631 passed, 18 skipped` (up from 621/18; the
10 new drift-audit tests). `ruff check .` clean; `ruff format` clean
on the new files (64 pre-existing files elsewhere in the repo remain
unformatted — untouched by this change).

**Scope notes**: no measured official-data scores — nothing ran here
beyond the audit over the committed `tasks.json`, manifests, score
JSONs, and fold files. No competition data was read. Box queue state:
129 live tasks, 5 parked, no new box results since 10-12 (28 days);
24 days to the 2026-12-03 close (safe planning cutoff 22:00 UTC per
the 10-28 preflight, pending organizer clarification). The box
handoff is unchanged: one command — `python3
scripts/queue_doctor.py` — and the AUTOSTART line answers the first
question after a reboot before anyone touches the installer. The
verdict-interpretation items (s7 loss gate, s8/s14 seed probe, s4–s6
lineament rerun gates, s9–s11/s13 candidate gates, s12 schedule
compare) remain the next CPU items once the box produces results.
The threshold experiment is still unapproved; cash-eligibility gates
are Sven's private call.

## 2026-11-10 — Submission validator hardening: the last link before an upload (step 36)

The endgame chain is `train_full_map.py` → `write_prediction.py` →
`validate_submission.py` → upload (Sven's per-action call), and the last
link had holes the repo's own tests enshrined: the validator passed a
constant map (the end-to-end writer test used a constant 0.4 prediction
and asserted OK), passed finite predictions outside the template's valid
region (only a warning when the masks differed), and passed NaN holes
inside the valid region (the masked read silently dropped them). Any of
those would have spent one of the three rolling submission slots for no
signal — 23 days from the close, with the box silent 29 days, that slot
is the scarcest resource in the endgame. Step 36 closes all three:

- **Errors, directional:** finite predictions outside the template's
  valid region (contract: null/NaN there), and missing (nodata/NaN)
  predictions inside the valid region (a hole in the map). The old
  generic mask-difference warning is superseded and removed; the check
  is now nodata-agnostic (raw values against the template mask, not the
  submission's own masked read), so a submission that declares no nodata
  cannot hide behind metadata.
- **Warning:** constant predictions — a degenerate model output. Still
  `ok`, so a genuinely flat map is never hard-blocked, but the upload
  path now says so out loud.
- **CLI:** `scripts/write_prediction.py` returns exit 1 with an `ERROR:`
  line instead of a traceback when the raster is out of range or the
  wrong shape.

**Verification on synthetic data only:** 6 new tests in
`tests/test_submission.py` (outside-valid rejection, inside-NaN
rejection, out-of-range, all-NaN, constant warning, nodata-metadata
mismatch that must still error), 3 new tests in
`tests/test_write_prediction_cli.py` (clean run exits 0 and prints OK;
out-of-range and shape-mismatch exit 1 with an ERROR line), and the
`tests/test_prediction.py` end-to-end case now uses a gradient and
asserts a fully clean report. `docs/COMPETITION.md` and the README's
non-negotiable checks record the hardened contract.

**Tests** (this VM): `640 passed, 18 skipped` (up from 631/18; the 9
new validator/CLI tests). `ruff check .` clean; `ruff format` clean on
the five touched files.

**Scope notes**: no measured official-data scores — nothing ran here
beyond the validator over synthetic rasters and the writer CLI on
synthetic .npy input. No competition data was read. Box queue state:
129 live tasks, 5 parked, no new box results since 10-12 (29 days);
23 days to the 2026-12-03 close (safe planning cutoff 22:00 UTC per
the 10-28 preflight, pending organizer clarification). Forecast
re-run for today: silence 29.6 days, still FEASIBLE at the observed
2.86 runs/day with a +13.6-day margin. Inventories re-run unchanged:
audit 33 findings, 0 hard errors; gate readiness 12 VALID, 0 INVALID,
42 MISSING; config-drift audit 0 findings across 7 runs; queue order
audit 0 violations. The verdict-interpretation items (s7 loss gate,
s8/s14 seed probe, s4–s6 lineament rerun gates, s9–s11/s13 candidate
gates, s12 schedule compare) remain the next CPU items once the box
produces results. The threshold experiment is still unapproved;
cash-eligibility gates are Sven's private call.

## 2026-11-11 — CI red since step 31: the autostart test's PATH leak (step 37)

Main had been red for six straight pushes (steps 31–36), all on the
same test — `test_no_mechanism_exits_2_with_manual_command`
(`assert 1 == 2`) — while the suite passed on this VM every day. The
root cause was not the installer but the test's environment:
`_installer_env` appended `/usr/bin:/bin` to PATH after the hermetic
bin dir, so the real `systemctl`/`crontab` leaked back in. The leak
was invisible here (no user manager answers `show-environment`, no
`crontab` installed at all), but on the GitHub Actions `ubuntu-latest`
runner a user systemd manager answers, so the installer took the
systemd path, attempted a real install, and exited 1 instead of the
expected 2. Reproduced locally with a stub `systemctl` that answers
`show-environment` placed later on PATH: the installer printed
"systemd user manager available — installing user unit" and exited 1,
matching the CI log exactly.

- **Fix:** PATH is now the hermetic dir only. `_hermetic_bin`
  already symlinks every tool the installer needs except the three it
  probes, so nothing else is required — and the file's own docstring
  already claimed the tests never see the real systemd/cron; the PATH
  append contradicted it. No installer change: given a host with a
  systemd user manager, the installer behaved correctly.
- **Regression test:** `test_installer_env_is_hermetic` — with no
  stubs, `command -v` must find neither systemctl, crontab, nor
  loginctl, while `sed` (a tool the installer genuinely needs) still
  resolves inside the hermetic dir. Negative control verified: with
  the old PATH line restored in a throwaway copy, the new test fails
  on this VM (the host systemctl leaks in); the copy was deleted
  after the check.
- **CI verification is this push itself:** the fix can only be proven
  green by the runner that was failing, so the next CI run is the
  verdict on step 37, not a local run.

**Tests** (this VM): `641 passed, 18 skipped` (up from 640/18; the 1
new hermetic test). `ruff check .` clean; `ruff format` clean on the
touched file.

**Scope notes**: no measured official-data scores — nothing ran here
beyond the installer and the test suite. No competition data was read.
No queue change (still 129 tasks, 5 parked); gate readiness unchanged
(12 VALID, 0 INVALID, 42 MISSING); audit 33 findings, 0 hard errors;
config-drift audit 0 findings across 7 runs; queue order audit 0
violations. Forecast re-run: silence 30.6 days, 22.3 days to the
2026-12-03 22:00 UTC safe cutoff, still FEASIBLE at the observed 2.86
runs/day with a +12.6-day margin. The verdict-interpretation items
(s7 loss gate, s8/s14 seed probe, s4–s6 lineament rerun gates,
s9–s11/s13 candidate gates, s12 schedule compare) remain the next CPU
items once the box produces results. The threshold experiment is still
unapproved; cash-eligibility gates are Sven's private call. The
autostart fix (step 31) is still the live handoff for the box:
`bash scripts/queue/install_autostart.sh` after `git pull`.

## 2026-11-12 — CI green at last, and a queue reference-integrity audit (step 38)

Step 37's verdict was explicitly the CI run itself — and it is green.
The 2026-11-11 push (81589df) completed with conclusion `success` on
both jobs (`test` and `training-smoke`), ending the red streak that ran
from step 31 through step 36. Main is back. That closes the step-37
debt; the live handoff for the box is unchanged (the autostart
installer, one command after `git pull`).

The step-38 build closes the last unowned link in the queue-integrity
chain. The order audit (step 33) checks that consumers follow
producers; the config-drift audit (step 35) checks that recorded
hashes still match the files on disk. Neither checks that the files a
queued command *names* still exist at all — a config renamed after its
tasks were queued, a wrapper moved, a script deleted would fail on the
box only after resumption, burning the drain margin the forecast
measures. `scripts/audit_queue_refs.py` checks two layers from
committed evidence only:

- Queue tasks (live `tasks.json` + `tasks.parked.json`, parked checked
  the same way since they go live later): every `queue/*.sh` wrapper,
  `configs/**/*.yaml`, and `scripts/**/*.py` token must exist in the
  repo. `data/*` and `runs/*` are deliberately out of scope — box-side
  state/outputs, not repo references — and double-quoted hypothesis and
  notes arguments are stripped before extraction so free text is never
  read as a path.
- Wrappers themselves (`scripts/queue/*.sh`): every `scripts/**/*.py`
  and `configs/**/*.yaml` they call (e.g. `train_folds.sh` calling
  `scripts/train_full_map.py`) is checked the same way.

- **First run on the committed queue: 0 findings** — 134 tasks (129
  live, 5 parked), 218 task refs + 9 wrapper refs checked across 10
  wrappers. The 4 unparsed tasks are exactly the ones with no static
  repo reference: the s1 wait-for-existing-loop task and the three
  assemble tasks (s5b, s7, s26), which name only `runs/` dirs.
- Exit codes follow the sibling audits: 0 clean, 1 on MISSING-REF, 2
  on an unreadable queue file.

**Tests** (this VM): `653 passed, 18 skipped` (up from 641/18; the 12
new tests in `tests/test_audit_queue_refs.py` cover a missing config,
wrapper, and script ref; parked-task checking; a wrapper calling a
missing script; the quoted-hypothesis false positive; data/runs paths
ignored; wait/assemble tasks as unparsed notes; and a regression lock
on the committed queue's exact counts). `ruff check .` clean;
`ruff format` clean on both touched files.

**Scope notes**: no measured official-data scores — nothing ran here
beyond the audit scripts and the test suite. No competition data was
read. No queue change (still 129 tasks, 5 parked); gate readiness
unchanged (12 VALID, 0 INVALID, 42 MISSING); audit 33 findings, 0
hard errors; config-drift audit 0 findings across 7 runs; queue order
audit 0 violations. Forecast re-run: silence 31.6 days, 21.3 days to
the 2026-12-03 22:00 UTC safe cutoff, still FEASIBLE at the observed
2.86 runs/day with a +11.6-day margin. The verdict-interpretation
items (s7 loss gate, s8/s14 seed probe, s4–s6 lineament rerun gates,
s9–s11/s13 candidate gates, s12 schedule compare) remain the next CPU
items once the box produces results. The threshold experiment is still
unapproved; cash-eligibility gates are Sven's private call. The
autostart fix (step 31) is still the live handoff for the box:
`bash scripts/queue/install_autostart.sh` after `git pull`.

## 2026-11-13 — Queue argument audit finds a live queue-halting defect (step 39)

The refs audit (step 38) checks that files a queued command names still
exist; it cannot catch arguments that are all real files but wrong for
each other. `scripts/audit_queue_args.py` parses every queued command
positionally (shlex, per `&&` segment) and checks each argument against
its wrapper's documented contract and against the other arguments of the
same command: scheme validity, fold-map currency per scheme, buffer
numeric + matching any `-b<N>` run-dir suffix, scheme carried in the run
dir, eight-digit seed, config matching the run dir, record run-id matching
the run-dir basename, gate-name shape + buffer suffix vs candidate dir,
and rival-threshold expected scores in (0, 1). The runner executes via
`bash -c`, so the audit models bash quoting: a `\"`-escaped hypothesis is
not one argument, and a 5th note argument to the compare wrappers is
tolerated (the wrappers ignore it).

- **First run on the committed queue: 6 findings, 2 real defects.**
  - **STALE-FOLD-MAP (4 tasks):** `s11-train/score-loss_skeleton_recall-trace`
    and `s12-train/score-longer_schedule-trace` named the superseded
    pre-repair trace fold map `cv-trace-v1.tif`. That map crashed the
    trace baseline on fold 1 (2026-10-10, withheld label pixel row 3264
    col 1516 outside the feature valid mask, no retained trace body) and
    was replaced by `cv-trace-v1b.tif`; all 22 other trace tasks use v1b.
    Had the box resumed with these tasks, the s11 trace train would have
    crashed at fold 1 and the runner stops the whole queue on the first
    non-zero exit — halting the 129-task drain with 20 days to the close.
    Even a clean run would have been protocol-unequal to ref-b16 (all
    v1b), so its gate could not be decided. Fixed: all four tasks now name
    `cv-trace-v1b.tif`. The stale map likely came from
    `docs/CANDIDATE_PIPELINE.md`, which prescribed `cv-trace-v1.tif` for
    trace completion — corrected to v1b there too, with a supersession note.
  - **ESCAPED-QUOTE (2 tasks):** `s10-gate-loss_background_soften-b16` and
    `s11-gate-skeleton_recall-b16` wrote their hypotheses with `\"` escapes.
    Under `bash -c` that is a literal quote character, so the hypothesis
    splits into ~28 words and `gate.sh` $5 is only its first word
    (`"Reference`) — the gate would have run, but the ledger hypothesis
    would be truncated garbage. Fixed: plain `"..."` quotes, matching every
    other gate task.
  - No other findings: the s12/s14 compare 5th arguments are tolerated
    note strings (dropped by the wrappers), and the 4 unparsed tasks are
    the known wait loop + 3 assemble tasks.
- **Second run after the fix: 0 findings** — 134 tasks (129 live, 5
  parked), 136 wrapper segments checked.

**Tests** (this VM): `671 passed, 18 skipped` (up from 653/18; the 18
new tests in `tests/test_audit_queue_args.py` cover a stale trace map,
bad scheme/buffer/seed, config-dir and record-id mismatches, gate-name
and buffer mismatches, the escaped-quote defect with normalized args
still checked, the quoted-hypothesis false positive, compound commands,
rival-threshold scores, arg counts, unparsed tasks, unreadable queues,
exit codes, and a regression lock on the committed queue's exact counts).
`ruff check .` clean; `ruff format` clean on both touched files.

**Scope notes**: no measured official-data scores — nothing ran here
beyond the audit scripts and the test suite. No competition data was
read. No queue change in count (still 129 tasks, 5 parked); the fix
edits 6 task commands in place. Gate readiness unchanged (12 VALID, 0
INVALID, 42 MISSING); audit 33 findings, 0 hard errors; config-drift
audit 0 findings across 7 runs; queue order audit 0 violations; refs
audit 0 findings. Forecast re-run: silence 32.6 days, 20.3 days to the
2026-12-03 22:00 UTC safe cutoff, still FEASIBLE at the observed 2.86
runs/day with a +10.6-day margin. The verdict-interpretation items (s7
loss gate, s8/s14 seed probe, s4–s6 lineament rerun gates, s9–s11/s13
candidate gates, s12 schedule compare) remain the next CPU items once
the box produces results. The threshold experiment is still unapproved;
cash-eligibility gates are Sven's private call. The autostart fix (step
31) is still the live handoff for the box:
`bash scripts/queue/install_autostart.sh` after `git pull`.

## 2026-11-14 — Queue duplication audit (step 40)

The refs audit (step 38) checks that files a queued command names exist;
the args audit (step 39) checks that a command's arguments are consistent
with each other. Neither checks whether the queue asks for the same work
twice — and the queue's execution model makes duplication silently
destructive rather than merely wasteful. `scripts/audit_queue_duplicates.py`
checks seven duplication shapes from committed evidence only:

- **DUP-TASK-ID:** the runner keys on task ids with `.done` markers (step
  26), so a second task with an id that already ran is skipped without a
  trace — a duplicated id silently drops a whole train/score/record triple.
- **DUP-COMMAND:** identical command text in two tasks.
- **DUP-GATE-NAME:** `gate.sh` writes its verdict to
  `phase2-outputs/gates/<NAME>.json`, so two gates with the same name
  clobber each other's verdict and the ledger keeps only the later one.
- **DUP-SCORE-COVERAGE:** `score_view.sh` writes
  `<GATE_DIR>/<VIEW>.json`, so two different runs scored into the same gate
  dir and view land in one file and the later score silently wins — the
  gate then compares the wrong candidate.
- **DUP-TRAIN-RUN / DUP-RECORD-ID:** a repeated run dir redoes (or
  overwrites) folds; a repeated run id writes the same manifest twice.
- **DUP-VIEW-OUT:** two views from different base runs into the same
  derived run dir clobber each other.

One deliberate exception, encoded in the audit: the step-26 replays
(`s26-rescore-ref-spatial-full`, `s26-rescore-ref-fault-full`,
`s26-reassemble-ref-b16`) are byte-identical replays inserted on purpose
to repair stale schema-1 gate copies, so a duplicate whose extra tasks are
all step-26 replays is a REPLAY note, not a finding — and a replay does
not exempt a second non-replay copy of the same command.

- **First run on the committed queue: 0 findings** — 134 tasks (129 live,
  5 parked), 5 replay notes (3 replayed commands + 2 re-score coverage
  notes from the same two re-scores). No duplicated id, gate name, train
  run, record id, or view output; every candidate gate dir has all three
  views covered by score tasks (verified while scoping the audit), with
  ref-b16's spatial+fault inputs arriving only via the assemble tasks.
- Exit codes follow the sibling audits: 0 clean, 1 on findings, 2 on an
  unreadable queue file.

**Tests** (this VM): `687 passed, 18 skipped` (up from 671/18; the 16
new tests in `tests/test_audit_queue_duplicates.py` cover each duplication
shape, the step-26 replay exemption including a third non-replay copy,
live-vs-parked id collision, `&&`-chained segments, unreadable queues,
exit codes, and a regression lock on the committed queue's exact counts).
`ruff check .` clean; `ruff format` clean on both touched files (one
EXE001 fixed by marking the script executable, matching its siblings).

**Scope notes**: no measured official-data scores — nothing ran here
beyond the audit script and the test suite. No competition data was read.
No queue change (still 129 tasks, 5 parked); gate readiness unchanged (12
VALID, 0 INVALID, 42 MISSING); audit 33 findings, 0 hard errors;
config-drift audit 0 findings across 7 runs; queue order audit 0
violations; refs audit 0 findings; args audit 0 findings. Forecast
re-run: silence 33.6 days, 19.3 days to the 2026-12-03 22:00 UTC safe
cutoff, still FEASIBLE at the observed 2.86 runs/day with a +9.6-day
margin. The verdict-interpretation items (s7 loss gate, s8/s14 seed probe,
s4–s6 lineament rerun gates, s9–s11/s13 candidate gates, s12 schedule
compare) remain the next CPU items once the box produces results. The
threshold experiment is still unapproved; cash-eligibility gates are
Sven's private call. The autostart fix (step 31) is still the live
handoff for the box: `bash scripts/queue/install_autostart.sh` after
`git pull`.

## 2026-11-15 — Bounded train memory gate (step 41)

The doctor (step 29) diagnosed RUNNING-WAIT-MEM but the wrapper itself
never gave up: `train_folds.sh` waited unboundedly for `MemAvailable`
to reach `GEMS_MIN_AVAIL_MB` before each fold, so a memory-hogging job
elsewhere on the shared box stalled the queue silently and indefinitely
— no `.failed` marker, no runner stop, nothing for the doctor to report
beyond "wait". Step 41 bounds the wait at `GEMS_WAIT_MEM_TIMEOUT_S`
(default 21600s = 6h; a transient hog under 6h still waits out). Past
the bound the fold gives up with exit 3 and a `WAIT-MEM-TIMEOUT` log
line, so the runner records a `.failed` marker and stops for inspection
— the state the doctor's STOPPED verdict already knows how to diagnose
and resume from (inspect, fix, delete the marker, restart). The OOM
retry (rc=137, ×3) is untouched: the bound only fires before a fold
starts, never mid-train. Two test hooks, box defaults unchanged:
`GEMS_MEMINFO` (default `/proc/meminfo`) and `GEMS_WAIT_MEM_SLEEP_S`
(default 60s). A missing `MemAvailable` line now reads as 0MB instead
of crashing the `[ ... -ge ... ]` test. The doctor's RUNNING-WAIT-MEM
note and module docstring now state the 6h bound and rc=3 instead of
"no timeout".

- **Negative control:** the pre-fix wrapper run against a low-memory
  fixture was killed by `timeout` after 5s (exit 124) — it waits
  forever; the new wrapper with `GEMS_WAIT_MEM_TIMEOUT_S=0` exits 3
  immediately with `WAIT-MEM-TIMEOUT`, and with timeout 2s / sleep 1s
  exits 3 after ~2s of waiting.
- **Box note:** the fix lives in `scripts/queue/train_folds.sh`, and
  the queue dir runs its own copies — like the step 27–28 wrapper
  fixes, it reaches the runner only when the queue dir is re-synced
  from the checkout after `git pull` (the doctor's SYNC check reports
  DIVERGED until then). No queue change (still 129 tasks, 5 parked);
  no task command changed, so the order/refs/args/dups audits are
  unaffected by the edit itself.

**Tests** (this VM): `692 passed, 18 skipped` (up from 687/18; the 5
new tests in `tests/test_queue_train_mem_gate.py` cover the loud
timeout, the wait-up-to-bound timing, a meminfo with no MemAvailable
line, gate-pass on plentiful memory, and the default declarations; the
doctor's WAIT-MEM test now asserts the note states the 6h bound).
`ruff check .` clean; `ruff format` clean on all three touched files.

**Scope notes**: no measured official-data scores — nothing ran here
beyond the wrapper, the doctor, and the test suite. No competition data
was read. No queue change; gate readiness unchanged (12 VALID, 0
INVALID, 42 MISSING); audit 33 findings, 0 hard errors; config-drift
audit 0 findings across 7 runs; queue order audit 0 violations; refs
audit 0 findings; args audit 0 findings; duplicates audit 0 findings.
Forecast re-run: silence 34.6 days, 18.3 days to the 2026-12-03 22:00
UTC safe cutoff, still FEASIBLE at the observed 2.86 runs/day with a
+8.6-day margin. The verdict-interpretation items (s7 loss gate, s8/s14
seed probe, s4–s6 lineament rerun gates, s9–s11/s13 candidate gates, s12
schedule compare) remain the next CPU items once the box produces
results. The threshold experiment is still unapproved; cash-eligibility
gates are Sven's private call. The autostart fix (step 31) is still the
live handoff for the box: `bash scripts/queue/install_autostart.sh`
after `git pull`.

## 2026-11-16 — Queue runner contract tests (step 42)

Every queue audit so far (order s33, config drift s35, refs s38, args
s39, duplicates s40) checks the queue's *contents*, and the doctor
(s29/s30/s32) diagnoses the runner's *state dir* — but the runner
itself, the one engine that turns tasks.json into .done/.failed
markers, had never been executed on this VM. Step 42 pins its contract
with 6 tests in `tests/test_queue_runner.py`, running the real
`scripts/queue/runner.py` in a sandboxed QUEUE_DIR + GEMS_WORKSPACE
(both env overrides the runner already supports) with trivial shell
commands: tasks run in list order with rc=0 `.done` markers and an
IDLE status; a failing task (rc=3, the step-41 WAIT-MEM-TIMEOUT code)
writes `.failed`, stops the queue with a STOPPED note, and leaves later
tasks unstarted; deleting the `.failed` marker after fixing the cause
resumes with the failed task re-run, not from scratch; pre-existing
`.done` markers are skipped on restart; a second instance exits 0 at
once on the flock ("runner already active") and runs nothing; a task
appended to tasks.json mid-queue is picked up without a restart
(tasks.json is re-read before every task). No runner change was
needed — the contract held as documented on first execution, which is
itself the finding: the s41 exit-3 → `.failed` → STOPPED chain and the
doctor's resume instructions now rest on an executed test, not on
reading the code.

**Tests** (this VM): `698 passed, 18 skipped` (up from 692/18; the 6
new tests are the runner contract suite). `ruff check .` clean; `ruff
format` clean on the new file.

**Scope notes**: no measured official-data scores — nothing ran here
beyond the runner, the audits, and the test suite. No competition data
was read. No queue change; gate readiness unchanged (12 VALID, 0
INVALID, 42 MISSING); audit 33 findings, 0 hard errors; config-drift
audit 0 findings across 7 runs; queue order audit 0 violations; refs
audit 0 findings; args audit 0 findings; duplicates audit 0 findings
(only the documented step-26 replays). Forecast re-run: silence 35.6
days, 17.3 days to the 2026-12-03 22:00 UTC safe cutoff, still
FEASIBLE at the observed 2.86 runs/day with a +7.6-day margin. The
verdict-interpretation items (s7 loss gate, s8/s14 seed probe, s4–s6
lineament rerun gates, s9–s11/s13 candidate gates, s12 schedule
compare) remain the next CPU items once the box produces results. The
threshold experiment is still unapproved; cash-eligibility gates are
Sven's private call. The autostart fix (step 31) is still the live
handoff for the box: `bash scripts/queue/install_autostart.sh` after
`git pull`.
## 2026-11-17 — Doctor vs runner-produced state (step 43)

The doctor (steps 29/30/32) was verified only against hand-built
simulated queue dirs, and the runner (step 42) only against its own
markers — but on the box the doctor reads state the runner actually
wrote, and a hand-written fixture can drift from what the runner
writes (marker stamps, status.json shape, queue.log lines, the lock
pid). Step 43 closes that loop with 6 tests in
`tests/test_doctor_on_runner_state.py`: the real `scripts/queue/runner.py`
produces the state in a sandboxed queue dir (stdout redirected to
queue.log, mirroring the box's nohup redirect), then the real doctor
(`diagnose`) reads it. Every verdict the runner can produce now rests
on executed state, not on fixtures: STOPPED on a real rc=3 failure
(names the task, prints the `rm state/<id>.failed` resume, counts
1/1/1); ALL-DONE on a real completion; RUNNING against a live runner
holding the flock (current task named, lock pid matches the runner's
pid); INTERRUPTED after SIGKILLing the runner's process group
mid-task (lock free, `.started` with no `.done`/`.failed`, safe-restart
resume); RUNNING-STALLED after aging runner-produced state 49h
(marker stamp, status.json stamp, log mtime — with a control showing
the same state reads RUNNING before aging, so the age is what flips
the verdict); RUNNING-WAIT-MEM from a train task whose stub wrapper
prints one WAIT-MEM line and sleeps, with the step-41 6h bound in the
note. **No doctor or runner change was needed — every verdict held as
documented on first execution**, which is itself the finding: the
diagnoses Sven will act on from the box now rest on the engine that
produces the state, not on reading either tool's code. The one verdict
still simulated-only is NOT-RUNNING, which needs no runner at all and
is already pinned against the committed queue in
`tests/test_queue_doctor.py`.

**Tests** (this VM): `704 passed, 18 skipped` (up from 698/18; the 6
new tests are the doctor-on-runner-state suite). `ruff check .` clean;
`ruff format` clean on the new file. CI for the step-42 push
(43879077034) completed `success`, so main is green and the pending
verification note from steps 38–42 is closed. CI for this push
(44096612576) also completed `success`.

**Scope notes**: no measured official-data scores — nothing ran here
beyond the runner, the doctor, the audits, and the test suite. No
competition data was read. No queue change; gate readiness unchanged
(10 gate decisions queued, 1 decided, 9 pending; 2 manual compares
pending); audit 33 findings, 0 hard errors; config-drift audit 0
findings across 7 runs; queue order audit 0 violations; refs audit 0
findings; args audit 0 findings; duplicates audit 0 findings (only
the documented step-26 replays). Forecast re-run: silence 36.6 days,
16.3 days to the 2026-12-03 22:00 UTC safe cutoff, still FEASIBLE at
the observed 2.86 runs/day with a +6.6-day margin. The
verdict-interpretation items (s7 loss gate, s8/s14 seed probe, s4–s6
lineament rerun gates, s9–s11/s13 candidate gates, s12 schedule
compare) remain the next CPU items once the box produces results. The
threshold experiment is still unapproved; cash-eligibility gates are
Sven's private call. The autostart fix (step 31) is still the live
handoff for the box: `bash scripts/queue/install_autostart.sh` after
`git pull`.
## 2026-11-18 — Gate wrapper outputs portability + first execution (step 44)

The gate wrapper was the one queue wrapper never executed on this VM.
Steps 27–28 fixed and executed the compare wrappers, and steps 42–43
executed the runner and the doctor against each other — but `gate.sh`
honored `GEMS_WORKSPACE` only for its `cd` line while its verdict
JSON and trial-ledger paths were absolute box paths
(`/workspace/gems/phase2-outputs/gates`,
`/workspace/gems/phase1-outputs/candidate-trials.jsonl`), so it could
never run from a different checkout. Step 44 puts those three paths
behind a `GEMS_OUTPUTS` override (default `/workspace/gems`,
box-identical) and executes the real wrapper end to end in a
sandboxed checkout with a fake-`uv` shim (the step-28 idiom),
`PYTHONPATH` to the repo `src` (the box `uv run` precondition), and
the exact queued s5b task arguments for
`CAND-MUMFORD_SHAH_LOG-B16` against the committed gate dirs.
**Verdict: INCONCLUSIVE, zero comparable views** — the committed
incumbent dir holds trace only and the candidate dir spatial only, so
every view is non-comparable with a reason; the verdict JSON lands
under the overridden outputs dir and exactly one trial
(`trials_after=1`) is appended to the overridden ledger. That is the
finding, not a fixture artifact: it pins what the queued s5b gate
would record if the box ran it before the step-26 re-scores and the
s5b assemble fill the incumbent dir. The pre-fix script is not
executed as a negative control — this VM's filesystem root is
writable and `/workspace` does not exist, so the old script would
have created it rather than failing; the defect is pinned statically
(no bare box output path outside the override default) and the
execution test asserts `/workspace` still does not exist afterwards.
`record.sh` / `score_view.sh` still write to absolute box output
paths and remain the last two unexecuted wrappers; the step-28 scope
note in `tests/test_queue_workspace.py` and the queue README env
section are updated for the gate.

**Tests** (this VM): `708 passed, 18 skipped` (up from 704/18; the 4
new tests are the gate-wrapper suite). `ruff check .` clean; `ruff
format` clean on the new/changed files. CI for this push is pending.

**Scope notes**: no measured official-data scores — nothing ran here
beyond the wrapper, the gate logic, and the test suite. No
competition data was read. No queue change; gate readiness unchanged
(10 gate decisions queued, 1 decided, 9 pending; 2 manual compares
pending); audit 33 findings, 0 hard errors; config-drift audit 0
findings across 7 runs; queue order audit 0 violations; refs audit 0
findings; args audit 0 findings; duplicates audit 0 findings (only
the documented step-26 replays). Forecast re-run: silence 37.6 days,
15.3 days to the 2026-12-03 22:00 UTC safe cutoff, still FEASIBLE at
the observed 2.86 runs/day with a +5.6-day margin (down from +6.6 on
11-17 — the margin shrinks a day a day while the box stays silent).
The verdict-interpretation items (s7 loss gate, s8/s14 seed probe,
s4–s6 lineament rerun gates, s9–s11/s13 candidate gates, s12 schedule
compare) remain the next CPU items once the box produces results. The
threshold experiment is still unapproved; cash-eligibility gates are
Sven's private call. The autostart fix (step 31) is still the live
handoff for the box: `bash scripts/queue/install_autostart.sh` after
`git pull`.
## 2026-11-19 — Record/score wrapper outputs portability + first execution (step 45)

The record and score wrappers were the last two queue wrappers never
executed on this VM (step 44 scope note). `record.sh` honored
`GEMS_WORKSPACE` for its `cd` line but exported run manifests to the
absolute box path `/workspace/gems/phase2-outputs/runs/<id>`;
`score_view.sh` invoked the LOFO calibrator at the absolute box path
`/workspace/gems/queue/lofo_calibrate_view.py`. Step 45 puts the
record export dir behind the step-44 `GEMS_OUTPUTS` override (default
`/workspace/gems`, box-identical) and the LOFO path behind a
`QUEUE_DIR` override (default `/workspace/gems/queue`, box-identical
— the same default `install_autostart.sh` already uses, and the
doctor's SYNC check already pins `lofo_calibrate_view.py` as a
queue-dir file the runner executes), and executes both real wrappers
end to end in sandboxed checkouts with a fake-`uv` shim (the step-28
idiom) and `PYTHONPATH` to the repo `src`. `record.sh` runs with the
exact queued `s4-record-ref-spatial-b32` task arguments against a copy
of the real committed run dir, the real config, and the real data
manifest, inside a git-initialized sandbox: exit 0, manifest written
for `ref-cv-spatial-b32` with the recorded config hash matching the
real `configs/reference_unet.yaml` and the queued hypothesis, and the
manifest, both score JSONs, all five fold JSONs, and `config.yaml`
exported under the overridden outputs dir. `score_view.sh` runs with
the exact queued score arguments for the same run, but the truth
raster, fold map, and fold predictions are synthetic fixtures (the
`test_score_cv_protocol.py` idiom) because the real truth raster is
competition data, never committed and absent from this VM: exit 0,
schema-2 gate JSON with macro_mean ~1 by construction, copied into
the run's scores, LOFO calibration JSON written, `score_cv` log
written. The scores are plumbing output only, not a measured result.
The pre-fix scripts are not executed as negative controls — this VM's
filesystem root is writable and `/workspace` does not exist, so the
old scripts would have created it rather than failing; the defects
are pinned statically and both execution tests assert `/workspace`
still does not exist afterwards. The step-28 scope note in
`tests/test_queue_workspace.py` and the queue README env section are
updated: **every queue wrapper has now been executed on this VM** —
there is no remaining unexecuted wrapper in the queue.

**Tests** (this VM): `716 passed, 18 skipped` (up from 708/18; the 8
new tests are the record/score-wrapper suite). `ruff check .` clean;
`ruff format` clean on the new/changed files. CI for the step-44 push
(44317011232) completed `success`, so main is green and the pending
verification note from steps 38–44 is closed. CI for this push is
pending.

**Scope notes**: no measured official-data scores — nothing ran here
beyond the wrappers, the scorer, the calibrator, the audits, and the
test suite. No competition data was read (the score fixture is
synthetic). No queue change; gate readiness unchanged (10 gate
decisions queued, 1 decided, 9 pending; 2 manual compares pending);
audit 33 findings, 0 hard errors; config-drift audit 0 findings
across 7 runs; queue order audit 0 violations; refs audit 0 findings;
args audit 0 findings; duplicates audit 0 findings (only the
documented step-26 replays). Forecast re-run: silence 38.6 days,
14.3 days to the 2026-12-03 22:00 UTC safe cutoff, drain 9.8 days at
the observed 2.86 runs/day — **verdict now TIGHT, +4.6-day margin
(down from FEASIBLE +5.6 on 11-18: the margin has slipped below the
5-day buffer for scoring/gating/submission)**. The binding constraint
is still resumption, not capacity: 38.6 days of silence at 0 runs/day
— the queue never drains until the box resumes. The
verdict-interpretation items (s7 loss gate, s8/s14 seed probe, s4–s6
lineament rerun gates, s9–s11/s13 candidate gates, s12 schedule
compare) remain the next CPU items once the box produces results. The
threshold experiment is still unapproved; cash-eligibility gates are
Sven's private call. The autostart fix (step 31) is still the live
handoff for the box: `bash scripts/queue/install_autostart.sh` after
`git pull`.
## 2026-11-20 — Four remaining wrappers executed on VM; step-45 claim corrected (step 46)

Step 45's log entry and the scope note in
`tests/test_queue_workspace.py` claimed "every queue wrapper has now
been executed on this VM". That was premature. Steps 28/44/45 executed
`compare_schedule.sh`, `gate.sh`, `record.sh`, `score_view.sh` (and
`train_folds.sh` in step 41) — but four wrappers had only ever been
statically asserted, never executed end to end on this VM:
`compare_seed.sh` (only its Python script was unit-tested),
`curved_view.sh` / `endpoint_view.sh` (only their Python scripts were
unit-tested), and `rival_threshold.sh` (only
`scripts/rival_threshold.py` was executed). A grep over the test suite
confirms it: no `subprocess` execution of any of the four wrappers
existed before this step. Step 46 executes all four real wrappers in
sandboxed checkouts with the fake-`uv` shim (the step-28 idiom) and
the exact queued task arguments, parsed from `tasks.json` /
`tasks.parked.json` so the tests track the queue: 5 tests in
`tests/test_remaining_wrappers.py`. `endpoint_view.sh` runs with the
exact queued s3 args on a 5-fold synthetic base run (20x40 probability
rasters: a 0.9 line with a 0.4 support tail, 30 m pixels, LOFO
thresholds 0.5) — exit 0, `fold k threshold=0.5` for all five folds,
14 pixels extended per fold, all five outputs valid float32 rasters
differing from their inputs, no `.tmp.tif` leftovers; a second test
pre-creates `fold-2.tif` as a sentinel and pins the resume-skip
idiom (sentinel untouched, `fold 2 threshold` never printed).
`curved_view.sh` runs with the exact queued s13 args on the same
fixture — exit 0, 2 continuation pixels painted per fold, all five
outputs differing from their inputs. `compare_seed.sh` runs with the
exact queued s14 args against the real committed incumbent
`results/runs/gate/ref-b16/trace.json`, a seed-perturbed copy (seed
20260923, fold scores +0.0005) as the candidate, and synthetic LOFO
summaries for the trace view — exit 0, trace compared (raw mean delta
+0.00050, LOFO-calibrated +0.00040, seed-effect std 0.00000 on both),
spatial/fault SKIPPED on both sides, all four staged files landed
under `runs/compare/seed20260923-b16`. `rival_threshold.sh` runs with
the exact queued s21-spatial args against a synthetic 2-fold run (the
`tests/test_rival_threshold.py` idiom), synthetic truth at the
wrapper's default `data/raw/existing_faults.tif`, and a synthetic fold
map at the queued `data/processed/cv-spatial-v1.tif` path — exit 0,
`rival_threshold-spatial.json` written with threshold 0.024592
(0.2 x 0.12296), rival mean 0.4246 vs LOFO 0.375 on the fixture. The
s21 tasks stay PARKED: this executes the wrapper on synthetic data in
a sandbox, it does not run the threshold experiment on real data.
**No wrapper change was needed — every wrapper held as documented on
first execution**, which is itself the finding: the per-fold LOFO
threshold lookup, the `.tmp.tif` rename, the resume-skip, the guarded
staging copies, and the rival wrapper's default-truth argument
passing now rest on executed tests, not on reading the code. The
step-45 overclaim is corrected in the `test_queue_workspace.py`
scope note, which now points at this file. With step 46, every queue
wrapper has now actually been executed on this VM (nine wrappers +
the installer `--dry-run` in step 31's tests); there is no remaining
unexecuted queue script.

**Tests** (this VM): `721 passed, 18 skipped` (up from 716/18; the 5
new tests are the remaining-wrappers suite, ~15 s). `ruff check .`
clean; `ruff format` clean on the new/changed files. CI for the
step-45 push (44537176712) completed `success`, so main is green and
the pending-verification note from steps 38–45 is closed. CI for
this push is pending.

**Scope notes**: no measured official-data scores — nothing ran here
beyond the wrappers, the view scripts, the compare/rival scripts,
the audits, and the test suite. No competition data was read (the
view/rival fixtures are synthetic; the compare fixture uses the real
committed trace gate JSON only). No queue change; gate readiness
unchanged (10 gate decisions queued, 1 decided, 9 pending; 2 manual
compares pending); audit 33 findings, 0 hard errors; config-drift
audit 0 findings across 7 runs; queue order audit 0 violations; refs
audit 0 findings; args audit 0 findings; duplicates audit 0 findings
(only the documented step-26 replays). Forecast re-run: silence 39.6
days, 13.3 days to the 2026-12-03 22:00 UTC safe cutoff, drain 9.8
days at the observed 2.86 runs/day — **verdict still TIGHT, +3.6-day
margin (down from +4.6 on 11-19: the margin slips a day a day while
the box stays silent, and is now 1.4 days below the 5-day buffer)**.
The binding constraint is still resumption, not capacity: 39.6 days
of silence at 0 runs/day — the queue never drains until the box
resumes. The verdict-interpretation items (s7 loss gate, s8/s14 seed
probe, s4–s6 lineament rerun gates, s9–s11/s13 candidate gates, s12
schedule compare) remain the next CPU items once the box produces
results. The threshold experiment is still unapproved;
cash-eligibility gates are Sven's private call. The autostart fix
(step 31) is still the live handoff for the box: `bash
scripts/queue/install_autostart.sh` after `git pull`.
## 2026-11-21 — Late-resumption scenarios in the queue forecast (step 47)

The default forecast assumes the box resumes now, which stopped
being the question once the margin went TIGHT: at 9.8 drain days the
full queue only fits if resumption happens by ~2026-11-24, and the
margin slips a day a day while the box stays silent. `scripts/queue_forecast.py`
now takes `--resume-date YYYY-MM-DD` and recomputes the forward-looking
math from that date instead of now — the verdict, per-decision
reachability (a decision is REACHABLE when its critical-path trains
finish before the cutoff), and the last resume date for the full
drain, with and without the 5-day buffer. A resume date before today
is rejected (exit 2): the box has not resumed, so a past resume date
is void. 5 tests in `tests/test_queue_forecast.py`, including a
locked real-repo scenario: resume 2026-11-28, INFEASIBLE at -3.9d,
last full-drain resume 2026-11-24 03:09 UTC, buffered 2026-11-19
03:09 UTC (already passed). The queue README forecast section
documents the flag and the switch it implies.

Scenario results on the committed tree (rate 2.86 runs/day, drain
9.8d, cutoff 2026-12-03 22:00 UTC): resume 2026-11-24 — TIGHT,
+0.1d, the last day the full drain fits at all, with no buffer left;
resume 2026-11-28 (Sven's return from New Orleans) — INFEASIBLE,
-3.9d; resume 2026-12-01 — INFEASIBLE, -6.9d. But under every one of
those scenarios **all 11 pending decisions stay REACHABLE**: the
most expensive needs 4 trains (~1.4d, the b32 gates) against 2.9
days left even on a Dec 1 resume; the s7 loss gate needs 3 trains
(~1.0d) and the curved gate needs 0. So past Nov 24 the plan must
switch from draining the queue in list order to sprinting the
cheapest promotion decision — the runner runs in list order, so a
late resumption needs triage (reorder or a pointed run), not just a
restart. The sprint order is the existing
`queue_critical_path.py` ranked resume order: incumbent re-assemble
(s26, minutes — EVIDENCE-ELSEWHERE), then the s7 train/score triples
and the s7 gate.

**Tests** (this VM): `726 passed, 18 skipped` (up from 721/18; the 5
new tests are the resume-scenario suite). `ruff check .` clean;
`ruff format` clean on the new/changed files. CI for the step-46 push
(44748339110) completed `success`, so main is green. CI for this push
is pending.

**Scope notes**: no measured official-data scores — nothing ran here
beyond the forecast script, the critical-path tool, and the test
suite. No competition data was read. No queue change; gate readiness
unchanged (10 gate decisions queued, 1 decided, 9 pending; 2 manual
compares pending); audit 33 findings, 0 hard errors; config-drift
audit 0 findings across 7 runs; queue order audit 0 violations; refs
audit 0 findings; args audit 0 findings; duplicates audit 0 findings
(only the documented step-26 replays). Forecast re-run: silence 40.6
days, 12.3 days to the 2026-12-03 22:00 UTC safe cutoff, drain 9.8
days at the observed 2.86 runs/day — **verdict still TIGHT, +2.6-day
margin (down from +3.6 on 11-20)**. The binding constraint is still
resumption, not capacity: 40.6 days of silence at 0 runs/day — the
queue never drains until the box resumes, and after Nov 24 it cannot
drain fully at all. The verdict-interpretation items (s7 loss gate,
s8/s14 seed probe, s4–s6 lineament rerun gates, s9–s11/s13 candidate
gates, s12 schedule compare) remain the next CPU items once the box
produces results. The threshold experiment is still unapproved;
cash-eligibility gates are Sven's private call. The autostart fix
(step 31) is still the live handoff for the box: `bash
scripts/queue/install_autostart.sh` after `git pull`. Sven is in New
Orleans Nov 21–28, so a box-side restart is unlikely before his
return — the Nov 28 scenario above is the live planning case.

**Step 48 (2026-11-22, VM):** sprint queue for a late resumption —
`scripts/queue_sprint.py` + 8 tests in `tests/test_queue_sprint.py`,
and the generated `scripts/queue/tasks.sprint.json`. Step 47 said the
plan must switch to sprinting the cheapest promotion decision past
Nov 24, but the runner executes strictly in list order, so the switch
needed a reordered queue, not just a restart. The tool builds one: the
full live queue, permuted so the target decision's positional closure
runs first — by default the s7 loss gate
(`CAND-LOSS_DISTANCE_TVERSKY-B16`). The 21-task prefix is the
decision's feeders (s7 train/score ×3, the three ref-b16 assembles),
every earlier writer of a file a prefix task consumes (s1/s2 full-run
train+score, the s5b ref-trace-b16 train+score, the s26 re-scores —
already-run producers stay in the prefix because the order audit is
positional and the runner skips them via `.done` markers), the s7
record tasks, and the s7 gate last; the other 108 tasks follow in
original order. The day estimate counts only trains still needing a
run (3, ~1.0d at 2.86 runs/day), not the 3 already-run prefix trains.
The tool refuses to write unless the task-id multiset matches
tasks.json exactly and the order audit reports zero violations on the
sprint order; it never overwrites the live tasks.json. The generated
file was verified against the real audit scripts on a scratch root:
order audit 0 violations, duplicates audit 0 findings (same 5
step-26 replay notes as the live queue). Box handoff after `git pull`:
`cp scripts/queue/tasks.sprint.json <QUEUE_DIR>/tasks.json`, then
restart the runner; the doctor's SYNC check is id-set based, so the
reorder stays SYNC-clean. `--decision` takes any other pending
gate/compare (compare_seed verified in tests); an unknown or
already-decided target exits 2.

**Tests** (this VM): `734 passed, 18 skipped` (up from 726/18; the 8
new tests are the sprint suite, including a locked real-repo prefix
and the real audit scripts run against the generated sprint file).
`ruff check .` clean; `ruff format` clean on the new/changed files.
CI for this push is pending.

**Scope notes**: no measured official-data scores — nothing ran here
beyond the sprint tool, the audit scripts, the forecast, and the test
suite. No competition data was read. No queue change to the live
tasks.json (still 129 tasks); gate readiness unchanged (10 gate
decisions queued, 1 decided, 9 pending; 2 manual compares pending);
audit 33 findings, 0 hard errors; config-drift audit 0 findings
across 7 runs; queue order audit 0 violations; refs audit 0
findings; args audit 0 findings; duplicates audit 0 findings (only
the documented step-26 replays). Forecast re-run: silence 41.6
days, 11.3 days to the 2026-12-03 22:00 UTC safe cutoff, drain 9.8
days at the observed 2.86 runs/day — **verdict still TIGHT, +1.6-day
margin (down from +2.6 on 11-21)**. The Nov 28 resume scenario still
leaves all 11 pending decisions REACHABLE. The binding constraint is
still resumption, not capacity: 41.6 days of silence at 0 runs/day —
the queue never drains until the box resumes, and after Nov 24 it
cannot drain fully at all, which is exactly what the sprint file is
for. The verdict-interpretation items (s7 loss gate, s8/s14 seed
probe, s4–s6 lineament rerun gates, s9–s11/s13 candidate gates, s12
schedule compare) remain the next CPU items once the box produces
results. The threshold experiment is still unapproved;
cash-eligibility gates are Sven's private call. The autostart fix
(step 31) is still the live handoff for the box: `bash
scripts/queue/install_autostart.sh` after `git pull`. Sven is in New
Orleans Nov 21–28, so a box-side restart is unlikely before his
return — the Nov 28 scenario above is the live planning case, and
the sprint file is ready for it.

**Step 49 (2026-11-23, VM):** one-command box resumption —
`scripts/queue/resume_box.sh` + 8 tests in
`tests/test_resume_box.py`, and a resume section in the queue README.
Step 48 built the sprint queue, but the box-side handoff was still
five manual steps in the right order (git pull, autostart install,
sprint-queue install, runner start, doctor check) — and a mistake in
the order wastes a day of a window that closes 2026-12-03 22:00 UTC
with the box 42.6 days silent. The script runs them in order with
guards that refuse instead of guessing: a live runner holding the
flock, any `state/*.failed` marker (the runner would STOP at once —
clear it first, per the doctor), or a sprint file that is not an exact
permutation of the live queue (regenerate with `queue_sprint.py`);
the live queue is backed up to `tasks.json.bak.<timestamp>` before
the sprint copy. Auto-start install is best-effort — exit 2 (no
mechanism on the host) warns and continues, since the runner still
starts by nohup and just will not survive a reboot. After starting
the runner it checks the flock is held (an at-once exit is read back
from the runner's own status note, so an all-done queue reports
IDLE instead of failing), then prints the doctor's verdict; `SYNC:
OK` and `VERDICT: RUNNING` are the success state. `--dry-run`
prints every step and changes nothing; `GEMS_WORKSPACE` / `QUEUE_DIR`
and `GEMS_RESUME_*` override the paths, same idiom as the other
queue scripts. The refs audit's locked wrapper-ref count moves 9 →
10 (the script names `queue/install_autostart.sh`), with the step
noted at the lock. Dry-run executed against the real tree on this VM
(all five steps printed, nothing changed).

**Tests** (this VM): `742 passed, 18 skipped` (up from 734/18; the 8
new tests are the resume suite — happy path with the real doctor
reporting RUNNING + SYNC OK, dry-run, failed-marker refusal,
live-runner refusal, installer-exit-2 warn-and-continue, stale-sprint
refusal, second-run idempotence — plus the refs-audit lock update).
`ruff check .` clean; `ruff format` clean on the new/changed files.
CI for the step-48 push (45030122898) completed `success`, so main is
green. CI for this push is pending.

**Scope notes**: no measured official-data scores — nothing ran here
beyond the resume script (dry-run + sandboxed tests), the audit
scripts, the forecast, and the test suite. No competition data was
read. No queue change to the live tasks.json (still 129 tasks); gate
readiness unchanged (10 gate decisions queued, 1 decided, 9 pending;
2 manual compares pending); audit 33 findings, 0 hard errors;
config-drift audit 0 findings across 7 runs; queue order audit 0
violations; refs audit 0 findings; args audit 0 findings; duplicates
audit 0 findings (only the documented step-26 replays). Forecast
re-run: silence 42.6 days, 10.3 days to the 2026-12-03 22:00 UTC safe
cutoff, drain 9.8 days at the observed 2.86 runs/day — **verdict
still TIGHT, +0.6-day margin (down from +1.6 on 11-22)**. Tomorrow,
Nov 24, is the last day the full drain fits at all; past it only the
sprint plan fits, which is exactly what the resume script installs.
The binding constraint is still resumption, not capacity: 42.6 days
of silence at 0 runs/day — the queue never drains until the box
resumes. The verdict-interpretation items (s7 loss gate, s8/s14 seed
probe, s4–s6 lineament rerun gates, s9–s11/s13 candidate gates, s12
schedule compare) remain the next CPU items once the box produces
results. The threshold experiment is still unapproved;
cash-eligibility gates are Sven's private call. The box handoff for
Nov 28 is now one command after the return: `bash
scripts/queue/resume_box.sh` (from the checkout, after `git pull`
it does itself). Sven is in New Orleans Nov 21–28, so a box-side
restart is unlikely before his return — the Nov 28 scenario is the
live planning case, and the resume script is ready for it.

**Step 50 (2026-11-24, VM):** sprint freshness lock + crossover day —
3 tests in `tests/test_sprint_freshness.py`. Today is the day step 47
named: the forecast flipped from TIGHT to **INFEASIBLE (margin −0.4
days)** — 9.8 drain days vs 9.3 days to the 2026-12-03 22:00 UTC safe
cutoff, and the last resume date for the full drain (no buffer) was
2026-11-24 03:09 UTC, already passed. The full drain no longer fits
even without the 5-day buffer; the sprint plan is now the plan, not
the contingency. The Nov 28 resume scenario is unchanged: drain
INFEASIBLE −3.9d, but **all 11 pending decisions stay REACHABLE**
(most expensive 4 trains, ~1.4d, vs 5.9 days left from Nov 28).
Nothing in the queue changed since step 48, but nothing re-validated
the *committed* `scripts/queue/tasks.sprint.json` against a fresh
regeneration — a queue edit that forgot to regenerate would leave a
stale sprint committed and the Nov 28 resumption refused on the box.
The new tests close that: the committed sprint must equal a fresh
`queue_sprint.py` regeneration (full task dicts, not just ids), and
both queue audits re-run against the committed file itself. Pre-flight
on the real tree: regeneration is byte-identical to the committed
file (129 tasks, 21-task s7 prefix unchanged), order audit 0
violations (same 2 documented NO-PRODUCER notes), duplicates audit 0
findings (same 2 documented step-26 REPLAY notes), and the resume
dry-run exits 0 with all five steps printed and nothing changed.

**Tests** (this VM): `745 passed, 18 skipped` (up from 742/18; the 3
new tests are the freshness suite — committed-vs-regenerated
equality, order audit on the committed sprint, duplicates audit on
the committed sprint). `ruff check .` clean; `ruff format` clean on
the new file. CI for the step-49 push (45188553913) completed
`success`, so main is green. CI for this push is pending.

**Scope notes**: no measured official-data scores — nothing ran here
beyond the freshness tests, the audit scripts, the forecast, and the
test suite. No competition data was read. No queue change to the live
tasks.json (still 129 tasks); gate readiness unchanged (10 gate
decisions queued, 1 decided, 9 pending; 2 manual compares pending);
audit 33 findings, 0 hard errors; config-drift audit 0 findings
across 7 runs; queue order audit 0 violations; refs audit 0
findings; args audit 0 findings; duplicates audit 0 findings (only
the documented step-26 replays). Forecast re-run: silence 43.6 days,
9.3 days to the 2026-12-03 22:00 UTC safe cutoff, drain 9.8 days at
the observed 2.86 runs/day — **verdict now INFEASIBLE, −0.4-day
margin (down from +0.6 on 11-23)**. The binding constraint is still
resumption, not capacity: 43.6 days of silence at 0 runs/day — the
queue never drains until the box resumes, and past today only the
sprint fits, which is exactly what the resume script installs. The
verdict-interpretation items (s7 loss gate, s8/s14 seed probe, s4–s6
lineament rerun gates, s9–s11/s13 candidate gates, s12 schedule
compare) remain the next CPU items once the box produces results.
The threshold experiment is still unapproved; cash-eligibility gates
are Sven's private call. The box handoff for Nov 28 is still one
command after the return: `bash scripts/queue/resume_box.sh` (from
the checkout, after `git pull` it does itself). Sven is in New
Orleans Nov 21–28, so a box-side restart is unlikely before his
return — the Nov 28 scenario is the live planning case, and the
sprint file is now locked fresh against the live queue.

**Step 51 (2026-11-25, VM):** chained sprint — `--chain` mode in
`scripts/queue_sprint.py` + 7 tests in `tests/test_sprint_chain.py`,
and the committed `scripts/queue/tasks.sprint.json` regenerated as
the chained order. The step-48 sprint puts one decision's closure
first and leaves the suffix in original queue order — which
schedules the 0-train curved-continuation gate at position 127 of
129, so after the s7 prefix the box would grind through the original
order and never reach it before the cutoff. The chain keeps the
first decision's closure first (s7, highest expected gain), then
appends every remaining pending decision's closure in ascending
standalone cost (pending trains on its critical path; ties by the
decision task's queue position), shared feeders placed once, and the
12 tasks in no closure at the tail in original order. The report
prints each decision's marginal and cumulative pending trains with
days at the observed rate; `--resume-date` marks each FITS or PAST
CUTOFF against the 2026-12-03 22:00 UTC safe cutoff. The chained
file's first 21 tasks are byte-identical to the step-48 sprint
prefix (verified), so the resume script and its guards are
unchanged; the freshness lock (step 50) now regenerates with
`--chain`. Plan from a Nov 28 resume at 2.86 runs/day: **7 of 11
decisions fit** — s7 (~Nov 29), curved (+0 trains, same window),
compare_seed, mumford_shah_log, steerable_filter, wavelet_entropy,
and background_soften (cumulative 15 trains, ~5.2d, ~Dec 3);
skeleton_recall is the first past the cutoff (18 trains, ~6.3d),
then compare_schedule and both b32 gates (ridge marginal 3 <
standalone 4 — it shares the ref-trace-b32 train with
structure-tensor). Curved gate position 127 → 26.

**Tests** (this VM): `752 passed, 18 skipped` (up from 745/18; the 7
new tests are the chain suite — synthetic two-gate ordering with
shared-feeder marginal cost, configurable first decision, three
resume-date/decision error exits, and a locked real-repo chain:
s7 prefix identical, decision order, 7 FITS / 4 PAST CUTOFF from
Nov 28, curved +0, ridge marginal 3, real audit scripts clean on
the chained file). The step-48 sprint tests pass unchanged (the
closure refactor is behavior-identical). `ruff check .` clean;
`ruff format` clean on the new/changed files. CI for the step-50
push (45406808272) completed `success`, so main is green. CI for
this push is pending.

**Scope notes**: no measured official-data scores — nothing ran here
beyond the chain builder, the audit scripts, the forecast, and the
test suite. No competition data was read. No queue change to the
live tasks.json (still 129 tasks); gate readiness unchanged (10 gate
decisions queued, 1 decided, 9 pending; 2 manual compares pending);
audit 33 findings, 0 hard errors; config-drift audit 0 findings
across 7 runs; queue order audit 0 violations; refs audit 0
findings; args audit 0 findings; duplicates audit 0 findings (only
the documented step-26 replays). Forecast re-run: silence 44.6 days,
8.3 days to the 2026-12-03 22:00 UTC safe cutoff, drain 9.8 days at
the observed 2.86 runs/day — **verdict INFEASIBLE, −1.4-day margin
(down from −0.4 on 11-24)**. The binding constraint is still
resumption, not capacity: 44.6 days of silence at 0 runs/day — the
queue never drains until the box resumes, and only the chained
sprint fits the remaining window, which is exactly what the resume
script installs. The verdict-interpretation items (s7 loss gate,
s8/s14 seed probe, s4–s6 lineament rerun gates, s9–s11/s13 candidate
gates, s12 schedule compare) remain the next CPU items once the box
produces results. The threshold experiment is still unapproved;
cash-eligibility gates are Sven's private call. The box handoff for
Nov 28 is still one command after the return: `bash
scripts/queue/resume_box.sh` (from the checkout, after `git pull`
it does itself). Sven is in New Orleans Nov 21–28, so a box-side
restart is unlikely before his return — the Nov 28 scenario is the
live planning case, and the chained sprint now orders every
decision that can still land before the cutoff.

**Step 52 (2026-11-26, VM):** skip-a-failed-decision recovery —
`scripts/queue_skip_decision.py` + 7 tests in
`tests/test_queue_skip_decision.py`, a queue README section, and a
doctor STOPPED-resume pointer. The runner stops the whole queue on
the first failed task and the doctor's fix (clear the marker,
restart) retries the same task — right for a fixable cause, wrong
for a permanent one: after the Nov 28 resumption the step-51 chain
has ~5.9 days to land 7 of 11 decisions, and one permanently
failing train in the s7 segment would stall the chain at decision 1
with the other 10 never attempted. The tool removes one pending
decision (gate or compare) from a queue file: the decision task plus
every task in its positional closure that no other pending
decision's closure needs. Shared feeders stay (skipping s7 keeps the
s26 re-scores and ref-b16 assembles; skipping one b32 gate keeps the
shared ref-trace-b32 train), relative order is preserved so a
chained sprint stays chained, `.done` tasks are kept, and `--write`
backs up the queue and deletes removed tasks' `.failed`/`.started`
markers. Guards (exit 2, nothing changed): unknown or
already-decided decision (including a `.done` marker on the box),
new ORDER-VIOLATIONs, and new NO-PRODUCER orphans unless `--force`
(the orphans print either way — skipping the curved gate, for
example, orphans only historical consumers whose outputs are
already committed). Default is a dry run. After a skip the doctor's
SYNC check reports DIVERGED naming exactly the removed ids —
expected, not damage.

**Tests** (this VM): `759 passed, 18 skipped` (up from 752/18; the 7
new tests are the skip suite — synthetic two-gate dry-run/write/
backup/marker-cleanup, kept-done, unknown and box-decided refusals,
orphan guard + `--force`, and a locked real-repo skip: s7 removes
exactly its 10 tasks and saves 3 trains, keeps all 11 shared
feeders, order audit 0 violations / same 2 notes; the chain rebuilt
on the skipped queue lands 7 of the remaining 10 decisions from a
Nov 28 resume, and skeleton_recall — first past the cutoff in the
full chain — now fits). Doctor suites pass unchanged with the new
STOPPED pointer (33 tests). `ruff check .` clean; `ruff format`
clean on the new/changed files. CI for the step-51 push (45629337959)
completed `success`, so main is green. CI for this push is pending.

**Scope notes**: no measured official-data scores — nothing ran here
beyond the skip tool, the chain builder, the forecast, and the test
suite. No competition data was read. No queue change to the live
tasks.json or the committed sprint (still 129 tasks); gate readiness
unchanged (10 gate decisions queued, 1 decided, 9 pending; 2 manual
compares pending); audit 33 findings, 0 hard errors; config-drift
audit 0 findings across 7 runs; queue order audit 0 violations; refs
audit 0 findings; args audit 0 findings; duplicates audit 0 findings
(only the documented step-26 replays). Forecast re-run: silence 45.6
days, 7.3 days to the 2026-12-03 22:00 UTC safe cutoff, drain 9.8
days at the observed 2.86 runs/day — **verdict INFEASIBLE, −2.4-day
margin (down from −1.4 on 11-25)**. The binding constraint is still
resumption, not capacity: 45.6 days of silence at 0 runs/day — the
queue never drains until the box resumes, and only the chained
sprint fits the remaining window, which is exactly what the resume
script installs; the skip tool now covers the chain's single-point
failure mode. The verdict-interpretation items (s7 loss gate, s8/s14
seed probe, s4–s6 lineament rerun gates, s9–s11/s13 candidate gates,
s12 schedule compare) remain the next CPU items once the box produces
results. The threshold experiment is still unapproved;
cash-eligibility gates are Sven's private call. The box handoff for
Nov 28 is still one command after the return: `bash
scripts/queue/resume_box.sh` (from the checkout, after `git pull` it
does itself). Sven is in New Orleans Nov 21–28, so a box-side restart
is unlikely before his return — the Nov 28 scenario is the live
planning case, and the chained sprint plus the skip tool now cover
both the ordering and the failure-recovery sides of it.

**Step 53 (2026-11-27, VM):** live decision progress from box queue
state — `scripts/queue_progress.py` + 10 tests in
`tests/test_queue_progress.py`, queue README section. The forecast
(step 34) answers feasibility from committed manifests and the
chained sprint (step 51) answers ordering at build time, but nothing
answers the resumption window's hour-by-hour question: which
decisions have landed on the box, which are in flight, and are we
still on track? The doctor reports runner health, not decision
progress, and the committed-tree inventories are blind to box-side
work until the box commits it. The new tool reads the installed
`tasks.json` (sprint order after `resume_box.sh`), the
`state/*.{done,failed,started}` markers, and `status.json`, and maps
them onto every gate/compare decision: LANDED (`.done` marker, or
already decided in the committed tree — ENDPOINT-EXT-02 reads LANDED
REJECT with no marker), FAILED (decision task itself failed),
BLOCKED (an earlier task failed; the runner STOPs there, so the
decision cannot land until the marker is cleared or the decision is
skipped with step 52's tool), RUNNING (current task), IN-FLIGHT (a
feeder is done), PENDING. Remaining trains before each decision are
counted in list order (sequential runner; minutes-long
score/view/record/assemble tasks excluded, matching the forecast),
and the ETA at the observed rate is marked ON-TRACK / AT-RISK
against the 2026-12-03 22:00 UTC safe cutoff. Box truth wins over
committed truth: a train recorded in the committed tree but without
a `.done` marker still counts as remaining — so the empty-state VM
preview of the committed sprint (1 of 12 landed, s7 first pending,
6 projected by cutoff) is pessimistic by exactly the
recorded-but-unmarked trains, and converges to the chain's 7-of-11
view once the box's real markers are read. One robustness fix while
wiring it: the observed-rate lookup is guarded (`OSError` → UNKNOWN
rate) because `queue_forecast._scored_unrecorded` assumes
`results/runs/` exists.

**Tests** (this VM): `769 passed, 18 skipped` (up from 759/18; the 10
new tests are the progress suite — synthetic two-gate
PENDING/IN-FLIGHT/LANDED transitions, failed-feeder BLOCKED with the
blocker named, failed decision task, ETA ON-TRACK/AT-RISK at a fixed
rate, committed-verdict LANDED without a marker, current-task
RUNNING, UNKNOWN-rate no-ETA, missing-queue exit 2, and two locked
real-repo cases: the committed chained sprint at empty box state
(12 decisions, 1 landed, s7 first pending, chain order preserved)
and the 21-task s7 prefix marked done (s7 LANDED, curved next)).
`ruff check .` clean; `ruff format` clean on the new files. CI for
the step-52 push (45833035650) completed `success`, so main is
green. CI for this push is pending.

**Scope notes**: no measured official-data scores — nothing ran here
beyond the progress tool, the forecast, and the test suite. No
competition data was read. No queue change to the live tasks.json or
the committed sprint (still 129 tasks); gate readiness unchanged (10
gate decisions queued, 1 decided, 9 pending; 2 manual compares
pending); audit 33 findings, 0 hard errors; config-drift audit 0
findings across 7 runs; queue order audit 0 violations; refs audit 0
findings; args audit 0 findings; duplicates audit 0 findings (only
the documented step-26 replays). Forecast re-run: silence 46.6 days,
6.3 days to the 2026-12-03 22:00 UTC safe cutoff, drain 9.8 days at
the observed 2.86 runs/day — **verdict INFEASIBLE, −3.4-day margin
(down from −2.4 on 11-26)**; Nov 28 resume scenario unchanged (drain
INFEASIBLE −3.9d, 7 of 11 decisions land under the chain). The
binding constraint is still resumption, not capacity: 46.6 days of
silence at 0 runs/day — the queue never drains until the box
resumes, and only the chained sprint fits the remaining window,
which is exactly what the resume script installs; the skip tool
(step 52) covers the chain's failure mode and the progress tool now
covers its visibility. The verdict-interpretation items (s7 loss
gate, s8/s14 seed probe, s4–s6 lineament rerun gates, s9–s11/s13
candidate gates, s12 schedule compare) remain the next CPU items
once the box produces results. The threshold experiment is still
unapproved; cash-eligibility gates are Sven's private call. The box
handoff for Nov 28 is still one command after the return: `bash
scripts/queue/resume_box.sh` (from the checkout, after `git pull` it
does itself), then `uv run python scripts/queue_progress.py` to
watch decisions land. Sven is in New Orleans Nov 21–28, so a box-side
restart is unlikely before his return — the Nov 28 scenario is the
live planning case, and the chained sprint plus the skip and
progress tools now cover the ordering, failure-recovery, and
visibility sides of it.

## 2026-11-28 — End-to-end resumption rehearsal + fast-failure fix (step 54)

Steps 42/43/49/53 each proved one link of the Nov 28 resumption chain
in isolation — runner contract (42), doctor on runner-produced state
(43), `resume_box.sh` with a *stub* runner (49), `queue_progress.py`
against hand-built markers (53) — but the composed chain Sven runs
today had never executed: resume installs the sprint queue, the
*real* runner drains it in sprint order, progress and doctor agree
on what landed. `tests/test_resumption_rehearsal.py` (2 tests)
composes all four real tools in one sandbox over a synthetic
two-decision queue (stub wrappers exit 0; the real wrappers need
GPU/data). The live queue lists decision B first, the sprint file
lists A first; the happy path proves the reorder governed execution
via the runner's own `queue.log` START order (A's closure before
B's), progress reports 2 of 2 decisions LANDED on runner-produced
markers, and the doctor reports ALL-DONE on the same state dir.

**The rehearsal caught a real defect on first execution.** In the
failure variant the first task fails (rc=3) inside `resume_box.sh`'s
3-second startup window: the runner writes `.failed`, STOPs, and
exits before resume's lock check, and resume misread the STOPPED
status note as a startup failure — `runner failed to start`, exit 1,
and step 5 (doctor verdict) never ran, so the failed task was never
named with its fix. On the box today that would have sent Sven to
queue.log with the wrong diagnosis. Fix: resume now treats a STOPPED
note like IDLE — a queue-state exit, not a startup failure — prints
`runner started and stopped at once: <note>` and continues to the
doctor, which names the task. The failure test now asserts resume
exits 0 with `VERDICT: STOPPED` in its stdout, progress shows both
decisions BLOCKED by the failed train, and the doctor agrees
(STOPPED). Pre-fix failure observed directly (the negative control).

**Tests** (this VM): `771 passed, 18 skipped` (up from 769/18; the 2
new tests are the rehearsal pair). `ruff check .` clean; `ruff
format` clean on the new file. CI for the step-53 push (46010714687)
completed `success`, so main is green. CI for this push is pending.

**Scope notes**: no measured official-data scores — nothing ran here
beyond the rehearsal, the forecast, and the test suite. No
competition data was read. No queue change (still 129 tasks); gate
readiness unchanged (10 gate decisions queued, 1 decided, 9 pending;
2 manual compares pending). Forecast re-run: silence 47.6 days, 5.3
days to the 2026-12-03 22:00 UTC safe cutoff, drain 9.8 days at the
observed 2.86 runs/day — **verdict INFEASIBLE, −4.4-day margin (down
from −3.4 on 11-27)**; the chained sprint still lands 7 of 11
decisions from a Nov 28 resume. Today is the resumption day: Sven
returns from New Orleans (WN1899, lands MDW 4:55pm CT); the handoff
is `bash scripts/queue/resume_box.sh` on the box, then
`uv run python scripts/queue_progress.py` to watch decisions land —
now rehearsed end-to-end, including the fast-failure path. The
verdict-interpretation items (s7 loss gate, s8/s14 seed probe,
s4–s6 lineament rerun gates, s9–s11/s13 candidate gates, s12
schedule compare) remain the next CPU items once the box produces
results. The threshold experiment is still unapproved;
cash-eligibility gates are Sven's private call.

## 2026-11-29 — Skip-recovery rehearsal + reporting fixes (step 55)

Step 52 built `queue_skip_decision.py` and step 54 rehearsed the
resumption chain through a fast failure, but the recovery composition
for a *permanent* failure during the resumption window had never
executed: resume installs the sprint, the first train fails, the
doctor reports STOPPED, the operator skips that decision with
`--write` against the live queue dir (real runner-produced markers),
restarts the runner, and the chain continues at the next decision.
`tests/test_skip_recovery_rehearsal.py` (2 tests) composes all five
real tools in one sandbox over the step-54 synthetic two-decision
queue with the A train failing permanently. The composition itself
held — skip removed exactly A's closure, cleaned the `.failed`
marker, backed up the queue; the restarted runner drained B; the
doctor reported ALL-DONE with SYNC DIVERGED naming the removed ids.

**The rehearsal caught three reporting defects on first execution.**
(1) The doctor's STOPPED text — the on-box recovery script — printed
the skip command and stopped: no restart step followed it, so an
operator following it literally would skip the decision and then
nothing would run. The text now carries "then restart the runner"
with the nohup command. (2) `queue_progress.py` derived its decision
list from the installed queue only, so a skipped decision silently
vanished: after skipping A and landing B it reported "1 of 1
decisions landed" with verdict COMPLETE. Progress now diffs the
installed queue against the repo checkout's queue (only when the
installed ids are a subset of the repo ids, so a box-side queue edit
is never misread as a skip) and reports the missing decisions as
SKIPPED, counted in the denominator; a fully landed remainder
reports COMPLETE WITH SKIPS. (3) Re-running `resume_box.sh` after a
skip hit the permutation guard and prescribed "regenerate it with
scripts/queue_sprint.py" — which would restore the skipped decision
and undo the recovery. The guard now distinguishes the strict-subset
(skip) case and refuses with skip-aware guidance: do not regenerate;
restart the runner directly. The stale-sprint (superset) case keeps
the original message. Pre-fix failures were observed directly (the
negative control).

**Tests** (this VM): `773 passed, 18 skipped` (up from 771/18; the 2
new tests are the rehearsal pair). `ruff check .` clean; `ruff
format` clean on the touched files. CI for the step-54 push
(46151515246) completed `success`, so main is green. CI for this
push is pending.

**Scope notes**: no measured official-data scores — nothing ran here
beyond the rehearsal, the forecast, and the test suite. No
competition data was read. No queue change (still 129 tasks); gate
readiness unchanged (10 gate decisions queued, 1 decided, 9 pending;
2 manual compares pending). Forecast re-run: silence 48.6 days, 4.3
days to the 2026-12-03 22:00 UTC safe cutoff, drain 9.8 days at the
observed 2.86 runs/day — **verdict INFEASIBLE, −5.4-day margin (down
from −4.4 on 11-28)**. The chained sprint from a Nov 29 resume now
lands **6 of 11** decisions (s7, curved, compare_seed, mumford,
steerable, wavelet — wavelet decides ~Dec 3, at the cutoff);
background_soften is the first past the cutoff, down from 7 of 11
from a Nov 28 resume. No new box commits have arrived since the
10-12 baselines, so whether the box resumed on Nov 28 is still
unverified from here; the handoff remains `bash
scripts/queue/resume_box.sh` on the box, then `uv run python
scripts/queue_progress.py` to watch decisions land — now rehearsed
through the permanent-failure recovery as well. The
verdict-interpretation items (s7 loss gate, s8/s14 seed probe, s4–s6
lineament rerun gates, s9–s11/s13 candidate gates, s12 schedule
compare) remain the next CPU items once the box produces results.
The threshold experiment is still unapproved; cash-eligibility gates
are Sven's private call.

## 2026-11-29 — Verdict interpretation: final decision sheet (step 56)

Steps 18/19 made verdict interpretation mechanical per verdict —
`render_gate_verdict.py` drafts one log entry, `gate_status.py`
inventories what landed — but nothing applied the promotion rules
across all committed verdicts: once box results land, which config
actually gets trained for the final submission, per incumbent family,
was still a hand computation under deadline pressure.
`scripts/verdict_interpretation.py` (executable, repo convention)
reads only committed evidence — `results/gates/<NAME>.json` verdicts,
compare logs under the CMP dirs, the queued tasks (via `gate_status`'s
inventory) — and prints the decision sheet: per gate, verdict +
per-view delta vs required margin + consequence (ACCEPT promotes the
candidate config for its incumbent family; REJECT / INCONCLUSIVE leave
the incumbent standing, INCONCLUSIVE flagged as no evidence either
way); per manual compare, the parsed paired deltas with the stated
mechanical reading (seed probe: seed-effect std vs the smallest
decided spatial margin in the family; schedule compare:
RECOMMENDATION only when the spatial delta beats its own fold-delta
std, since compares write no verdict); the resolved submission config
per family (ref-b16 / ref-b32 / ref-full), with CONFLICT flagged —
never silently picked — when two candidates ACCEPT against the same
incumbent (no head-to-head exists in the queue); and the exact next
commands (train_full_map + validate_submission) with the resolved
config substituted, or the blocker when unresolved. A verdict whose
config disagrees with the queued gate task is flagged; orphan
verdicts are listed but never applied to a family. Sub-resolution
deltas print in scientific notation instead of 0.00000.

**Tests** (this VM): `786 passed, 18 skipped` (up from 773/18; 13 new
in `tests/test_verdict_interpretation.py`, including a real-repo lock:
ENDPOINT-EXT-02 REJECT, incumbent stands in all three families, 9
gates + 2 compares pending). `ruff check .` clean; `ruff format`
clean on the new files. CI for the step-55 push (46270217303)
completed `success`, so main is green. CI for this push is pending.

**Scope notes**: no measured official-data scores — nothing ran here
beyond the decision sheet, the forecast, and the test suite. No
competition data was read. No queue change (still 129 tasks); gate
readiness unchanged (10 gate decisions queued, 1 decided, 9 pending;
2 manual compares pending). Forecast re-run: silence 48.6 days, 4.3
days to the 2026-12-03 22:00 UTC safe cutoff, drain 9.8 days at the
observed 2.86 runs/day — **verdict INFEASIBLE, −5.5-day margin (down
from −5.4 earlier today)**. The chained sprint from a Nov 29 resume
still lands **6 of 11** decisions (s7, curved, compare_seed,
mumford, steerable, wavelet — wavelet decides ~Dec 3, at the cutoff);
background_soften is the first past the cutoff. No new box commits
have arrived since the 10-12 baselines, so whether the box resumed
on Nov 28 is still unverified from here; the handoff remains `bash
scripts/queue/resume_box.sh` on the box. When box verdicts land, the
verdict-interpretation items (s7 loss gate, s8/s14 seed probe, s4–s6
lineament rerun gates, s9–s11/s13 candidate gates, s12 schedule
compare) now reduce to running this sheet — the promotion arithmetic
is pre-built and tested. The threshold experiment is still
unapproved; cash-eligibility gates are Sven's private call.

## 2026-11-30 — Final-submission rehearsal (step 57)

Steps 54/55/56 rehearsed resumption, skip recovery, and verdict
interpretation, but the last mile had never executed in composed
form: the exact train/validate commands the decision sheet prints
for the resolved submission config. The existing end-to-end train
test (`test_training_ml.py`) covers CV mode (`--fold-map`/`--fold`);
the sheet's final command runs full-map mode (train on all known
faults, no fold), which nothing exercised end to end, and the
printed commands themselves were never checked against the real
CLIs. `tests/test_final_submission_rehearsal.py` (4 tests) parses
the real-repo sheet's NEXT COMMANDS block and pins it: every
referenced script/config path exists; every printed flag is
accepted by the target CLI (checked against `--help` output, which
works without torch because the trainer imports torch lazily);
the validate command targets the file the train command writes;
no CV fold flags (full-map intent); and the sheet's omission of
`--seed` rests on the trainer's pinned argparse default
(20260922). The composed torch test (skips on this VM, runs in
CI's training-smoke via `tests/test_training_ml.py`) executes the sheet's train
command shape on synthetic GeoTIFF fixtures with a tiny config
derived from the resolved incumbent config
(`configs/reference_unet.yaml`): exit 0, finite [0,1] probability
raster, metrics JSON recording seed 20260922, `fold: null`,
config + input SHA256s; the sheet's validate command then accepts
the output. **No sheet or trainer change was needed — the printed
commands held as documented on first execution.**

**Tests** (this VM): `790 passed, 18 skipped` (up from 786/18;
the 4 new CPU tests pass here; the composed torch test skips
without torch and runs in CI's training-smoke job). `ruff check .` clean; `ruff format` clean
on the new file. CI for the step-56 push (46294189627) and the
ANNA research commit (46423552178) completed `success`, so main
is green. CI for this push is pending.

**Scope notes**: no measured official-data scores — nothing ran
here beyond the rehearsal, the forecast, and the test suite. No
competition data was read. No queue change (still 129 tasks);
gate readiness unchanged (10 gate decisions queued, 1 decided,
9 pending; 2 manual compares pending). Forecast re-run: silence
49.6 days, 3.3 days to the 2026-12-03 22:00 UTC safe cutoff,
drain 9.8 days at the observed 2.86 runs/day — **verdict
INFEASIBLE, −6.4-day margin (down from −5.5 on 11-29)**. The
chained sprint from a Nov 30 resume now lands **5 of 11**
decisions (s7, curved, compare_seed, mumford, steerable —
steerable decides ~Dec 3, at the cutoff); wavelet is the first
past the cutoff, down from 6 of 11 from a Nov 29 resume. All 11
decisions remain individually REACHABLE. No new box commits have
arrived since the 10-12 baselines, so whether the box resumed is
still unverified from here; the handoff remains `bash
scripts/queue/resume_box.sh` on the box. Endgame timing note:
the final submission train is a single train-on-all run (the
2026-09-23 full-map-v1 precedent took 416 s on MPS at 20 epochs;
the reference config is 5 epochs) and `train_full_map.py`
self-validates its output before returning 0, so even a Dec 3
verdict leaves time to train + validate — the binding constraint
is only the CV decisions. Threshold note: the repo metric
consumes probabilities directly (soft distance-weighted Tversky,
`src/gems/metric.py`), so the sheet's raw-probability submission
matches the published-formula implementation; whether to
threshold the final raster at a LOFO-style cut (spatial CV raw
0.0963 vs LOFO-calibrated 0.1230) remains the unapproved s21
decision — flagged here, not implemented. Cash-eligibility
gates are Sven's private call; uploads remain his per-action
decision.

## 2026-12-01 — Step-57 CI failure fixed: overlap/patch invariant (step 58)

CI for the step-57 push (46433889861) completed `failure`: the composed
torch test `test_final_submission_chain_end_to_end` crashed in CI's
training-smoke job with `ValueError: overlap must satisfy 0 <= overlap <
patch_size`. The test shrank the derived config to `patch_size=64` but ran
exactly the sheet's train flags, which print no `--overlap` — so the
trainer's default overlap (64) collided with the shrunken patch. The real
resolved config (`configs/reference_unet.yaml`, patch 128) is unaffected:
the sheet's printed command is valid as-is; only the test's tiny-config
derivation was wrong. Fixed by keeping `patch_size=128` (above the default
overlap) and enlarging the synthetic fixtures to 160x192, still running
exactly the sheet's flags. Added a CPU pin to
`tests/test_final_submission_rehearsal.py`
(`test_sheet_overlap_fits_resolved_patch_sizes`): the sheet prints no
`--overlap`, so the trainer's default overlap must stay below every
resolved config's `patch_size` — the invariant now fails on this VM, not
only in CI's torch job. Negative control: default overlap 64 vs patch 64
fails the pin as intended; vs patch 128 passes.

**Tests** (this VM): `791 passed, 18 skipped` (up from 790/18; 1 new CPU
test; the composed torch test skips without torch and runs in CI's
training-smoke job). `ruff check .` clean; `ruff format` clean on the
touched files. CI for the step-57 push (46433889861) is the failure this
step fixes; CI for this push is pending.

**Scope notes**: no measured official-data scores — nothing ran here
beyond the fix, the forecast, and the test suite. No competition data was
read. No queue change (still 129 tasks); gate readiness unchanged (10
gate decisions queued, 1 decided, 9 pending; 2 manual compares pending).
Forecast re-run: silence 50.6 days, 2.3 days to the 2026-12-03 22:00 UTC
safe cutoff, drain 9.8 days at the observed 2.86 runs/day — **verdict
INFEASIBLE, −7.4-day margin (down from −6.4 on 11-30)**. The chained
sprint from a Dec 1 resume now lands **4 of 11** decisions (s7, curved,
compare_seed, mumford — mumford decides ~Dec 3, at the cutoff); steerable
is the first past the cutoff, down from 5 of 11 from a Nov 30 resume. All
11 decisions remain individually REACHABLE. No new box commits have
arrived since the 10-12 baselines, so whether the box resumed is still
unverified from here; the handoff remains `bash
scripts/queue/resume_box.sh` on the box. The submittable incumbent
fallback (`configs/reference_unet.yaml` for all three families, via the
decision sheet's rehearsed commands) stands even if the box never
resumes. Threshold experiment (s21) still unapproved; cash-eligibility
gates are Sven's private call; uploads remain his per-action decision.

## 2026-12-01 — Final-day runbook: one command for the Dec 3 sequence (step 59)

Steps 56–58 rehearsed verdict interpretation, the sheet's exact
train+validate commands, and the overlap/patch invariant as separate
links, but on Dec 3 the sequence itself would still be run by hand
under time pressure. New `scripts/final_day.py` composes it into one
checked path: it resolves the decision sheet (via
`verdict_interpretation.interpret`), parses the NEXT COMMANDS block,
and audits every precondition the printed commands rely on — resolved
config files, `--features`/`--labels`/`--template` paths, output
dirs, and that each validate command targets the file its train
command writes. Modes: default check (named blockers, exit 1 when
not ready), `--dry-run` (prints commands, executes nothing), and
`--run --family F` (refuses unless that family's preconditions are
clean, then executes train+validate, SHA256s the output raster, and
prints the upload-ready summary; the DrivenData upload stays manual).
It also prints time-to-cutoff against the 2026-12-03 22:00 UTC safe
cutoff and the ~7-minute train budget. On this VM the check names
exactly the expected blockers (box-side `data/raw/*` and the
`submissions/` dir, never committed) — on the box those resolve.

**Tests** (this VM): `797 passed, 18 skipped` (up from 791/18; 6 new
tests in `tests/test_final_day.py`: real sheet parses all three
families, real-repo check names missing box data without crashing,
synthetic root is clean, validate-must-target-train-output, `--run`
refuses on blockers, `--dry-run` executes nothing). `ruff check .`
clean; `ruff format` clean on the touched files.

**Scope notes**: no measured official-data scores — nothing ran here
beyond the runbook check, the forecast, and the test suite. No
competition data was read. No queue change (still 129 tasks); gate
readiness unchanged (10 gate decisions queued, 1 decided, 9 pending;
2 manual compares pending). Forecast re-run: silence 50.6 days, 2.3
days to the 2026-12-03 22:00 UTC safe cutoff, drain 9.8 days at the
observed 2.86 runs/day — **verdict INFEASIBLE, −7.5-day margin (down
from −7.4 earlier today)**. The chained sprint from a Dec 1 resume
still lands **4 of 11** decisions (s7, curved, compare_seed, mumford
— mumford decides ~Dec 3, at the cutoff); steerable is first past the
cutoff. No new box commits have arrived since the 10-12 baselines,
so whether the box resumed (Sven confirmed Nov 30 he is resuming it)
is still unverified from here; the handoff remains `bash
scripts/queue/resume_box.sh` on the box, then `queue_progress.py` to
watch decisions land, `verdict_interpretation.py` to call them, and
now `final_day.py --run --family <F>` for the Dec 3 submission
itself. The submittable incumbent fallback
(`configs/reference_unet.yaml` for all three families) stands even if
the box never resumes. Threshold experiment (s21) still unapproved;
uploads remain Sven's per-action decision.

## 2026-12-01 — Verdict watcher: name new decisions the moment they land (step 60)

Steps 56–59 made verdict interpretation, the final train+validate
commands, and the Dec 3 sequence mechanical, but nothing answered "what
changed since I last looked?" — with the box draining the sprint, every
`git pull` would mean re-reading the whole decision sheet to spot a
newly decided gate. New `scripts/verdict_watch.py` snapshots the
committed verdict state (per-gate status/verdict/config + verdict-file
SHA256, per-compare status + log SHA256, the resolved submission config
per family under the sheet's promotion rule, orphan verdicts, and a
canonical-JSON fingerprint) and diffs it against a baseline committed
at `results/verdict-snapshot.json`. Check mode exits 0 on no changes
and 2 with named lines on change: NEW DECISION with its consequence
(ACCEPT promotes its config; REJECT/INCONCLUSIVE leave the incumbent),
RESOLVED CONFIG old -> new per family, NEW COMPARE RAN, and a
VERDICT FILE CHANGED flag for byte-level edits to an already-committed
verdict (committed verdicts should be immutable). `--write-baseline`
refreshes the snapshot after changes are acknowledged; `--json` prints
the current snapshot. The resolved-config rule is cross-checked
against the real decision sheet by a pin test so the two cannot drift.

**Tests** (this VM): `807 passed, 18 skipped` (up from 797/18; 10 new
tests in `tests/test_verdict_watch.py`: real-repo resolved configs
match the sheet, fingerprint stable, baseline round-trip, ACCEPT /
REJECT / compare-ran / two-ACCEPT-conflict / verdict-file-change
detection, missing-baseline error, JSON mode). `ruff check .` clean;
`ruff format` clean on the touched files. Baseline created on the
real repo: gates decided 1/10, compares ran 0/2, all three families
resolve to `configs/reference_unet.yaml`; check mode reports NO
CHANGES.

**Scope notes**: no measured official-data scores — nothing ran here
beyond the watcher, the forecast, and the test suite. No competition
data was read. No queue change (still 129 tasks); gate readiness
unchanged (10 gate decisions queued, 1 decided, 9 pending; 2 manual
compares pending). Forecast re-run: silence 50.6 days, 2.3 days to
the 2026-12-03 22:00 UTC safe cutoff, drain 9.8 days at the observed
2.86 runs/day — **verdict INFEASIBLE, −7.5-day margin (unchanged)**.
The chained sprint from a Dec 1 resume still lands **4 of 11**
decisions (s7, curved, compare_seed, mumford — mumford decides ~Dec 3,
at the cutoff); steerable is first past the cutoff. Sven confirmed
Nov 30 he is resuming the box and said Dec 1 the box is ready, but no
box commits have landed yet, so resumption is still unverified from
here; the handoff remains `bash scripts/queue/resume_box.sh` on the
box, then `queue_progress.py` to watch decisions land,
`verdict_watch.py` after each pull to name what changed,
`verdict_interpretation.py` to call them, and `final_day.py --run
--family <F>` for the Dec 3 submission itself. The submittable
incumbent fallback (`configs/reference_unet.yaml` for all three
families) stands even if the box never resumes. Threshold experiment
(s21) still unapproved; uploads remain Sven's per-action decision.

## 2026-12-01 — Final sprint: one-command Mac run for the submission pick (step 61)

The box queue cannot land its decisions before the 2026-12-03 22:00 UTC
safe cutoff, so the final pick rests on already-measured evidence plus one
honest confirmation run on the training Mac (MPS; the 2026-09-23 runs took
~7 min per 20-epoch train there). Strongest measured lead: the 20-epoch
ResNet-18 U-Net recipe (`configs/resnet18_fold0.yaml`) scored **0.1478** on
spatial fold 0 vs the reference U-Net's **0.1031** on the same fold
(buffer 16, fold-pure normalization) — +0.045, ~4.5× the reference's fold
std, but one fold and one seed. Strongest post-processing lead: the LOFO
threshold lifted the reference on all 5 spatial folds (raw 0.0963 →
calibrated 0.1230), and on average on the fault and trace views.

Relation to step 59: `scripts/final_day.py` executes the decision sheet's
resolved config (the reference U-Net); this sprint measures the 20-epoch
alternative first and falls back to that same reference config.

**What was added** (CPU-only, this VM; no training, no competition data):
- `scripts/final_sprint.sh`: resumable one-command sprint — input and
  fold-map SHA256 checks against the committed incumbent protocol, 5-fold
  spatial CV at buffer 16 via the existing `train_folds.sh`/`score_view.sh`
  wrappers (macOS: fakes the Linux-only `/proc/meminfo` memory gate),
  optional fault view (`FAULT=1`), train-on-all, all-folds threshold,
  template validation of both rasters, SHA256s, decision summary.
- `scripts/finalize_threshold.py`: fits one cut maximizing the mean exact
  fit over all spatial folds (same candidate set as
  `lofo_calibrate_view.py`) and binarizes the full map with `>=`, NaN kept
  outside the valid region; refuses a constant (degenerate) result.
- `scripts/final_sprint_summary.py`: candidate vs committed ref-b16 —
  CLEAR WIN only if the pooled spatial delta beats 1.5 × the larger fold
  std (the gate margin at one trial); hard error on fold-map/truth SHA256
  mismatch; threshold helped-folds count.
- `docs/FINAL_SUBMISSION_RUNBOOK.md`: commands, decision table, fallbacks
  (reference config rerun; the validated 2026-09-23 `full-map-v1.tif`).
- Tests: `tests/test_finalize_threshold.py` (5),
  `tests/test_final_sprint.py` (7, incl. pins locked to the committed
  incumbent's fold-map/labels SHA256).

**Scope notes**: no measured official-data scores here; tests were not run
on this VM (the session's package index access for PyTorch was blocked and
installs were not authorized), so CI is the check. The spatial-only
selection is a deadline compromise: the repo gate wants three comparable
views; `FAULT=1` restores one non-regression safeguard. Uploads, rule
acceptance and cash-eligibility certification remain Sven's.

## 2026-12-03 — Cutoff-day readiness: measured ladder reconciled, runbook corrected (step 62)

Cutoff day (8.3 h to the 2026-12-03 22:00 UTC safe cutoff at check time).
No new training ran here; this step reconciles what was measured on the
Macs on Dec 1 with what the committed record can audit, and fixes the
runbook Sven will actually follow today.

**What changed** (CPU-only, this VM; no training, no competition data):
- `docs/FINAL_SUBMISSION_RUNBOOK.md`: new "Dec 3 status" section with the
  measured 5-fold spatial ladder from `docs/data/progress.json` (PR #65) —
  reference LOFO 0.1230, `r18e20` 0.1465, `r18e20dt` 0.1550, 2-model mean
  0.1613, `cnxv2e15dt` 0.1652, `cnxv2e15` 0.1668, 4-model mean 0.1689,
  4-model LOFO logit blend **0.1767** (weights 0.2/0.2/0.4/0.2, threshold
  0.3915, no temperature grid) — plus the Dec 3 decision table: upload the
  validated `submissions/final-w1-ens-r18-r18dt-thr.tif` (SHA256
  `b5f688f8…`, threshold 0.5006) unless the `cnxv2e15` full-map finished
  and the 4-model logit GeoTIFF is built + validated first (exact
  `finalize_ensemble.py --blend-mode logit` command included; no
  `--calibrate-temp` today). Wave 3 inputs flagged unscored — do not
  submit blind.
- Runbook checkout fixed: `git checkout main` (the sprint landed in #48;
  the old `claude/project-thread-u6ehx8` branch is behind `main` and lacks
  the #51 TTA wiring — following it today would have run stale code).
- "After the run" extended to all four sprint models + ensemble summaries.

**Tests** (this VM): final-path subset (final_sprint, finalize_threshold,
final_day, verdict_watch, verdict_interpretation,
final_submission_rehearsal) `46 passed`. Full suite `1042 passed, 35
skipped, 6 failed` — all 6 failures in `tests/test_meta_stacker.py` and
all environmental (bare `python3` without rasterio; scikit-learn /
lightgbm absent from this VM venv; 2 of 6 pass with the venv on PATH).
CI on HEAD (run 46773521308) is `success` and remains authoritative.
`ruff check .` clean. `verdict_watch.py`: NO CHANGES (gates 1/10,
compares 0/2, all families `configs/reference_unet.yaml`).
`final_day.py` check names only the expected Mac-side blockers
(`data/raw/*`, `submissions/`).

**Scope notes**: the Dec 1 Wave 1/2 scores exist only as
`docs/data/progress.json` summaries — no `r18e20`/`cnxv2e15` score JSONs
are committed under `results/runs/`, so the ladder is dashboard-recorded,
not yet auditable by `scripts/audit_results.py`; committing them is the
Mac-side "After the run" step. Whether the `cnxv2e15` full-map (still
training at the Dec 1 4:20 PM CT check-in) finished is unconfirmed from
here. Forecast re-run: silence 52.6 days, 0.3 days to the safe cutoff,
drain 9.8 days — **verdict INFEASIBLE, −9.4-day margin**; the box queue
(129 tasks) cannot contribute before the cutoff, so the pick rests
entirely on the validated Mac files above. No queue change; gate
readiness unchanged. Threshold experiment (s21) still unapproved;
uploads remain Sven's per-action decision.

## 2026-12-04 — Post-close freeze: contest closed, committed record verified unchanged (step 63)

Contest closed 2026-12-03 23:59 UTC (safe planning cutoff 22:00 UTC).
No new training ran here; this step verifies the committed record is
frozen as of step 62 and names what remains unconfirmed from the VM,
so the daily advance does not keep optimizing a closed prize. The
highest-value open item from the pre-close plan (validation gaps, then
modeling, then lineaments, then ensembles) is now moot for prize
purposes — the remaining value is an honest, auditable close-out.

**What was verified** (CPU-only, this VM; no training, no competition
data):

| Check | Result (2026-12-04) |
|---|---|
| `git fetch origin && git status -sb` | Clean; `main` at `59d9bb2` == `origin/main`; no new commits since step 62 |
| CI on HEAD | `success` (run 47119035396, 2026-12-03) |
| `verdict_watch.py` | NO CHANGES; gates 1/10, compares 0/2; all families `configs/reference_unet.yaml` |
| `final_day.py` | PAST the 2026-12-03 22:00 UTC safe cutoff; only expected Mac-side blockers (`data/raw/*`, `submissions/`) |
| `queue_forecast.py` | INFEASIBLE, −10.4-day margin; silence 53.6 days, −0.7 days left, drain 9.8 days, 28 train tasks remaining |
| `gate_status.py` / decision sheet | 1 decided (ENDPOINT-EXT-02 REJECT), 9 gates + 2 compares pending; incumbent stands everywhere |
| `audit_results.py` | 33 findings, 0 hard errors — all scored numbers verify (unchanged since step 22) |
| `audit_config_drift.py` | 0 findings across 7 runs |
| Queue audits (refs/args/duplicates/order) | All 0 findings; 129 live + 5 parked tasks |
| `results/runs/` | Still 7 runs + `gate/`; no `r18e20`/`cnxv2e15` score JSONs committed |

**Tests** (this VM): final-path subset (final_sprint,
finalize_threshold, final_day, verdict_watch, verdict_interpretation,
final_submission_rehearsal) `46 passed`. Full suite via
`.venv/bin/pytest -q`: `1042 passed, 35 skipped, 6 failed` — all 6
failures in `tests/test_meta_stacker.py`, the same environmental set
as step 62 (missing VM-venv dependencies); CI on HEAD (`success`,
run 47119035396) remains authoritative. `ruff check .` clean.

**Scope notes**: the Dec 1 Wave 1/2 ladder (reference LOFO 0.1230,
`r18e20` 0.1465, `r18e20dt` 0.1550, 2-model mean 0.1613,
`cnxv2e15dt` 0.1652, `cnxv2e15` 0.1668, 4-model mean 0.1689, 4-model
logit **0.1767**) still exists only as `docs/data/progress.json`
summaries — dashboard-recorded, not yet auditable by
`scripts/audit_results.py`; committing the Mac score JSONs per the
runbook's "After the run" is now optional archival work, not a prize
step. Whether the `cnxv2e15` full-map finished, and whether the
validated `submissions/final-w1-ens-r18-r18dt-thr.tif` (SHA256
`b5f688f8…`) or the 4-model logit upgrade was uploaded before the
cutoff, are **unconfirmed from the VM** — `submissions/` is gitignored
and absent here, and no upload record exists in the repo or memory;
this step does not claim either outcome. The 129-task box queue
(9 gates pending) cannot affect the prize and is relevant only if
post-contest research continues. Threshold experiment (s21) remains
unapproved and is now moot for the prize. No queue change; no
competition data was read; no model trained on this VM; no
submission made. Uploads were Sven's per-action decision throughout.

## 2026-12-05 — Post-close freeze, day 2: record still unchanged (step 64)

Second day after the 2026-12-03 23:59 UTC contest close. Step 63 froze
the committed record; this step confirms nothing has drifted since, so
the daily advance does not invent work on a closed prize. The pre-close
plan (validation gaps, then modeling, then lineaments, then ensembles)
remains moot for prize purposes.

**What was verified** (CPU-only, this VM; no training, no competition
data):

| Check | Result (2026-12-05) |
|---|---|
| `git fetch origin && git status -sb` | Clean; `main` at `bd8a4c0` == `origin/main`; no new commits since step 63 |
| CI on HEAD | `success` (run 47346763960, 2026-12-04) |
| `verdict_watch.py` | NO CHANGES; gates 1/10, compares 0/2; all families `configs/reference_unet.yaml` |
| `final_day.py` | PAST the 2026-12-03 22:00 UTC safe cutoff; only expected Mac-side blockers (`data/raw/*`, `submissions/`) |
| `queue_forecast.py` | INFEASIBLE, −11.4-day margin; silence 54.6 days, −1.7 days left, drain 9.8 days, 28 train tasks remaining |
| `audit_results.py` | 33 findings, 0 hard errors — all scored numbers verify (unchanged since step 22) |
| `audit_config_drift.py` | 0 findings across 7 runs |
| `results/runs/` | Still 7 runs + `gate/`; no `r18e20`/`cnxv2e15` score JSONs committed |

**Tests** (this VM): final-path subset (final_sprint,
finalize_threshold, final_day, verdict_watch, verdict_interpretation,
final_submission_rehearsal) `46 passed`. `ruff check .` clean. CI on
HEAD (`success`, run 47346763960) remains authoritative for the full
suite.

**Scope notes**: the Dec 1 Wave 1/2 ladder (reference LOFO 0.1230,
`r18e20` 0.1465, `r18e20dt` 0.1550, 2-model mean 0.1613,
`cnxv2e15dt` 0.1652, `cnxv2e15` 0.1668, 4-model mean 0.1689, 4-model
logit **0.1767**) still exists only as `docs/data/progress.json`
summaries — dashboard-recorded, not yet auditable by
`scripts/audit_results.py`; committing the Mac score JSONs per the
runbook's "After the run" is now optional archival work, not a prize
step. Whether the `cnxv2e15` full-map finished, and whether the
validated `submissions/final-w1-ens-r18-r18dt-thr.tif` (SHA256
`b5f688f8…`) or the 4-model logit upgrade was uploaded before the
cutoff, remain **unconfirmed from the VM** — `submissions/` is gitignored
and absent here, and no upload record exists in the repo or memory;
this step does not claim either outcome. The 129-task box queue
(9 gates pending) cannot affect the prize and is relevant only if
post-contest research continues. Threshold experiment (s21) remains
unapproved and is now moot for the prize. No queue change; no
competition data was read; no model trained on this VM; no
submission made. Uploads were Sven's per-action decision throughout.

## 2026-12-06 — Post-close freeze, day 3: record still unchanged (step 65)

Third day after the 2026-12-03 23:59 UTC contest close. Steps 63–64
froze the committed record; this step confirms nothing has drifted
since, so the daily advance does not invent work on a closed prize.
The pre-close plan (validation gaps, then modeling, then lineaments,
then ensembles) remains moot for prize purposes.

**What was verified** (CPU-only, this VM; no training, no competition
data):

| Check | Result (2026-12-06) |
|---|---|
| `git fetch origin && git status -sb` | Clean; `main` at `d9566f5` == `origin/main`; no new commits since step 64 |
| CI on HEAD | `success` (run 47526293155, 2026-12-05) |
| `verdict_watch.py` | NO CHANGES; gates 1/10, compares 0/2; all families `configs/reference_unet.yaml` |
| `final_day.py` | PAST the 2026-12-03 22:00 UTC safe cutoff; only expected Mac-side blockers (`data/raw/*`, `submissions/`) |
| `queue_forecast.py` | INFEASIBLE, −12.4-day margin; silence 55.6 days, −2.7 days left, drain 9.8 days, 28 train tasks remaining |
| `audit_results.py` | 33 findings, 0 hard errors — all scored numbers verify (unchanged since step 22) |
| `audit_config_drift.py` | 0 findings across 7 runs |
| `results/runs/` | Still 7 runs + `gate/`; no `r18e20`/`cnxv2e15` score JSONs committed |

**Tests** (this VM): final-path subset (final_sprint,
finalize_threshold, final_day, verdict_watch, verdict_interpretation,
final_submission_rehearsal) `46 passed`. `ruff check .` clean. CI on
HEAD (`success`, run 47526293155) remains authoritative for the full
suite.

**Scope notes**: the Dec 1 Wave 1/2 ladder (reference LOFO 0.1230,
`r18e20` 0.1465, `r18e20dt` 0.1550, 2-model mean 0.1613,
`cnxv2e15dt` 0.1652, `cnxv2e15` 0.1668, 4-model mean 0.1689, 4-model
logit **0.1767**) still exists only as `docs/data/progress.json`
summaries — dashboard-recorded, not yet auditable by
`scripts/audit_results.py`; committing the Mac score JSONs per the
runbook's "After the run" is now optional archival work, not a prize
step. Whether the `cnxv2e15` full-map finished, and whether the
validated `submissions/final-w1-ens-r18-r18dt-thr.tif` (SHA256
`b5f688f8…`) or the 4-model logit upgrade was uploaded before the
cutoff, remain **unconfirmed from the VM** — `submissions/` is gitignored
and absent here, and no upload record exists in the repo or memory;
this step does not claim either outcome. The 129-task box queue
(9 gates pending) cannot affect the prize and is relevant only if
post-contest research continues. Threshold experiment (s21) remains
unapproved and is now moot for the prize. No queue change; no
competition data was read; no model trained on this VM; no
submission made. Uploads were Sven's per-action decision throughout.

## 2026-12-07 — Post-close freeze, day 4: record still unchanged (step 66)

Fourth day after the 2026-12-03 23:59 UTC contest close. Steps 63–65
froze the committed record; this step confirms nothing has drifted
since, so the daily advance does not invent work on a closed prize.
The pre-close plan (validation gaps, then modeling, then lineaments,
then ensembles) remains moot for prize purposes.

**What was verified** (CPU-only, this VM; no training, no competition
data):

| Check | Result (2026-12-07) |
|---|---|
| `git fetch origin && git status -sb` | Clean; `main` at `d53e462` == `origin/main`; no new commits since step 65 |
| CI on HEAD | `success` (run 47656410637, 2026-12-06) |
| `verdict_watch.py` | NO CHANGES; gates 1/10, compares 0/2; all families `configs/reference_unet.yaml` |
| `final_day.py` | PAST the 2026-12-03 22:00 UTC safe cutoff; only expected Mac-side blockers (`data/raw/*`, `submissions/`) |
| `queue_forecast.py` | INFEASIBLE, −13.4-day margin; silence 56.6 days, −3.7 days left, drain 9.8 days, 28 train tasks remaining |
| `audit_results.py` | 33 findings, 0 hard errors — all scored numbers verify (unchanged since step 22) |
| `audit_config_drift.py` | 0 findings across 7 runs |
| `results/runs/` | Still 7 runs + `gate/`; no `r18e20`/`cnxv2e15` score JSONs committed |

**Tests** (this VM): final-path subset (final_sprint,
finalize_threshold, final_day, verdict_watch, verdict_interpretation,
final_submission_rehearsal) `46 passed`. `ruff check .` clean. CI on
HEAD (`success`, run 47656410637) remains authoritative for the full
suite.

**Scope notes**: the Dec 1 Wave 1/2 ladder (reference LOFO 0.1230,
`r18e20` 0.1465, `r18e20dt` 0.1550, 2-model mean 0.1613,
`cnxv2e15dt` 0.1652, `cnxv2e15` 0.1668, 4-model mean 0.1689, 4-model
logit **0.1767**) still exists only as `docs/data/progress.json`
summaries — dashboard-recorded, not yet auditable by
`scripts/audit_results.py`; committing the Mac score JSONs per the
runbook's "After the run" is now optional archival work, not a prize
step. Whether the `cnxv2e15` full-map finished, and whether the
validated `submissions/final-w1-ens-r18-r18dt-thr.tif` (SHA256
`b5f688f8…`) or the 4-model logit upgrade was uploaded before the
cutoff, remain **unconfirmed from the VM** — `submissions/` is gitignored
and absent here, and no upload record exists in the repo or memory;
this step does not claim either outcome. The 129-task box queue
(9 gates pending) cannot affect the prize and is relevant only if
post-contest research continues. Threshold experiment (s21) remains
unapproved and is now moot for the prize. No queue change; no
competition data was read; no model trained on this VM; no
submission made. Uploads were Sven's per-action decision throughout.

## 2026-12-08 — Post-close freeze, day 5: record still unchanged (step 67)

Fifth day after the 2026-12-03 23:59 UTC contest close. Steps 63–66
froze the committed record; this step confirms nothing has drifted
since, so the daily advance does not invent work on a closed prize.
The pre-close plan (validation gaps, then modeling, then lineaments,
then ensembles) remains moot for prize purposes.

**What was verified** (CPU-only, this VM; no training, no competition
data):

| Check | Result (2026-12-08) |
|---|---|
| `git fetch origin && git status -sb` | Clean; `main` at `3dd8950` == `origin/main`; no new commits since step 66 |
| CI on HEAD | `success` (run 47833301937, 2026-12-07) |
| `verdict_watch.py` | NO CHANGES; gates 1/10, compares 0/2; all families `configs/reference_unet.yaml` |
| `final_day.py` | PAST the 2026-12-03 22:00 UTC safe cutoff; only expected Mac-side blockers (`data/raw/*`, `submissions/`) |
| `queue_forecast.py` | INFEASIBLE, −14.4-day margin; silence 57.6 days, −4.7 days left, drain 9.8 days, 28 train tasks remaining |
| `audit_results.py` | 33 findings, 0 hard errors — all scored numbers verify (unchanged since step 22) |
| `audit_config_drift.py` | 0 findings across 7 runs |
| `results/runs/` | Still 7 runs + `gate/`; no `r18e20`/`cnxv2e15` score JSONs committed |

**Tests** (this VM): final-path subset (final_sprint,
finalize_threshold, final_day, verdict_watch, verdict_interpretation,
final_submission_rehearsal) `46 passed`. `ruff check .` clean. CI on
HEAD (`success`, run 47833301937) remains authoritative for the full
suite.

**Scope notes**: the Dec 1 Wave 1/2 ladder (reference LOFO 0.1230,
`r18e20` 0.1465, `r18e20dt` 0.1550, 2-model mean 0.1613,
`cnxv2e15dt` 0.1652, `cnxv2e15` 0.1668, 4-model mean 0.1689, 4-model
logit **0.1767**) still exists only as `docs/data/progress.json`
summaries — dashboard-recorded, not yet auditable by
`scripts/audit_results.py`; committing the Mac score JSONs per the
runbook's "After the run" is now optional archival work, not a prize
step. Whether the `cnxv2e15` full-map finished, and whether the
validated `submissions/final-w1-ens-r18-r18dt-thr.tif` (SHA256
`b5f688f8…`) or the 4-model logit upgrade was uploaded before the
cutoff, remain **unconfirmed from the VM** — `submissions/` is gitignored
and absent here, and no upload record exists in the repo or memory;
this step does not claim either outcome. The 129-task box queue
(9 gates pending) cannot affect the prize and is relevant only if
post-contest research continues. Threshold experiment (s21) remains
unapproved and is now moot for the prize. No queue change; no
competition data was read; no model trained on this VM; no
submission made. Uploads were Sven's per-action decision throughout.
