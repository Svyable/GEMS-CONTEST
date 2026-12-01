# Mathematical research for Svyable's GEMS entry

Checked 2026-10-07. Goal: win GEMS through reproducible hidden-fault discovery.

## Recent OpenAI release and what transfers

OpenAI's [October 6 release](https://openai.com/index/sharing-ai-progress-in-mathematics/)
links to [openai/math](https://github.com/openai/math), whose README describes 722
manuscripts in 372 families, at different verification stages. Some have Lean
formalizations; unformalized results may have issues. The producing model is
described as unreleased. We have not imported it, reproduced its results, or
checked these proof artifacts ourselves.

Catalogue inspection was pinned to commit
`adc7f1241b42e322a6451854ab7e4b4c146bf78a`; see the
[overview source](https://github.com/openai/math/blob/adc7f1241b42e322a6451854ab7e4b4c146bf78a/overview.tex).
The following are screening decisions based on its theorem summaries, not proof
reviews or established GEMS improvements.

| Family | Catalogue subject | GEMS connection / next evidence needed | Decision |
| --- | --- | --- | --- |
| 366 | Planar Mumford--Shah regularity | Closest theorem-adjacent match to lineament geometry: minimizer discontinuity sets locally form regular arcs, crack tips, or three-way junctions. Test Ambrosio--Tortorelli/Mumford--Shah-derived edge channels, but do not impose theorem-specific angles/topology on geology. | TEST as a derived-feature ablation |
| 365 | Joint metric/connection recovery; contrasting conductivity nonuniqueness | Conductivity is an input layer, but GEMS has raster features, not the theorem's boundary measurement setup. Do not infer unique fault geometry from one layer. Test independent feature-family ablations. | WATCH; assumptions do not match our observations |
| 372 | Uniqueness in smooth isotropic elasticity | Potential conceptual relevance to deformation, but static boundary displacement/traction and smooth Lamé moduli are not supplied GEMS data. Need an actual forward model and matching observations. | WATCH; no executable transfer established |
| 374 | Sharp stability exponent for optimal transport maps | Could inform a future alignment sensitivity experiment, but transport maps between probability measures are not fault probabilities. Need a licensed alignment method and held-out ablation. | WATCH; no direct metric guarantee |
| 212–214 | Percolation/geodesic and critical-cluster results | Candidate traces are spatial networks, but iid or quasi-transitive assumptions do not describe geologic rasters. Do not impose a theoretical critical threshold on model confidence. | DEFER |

Detailed source notes and experiment specifications are in
[`docs/research/OPENAI_MATH_RELEASES_2026-10-07.md`](research/OPENAI_MATH_RELEASES_2026-10-07.md).
The highest-priority new idea from the catalogue is `MS-EDGE-01`: a controlled
Mumford--Shah/Ambrosio--Tortorelli lineament-channel ablation. The transform and a
plain grouped-gradient control are now implemented in `src/gems/lineament.py` and
wired into `scripts/train_full_map.py`; official-data spatial-fold runs remain the
next evidence gate. `REG-SENS-01` is a
secondary one-pixel feature-family misregistration stress test. It is now
implemented as `--registration-sensitivity-json` for base-model spatial CV; the
optimal transport papers motivate the question but do not supply a guarantee for GEMS.

The [unit-distance result](https://openai.com/index/model-disproves-discrete-geometry-conjecture/)
uses algebraic number theory to construct extremal point sets. Its exact unit-distance
problem does not match GEMS's 300 m triangular kernel. No score increase follows
from using that theorem. The [First Proof update](https://openai.com/index/first-proof-submissions/)
also records a proof attempt later judged incorrect. Both support treating AI
reasoning as a proposal that must survive independent checks.

**Adopt now:** derive a concrete optimization from the organizer's published
objective, produce an executable implementation, and compare it against an
independently written oracle. This is our application of verification discipline;
the derivation below is not a theorem copied from the OpenAI release.

## Exact threshold optimization

For threshold `t`, let `b_t(x) = 1[p(x) >= t]`. The finite raster can change binary
state only at a distinct valid prediction value. Include one threshold strictly
above the maximum for the empty-prediction state.

For each truth pixel `g`, its contribution is the largest triangular weight among
active neighbors: `m_g(t) = max_{x: p(x)>=t} k(d(x,g))`, with zero for an empty set.
Activating predictions in descending probability order therefore creates only
nonnegative increments to `m_g`. Tied probabilities activate together.

The false-positive contribution of each activated pixel is fixed:
`1 - max_g k(d(x,g))`. Sum these FP events and the TP increments cumulatively,
then calculate `FN = number_of_truth_pixels - TP` and the published DTI ratio.
This enumerates every achievable binary threshold state exactly (up to floating
point arithmetic), without rescoring the whole raster at every threshold.

Implementation: `src/gems/calibration.py`. Cost is sorting valid probabilities and
local truth-neighbor events; memory is `O(N + K*G)` for valid pixels `N`, truth
pixels `G`, and positive-kernel offsets `K`. At the official radius, `K=25`.
It still allocates arrays proportional to the full valid raster and is not a
streaming implementation. Test realistic memory usage on the training host.

Tests compare **every** threshold against a coordinate-distance oracle and the
existing NumPy metric for multiple radii, seeded rasters, masks, edges and ties.
CLI tests check geometry, binary masks, nodata and calibration/evaluation overlap.
These are executable numerical checks, not a Lean formalization.

Binary thresholds are candidates, not a mandate to discard confidence. The binary
family need not beat the unchanged soft raster, and its best fit score is biased
by selection. Evaluate both unchanged and thresholded predictions on a separate
held-out region. No real-data score improvement is claimed for this implementation.

## Experiment order

1. Rerun the ResNet-18 control with training-only normalization on all five spatial
   folds. Existing fold-0 scores used older preprocessing and are historical.
2. Produce buffered calibration and evaluation subregions both excluded from
   training/preprocessing. Fit one threshold on calibration, then measure it once
   on evaluation; preserve immutable masks and input hashes. Ordinary OOF folds
   used as mutual calibration/evaluation are not automatically independent: a
   calibration fold's model may have trained on the evaluation fold's labels.
3. Score the newly implemented fault-discovery and trace-completion supervision
   paths. Both pass synthetic CPU U-Net train/infer/score tests; neither has an
   official-data model score. Verify calibration across these tasks before
   promoting it to final-map inference. See `docs/CANDIDATE_PIPELINE.md` for masking
   assumptions and the training/inference distribution-shift limitation.
4. Compare distance-aware training, directional features and external DEM channels
   one at a time under the same validation/provenance contract.

The blocker here is access to official rasters and held-out predictions on the
training host, not absence of another speculative architecture. This change runs
without paid model calls or paid compute and does not upload a submission.

## Verification status: the generate-and-verify method (2026-10-07)

The highest-priority transfer from the catalogue was not a theorem but the
*method* behind the results: massive generate-and-verify search with a strict
verifier and a significance filter (see `docs/OPENAI_MATH_LEADS.md` #1). Status:
**IMPLEMENTED**. `src/gems/verification.py` + `scripts/verify_candidate.py`
realize it for GEMS: generator = agent-proposed candidates; verifier =
`scripts/score_cv.py` on all three CV views with the published metric;
selection filter (updated 2026-10-10) = mandatory stitched pooled spatial gain
above the heuristic max fold-std × (1 + 0.5·log2(1 + n_trials)), plus all three
comparable non-regression safeguards; honest failure log =
`docs/candidate-trials.jsonl` (every verdict recorded, not only ACCEPTs).
The blunt caveat from the scan still holds: our CV is a noisy proxy for the
hidden label distribution, not a Lean proof, so the escalation schedule is a
documented judgment call, not a guarantee. The next evidence gate is an actual
candidate comparison — e.g. MS-EDGE-01 vs the resnet18 control — once official
fold scores are measured on Sven's Mac.


## Metric-aware selection and next experiments (2026-10-10)

**IMPLEMENTED / synthetic verification only:** schema-2 scoring exposes stitched
spatial TP/FP/FN evidence. The canonical verifier now uses that pooled score,
checks aggregate arithmetic/coverage, requires all three safeguards, and preserves
supplied training metadata when checking comparability. Tests demonstrate both
macro/pooled ranking reversal and cross-fold kernel matches. Historical ledger
entries remain historical; re-score their raster artifacts before a new verdict.

**PROPOSED / not measured:** distance-aware differentiable Tversky plus a stable
conventional loss, multiscale wavelet energy entropy, incomplete-label-aware
background weighting, then geometry continuation/topology ablations. The checked
source ledger and marginal-gain derivation are in
[the research note](research/METRIC_AWARE_RESEARCH_2026-10-10.md).

## Window 2 geophysical priors (2026-12-01)

These are classical potential-field and seismicity operators, not OpenAI
catalogue theorems. The GEMS connection is direct: gravity and magnetic bands
are competition inputs, and the published objective credits a trace within
3 pixels (300 m).

| Operator | Source | GEMS connection | Verification |
| --- | --- | --- | --- |
| HGM + Blakely–Simpson score 0..4, prominence, 3 px decay | Blakely & Simpson 1986; Grauch & Cordell 1987 | Horizontal-gradient ridges of Bouguer / RTP grids are candidate contacts. Decay uses the official triangular kernel. | **Unit-tested** on synthetic contacts, peaks, and NaN holes (`src/gems/geophysical_ridges.py`). No official-raster score. |
| FFT `\|k\|` vertical derivative and TDR zero crossing | Miller & Singh 1994 | TDR changes sign across a concealed contact. Computed on the same grids as the HGM. | **Unit-tested** on a Gaussian source (positive core, surrounding sign change). No official-raster score. |
| ComCat KDE, log moment `10**(1.5 M + 9.1)`, structure-tensor coherence | USGS ComCat (public domain); Hanks & Kanamori; Segall / Bürgmann active-tectonics use of seismicity | Epicenter lineaments are a spatial prior for Walker Lane / Central Nevada Seismic Belt corridors. Not labels. | **Unit-tested** offline with local GeoJSON and a fake HTTP client (`src/gems/seismicity_comcat.py`). No official-raster score. |
| 5-fold spatial LOFO pixel stacker | Distance-weighted Tversky, α=0.2, β=0.8, R=3 | Combines OOF logits, neighborhood contrast, and the priors above. Threshold is frozen on the training folds. | **Unit-tested** leak check (held-out labels do not change that fold's probabilities) and synthetic CLI. No official-raster score. |

Do not treat a synthetic Tversky number from these tests as a leaderboard estimate.
