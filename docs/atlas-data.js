/**
 * GEMS Concept Atlas — Data Model
 * Knowledge graph of concepts, connections, and provenance for the Svyable GEMS Prize entry
 */

const atlasData = {
  meta: {
    title: "GEMS Concept Atlas",
    subtitle: "Geothermal Fault Detection · Knowledge Graph & Verification Status",
    lastUpdated: "2026-12-01",
    baseline: 0.1230,
    best: 0.1613,
    repo: "https://github.com/Svyable/GEMS-CONTEST"
  },

  // 7 color-coded concept clusters
  clusters: [
    {
      id: "input-physics",
      name: "Input Physics & Feature Engineering",
      color: "#3b82f6",
      colorDark: "#2563eb",
      description: "Geophysical rasters, derived channels, structure tensors, gradients, ridge/valley response"
    },
    {
      id: "metric-validation",
      name: "Metric & Validation",
      color: "#f59e0b",
      colorDark: "#d97706",
      description: "Distance-Weighted Tversky, exact threshold optimization, spatial & fault-aware CV"
    },
    {
      id: "losses-training",
      name: "Losses & Training",
      color: "#ec4899",
      colorDark: "#db2777",
      description: "BCE, soft Dice/Tversky, focal variants, distance-aware training, metric-driven selection"
    },
    {
      id: "architectures",
      name: "Architectures",
      color: "#8b5cf6",
      colorDark: "#7c3aed",
      description: "ResNet-18 U-Net encoder, SAM2 Hiera, ConvNeXt V2, patch-based training"
    },
    {
      id: "inference-postproc",
      name: "Inference & Post-Processing",
      color: "#14b8a6",
      colorDark: "#0f766e",
      description: "Endpoint extension, ensemble fusion, LOFO calibration, overlap blending"
    },
    {
      id: "moonshots",
      name: "Moonshots & Research",
      color: "#f97316",
      colorDark: "#ea580c",
      description: "Mathematical research integration, Mumford-Shah geometry, wavelet energy entropy"
    },
    {
      id: "rs-diagnostics",
      name: "Remote-Sensing Diagnostics & Structural-Break Priors",
      color: "#10b981",
      colorDark: "#059669",
      description: "Buffer-stratum error audit, map-area bias, local-background residualization, linear-confounder suppression"
    }
  ],

  // Concept nodes with verified status and provenance
  nodes: [
    // Cluster 1: Input Physics & Feature Engineering
    {
      id: "geophysical-bands",
      cluster: "input-physics",
      label: "Geophysical Bands (19ch)",
      status: "Built & Ready",
      metric: null,
      description: "19-band GeoDAWN raster: gravity, magnetics, elevation, conductivity, strain rate, thermal features. EPSG:32611, 100m resolution, 3292×3730px study region.",
      links: ["data/raw/gems-geodawn-numerical-features.tif"]
    },
    {
      id: "structure-tensor",
      cluster: "input-physics",
      label: "Structure Tensor Coherence",
      status: "Built & Ready",
      metric: null,
      description: "Gradient eigenvalue decomposition: coherence (λ₁−λ₂)/(λ₁+λ₂+ε) ∈ [0,1] measures directional structure strength; orientation [-π/2, π/2] identifies lineament direction. High coherence + consistent orientation = fault trace.",
      links: ["src/gems/lineament.py", "configs/resnet18_structure_tensor.yaml"]
    },
    {
      id: "ridge-valley",
      cluster: "input-physics",
      label: "Ridge/Valley Response",
      status: "Built & Ready",
      metric: null,
      description: "Hessian-eigenvalue features: valley = relu(λmax−λmin)·relu(λmax), ridge = relu(λmax−λmin)·relu(−λmin), signed = valley−ridge normalized to [-1,1]. Multi-scale pyramid (Frangi-style) distinguishes fault-parallel troughs from isotropic blobs.",
      links: ["src/gems/lineament.py", "configs/resnet18_ridge_valley.yaml"]
    },
    {
      id: "steerable-filters",
      cluster: "input-physics",
      label: "Steerable Filters",
      status: "Built & Ready",
      metric: null,
      description: "Gabor-style oriented edge detectors at 8 equally-spaced angles (0 to π), Gaussian envelope × sinusoidal carrier. Max magnitude across orientations gives orientation-invariant lineament detection, normalized [0,1].",
      links: ["src/gems/lineament.py", "configs/resnet18_steerable_filter.yaml"]
    },
    {
      id: "log-edges",
      cluster: "input-physics",
      label: "LoG Edge Strength",
      status: "Built & Ready",
      metric: null,
      description: "Laplacian of Gaussian (LoG) second-derivative edge detector isolating sharp geophysical discontinuities (gravity, magnetic, conductivity jumps) from smooth gradients. Motivated by Mumford-Shah regularity.",
      links: ["src/gems/mumford_shah.py", "configs/resnet18_mumford_shah_log.yaml"]
    },
    {
      id: "fold-pure-norm",
      cluster: "input-physics",
      label: "Fold-Pure Normalization",
      status: "Built & Ready",
      metric: null,
      description: "Per-band statistics (mean, std, percentiles) computed only from training regions of each fold, preventing validation leakage. Derived channels inherit fold-pure normalization.",
      links: ["src/gems/lineament.py"]
    },

    // Cluster 2: Metric & Validation
    {
      id: "dwt-metric",
      cluster: "metric-validation",
      label: "Distance-Weighted Tversky",
      status: "Built & Ready",
      metric: null,
      description: "Official GEMS metric: 300m tolerance, α=0.2 (precision weight), β=0.8 (recall weight). Triangular kernel k(d) = max(0, 1−d/r). Unknown faults rewarded heavily; recall-biased.",
      links: ["src/gems/metrics.py", "docs/COMPETITION.md"]
    },
    {
      id: "exact-threshold",
      cluster: "metric-validation",
      label: "Exact Threshold Optimization",
      status: "Built & Ready",
      metric: "0.1465",
      description: "Event-based cumulative algorithm finding global-optimal binary threshold by evaluating every distinct prediction value. No grid search. LOFO-calibrated thresholds: mean 0.1465 spatial CV.",
      links: ["src/gems/calibration.py", "scripts/calibrate_threshold.py"]
    },
    {
      id: "spatial-cv",
      cluster: "metric-validation",
      label: "Spatial Block CV (5-fold)",
      status: "Built & Ready",
      metric: "0.1230",
      description: "256×256px contiguous geographic blocks with 16px buffer to prevent spatial leakage. Baseline raw 0.1230. Disjoint evaluation regions allow global OOF score.",
      links: ["data/processed/cv-spatial-v1.tif", "scripts/build_cv_manifest.py"]
    },
    {
      id: "fault-cv",
      cluster: "metric-validation",
      label: "Fault Component CV (5-fold)",
      status: "Built & Ready",
      metric: "0.0787",
      description: "Complete 8-connected fault traces held out per fold (3,198 components, median 12px). Tests unknown-fault discovery generalization. Overlapping backgrounds prevent global score (macro mean 0.0787).",
      links: ["data/processed/cv-fault-v1.tif", "scripts/build_cv_manifest.py"]
    },
    {
      id: "lofo-calibration",
      cluster: "metric-validation",
      label: "LOFO Threshold Calibration",
      status: "Built & Ready",
      metric: "0.1550",
      description: "Leave-One-Fold-Out calibration: threshold for fold k fitted on other 4 folds, preventing leakage. Best single model LOFO 0.1550 (r18e20dt).",
      links: ["src/gems/calibration.py"]
    },
    {
      id: "verification-gate",
      cluster: "metric-validation",
      label: "Propose-and-Verify Gate",
      status: "Built & Ready",
      metric: null,
      description: "Candidate beats incumbent on pooled spatial score with safeguards vs all 3 CV views. Threshold: max(fold-std) × (1 + 0.5·log₂(1+n_trials)). Honest failure log in candidate-trials.jsonl.",
      links: ["src/gems/verification.py", "scripts/verify_candidate.py", "docs/candidate-trials.jsonl"]
    },

    // Cluster 3: Losses & Training
    {
      id: "bce-dice",
      cluster: "losses-training",
      label: "BCE + Soft Dice/Tversky",
      status: "Built & Ready",
      metric: "0.1230",
      description: "Reference baseline: Binary Cross-Entropy + soft Dice. Reflects sparsity (1.18% fault prevalence) and recall pressure (β=0.8). Baseline spatial CV 0.1230.",
      links: ["src/gems/training.py", "configs/reference_unet.yaml"]
    },
    {
      id: "distance-aware-loss",
      cluster: "losses-training",
      label: "Distance-Aware Training Loss",
      status: "Moonshot",
      metric: null,
      description: "Direct optimization of distance-weighted metric during training via soft-DTI differentiable surrogate. Hypothesis: aligns training objective with evaluation. Requires controlled ablation.",
      links: ["docs/research/METRIC_AWARE_RESEARCH_2026-10-10.md"]
    },
    {
      id: "focal-tversky",
      cluster: "losses-training",
      label: "Focal & Tversky Variants",
      status: "Testable Bet",
      metric: null,
      description: "Focal loss (γ parameter down-weights easy examples) and Tversky variants (α/β asymmetric precision/recall trade-off). Candidates for sparse, recall-biased targets.",
      links: []
    },
    {
      id: "hard-negative-mining",
      cluster: "losses-training",
      label: "Hard Negative Mining",
      status: "Testable Bet",
      metric: null,
      description: "Up-weight false-positive-prone non-fault linear features (rivers, ridgelines, survey seams) during training to suppress confounders.",
      links: []
    },

    // Cluster 4: Architectures
    {
      id: "resnet18-unet",
      cluster: "architectures",
      label: "ResNet-18 U-Net",
      status: "Built & Ready",
      metric: "0.1550",
      description: "Reference encoder: ResNet-18 with U-Net decoder. Best single model r18e20dt LOFO 0.1550. 20 epochs, patch-based training (256×256px windows), MPS/CPU backend.",
      links: ["configs/resnet18_e20.yaml", "scripts/train_reference_oof.py"]
    },
    {
      id: "sam2-hiera",
      cluster: "architectures",
      label: "SAM2 Hiera Encoder",
      status: "Built & Ready",
      metric: "0.1281",
      description: "SAM2 Hiera-small encoder tested on fold 0: holdout score 0.1281 (10 epochs), degraded to 0.0990 (20 epochs, overfitting). ResNet-18 leads this budget.",
      links: ["configs/sam2_hiera_small_fold0.yaml"]
    },
    {
      id: "convnext-v2",
      cluster: "architectures",
      label: "ConvNeXt V2",
      status: "Built & Ready",
      metric: "0.1211",
      description: "ConvNeXt V2-tiny encoder tested on fold 0: holdout score 0.1211 (10 epochs). Underperforms ResNet-18 on this task.",
      links: ["configs/convnextv2_tiny_fold0.yaml"]
    },
    {
      id: "patch-training",
      cluster: "architectures",
      label: "Patch-Based Training",
      status: "Built & Ready",
      metric: null,
      description: "256×256px windows sampled from training regions with configurable fault/background balance. Memory-efficient for large rasters. Lazy window construction avoids OOM (peak RAM ~3.6GB).",
      links: ["scripts/train_reference_oof.py"]
    },

    // Cluster 5: Inference & Post-Processing
    {
      id: "endpoint-extension",
      cluster: "inference-postproc",
      label: "Endpoint Extension",
      status: "Built & Ready",
      metric: null,
      description: "Skeletonize predictions, find endpoints, estimate orientation via structure tensor, extend along direction with exponential decay (300m default). Targets \"newly mapped continuations\" class. Optional edge-strength gating.",
      links: ["src/gems/endpoint_extension.py", "scripts/extend_endpoints.py", "configs/resnet18_with_endpoint_extension.yaml"]
    },
    {
      id: "ensemble-fusion",
      cluster: "inference-postproc",
      label: "Ensemble Fusion",
      status: "Built & Ready",
      metric: "0.1613",
      description: "Three strategies: arithmetic mean, LOFO metric-fit weighted mean, rank-average. Best ensemble (r18e20 + r18e20dt mean) achieves 0.1613 spatial LOFO CV, beating both single models on all 5 folds.",
      links: ["src/gems/ensemble.py", "scripts/build_ensemble.py", "configs/ensemble_example.json"]
    },
    {
      id: "overlap-blending",
      cluster: "inference-postproc",
      label: "Overlap Blending",
      status: "Built & Ready",
      metric: null,
      description: "Full-raster patch inference with overlap and weighted blending to avoid tile-boundary artifacts. Produces continuous probability maps for calibration.",
      links: ["scripts/train_reference_oof.py"]
    },
    {
      id: "lofo-weight-fitting",
      cluster: "inference-postproc",
      label: "LOFO Weight Fitting",
      status: "Built & Ready",
      metric: "0.1613",
      description: "Ensemble weights for fold k fitted on other 4 folds, preventing leakage. Grid search over equal weights, best-single, and 0.1-step combinations. Achieves 0.1613 pooled LOFO.",
      links: ["src/gems/ensemble.py"]
    },

    // Cluster 6: Moonshots & Research
    {
      id: "mumford-shah-geometry",
      cluster: "moonshots",
      label: "Mumford-Shah Geometry",
      status: "Research Foundation",
      metric: null,
      description: "OpenAI Family 366: Fault networks are piecewise-smooth arcs with bounded curvature, locally forming regular arcs, crack tips, or three-way junctions. Motivates LoG edge features and endpoint extension.",
      links: ["docs/MATH_RESEARCH.md", "docs/research/OPENAI_MATH_RELEASES_2026-10-07.md"]
    },
    {
      id: "wavelet-energy-entropy",
      cluster: "moonshots",
      label: "Wavelet Energy Entropy",
      status: "Moonshot",
      metric: null,
      description: "Potential-field anomaly localization via wavelet decomposition energy entropy on gravity/magnetics. Hypothesis: faults create multi-scale singularities. Requires physical validation.",
      links: ["docs/research/METRIC_AWARE_RESEARCH_2026-10-10.md"]
    },
    {
      id: "geodesic-continuation",
      cluster: "moonshots",
      label: "Geodesic Continuation",
      status: "Moonshot",
      metric: null,
      description: "Extend fault predictions along geodesic paths constrained by feature evidence (gradient direction, local coherence). Controlled experiment needed to separate from simpler linear extension.",
      links: ["docs/research/METRIC_AWARE_RESEARCH_2026-10-10.md"]
    },
    {
      id: "incomplete-label-penalty",
      cluster: "moonshots",
      label: "Background Penalty (Incomplete Labels)",
      status: "Moonshot",
      metric: null,
      description: "Small penalty on background predictions to hedge against incomplete training labels. Unknown faults may exist in nominal-background regions. Requires careful tuning to avoid false suppression.",
      links: ["docs/research/METRIC_AWARE_RESEARCH_2026-10-10.md"]
    },

    // Cluster 7: Remote-Sensing Diagnostics & Structural-Break Priors
    {
      id: "buffer-stratum-audit",
      cluster: "rs-diagnostics",
      label: "Buffer-Stratum Error Audit",
      status: "Built & Ready",
      metric: null,
      description: "Stratifies OOF predictions into Core (d=0), Inner Buffer (0<d≤16px), Outer Buffer (16<d≤32px), Far Background (d>32px) using Euclidean distance transform. Verifies whether score gains come from real fault cores or buffer halo.",
      links: ["scripts/audit_oof_errors.py", "src/gems/error_audit.py"]
    },
    {
      id: "map-area-bias",
      cluster: "rs-diagnostics",
      label: "Map-Area Bias & Fold Prevalence",
      status: "Built & Ready",
      metric: null,
      description: "Tracks predicted-to-true fault area ratio (pred_pixels / gt_pixels) and relative area bias ((pred−gt)/gt) fold-by-fold. Ensures LOFO thresholding doesn't silently over- or under-paint fault density on unseen test region.",
      links: ["scripts/audit_oof_errors.py", "src/gems/error_audit.py"]
    },
    {
      id: "local-background-residualization",
      cluster: "rs-diagnostics",
      label: "Local-Background Residualization (Spatial CODED)",
      status: "Moonshot",
      metric: null,
      description: "Spatial analog of CODED's harmonic stable-state baseline: subtract multi-scale local Gaussian/plane baselines from gravity, magnetics, elevation, thermal layers to isolate structural breaks rather than raw absolute levels. Inspired by Bullock's continuous degradation detection.",
      links: []
    },
    {
      id: "linear-confounder-suppression",
      cluster: "rs-diagnostics",
      label: "Linear-Confounder Suppression",
      status: "Moonshot",
      metric: null,
      description: "Diagnose and suppress non-fault linear lookalikes (rivers, ridgelines, survey seams) via multi-channel geophysical agreement and hard-negative weighting. Directly inspired by river-edge false positives in remote-sensing disturbance maps.",
      links: []
    },
    {
      id: "subpixel-unmixing",
      cluster: "rs-diagnostics",
      label: "Sub-Pixel Geophysical Unmixing",
      status: "Moonshot",
      metric: null,
      description: "Decompose multi-band geophysical rasters into physical anomaly/contrast endmembers before segmentation, analogous to Spectral Mixture Analysis + NDFI in CODED. Could isolate fault-specific geophysical signatures from background variations.",
      links: []
    },
    {
      id: "producer-user-curves",
      cluster: "rs-diagnostics",
      label: "Producer's vs. User's Accuracy Curves",
      status: "Built & Ready",
      metric: null,
      description: "Plot omission (Producer's accuracy / recall) vs. commission (User's accuracy / precision) across thresholds and strata alongside Distance-Weighted Tversky. Standard BU/Olofsson stratified accuracy assessment methodology adapted for geophysical fault detection.",
      links: ["src/gems/error_audit.py"]
    }
  ],

  // Edges connecting concepts (source -> target with relationship type)
  edges: [
    // Input Physics connections
    { source: "geophysical-bands", target: "structure-tensor", type: "derives" },
    { source: "geophysical-bands", target: "ridge-valley", type: "derives" },
    { source: "geophysical-bands", target: "steerable-filters", type: "derives" },
    { source: "geophysical-bands", target: "log-edges", type: "derives" },
    { source: "fold-pure-norm", target: "structure-tensor", type: "normalizes" },
    { source: "fold-pure-norm", target: "ridge-valley", type: "normalizes" },
    { source: "fold-pure-norm", target: "steerable-filters", type: "normalizes" },
    { source: "fold-pure-norm", target: "log-edges", type: "normalizes" },
    { source: "mumford-shah-geometry", target: "log-edges", type: "motivates" },

    // Architecture connections
    { source: "geophysical-bands", target: "resnet18-unet", type: "feeds" },
    { source: "structure-tensor", target: "resnet18-unet", type: "feeds" },
    { source: "ridge-valley", target: "resnet18-unet", type: "feeds" },
    { source: "steerable-filters", target: "resnet18-unet", type: "feeds" },
    { source: "log-edges", target: "resnet18-unet", type: "feeds" },
    { source: "patch-training", target: "resnet18-unet", type: "trains" },
    { source: "patch-training", target: "sam2-hiera", type: "trains" },
    { source: "patch-training", target: "convnext-v2", type: "trains" },

    // Training connections
    { source: "bce-dice", target: "resnet18-unet", type: "optimizes" },
    { source: "bce-dice", target: "sam2-hiera", type: "optimizes" },
    { source: "bce-dice", target: "convnext-v2", type: "optimizes" },
    { source: "dwt-metric", target: "bce-dice", type: "guides" },
    { source: "dwt-metric", target: "distance-aware-loss", type: "guides" },

    // Validation connections
    { source: "spatial-cv", target: "verification-gate", type: "validates" },
    { source: "fault-cv", target: "verification-gate", type: "validates" },
    { source: "dwt-metric", target: "spatial-cv", type: "scores" },
    { source: "dwt-metric", target: "fault-cv", type: "scores" },
    { source: "exact-threshold", target: "lofo-calibration", type: "enables" },

    // Inference & Post-Processing connections
    { source: "resnet18-unet", target: "overlap-blending", type: "produces" },
    { source: "overlap-blending", target: "endpoint-extension", type: "feeds" },
    { source: "overlap-blending", target: "ensemble-fusion", type: "feeds" },
    { source: "lofo-calibration", target: "ensemble-fusion", type: "calibrates" },
    { source: "lofo-weight-fitting", target: "ensemble-fusion", type: "weights" },
    { source: "exact-threshold", target: "lofo-weight-fitting", type: "enables" },
    { source: "mumford-shah-geometry", target: "endpoint-extension", type: "motivates" },
    { source: "structure-tensor", target: "endpoint-extension", type: "orients" },

    // Moonshots connections
    { source: "geophysical-bands", target: "wavelet-energy-entropy", type: "analyzes" },
    { source: "overlap-blending", target: "geodesic-continuation", type: "feeds" },

    // Remote-Sensing Diagnostics connections (Cluster 7)
    { source: "overlap-blending", target: "buffer-stratum-audit", type: "feeds" },
    { source: "spatial-cv", target: "buffer-stratum-audit", type: "validates" },
    { source: "fault-cv", target: "buffer-stratum-audit", type: "validates" },
    { source: "dwt-metric", target: "buffer-stratum-audit", type: "compares" },
    { source: "buffer-stratum-audit", target: "producer-user-curves", type: "generates" },
    { source: "lofo-calibration", target: "map-area-bias", type: "monitors" },
    { source: "exact-threshold", target: "map-area-bias", type: "monitors" },
    { source: "geophysical-bands", target: "local-background-residualization", type: "feeds" },
    { source: "local-background-residualization", target: "structure-tensor", type: "feeds" },
    { source: "local-background-residualization", target: "log-edges", type: "feeds" },
    { source: "hard-negative-mining", target: "linear-confounder-suppression", type: "implements" },
    { source: "geophysical-bands", target: "subpixel-unmixing", type: "decomposes" },
    { source: "subpixel-unmixing", target: "resnet18-unet", type: "feeds" },
    { source: "verification-gate", target: "buffer-stratum-audit", type: "uses" },
    { source: "verification-gate", target: "map-area-bias", type: "uses" }
  ],

  // Glossary for detailed explanations (shown in Inspector Panel and modal)
  glossary: {
    "geophysical-bands": {
      term: "Geophysical Bands (19ch)",
      definition: "19-channel GeoDAWN numerical feature raster provided by the competition organizers. Includes gravity anomalies, magnetic intensity, elevation, electrical conductivity, strain rate, and thermal features. EPSG:32611 (UTM Zone 11N), 100m spatial resolution, 3292×3730 pixel study area covering the GeoDAWN region in Nevada.",
      methodology: "Official competition data downloaded 2026-09-23. Fingerprinted via SHA256 manifest (data/manifests/official.json). Used as-is plus derived channels. Each band captures different geophysical properties sensitive to subsurface fault structures.",
      verification: "Data integrity verified via scripts/verify_inputs.py and scripts/fingerprint_data.py. Manifest committed (not raw data). Valid pixel count: 5,164,312. Fault prevalence: 1.18% (60,894 pixels)."
    },
    "structure-tensor": {
      term: "Structure Tensor Coherence",
      definition: "2D structure tensor eigenvalue decomposition measuring local directional structure strength. Coherence = (λ₁−λ₂)/(λ₁+λ₂+ε) ∈ [0,1] quantifies how strongly the local gradient field is oriented in a single direction. Orientation = arctan(v₁_y / v₁_x) ∈ [-π/2, π/2] gives the dominant direction.",
      methodology: "Gaussian pre-smoothing (sigma_pixels) then gradient-product smoothing (structure_tensor_window, default 3.0). High coherence + consistent orientation = linear feature (fault candidate). Motivated by OpenAI Family 083 (Hilbert/Lipschitz stability): filter lengths should stay below orientation-change scale.",
      verification: "Implemented in src/gems/lineament.py with 7 unit tests: constant-field zero coherence, strong-gradient high coherence, H/V orientation detection, invalid-pixel masking, multi-channel aggregation. Config: configs/resnet18_structure_tensor.yaml. Fold-pure normalization prevents leakage."
    },
    "ridge-valley": {
      term: "Ridge/Valley Response",
      definition: "Hessian-based second-derivative features distinguishing ridges (positive curvature along principal axis) from valleys (negative curvature). valley = relu(λmax−λmin)·relu(λmax), ridge = relu(λmax−λmin)·relu(−λmin), signed = valley−ridge. Normalized to [-1,1] by fold-pure 99th percentile.",
      methodology: "Multi-scale pyramid (ridge_valley_scales, e.g. [1.0, 2.0, 4.0]): valley and ridge terms maxed independently across scales (Frangi-style). structure_tensor_window smooths Hessian components. Fault-parallel troughs/crests are geologically meaningful; this separates them from step edges (gradient) and isotropic blobs.",
      verification: "Implemented in src/gems/lineament.py with 9 unit tests: synthetic Gaussian trough (valley-positive), synthetic crest (ridge-negative), constant field (zero), metadata sigmas, invalid-pixel isolation, scale validation. Config: configs/resnet18_ridge_valley.yaml."
    },
    "steerable-filters": {
      term: "Steerable Filters",
      definition: "Gabor-style oriented edge detectors at multiple angles (default 8 orientations from 0 to π). Each filter is a Gaussian envelope × sinusoidal carrier (real Gabor) at characteristic wavelength (default 8 pixels). Max magnitude across orientations gives orientation-invariant lineament response, normalized [0,1].",
      methodology: "steerable_wavelength (pixels, typical 6-12), steerable_orientations (angle count, 2-32, default 8). Convolution at each angle, take max response. Fold-pure 99th-percentile normalization. Completes the full derived-feature suite: gradient, phase, LoG, structure tensor, ridge/valley, steerable.",
      verification: "Implemented in src/gems/lineament.py with 12 unit tests: horizontal/vertical/diagonal line detection, constant-field quietness, invalid-region handling, multi-channel aggregation, parameter validation. Config: configs/resnet18_steerable_filter.yaml. All lineament tests (37 total) pass."
    },
    "log-edges": {
      term: "LoG Edge Strength",
      definition: "Laplacian of Gaussian (LoG) second-derivative edge detector. Gaussian smoothing followed by Laplacian (∇²) to find zero-crossings indicating sharp discontinuities. Isolates structural breaks (gravity, magnetic, conductivity jumps at faults) from smooth regional trends.",
      methodology: "Motivated by Mumford-Shah regularity (OpenAI Family 366): fault discontinuity sets are piecewise-smooth arcs. LoG detects where geophysical fields jump. NOT an Ambrosio-Tortorelli solver; classical second-derivative edge detection. Fold-pure normalization.",
      verification: "Implemented in src/gems/mumford_shah.py with 16 unit tests. Integrated into src/gems/lineament.py as kind: mumford_shah_log. Config: configs/resnet18_mumford_shah_log.yaml. Synthetic-data tests verify edge detection, fold-pure stats, invalid-pixel masking."
    },
    "fold-pure-norm": {
      term: "Fold-Pure Normalization",
      definition: "Per-band statistics (mean, standard deviation, percentiles) computed exclusively from the training regions of each cross-validation fold. Validation/test regions are never seen during normalization. Prevents validation leakage.",
      methodology: "Applied to all derived channels (structure tensor, ridge/valley, steerable filters, LoG). Training patches normalized using training-region-only statistics; validation patches normalized using those same held-out-safe statistics. Immutable fold manifests (cv-spatial-v1.tif, cv-fault-v1.tif) ensure reproducibility.",
      verification: "Enforced in src/gems/lineament.py. Unit tests verify that validation regions contribute zero weight to normalization. CV manifests fingerprinted and committed (data/processed/cv-spatial-v1.json, cv-fault-v1.json)."
    },
    "dwt-metric": {
      term: "Distance-Weighted Tversky Index",
      definition: "Official GEMS competition metric. Triangular kernel k(d) = max(0, 1−d/300m) with 300m tolerance (3 pixels at 100m resolution). Tversky index with α=0.2 (precision weight), β=0.8 (recall weight). Formula: TP / (TP + α·FP + β·FN) where TP is sum of kernel-weighted matches.",
      methodology: "Each true fault pixel contributes max kernel weight among predicted positives within 300m. Each false positive contributes (1 − max kernel weight to any true pixel). Heavily recall-biased (β=0.8) because discovering unknown faults matters more than avoiding false alarms.",
      verification: "Implemented in src/gems/metrics.py with coordinate-distance oracle tests. Validated against organizer examples. Known faults masked out of evaluation (organizer clarification 2026-09-23), so this is an unknown-fault discovery metric, not trace reproduction."
    },
    "exact-threshold": {
      term: "Exact Threshold Optimization",
      definition: "Event-based cumulative algorithm finding the global-optimal binary threshold by evaluating every distinct probability value in the raster. No grid search; exact solution. Sorts valid probabilities once, maintains cumulative TP/FP sums, recalculates metric at each threshold transition.",
      methodology: "Cost: O(N log N) for sorting N valid pixels, O(N + K·G) memory for K kernel offsets and G ground-truth pixels. At 300m radius, K=25. For each true pixel, track which prediction activations increase its max-kernel contribution. Cumulative events avoid rescoring the full raster.",
      verification: "Implemented in src/gems/calibration.py. Unit tests compare every threshold against coordinate-distance oracle and existing NumPy metric for multiple radii, masks, edge cases, ties. CLI tests (scripts/calibrate_threshold.py) verify geometry, nodata, overlap. First real-data use: LOFO-calibrated mean 0.1465 spatial CV (baseline 0.1230)."
    },
    "spatial-cv": {
      term: "Spatial Block CV (5-fold)",
      definition: "5-fold cross-validation using 256×256 pixel contiguous geographic blocks with 16-pixel buffer to prevent spatial leakage. Disjoint evaluation regions allow global out-of-fold (OOF) score aggregation. Baseline raw spatial CV: 0.1230.",
      methodology: "Built via scripts/build_cv_manifest.py with --scheme spatial. Each fold withholds a geographic region; buffer zone excluded from both train and validation. 99 of 105 valid blocks contain faults (94.3%), median 559 fault pixels per positive block. Spatial autocorrelation in geophysical data makes spatial holdout mandatory.",
      verification: "Manifests: data/processed/cv-spatial-v1.tif (fold assignments), data/processed/cv-spatial-v1.json (fingerprint). Rendered preview: cv-spatial-v1.png (white fault traces over categorical fold colors). Fingerprinted and committed. Immutable for reproducibility."
    },
    "fault-cv": {
      term: "Fault Component CV (5-fold)",
      definition: "5-fold cross-validation withholding complete 8-connected fault components. 3,198 components total (median 12 px, largest 360 px). Tests whether model generalizes to previously unseen fault structures. Overlapping backgrounds prevent global score; macro mean 0.0787 across folds.",
      methodology: "Built via scripts/build_cv_manifest.py with --scheme fault. 8-connected (not 4-connected) because diagonal traces shouldn't be split. Held-out component is the positive truth; training-known faults excluded from that fold's evaluation mask. Addresses unknown-fault discovery requirement.",
      verification: "Manifests: data/processed/cv-fault-v1.tif, cv-fault-v1.json. Rendered preview: cv-fault-v1.png (colored assigned components, white unassigned positives). Topology analysis confirms 8-connected is appropriate (4-connected breaks diagonals into 25,058 pieces). Immutable."
    },
    "lofo-calibration": {
      term: "LOFO Threshold Calibration",
      definition: "Leave-One-Fold-Out calibration: optimal threshold for fold k is fitted on the other 4 folds, ensuring fold k's score does not use weights/thresholds fit on fold k's labels. Prevents validation leakage. Best single model LOFO: 0.1550 (r18e20dt).",
      methodology: "For each fold k, run exact_threshold_curve on concatenated predictions/labels from folds j≠k, select threshold maximizing metric, apply that threshold to fold k's predictions. Aggregate 5 fold scores for final LOFO metric. Used in both single-model calibration and ensemble weight fitting.",
      verification: "Implemented in src/gems/calibration.py and src/gems/ensemble.py. Unit tests verify LOFO non-leakage guarantee: changing fold 0's labels does not change fold 0's fitted threshold. CLI: scripts/calibrate_threshold.py. First real-data use improved baseline 0.1230 raw to 0.1465 LOFO-calibrated."
    },
    "verification-gate": {
      term: "Propose-and-Verify Acceptance Gate",
      definition: "Candidate beats incumbent if pooled spatial score improves AND all three comparable CV views (spatial, fault, trace) pass non-regression safeguards. Threshold: improvement > max(fold-std) × (1 + 0.5·log₂(1+n_trials)) to account for search pressure. INCONCLUSIVE verdicts never accept.",
      methodology: "Records every trial verdict in committed honest-failure ledger (docs/candidate-trials.jsonl). Candidate configurations must have comparable buffer_pixels, seed, epochs, fold_map. If incomparable, re-run incumbent under candidate settings. Verdict is evidence for upload decision, not an automatic trigger.",
      verification: "Implemented in src/gems/verification.py and scripts/verify_candidate.py with 15 unit tests (synthetic data only). Canonical gate as of 2026-10-10 (experiment_gate.py deprecated). No official-data trials yet; infrastructure ready."
    },
    "bce-dice": {
      term: "BCE + Soft Dice/Tversky",
      definition: "Reference baseline loss: Binary Cross-Entropy + soft Dice coefficient. BCE handles per-pixel classification; soft Dice addresses class imbalance (1.18% fault prevalence). Baseline spatial CV: 0.1230 raw, 0.1465 LOFO-calibrated.",
      methodology: "Soft Dice = 2·TP / (2·TP + FP + FN) with smooth term to avoid division by zero. Combined as weighted sum BCE + λ·Dice. Training uses patch sampling (256×256px windows) with configurable fault/background balance. Chosen by published competition metric on held-out data, not training loss.",
      verification: "Implemented in src/gems/training.py. Config: configs/reference_unet.yaml. Reproduced organizer U-Net OOF on MPS (Apple M4 Pro), 438s, full-valid DTI 0.0877 (not CV score). First spatial-fold CV: 0.1230 (5-fold mean). Artifact SHA256 committed."
    },
    "distance-aware-loss": {
      term: "Distance-Aware Training Loss",
      definition: "Moonshot: Directly optimize distance-weighted metric during training via soft-DTI differentiable surrogate. Hypothesis: aligning training objective with evaluation metric improves performance. Requires controlled ablation vs conventional loss on matched architecture/data.",
      methodology: "P1 priority in metric-aware research queue (docs/research/METRIC_AWARE_RESEARCH_2026-10-10.md). Needs: soft triangular kernel, differentiable Tversky index, matched ResNet-18 ablation pair. Must re-score with schema-2 pooled selection, complete fault/trace holdouts, adequately trained baseline first.",
      verification: "Design documented, implementation pending. No score uplift measured. Priority behind completing baseline training and re-gating existing candidates."
    },
    "focal-tversky": {
      term: "Focal & Tversky Variants",
      definition: "Testable bet: Focal loss (γ parameter down-weights easy examples to focus on hard cases) and Tversky variants (α/β asymmetric precision/recall trade-off matching competition β=0.8 bias). Candidates for sparse, recall-biased targets.",
      methodology: "Focal Tversky = (1 − Tversky_index)^γ with γ ∈ [1, 3] typical. Tversky α=0.2, β=0.8 matches competition metric asymmetry. Must clear propose-and-verify gate vs BCE+Dice baseline on all 3 CV views. No implementation yet.",
      verification: "Hypothesis stage. Requires experiment design, implementation, fold training, gate comparison. No measured uplift."
    },
    "hard-negative-mining": {
      term: "Hard Negative Mining",
      definition: "Testable bet: Up-weight false-positive-prone non-fault linear features (rivers, ridgelines, survey seams) during training to teach model to suppress confounders. Motivated by remote-sensing experience with river-edge false alarms.",
      methodology: "Requires labeling or heuristically identifying hard-negative regions (e.g. DEM-derived drainage networks, geologic contact lines). Increase loss weight on those background pixels. Synergizes with linear-confounder suppression in Cluster 7. No implementation yet.",
      verification: "Hypothesis stage. Needs hard-negative identification method, training integration, ablation. No measured uplift."
    },
    "resnet18-unet": {
      term: "ResNet-18 U-Net",
      definition: "Reference encoder: ResNet-18 pretrained backbone with U-Net decoder for dense fault segmentation. Best single model: r18e20dt LOFO 0.1550 (20 epochs, patch training). Leads this budget vs SAM2 Hiera and ConvNeXt V2.",
      methodology: "256×256px patch-based training, MPS/CPU backend. Lazy window construction to avoid OOM (peak RAM ~3.6GB). Full-raster patch inference with overlap blending. Accepts derived feature channels (structure tensor, ridge/valley, steerable filters, LoG) in addition to 19 geophysical bands.",
      verification: "Config: configs/resnet18_e20.yaml. Fold-0 holdout: 0.1478 (20 epochs) vs 0.1427 (10 epochs). 5-fold LOFO spatial CV: 0.1550 (r18e20dt variant). Artifact SHA256s committed. Reproduced organizer U-Net as validation (full-valid DTI 0.0877, not CV score)."
    },
    "sam2-hiera": {
      term: "SAM2 Hiera Encoder",
      definition: "SAM2 Hiera-small encoder tested on spatial fold 0. Holdout score 0.1281 (10 epochs), degraded to 0.0990 (20 epochs, overfitting). Underperforms ResNet-18 on this task and budget.",
      methodology: "Same patch-based training setup as ResNet-18. Hiera is a hierarchical vision transformer from Meta's Segment Anything 2. 224px window size had insufficient valid windows (124 legal windows, score 0.070, incomparable). 256px windows comparable.",
      verification: "Config: configs/sam2_hiera_small_fold0.yaml. Fold-0 results recorded in docs/EXPERIMENT_LOG.md (2026-09-23). No 5-fold training due to underperformance. Artifact local-only (not submitted)."
    },
    "convnext-v2": {
      term: "ConvNeXt V2",
      definition: "ConvNeXt V2-tiny encoder tested on spatial fold 0. Holdout score 0.1211 (10 epochs). Underperforms ResNet-18 (0.1427 same budget). No 5-fold training.",
      methodology: "ConvNeXt V2 is a modern ConvNet architecture with depthwise separable convolutions, GELU, LayerNorm. Same patch-training framework. Hypothesized to handle geophysical multi-scale structure, but ResNet-18 wins on this dataset.",
      verification: "Config: configs/convnextv2_tiny_fold0.yaml. Fold-0 results recorded 2026-09-23. No further training due to underperformance. Artifact local-only."
    },
    "patch-training": {
      term: "Patch-Based Training",
      definition: "256×256 pixel windows sampled from training regions with configurable fault/background balance. Memory-efficient for large rasters (3292×3730px study area). Lazy window construction avoids OOM (peak RAM ~3.6GB vs 7.6GB eager).",
      methodology: "Implemented in scripts/train_reference_oof.py as make_reference_split_lazy. Windows constructed on-the-fly during training, not materialized upfront. Fault/background sampling ratio tunable (default: all fault windows + subset of background). Sliding-window stride configurable (train_step, default 32).",
      verification: "Bug fixed 2026-10-09 (PR #32): eager implementation OOM'd on 15.6GB host. Lazy implementation peak ~3.6GB. Unit test verifies lazy == eager patches for fixed seed. First real-data training succeeded on 8-vCPU CPU-only box."
    },
    "endpoint-extension": {
      term: "Endpoint Extension",
      definition: "Post-processing to extend fault predictions at skeleton endpoints along locally dominant orientation with exponential decay (300m default). Targets organizer-confirmed 'newly mapped continuations' class. Optional edge-strength gating prevents unsupported extension.",
      methodology: "Skimage morphology.skeletonize on thresholded predictions → find endpoints → structure-tensor eigenvalue orientation at each endpoint → extend along direction with decay exp(-d/λ). Bounded distance, preserves float32 [0,1], valid-region masks. Motivated by Mumford-Shah crack-tip geometry (OpenAI Family 366).",
      verification: "Implemented in src/gems/endpoint_extension.py and scripts/extend_endpoints.py with 19 unit tests: gap-bridging (broken lines with gaps < extension distance), noise-blob stability (isolated blobs don't sprout long tails), mask preservation, idempotence/bounded growth. Config: configs/resnet18_with_endpoint_extension.yaml. No OOF ablation yet."
    },
    "ensemble-fusion": {
      term: "Ensemble Fusion",
      definition: "Combine fold-wise OOF probability rasters from multiple models. Three strategies: arithmetic mean, LOFO metric-fit weighted mean, rank-average (robust to scale). Best ensemble (r18e20 + r18e20dt mean) achieves 0.1613 spatial LOFO CV, beating both single models on all 5 folds.",
      methodology: "LOFO weight fitting: for fold k, fit weights on folds j≠k via grid search (equal weights, best-single, 0.1-step combinations) maximizing mean score. Apply those weights to fold k. Prevents leakage. Optional threshold calibration via exact_threshold_curve. Outputs GeoTIFFs passing validate_submission.py.",
      verification: "Implemented in src/gems/ensemble.py and scripts/build_ensemble.py with 18 unit tests: mean/weighted/rank combinations, LOFO non-leakage (fold 0 weights unchanged when fold 0 labels change), threshold calibration, raster I/O. Config: configs/ensemble_example.json. Best result 0.1613 LOFO (+0.0383 vs baseline 0.1230 raw)."
    },
    "overlap-blending": {
      term: "Overlap Blending",
      definition: "Full-raster patch inference with overlapping windows and weighted blending to avoid tile-boundary artifacts. Produces continuous probability maps [0,1] for calibration and ensembling.",
      methodology: "Sliding-window stride < patch size (e.g. stride 128 for 256px patches = 50% overlap). Overlapping predictions averaged or weighted by distance from patch center. Ensures smooth transitions, no seams. Output is float32 GeoTIFF matching study-region geometry.",
      verification: "Integrated into scripts/train_reference_oof.py. Validated via visual inspection (no seam artifacts) and submission validator (passes template checks). All fold predictions and ensemble outputs use overlap blending."
    },
    "lofo-weight-fitting": {
      term: "LOFO Weight Fitting",
      definition: "Ensemble member weights for fold k fitted exclusively on folds j≠k, preventing leakage. Grid search over equal weights, best-single-model, and 0.1-step combinations to maximize mean score across other folds. Achieves 0.1613 pooled spatial LOFO.",
      methodology: "For N models and fold k: enumerate weight combinations [w1, w2, ..., wN] where Σwi=1, wi ∈ {0.0, 0.1, ..., 1.0}. Score each combination on folds j≠k, select best. Apply those frozen weights to fold k. Aggregate 5 fold scores. Synergizes with LOFO threshold calibration.",
      verification: "Implemented in src/gems/ensemble.py. Unit test: changing fold 0 labels does not change fold 0's fitted weights. CLI: scripts/build_ensemble.py with JSON config. First real-data use: r18e20 + r18e20dt mean ensemble, 0.1613 LOFO (best result to date)."
    },
    "mumford-shah-geometry": {
      term: "Mumford-Shah Geometry",
      definition: "OpenAI Family 366 (October 2026 release): Planar Mumford-Shah regularity theorem. Fault networks are piecewise-smooth arcs with bounded curvature, locally forming regular arcs, crack tips, or three-way junctions. Not four-way. Motivates LoG edge features and endpoint extension.",
      methodology: "Theorem-adjacent inspiration, not direct application. GEMS has raster inputs, not boundary-value problems. LoG edge detector finds discontinuities (fault boundaries). Endpoint extension extends arcs from crack tips. Do not impose theorem-specific angles/topology on geology; test as ablations.",
      verification: "Catalogued in docs/MATH_RESEARCH.md and docs/research/OPENAI_MATH_RELEASES_2026-10-07.md. LoG implementation (src/gems/mumford_shah.py) and endpoint extension (src/gems/endpoint_extension.py) are testable bets. No measured GEMS uplift yet. Research foundation, not established improvement."
    },
    "wavelet-energy-entropy": {
      term: "Wavelet Energy Entropy",
      definition: "Moonshot (P2 in metric-aware research queue): Potential-field anomaly localization via wavelet decomposition energy entropy on gravity/magnetics. Hypothesis: faults create multi-scale singularities detectable via wavelet analysis. Requires physical validation.",
      methodology: "Wavelet transform on gravity/magnetic bands → compute energy distribution across scales → entropy measures multi-scale concentration. High entropy = localized anomaly (fault candidate). Needs: wavelet family selection, scale range, synthetic fault tests, physical grounding.",
      verification: "Design stage only. Documented in docs/research/METRIC_AWARE_RESEARCH_2026-10-10.md. No implementation, no measured uplift. Priority behind baseline completion and re-gating existing candidates."
    },
    "geodesic-continuation": {
      term: "Geodesic Continuation",
      definition: "Moonshot: Extend fault predictions along geodesic paths constrained by feature evidence (gradient direction, local coherence, edge strength). Hypothesis: faults follow minimum-energy curves in geophysical feature space. Requires controlled experiment vs simpler linear extension.",
      methodology: "Geodesic distance computed on feature-derived Riemannian metric (e.g. inverse of edge strength or coherence). Extend skeleton endpoints along geodesic rather than straight line. Needs: metric design, numerical geodesic solver, ablation vs endpoint extension (straight-line), synthetic/real validation.",
      verification: "Design stage. Documented in docs/research/METRIC_AWARE_RESEARCH_2026-10-10.md. No implementation, no measured uplift. Later controlled experiment after simpler methods are gated."
    },
    "incomplete-label-penalty": {
      term: "Background Penalty (Incomplete Labels)",
      definition: "Moonshot (P3): Small penalty on background predictions to hedge against incomplete training labels. Unknown faults may exist in nominal-background regions. Hypothesis: slight background skepticism improves recall on hidden faults. Risk: false suppression of true negatives.",
      methodology: "Add λ·Σ(background predictions) to loss, where λ is small penalty weight. Requires careful tuning: too high suppresses model confidence everywhere, too low has no effect. Must ablate vs unpenalized baseline. Motivated by organizer clarification that known faults are masked, implying labels incomplete.",
      verification: "Design stage. Documented in docs/research/METRIC_AWARE_RESEARCH_2026-10-10.md. No implementation, no measured uplift. Low priority; requires substantial validation to avoid harm."
    },
    "buffer-stratum-audit": {
      term: "Buffer-Stratum Error Audit",
      definition: "Stratifies OOF predictions into Core (d=0), Inner Buffer (0<d≤16px), Outer Buffer (16<d≤32px), Far Background (d>32px) using scipy.ndimage.distance_transform_edt. Verifies whether score gains come from real fault cores or buffer halo. Inspired by CODED continuous degradation detection stratified accuracy assessment.",
      methodology: "Compute Euclidean distance transform from ground-truth fault mask. Classify each valid pixel into 4 strata. Report per-stratum: pixel count, predicted-positive count, share of all predicted positives (fp_share for non-core), positive prediction rate. Exact Producer's accuracy (recall on core), exact User's accuracy (precision on core), buffered User's accuracy at inner/outer radii.",
      verification: "Implemented in src/gems/error_audit.py (pure NumPy + SciPy, NO sklearn to keep base CI green). CLI: scripts/audit_oof_errors.py. Unit tests in tests/test_error_audit.py: synthetic fault lines, exact matches, shifted predictions (buffer vs background), fold aggregation. Lazy rasterio import for .tif/.npy support."
    },
    "map-area-bias": {
      term: "Map-Area Bias & Fold Prevalence",
      definition: "Tracks predicted-to-true fault area ratio (pred_pixels / max(gt_pixels, 1)) and relative area bias ((pred_pixels − gt_pixels) / max(gt_pixels, 1)) fold-by-fold. Ensures LOFO thresholding doesn't silently over- or under-paint fault density on the unseen test region. BU/Olofsson stratified accuracy methodology.",
      methodology: "Computed by src/gems/error_audit.py audit_binary_predictions() and audit_oof_by_fold(). Aggregate summary reports mean/std of area_ratio and map_area_bias across folds. Large variance signals threshold instability or fold imbalance. Positive bias = over-prediction, negative = under-prediction.",
      verification: "Implemented in src/gems/error_audit.py and scripts/audit_oof_errors.py. Unit tests verify fold aggregation, area-bias calculation, threshold sweeps. CLI outputs JSON (--out-json) and Markdown summary (--out-md). Ready for use on OOF rasters."
    },
    "local-background-residualization": {
      term: "Local-Background Residualization (Spatial CODED)",
      definition: "Moonshot: Spatial analog of Eric Bullock's CODED harmonic stable-state baseline. Subtract multi-scale local Gaussian/plane baselines from gravity, magnetics, elevation, thermal layers to isolate structural breaks rather than raw absolute levels. Hypothesis: faults are deviations from local background, not global thresholds.",
      methodology: "For each geophysical band: fit local polynomial or Gaussian baseline at multiple scales (e.g. 500m, 2km, 10km), subtract from raw raster → residual captures anomalies. Feed residuals (not raw) to structure tensor, LoG, model input. Analogous to CODED's time-series stable state, here spatial stable state.",
      verification: "Design stage, no implementation. Inspired by Bullock's CODED continuous degradation detection (remote-sensing break detection). Requires: scale selection, baseline-fitting method, synthetic validation, ablation vs raw bands. No measured uplift."
    },
    "linear-confounder-suppression": {
      term: "Linear-Confounder Suppression",
      definition: "Moonshot: Diagnose and suppress non-fault linear lookalikes (rivers, ridgelines, survey seams) via multi-channel geophysical agreement and hard-negative weighting. Directly inspired by river-edge false positives in remote-sensing disturbance maps (CODED, Landsat-based change detection).",
      methodology: "Hypothesis: true faults show coordinated multi-channel geophysical signatures (gravity + magnetics + conductivity). Rivers show only DEM/elevation signatures. Survey seams show stripe artifacts in one band. Test multi-channel coherence; suppress low-agreement edges. Hard-negative mining on identified confounders during training.",
      verification: "Design stage, no implementation. Synergizes with hard-negative-mining in Cluster 3. Requires: confounder identification (DEM-derived drainage networks, geologic contacts, metadata-based survey seams), multi-channel agreement metric, ablation. No measured uplift."
    },
    "subpixel-unmixing": {
      term: "Sub-Pixel Geophysical Unmixing",
      definition: "Moonshot: Decompose multi-band geophysical rasters into physical anomaly/contrast endmembers before segmentation, analogous to Spectral Mixture Analysis + NDFI in CODED. Hypothesis: fault-specific geophysical signatures (endmembers) can be isolated from background variations via linear unmixing.",
      methodology: "Linear spectral unmixing: each pixel = Σ(weight_i × endmember_i). Endmembers could be: fault signature, regional background, noise. Learn endmembers via PCA, ICA, or domain knowledge. Feed unmixed weights (not raw bands) to model. Analogous to vegetation/soil/shade endmembers in optical remote sensing.",
      verification: "Design stage, no implementation. Requires: endmember extraction method, physical validation (do faults have consistent multi-band signature?), synthetic tests, ablation. No measured uplift. High-risk moonshot."
    },
    "producer-user-curves": {
      term: "Producer's vs. User's Accuracy Curves",
      definition: "Plot omission (Producer's accuracy = recall = TP/(TP+FN)) vs. commission (User's accuracy = precision = TP/(TP+FP)) across thresholds and strata alongside Distance-Weighted Tversky. Standard BU/Olofsson stratified accuracy assessment methodology adapted for geophysical fault detection.",
      methodology: "Implemented in src/gems/error_audit.py sweep_omission_commission(). For each threshold: compute exact_producers_accuracy (recall on core d=0), exact_users_accuracy (precision on core), buffered_users_accuracy_inner/outer (fraction of predictions within buffer), plus DTI score. Curve reveals precision-recall trade-off and buffer effects.",
      verification: "Implemented with unit tests in tests/test_error_audit.py. Function returns arrays: thresholds, omission_rates (1−recall), commission_rates (1−precision), dti_scores, buffered metrics. CLI: scripts/audit_oof_errors.py with --threshold-sweep. Ready for use on OOF probability maps."
    }
  }
};

// Make data available globally
if (typeof module !== 'undefined' && module.exports) {
  module.exports = atlasData;
} else {
  window.atlasData = atlasData;
}
