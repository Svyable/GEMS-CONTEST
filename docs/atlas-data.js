/**
 * GEMS Concept Atlas - Data Definitions
 * All verified metrics from real experiments
 */

const conceptsData = {
    // Central node
    center: {
        id: 'distance-tversky',
        label: 'Distance-Weighted\nTversky Index',
        cluster: 'metric',
        status: 'proven-win',
        x: 0,
        y: 0
    },
    
    // All concepts organized by cluster
    concepts: [
        // ==================== CLUSTER 1: METRIC & VALIDATION ====================
        {
            id: 'distance-buffer',
            label: 'Distance Buffer\nSensitivity',
            cluster: 'metric',
            status: 'proven-win',
            intuition: 'The competition metric uses a 300m tolerance buffer. Buffer size (b16 vs b32) affects both training field-of-view and validation protocol.',
            connection: 'Buffer 16 (1600m) gives baseline 0.1230; buffer 32 (3200m) gives 0.1245 — essentially equal, validating robustness.',
            evidence: 'Ref spatial b16 LOFO 0.1230, b32 LOFO 0.1245 (PR #45, #46)',
            reference: 'docs/REFERENCE_BASELINE.md',
            connectedTo: ['distance-tversky', 'spatial-cv', 'leak-free-lofo']
        },
        {
            id: 'spatial-cv',
            label: 'Spatial 5-Fold CV',
            cluster: 'metric',
            status: 'proven-win',
            intuition: 'Geographic block holdout with buffer zones prevents leakage from spatially-autocorrelated geophysical fields and connected fault traces.',
            connection: 'Primary validation view for the distance-weighted Tversky metric. Baseline raw 0.0963 → LOFO-calibrated 0.1230.',
            evidence: 'cv-spatial-v1.tif, 5 folds with 1600m buffer. Ref baseline helped 5/5 folds.',
            reference: 'data/processed/cv-spatial-v1.tif, docs/LINEAMENT_CV_PROTOCOL_SUMMARY.md',
            connectedTo: ['distance-tversky', 'distance-buffer', 'leak-free-lofo']
        },
        {
            id: 'fault-holdout-cv',
            label: 'Fault-Holdout CV',
            cluster: 'metric',
            status: 'proven-win',
            intuition: 'Withhold complete connected fault components to test generalization to truly unknown structures, not just unseen pixels of known faults.',
            connection: 'Discovery safeguard: harder than spatial CV (0.0547 vs 0.1230 baseline). Ensures model finds new faults, not memorizes known ones.',
            evidence: 'Ref baseline fault CV LOFO 0.0547 (PR #38, #46). r18e20 fault LOFO 0.0635.',
            reference: 'docs/REFERENCE_BASELINE.md, PR #38',
            connectedTo: ['distance-tversky', 'spatial-cv']
        },
        {
            id: 'leak-free-lofo',
            label: 'Leak-Free LOFO\nCalibration',
            cluster: 'metric',
            status: 'proven-win',
            intuition: 'Leave-one-fold-out threshold calibration fits optimal cuts on N-1 folds, applies to held-out fold N. Prevents validation leakage.',
            connection: 'Lifts Tversky scores honestly: ref baseline raw 0.0963 → LOFO 0.1230 (helped 5/5 folds). r18e20 raw 0.1351 → LOFO 0.1465 (helped 4/5).',
            evidence: 'Baseline +0.0267, r18e20 +0.0114, r18e20dt +0.0134, ensemble +0.0273 (helped 5/5 folds)',
            reference: 'src/gems/calibration.py, docs/STRATEGY.md',
            connectedTo: ['distance-tversky', 'threshold-tuning', 'spatial-cv']
        },
        {
            id: 'threshold-tuning',
            label: 'Threshold Tuning',
            cluster: 'metric',
            status: 'proven-win',
            intuition: 'Exact threshold optimization evaluates every distinct probability level efficiently via event-based cumulative sums.',
            connection: 'Maximizes distance-weighted Tversky by finding optimal binarization point. β=0.8 (recall) > α=0.2 (precision) favors lower thresholds.',
            evidence: 'Ensemble threshold 0.5006 → 3.82% positive. Exact method faster & more accurate than grid search.',
            reference: 'src/gems/calibration.py, scripts/calibrate_threshold.py',
            connectedTo: ['distance-tversky', 'leak-free-lofo']
        },

        // ==================== CLUSTER 2: INPUT PHYSICS & PRIORS ====================
        {
            id: 'geophysical-rasters',
            label: 'Geophysical\nRasters',
            cluster: 'physics',
            status: 'proven-win',
            intuition: 'Gravity, magnetics, conductivity, and strain-rate fields reveal subsurface density, magnetic susceptibility, and deformation patterns.',
            connection: 'Raw inputs to Tversky-optimized models. Faults create step edges, lineaments, and anomalies in these potential fields.',
            evidence: 'Official features: gems-geodawn-numerical-features.tif, 100m resolution, EPSG:32611',
            reference: 'data/raw/gems-geodawn-numerical-features.tif, docs/DATA_INTAKE.md',
            connectedTo: ['distance-tversky', 'structure-tensor', 'steerable-filters']
        },
        {
            id: 'structure-tensor',
            label: 'Structure-Tensor\nCoherence',
            cluster: 'physics',
            status: 'ruled-out',
            intuition: 'Measures directional structure strength: coherence (λ1-λ2)/(λ1+λ2+ε) ∈ [0,1] and dominant orientation. High coherence = strong lineament.',
            connection: 'Engineered feature to expose fault lineaments for Tversky-optimized detection. Did not beat baseline in ablation.',
            evidence: 'Ruled out: did not beat reference baseline in fair comparison.',
            reference: 'src/gems/lineament.py, configs/resnet18_structure_tensor.yaml',
            connectedTo: ['geophysical-rasters', 'steerable-filters']
        },
        {
            id: 'steerable-filters',
            label: 'Steerable Oriented\nRidge Filters',
            cluster: 'physics',
            status: 'ruled-out',
            intuition: 'Gabor-style oriented edge detectors at multiple angles. Returns max magnitude across orientations for rotation-invariant lineament response.',
            connection: 'Designed to find linear features in geophysical fields. Ruled out: did not improve Tversky score.',
            evidence: 'Ruled out: did not beat reference baseline.',
            reference: 'src/gems/lineament.py, configs/resnet18_steerable_filter.yaml',
            connectedTo: ['geophysical-rasters', 'structure-tensor']
        },
        {
            id: 'distance-transform',
            label: 'Distance\nTransform Maps',
            cluster: 'physics',
            status: 'built-ready',
            intuition: 'Euclidean distance to nearest positive pixel. Encodes spatial proximity to known faults, used in distance-weighted loss.',
            connection: 'Weights Tversky loss by distance to positive labels. Emphasizes recall near existing faults (where new discoveries likely cluster).',
            evidence: 'distance_tversky loss with weight=0.5. r18e20dt fold 0 raw 0.1287 vs r18e20 0.1361.',
            reference: 'src/gems/distance_tversky.py, PR #49',
            connectedTo: ['distance-tversky', 'distance-weighted-loss']
        },

        // ==================== CLUSTER 3: MODEL ARCHITECTURES ====================
        {
            id: 'resnet18-unet',
            label: 'ResNet18 U-Net',
            cluster: 'architecture',
            status: 'proven-win',
            intuition: 'Encoder-decoder with ResNet18 backbone. Skip connections preserve spatial detail for pixel-wise segmentation.',
            connection: 'Strongest single model. 20-epoch: spatial LOFO 0.1465 (baseline 0.1230). Fault LOFO 0.0635.',
            evidence: 'r18e20: 0.1465 spatial LOFO, 0.0635 fault LOFO. Helped 4/5 spatial folds.',
            reference: 'configs/resnet18_fold0.yaml, docs/EXPERIMENT_LOG.md',
            connectedTo: ['distance-tversky', 'tversky-loss', 'convnext-v2']
        },
        {
            id: 'convnext-v2',
            label: 'ConvNeXtV2-Tiny',
            cluster: 'architecture',
            status: 'training-now',
            intuition: 'Modern ConvNet architecture with improved training stability. Promising early results on fold 0.',
            connection: 'Wave 2 architecture. Fold 0 raw 0.1455 → new single-fold raw leader (+0.0095 over r18e20 fold 0).',
            evidence: 'cnxv2e15: fold 0 raw 0.1455 (r18e20 fold 0 raw 0.1361). Training in progress.',
            reference: 'configs/convnextv2_tiny_fold0.yaml, data/progress.json',
            connectedTo: ['distance-tversky', 'resnet18-unet']
        },
        {
            id: 'unetpp',
            label: 'UNet++\nNested Skips',
            cluster: 'architecture',
            status: 'built-ready',
            intuition: 'Nested skip pathways with dense connections. Captures multi-scale context for segmentation.',
            connection: 'Decoder option for Tversky-optimized segmentation. Wired in PR #52, not yet trained.',
            evidence: 'Built & Ready: PR #52 wired model.family decoders.',
            reference: 'src/gems/architectures.py, PR #52',
            connectedTo: ['distance-tversky', 'fpn', 'manet']
        },
        {
            id: 'fpn',
            label: 'FPN Feature\nPyramid',
            cluster: 'architecture',
            status: 'built-ready',
            intuition: 'Feature Pyramid Network builds multi-scale representations. Detects lineaments at multiple resolutions.',
            connection: 'Alternative decoder for Tversky metric. Wired in PR #52, awaiting ablation.',
            evidence: 'Built & Ready: PR #52 wired model.family decoders.',
            reference: 'src/gems/architectures.py, PR #52',
            connectedTo: ['distance-tversky', 'unetpp', 'manet']
        },
        {
            id: 'manet',
            label: 'MAnet /\nDeepLabV3+',
            cluster: 'architecture',
            status: 'built-ready',
            intuition: 'MAnet: attention-guided skip connections. DeepLabV3+: atrous spatial pyramid pooling for multi-scale context.',
            connection: 'Additional decoder options for distance-weighted Tversky. Wired, not yet trained.',
            evidence: 'Built & Ready: PR #52 wired model.family decoders.',
            reference: 'src/gems/architectures.py, PR #52',
            connectedTo: ['distance-tversky', 'unetpp', 'fpn']
        },
        {
            id: 'resnet34-unetpp',
            label: 'ResNet34\nUNet++',
            cluster: 'architecture',
            status: 'moonshot',
            intuition: 'Deeper ResNet34 encoder with UNet++ nested skips. Moonshot: may capture more complex fault patterns.',
            connection: 'Cross-backbone ensemble candidate. Deeper capacity may improve Tversky score on complex geology.',
            evidence: 'Moonshot: not yet trained. Part of planned 4-model ensemble.',
            reference: 'Planned architecture',
            connectedTo: ['distance-tversky', 'unetpp']
        },

        // ==================== CLUSTER 4: LOSSES & TRAINING ====================
        {
            id: 'tversky-loss',
            label: 'Tversky Loss',
            cluster: 'training',
            status: 'proven-win',
            intuition: 'Soft Dice variant with asymmetric recall/precision weighting. α=0.2 (FP), β=0.8 (FN) → emphasizes recall.',
            connection: 'Training loss aligned to competition metric. r18e20: spatial LOFO 0.1465, beats baseline 0.1230.',
            evidence: 'r18e20 (Tversky α=0.2 β=0.8): spatial LOFO 0.1465. Proven win.',
            reference: 'src/gems/losses.py, configs/resnet18_fold0.yaml',
            connectedTo: ['distance-tversky', 'resnet18-unet', 'distance-weighted-loss']
        },
        {
            id: 'distance-weighted-loss',
            label: 'Distance-Weighted\nTversky Loss',
            cluster: 'training',
            status: 'proven-win',
            intuition: 'Weights Tversky loss by Euclidean distance to nearest positive pixel. Emphasizes recall near known faults.',
            connection: 'Metric-aligned loss with spatial prior. r18e20dt: spatial LOFO 0.1550, single-model leader.',
            evidence: 'r18e20dt (distance_tversky weight=0.5): spatial LOFO 0.1550. Best single model.',
            reference: 'src/gems/distance_tversky.py, PR #49',
            connectedTo: ['distance-tversky', 'tversky-loss', 'distance-transform']
        },
        {
            id: 'skeleton-recall',
            label: 'Skeleton Recall\nLoss',
            cluster: 'training',
            status: 'ruled-out',
            intuition: 'Skeletonizes predictions & targets, penalizes recall on thinned centerlines. Hypothesis: emphasize topological connectivity.',
            connection: 'Negative ablation: fold 0 0.0787, fold 1 0.0705 — massive drop vs baseline 0.1031. Ruled out.',
            evidence: 'r18e20sk: fold 0 raw 0.0787 (baseline 0.1031). Stopped after fold 1 0.0705.',
            reference: 'Experiment r18e20sk, docs/EXPERIMENT_LOG.md (Wave 2)',
            connectedTo: ['distance-tversky', 'tversky-loss']
        },
        {
            id: 'epoch-scaling',
            label: 'Epoch Scaling\n5ep → 20ep',
            cluster: 'training',
            status: 'proven-win',
            intuition: 'Longer training (5→20 epochs) allows convergence. Baseline 5-epoch barely trained; 20-epoch models reach strong performance.',
            connection: 'Baseline 5ep LOFO 0.1230 → r18e20 20ep LOFO 0.1465 (+0.0235). Training budget directly improves Tversky.',
            evidence: 'Baseline 5ep: 0.1230. r18e20 20ep: 0.1465. r18e20dt 20ep: 0.1550.',
            reference: 'configs/reference_unet.yaml vs configs/resnet18_fold0.yaml',
            connectedTo: ['distance-tversky', 'tversky-loss', 'mps-fleet']
        },
        {
            id: 'mps-fleet',
            label: 'Dual-Mac MPS Fleet\nM4 Pro + M1 Pro',
            cluster: 'training',
            status: 'proven-win',
            intuition: 'Two Apple Silicon MPS GPUs (M4 Pro, M1 Pro) train models in parallel. Doubles throughput for 5-fold CV.',
            connection: 'Enables rapid iteration: r18e20 on M4 Pro, r18e20dt on M1 Pro in parallel. Both reach strong Tversky scores.',
            evidence: 'r18e20 (M4 Pro) 0.1465, r18e20dt (M1 Pro) 0.1550 trained in parallel.',
            reference: 'data/progress.json, docs/EXPERIMENT_LOG.md',
            connectedTo: ['epoch-scaling', 'resnet18-unet']
        },

        // ==================== CLUSTER 5: INFERENCE & POST-PROCESSING ====================
        {
            id: 'tta-dihedral',
            label: '8-Way Dihedral\nTTA',
            cluster: 'inference',
            status: 'built-ready',
            intuition: 'Test-time augmentation with 8 dihedral group transforms (4 rotations × 2 flips). Averages predictions for robustness.',
            connection: 'Post-inference ensemble reduces noise, may lift Tversky score. PR #51 wired, not yet ablated.',
            evidence: 'Built & Ready: PR #51 added optional 8-way TTA.',
            reference: 'src/gems/inference.py, PR #51',
            connectedTo: ['distance-tversky', 'checkpoint-tta']
        },
        {
            id: 'checkpoint-tta',
            label: 'Checkpoint TTA\nRe-Inference',
            cluster: 'inference',
            status: 'built-ready',
            intuition: 'Re-run inference on best checkpoints with TTA enabled. Smooth predictions without retraining.',
            connection: 'Wave 3 refinement: applies TTA to proven winners (r18e20, r18e20dt) for Tversky uplift.',
            evidence: 'Built & Ready: PR #55 configs for TTA checkpoint re-inference.',
            reference: 'PR #55, configs/wave3/',
            connectedTo: ['distance-tversky', 'tta-dihedral']
        },
        {
            id: 'lofo-ensembling',
            label: 'Multi-Model LOFO\nEnsembling',
            cluster: 'inference',
            status: 'proven-win',
            intuition: 'Blend predictions from multiple models. Leave-one-fold-out weight fitting prevents leakage. Mean blend simplest.',
            connection: '50/50 mean (r18e20 + r18e20dt): spatial LOFO 0.1613 (baseline 0.1230, +0.0383). Helped 5/5 folds.',
            evidence: 'ens_r18_r18dt_mean: 0.1613 LOFO, helped 5/5 folds. The later 4-model logit blend is 0.1767 (PR #61).',
            reference: 'src/gems/ensemble.py, scripts/build_ensemble.py, PR #53',
            connectedTo: ['distance-tversky', 'resnet18-unet', 'leak-free-lofo']
        },
        {
            id: 'hysteresis-dual-threshold',
            label: 'Dual-Threshold\nHysteresis',
            cluster: 'inference',
            status: 'built-ready',
            intuition: 'High-confidence seeds (threshold_high) + low-confidence connected pixels (threshold_low). Preserves connectivity.',
            connection: 'Post-processing to refine Tversky predictions: seed strong faults, grow along weaker continuations.',
            evidence: 'Built & Ready: PR #54 hysteresis + pruning module.',
            reference: 'src/gems/postprocessing.py, PR #54',
            connectedTo: ['distance-tversky', 'small-component-pruning']
        },
        {
            id: 'small-component-pruning',
            label: 'Small-Component\nPruning',
            cluster: 'inference',
            status: 'built-ready',
            intuition: 'Remove tiny isolated blobs (noise) while preserving large connected fault traces. Improves precision.',
            connection: 'Post-processing filter: reduces false positives without hurting recall, lifts Tversky score.',
            evidence: 'Built & Ready: PR #54 hysteresis + pruning module.',
            reference: 'src/gems/postprocessing.py, PR #54',
            connectedTo: ['distance-tversky', 'hysteresis-dual-threshold']
        },

        // ==================== CLUSTER 6: MOONSHOTS & FRONTIER ====================
        {
            id: 'distance-kernel-bayes',
            label: 'Distance-Kernel\nBayes Decoder',
            cluster: 'moonshot',
            status: 'moonshot',
            intuition: 'Probabilistic decoder using distance-kernel likelihood. Models fault discovery as Bayesian inference under spatial prior.',
            connection: 'Moonshot: directly optimizes posterior for distance-weighted Tversky. May outperform softmax decoder.',
            evidence: 'Moonshot: PR #56 open, not yet trained.',
            reference: 'PR #56',
            connectedTo: ['distance-tversky', 'distance-transform']
        },
        {
            id: 'oriented-spatial-meta-stacker',
            label: '2nd-Stage Oriented\nSpatial Meta-Stacker',
            cluster: 'moonshot',
            status: 'moonshot',
            intuition: 'Second-stage model consumes first-stage predictions + spatial/orientation context. Learns cross-model patterns.',
            connection: 'Moonshot meta-learner: stacks ensemble outputs with spatial features to lift Tversky score.',
            evidence: 'Moonshot: PR #56 open, not yet trained.',
            reference: 'PR #56',
            connectedTo: ['distance-tversky', 'lofo-ensembling']
        },
        {
            id: 'hard-negative-mining',
            label: 'Hard-Negative\nDistance-Band Mining',
            cluster: 'moonshot',
            status: 'moonshot',
            intuition: 'Sample hard negatives from distance bands around known faults. Teaches model to discriminate fault vs near-fault.',
            connection: 'Moonshot training strategy: focuses learning on ambiguous regions, may improve Tversky precision/recall balance.',
            evidence: 'Moonshot: not yet implemented.',
            reference: 'Planned experiment',
            connectedTo: ['distance-tversky', 'distance-weighted-loss']
        },
        {
            id: 'pseudo-labeling',
            label: 'High-Confidence\nPseudo-Labeling',
            cluster: 'moonshot',
            status: 'moonshot',
            intuition: 'Use high-confidence model predictions as pseudo-labels for semi-supervised learning. Iteratively discover unknown faults.',
            connection: 'Moonshot self-training: leverages unlabeled regions to find new faults, directly targets Tversky unknown-fault objective.',
            evidence: 'Moonshot: not yet implemented.',
            reference: 'Planned experiment',
            connectedTo: ['distance-tversky', 'lofo-ensembling']
        },
        {
            id: 'spectral-geometric-priors',
            label: 'Spectral/Geometric\nContinuity Priors',
            cluster: 'moonshot',
            status: 'moonshot',
            intuition: 'Encode geological continuity priors: faults are smooth arcs with bounded curvature. Mumford-Shah-inspired regularization.',
            connection: 'Moonshot regularizer: penalizes fragmented or geometrically implausible predictions, refines Tversky score.',
            evidence: 'Moonshot: inspired by docs/MATH_RESEARCH.md Family 366.',
            reference: 'docs/MATH_RESEARCH.md, docs/OPENAI_MATH_LEADS.md',
            connectedTo: ['distance-tversky', 'distance-kernel-bayes']
        },

        // ==================== CLUSTER 7: REMOTE-SENSING DIAGNOSTICS ====================
        {
            id: 'buffer-stratum-audit',
            label: 'Buffer-Stratum\nError Audit',
            cluster: 'diagnostics',
            status: 'built-ready',
            intuition: 'Stratifies OOF predictions into Core (d=0), Inner Buffer (0<d≤16px), Outer Buffer (16<d≤32px), Far Background (d>32px) using distance transform.',
            connection: 'Verifies whether Tversky score gains come from real fault cores or buffer halo. Exact Producer\'s accuracy (recall on core) vs buffered User\'s accuracy.',
            evidence: 'Built & Ready: src/gems/error_audit.py, scripts/audit_oof_errors.py, 19 unit tests pass',
            reference: 'src/gems/error_audit.py, tests/test_error_audit.py',
            connectedTo: ['distance-tversky', 'spatial-cv', 'leak-free-lofo', 'lofo-ensembling']
        },
        {
            id: 'map-area-bias',
            label: 'Map-Area Bias &\nFold Prevalence',
            cluster: 'diagnostics',
            status: 'built-ready',
            intuition: 'Tracks predicted-to-true fault area ratio (pred/gt) and relative area bias ((pred-gt)/gt) fold-by-fold.',
            connection: 'Ensures LOFO thresholding doesn\'t silently over- or under-paint fault density on the unseen test region. BU/Olofsson stratified accuracy methodology.',
            evidence: 'Built & Ready: audit_oof_by_fold() reports area_ratio_mean, area_ratio_std, map_area_bias_mean/std',
            reference: 'src/gems/error_audit.py, scripts/audit_oof_errors.py',
            connectedTo: ['distance-tversky', 'leak-free-lofo', 'threshold-tuning', 'lofo-ensembling']
        },
        {
            id: 'producer-user-curves',
            label: 'Producer\'s vs User\'s\nAccuracy Curves',
            cluster: 'diagnostics',
            status: 'built-ready',
            intuition: 'Plot omission (1 - Producer\'s accuracy = 1 - recall) vs commission (1 - User\'s accuracy = 1 - precision) across thresholds and strata.',
            connection: 'Standard BU/Olofsson stratified accuracy assessment adapted for geophysical fault detection. Reveals precision-recall trade-offs alongside Tversky.',
            evidence: 'Built & Ready: sweep_omission_commission() with --threshold-sweep flag',
            reference: 'src/gems/error_audit.py, scripts/audit_oof_errors.py',
            connectedTo: ['distance-tversky', 'threshold-tuning', 'buffer-stratum-audit']
        },
        {
            id: 'local-background-residualization',
            label: 'Local-Background\nResidualization',
            cluster: 'diagnostics',
            status: 'moonshot',
            intuition: 'Spatial analog of CODED\'s harmonic stable-state baseline: subtract multi-scale local Gaussian/plane baselines from geophysical layers to isolate structural breaks.',
            connection: 'Moonshot: faults are deviations from local background, not global thresholds. Feed residuals (not raw) to structure tensor, LoG, model input.',
            evidence: 'Moonshot: inspired by Bullock\'s CODED continuous degradation detection (remote-sensing break detection)',
            reference: 'Planned experiment',
            connectedTo: ['geophysical-rasters', 'structure-tensor', 'distance-tversky']
        },
        {
            id: 'linear-confounder-suppression',
            label: 'Linear-Confounder\nSuppression',
            cluster: 'diagnostics',
            status: 'moonshot',
            intuition: 'Diagnose and suppress non-fault linear lookalikes (rivers, ridgelines, survey seams) via multi-channel geophysical agreement and hard-negative weighting.',
            connection: 'Moonshot: true faults show coordinated multi-channel signatures (gravity + magnetics + conductivity). Rivers show only DEM. Suppress low-agreement edges.',
            evidence: 'Moonshot: directly inspired by river-edge false positives in remote-sensing disturbance maps (CODED, Landsat)',
            reference: 'Planned experiment',
            connectedTo: ['geophysical-rasters', 'hard-negative-mining', 'distance-tversky']
        },
        {
            id: 'subpixel-unmixing',
            label: 'Sub-Pixel\nGeophysical Unmixing',
            cluster: 'diagnostics',
            status: 'moonshot',
            intuition: 'Decompose multi-band geophysical rasters into physical anomaly/contrast endmembers before segmentation, analogous to Spectral Mixture Analysis + NDFI in CODED.',
            connection: 'Moonshot: fault-specific geophysical signatures (endmembers) can be isolated from background variations via linear unmixing. Feed unmixed weights to model.',
            evidence: 'Moonshot: requires endmember extraction (PCA/ICA), physical validation (do faults have consistent multi-band signature?)',
            reference: 'Planned experiment',
            connectedTo: ['geophysical-rasters', 'resnet18-unet', 'distance-tversky']
        },

        // ==================== CLUSTER 8: STRUCTURAL SETTING, ROBUST BREAKS & RIDGE THINNING ====================
        {
            id: 'fault-interaction-zones',
            label: 'Fault Interaction\nZones (FSS)',
            cluster: 'structural-thinning',
            status: 'moonshot',
            intuition: 'Great Basin permeability clusters in fault interaction zones, not on the middle of a range-front fault. Faulds & Hinz (2015, World Geothermal Congress; Nevada Bureau of Mines and Geology) found, among ~250 categorized fields, step-overs/relay ramps ~32%, terminations with horsetails 25%, intersections 22%, and mid-segment range-front faults ~1%. Faulds, Coolbaugh & Hinz (2021, NBMG Report 58) inventory those Nevada settings. Faulds et al. (Stanford Geothermal Workshop 2026) still rank step-overs first: ~39.6% of more than 1,430 mapped favorable-structural-setting polygons, ~27.5% of 403 known systems (≥37°C), and ~34% of ≥120°C training sites, against major normal-fault segments of ~0.6–2.2%.',
            connection: 'A soft strike prior, not a hard mask. N- to NE-striking faults (N0°E–N60°E) are the primary control for ~75% of fields, and the northwest Great Basin mode is NNE, orthogonal to extension (Faulds & Hinz 2015, citing Coolbaugh et al. 2002 and Faulds et al. 2004). Many NNE faults are barren, so strike only reweights discovery hypotheses. In the Nevada play-fairway local-permeability index, structural setting is 2× and slip-and-dilation tendency is 0.3×, because the tendency correlates weakly once most Quaternary faults are already well oriented (Faulds et al., DOE DE-EE0006731). New-fault labels may be continuations, splays, or parallel strands of a known system, which is exactly this geometry.',
            evidence: 'Literature prior, not a GEMS score. Faulds & Hinz 2015 (WGC): step-overs ~32%, terminations/horsetails 25%, intersections 22%, range-front ~1%; N0°E–N60°E faults control ~75% of fields. NBMG Report 58 (Faulds, Coolbaugh & Hinz 2021). Faulds et al. SGW 2026: step-overs ~39.6% of mapped FSS polygons. Play-fairway local permeability uses 2× structural setting and 0.3× slip-and-dilation tendency (DOE DE-EE0006731). None of these frequencies is a measured Tversky gain.',
            reference: 'docs/COMPETITION.md',
            connectedTo: ['distance-tversky', 'fault-holdout-cv', 'spectral-geometric-priors', 'oriented-ridge-nms']
        },
        {
            id: 'dem-wash-shoreline-fp',
            label: 'DEM Wash &\nShoreline FPs',
            cluster: 'structural-thinning',
            status: 'moonshot',
            intuition: 'Detrended elevation and its slope are official 100 m bands. Alluvial washes, Lake Lahontan and Lake Bonneville shorelines, and survey seams can imitate a scarp in elevation while gravity and magnetics stay continuous. A fault worth scoring should be a potential-field break, not a topographic edge alone.',
            connection: 'These lookalikes spend false-positive mass in the distance-weighted Tversky denominator (alpha 0.2) without raising matched truth. They are the DEM-specific case of linear confounders: a wash or paleoshoreline fails a multi-band break test even when the elevation step is sharp. No Lahontan/Bonneville mask is in the repo.',
            evidence: 'Moonshot. Official stack lists detrended elevation and slope (docs/COMPETITION.md). cross_channel_break_agreement in src/gems/spatial_coded.py already down-weights single-channel edges (rivers, survey seams) and does not encode pluvial shorelines. No measured false-positive rate for these landforms is claimed.',
            reference: 'src/gems/spatial_coded.py',
            connectedTo: ['linear-confounder-suppression', 'geophysical-rasters', 'multiband-chi2-break']
        },
        {
            id: 'anisotropic-robust-background',
            label: 'Robust Anisotropic\nBackground',
            cluster: 'structural-thinning',
            status: 'moonshot',
            intuition: 'A fault scarp must not set its own local mean or scale. The current Spatial-CODED residual uses an isotropic Gaussian mean and Gaussian standard deviation, so the scarp leaks into μ and σ and shrinks its own z-score. The proposed background is strike-elongated (long along the structure-tensor strike, short across strike) and two-pass: a first pass flags outliers, and the second estimates μ and scale with those pixels withheld.',
            connection: 'Robust scale is max(1.4826·MAD, IQR/1.349) with a positive floor so a flat window cannot explode the z-score. Residuals from that background are the input to the multi-band break test. This extends local_background_residual and multiscale_break_contrast; it is not a replacement and has no scored ablation.',
            evidence: 'Moonshot on top of src/gems/spatial_coded.py (isotropic Gaussian only). Structure-tensor strike comes from src/gems/lineament.py. No MAD/IQR background is implemented. Inspired by Zhu & Woodcock CCDC (2014) and Zhu et al. COLD (2020), which keep the stable state out of the disturbance estimate.',
            reference: 'src/gems/spatial_coded.py',
            connectedTo: ['local-background-residualization', 'structure-tensor', 'multiband-chi2-break']
        },
        {
            id: 'multiband-chi2-break',
            label: 'Multi-Band χ²\nBreak',
            cluster: 'structural-thinning',
            status: 'moonshot',
            intuition: 'Confirm a break only when DEM, gravity, and magnetics jump together. On the robust residual vector r, the regularized Mahalanobis statistic is D² = rᵀ (Σ + εI)⁻¹ r. A pixel is a candidate when D² exceeds the chi-square critical value at probability 0.99 with degrees of freedom equal to the channel count.',
            connection: 'Spatial analog of COLD, not a copy of its clock. Zhu et al. (2020, Remote Sensing of Environment) confirm a disturbance at chi-square probability 0.99, over six consecutive clear observations, with mean included angle below 45°. Here the count k is consecutive pixels along strike, and the 45° test is the step from pixel to pixel versus local strike. k is not tuned. CCDC (Zhu & Woodcock 2014) is the predecessor that used three consecutive observations. A DEM-only shoreline fails this test because gravity and magnetics do not move.',
            evidence: 'Moonshot. The repo has per-channel z-scores and a gradient-agreement fraction (cross_channel_break_agreement), not a regularized Mahalanobis gate and not an along-strike run-length. No GEMS omission or commission number is claimed for this test. COLD operating point: p = 0.99, six consecutive observations, mean included angle below 45° (Zhu et al. 2020).',
            reference: 'src/gems/spatial_coded.py',
            connectedTo: ['subpixel-unmixing', 'distance-tversky', 'oriented-ridge-nms']
        },
        {
            id: 'oriented-ridge-nms',
            label: 'Oriented Ridge\nThinning / NMS',
            cluster: 'structural-thinning',
            status: 'built-ready',
            intuition: 'After dual-threshold hysteresis, non-maximum suppression along the across-strike normal keeps a 1-pixel skeleton. The normal is the major eigenvector of the structure tensor (dominant gradient direction). A pixel survives only when its ridge response is the maximum along that normal, so parallel relay-ramp and horsetail strands are not dilated into one blob.',
            connection: 'The metric pays credit out to 3 pixels, but glued strands spend false-positive mass between traces that should stay separate. Isotropic Zhang–Suen thinning (src/gems/curved_continuation.py) and component pruning do not consult strike. Wu et al. FaultSeg3D (Geophysics, 2019) compare a fault-probability volume with thinned fault likelihood (Hale 2013; Wu & Hale 2016); this node is that thinning step, not a claim that the FaultSeg U-Net itself runs NMS.',
            evidence: 'Implemented in src/gems/postprocess.py as oriented_ridge_nms and postprocess_hysteresis_nms (PR #62), with the leak-free sweep in scripts/tune_ridge_nms.py. Hysteresis and small-component pruning landed in PR #54. redilate_radius 0 keeps a 1-pixel crest. No scored LOFO gain is claimed. The public skeleton numbers are on the Cluster 9 node. Structure-tensor coherence as an input feature remains ruled out.',
            reference: 'src/gems/postprocess.py',
            connectedTo: ['hysteresis-dual-threshold', 'skeleton-recall', 'steerable-filters']
        },
        {
            id: 'soft-triangular-supervision',
            label: 'Soft Triangular\nSupervision',
            cluster: 'structural-thinning',
            status: 'proven-win',
            intuition: 'Labels are 1 pixel wide. The official score uses a triangular kernel of radius 3 pixels (300 m at 100 m): weight w(d) = max(1 − d/3, 0), and matched truth at label pixel g is the max of p(x)·w(d(x,g)) for d ≤ 3. Training on hard 1-pixel overlap does not supply that neighborhood gradient.',
            connection: 'src/gems/distance_tversky.py supervises with that same kernel (core-only contributions, 3-pixel context halo, no wraparound) blended with ordinary Tversky. That is the scored distance-weighted loss, not a new trial: r18e20dt spatial LOFO 0.1550. An auxiliary distance-to-fault head is optional and is not a separate trained output; distance maps currently reweight the loss rather than adding a second head.',
            evidence: 'Same measured result as Distance-Weighted Tversky Loss: r18e20dt spatial LOFO 0.1550 (PR #49). Kernel defaults radius_pixels = 3 in src/gems/metric.py and src/gems/distance_tversky.py. No additional score is claimed for an auxiliary head.',
            reference: 'src/gems/distance_tversky.py',
            connectedTo: ['distance-weighted-loss', 'buffer-stratum-audit', 'resnet18-unet', 'oriented-ridge-nms']
        },

        // ==================== CLUSTER 9: FRONTIER EXTERNAL DATA & 1-PX TOPOLOGY ====================
        // 16 cross-cluster edges: Cluster 8 (Wu/Faulds/Zhu), Cluster 7 (Bullock audit),
        // ensembles/CV (lofo-ensembling, spatial-cv, fault-holdout-cv, leak-free-lofo),
        // and Clusters 1–2 (metric and geology). Six internal edges keep the filtered cluster linked.
        {
            id: 'cv-lb-zero-buffer',
            label: 'CV vs LB Scale\n& Zero-Buffer Mask',
            cluster: 'frontier',
            status: 'verified',
            intuition: 'Local spatial LOFO and the live leaderboard are different tasks. src/gems/metric.py scores the official Distance-Weighted Tversky formula (α=0.2, β=0.8, triangular radius R=3 px = 300 m). Our best local number, 0.1767, is spatial leave-one-fold-out on held-out known USGS/INGENIOUS faults. The leaderboard scores only new expert-mapped faults.',
            connection: 'DrivenData thread 11516 (https://community.drivendata.org/t/11516): the known-fault mask is pixel-exact, identical to the training labels, in both rounds. A predicted pixel next to a known fault is fully penalized when it is far from new-fault truth. Thread 11516 also says a new-fault pixel can lie within 300 m of a known trace (a correction or modification). Thread 11536 (https://community.drivendata.org/t/11536): a new fault is any pixel not already in USGS/INGENIOUS, including a continuation, splay, or parallel strand. Known-fault prevalence in our raster is 60,894 pixels, 1.18% of 5,164,312 valid pixels (docs/AI_DISCLOSURE.md).',
            evidence: 'Status: Verified / Active. Metric identity is the code default in src/gems/metric.py, not a new fit. Local CV 0.1767 is ens_w1_4model_logit spatial LOFO (PR #61). Public leaderboard snapshot, Dec 1, 2026, 4:30 PM CT, is not a local CV score: #1 xiaofanhu 0.4867, #2 jataware-corp 0.4733, #3 dostrelic 0.4534, #4 damek 0.4525, #5 Mil2mi 0.4504, #12 Zanskar_Geothermal 0.4309, #50 0.4125, organizer baseline 0.0387. syntropydigital/gems-eval reports the same 0.0387 baseline on the board and a 0.305 random-patch local score for a map that redrew known faults.',
            reference: 'src/gems/metric.py',
            connectedTo: ['spatial-cv', 'fault-holdout-cv', 'buffer-stratum-audit', 'known-fault-halo', 'dinkelbach-hard-01']
        },
        {
            id: 'one-px-ridge-nms',
            label: '1-px Skeleton\n& Ridge NMS',
            cluster: 'frontier',
            status: 'built-ready',
            intuition: 'The public syntropydigital/gems-eval harness (https://github.com/syntropydigital/gems-eval) measured, on its own held-out-segment protocol, raw probabilities 0.088, then a top-2% binary map 0.106, then a 1-px skeleton of the top 5% at 0.132. The README states that lift as +49%. Putting a 3 px band back around the skeleton lost score. Those figures are their internal protocol (they exclude a 3 px buffer around retained known faults). They are not our spatial LOFO and not a DrivenData leaderboard score.',
            connection: 'The same thinning point Wu et al. make for FaultSeg3D: a thick probability band spends false-positive mass the triangular kernel does not pay back, because matched truth at each label pixel is a max over the kernel. PR #62 implements that step for our maps: oriented_ridge_nms keeps the crest along the across-strike normal after hysteresis, and redilate_radius 0 leaves the 1-pixel crest. It is queued for Window 1 assembly. No LOFO gain is claimed for the routine.',
            evidence: 'Status: Implemented (PR #62) / Queued for Window 1 assembly. Code: src/gems/postprocess.py (oriented_ridge_nms, postprocess_hysteresis_nms) and scripts/tune_ridge_nms.py. Public comparison: https://github.com/syntropydigital/gems-eval (EfficientNet-B3 25 ep held-out DTI 0.088; skeleton of top 5% 0.132). Our spatial LOFO numbers are unchanged.',
            reference: 'src/gems/postprocess.py',
            connectedTo: ['oriented-ridge-nms', 'soft-triangular-supervision', 'cv-lb-zero-buffer', 'dinkelbach-hard-01']
        },
        {
            id: 'dinkelbach-hard-01',
            label: 'Dinkelbach Hard\n0/1 Binarization',
            cluster: 'frontier',
            status: 'active',
            intuition: 'munimtechnologies/gems-fault-mapping (https://github.com/munimtechnologies/gems-fault-mapping) and the write-up at https://dev.to/munimv2/what-the-doe-gems-prize-metric-actually-rewards-and-a-free-local-scorer-4054 argue that hard 0/1 maps are near-optimal for Distance-Weighted Tversky. Dinkelbach on the ratio marks a pixel when its probability exceeds 0.2 times the target score (α=0.2, β=0.8). At a target of 0.4 that cutoff is 0.08. Soft probability spread pays the false-positive term on every off-trace pixel.',
            connection: 'Our measured hard decision is the LOFO logit blend in src/gems/ensemble_blend.py (PR #61): spatial LOFO mean 0.1767, full-data threshold 0.3915, weights r18e20 0.2, r18e20dt 0.2, cnxv2e15 0.4, cnxv2e15dt 0.2, temperatures left at 1. That threshold was swept on known-fault folds. It is not the Dinkelbach cutoff for 0.1767, and we have not scored a Dinkelbach-threshold submission. Window 1–3 assembly can apply the hard 0/1 rule after the logit blend and the 1-px ridge thin.',
            evidence: 'Status: Active for Window 1–3 submissions. Verified local score remains 0.1767 (ens_w1_4model_logit). The 0.2 × score rule is the public write-up, not a number we have submitted. The 4-model temperature grid (~3.2 h) stayed deferred past the Dec 1, 6:00 PM CT Window 1 cutoff.',
            reference: 'src/gems/ensemble_blend.py',
            connectedTo: ['lofo-ensembling', 'leak-free-lofo', 'distance-tversky']
        },
        {
            id: 'lidar-3dep-10m',
            label: '10 m 3DEP Lidar\nDerivatives',
            cluster: 'frontier',
            status: 'in-progress',
            intuition: 'New-fault labels were drawn on the 1 m GeoDAWN/3DEP lidar the competition distributes (docs/COMPETITION.md). Hermant, Kiersnowski & Bellanger (Stanford Geothermal Workshop 2025, https://pangea.stanford.edu/ERE/db/GeoConf/papers/SGW/2025/Hermant.pdf) trained on ~10 m USGS 3DEP elevation, slope only where that elevation is lidar-derived, and Sentinel-2 B8A near-infrared resampled to 10 m. Their labels used a 50 m buffer on 10 m pixels.',
            connection: 'Wave 3 track GEM-19, in progress, builds multi-azimuth hillshades, slope, profile curvature, TPI/openness, and 10 m structure-tensor coherence on 10 m 3DEP DEMs, then aggregates onto the 100 m contest grid with scarp-preserving p95 and max summaries. A wash or paleoshoreline that is only an elevation step still fails the multi-band break test. No CV score exists for these channels.',
            evidence: 'Status: In Progress (Wave 3). No local CV and no leaderboard score. The fetch and raster code are not on main. Hermant et al. 2025 is the published 10 m lidar + slope + Sentinel-2 NIR precedent. Official detrended elevation and slope remain the 100 m bands already in the feature stack.',
            reference: 'docs/SOURCES.md',
            connectedTo: ['geophysical-rasters', 'dem-wash-shoreline-fp', 'multiband-chi2-break', 'macrostrat-map-faults']
        },
        {
            id: 'macrostrat-map-faults',
            label: 'Macrostrat Faults\nCC BY 4.0',
            cluster: 'frontier',
            status: 'in-progress',
            intuition: 'The Dec 1 leaderboard snapshot places jataware-corp at #2 with 0.4733. That entry is the DARPA CriticalMAAS team (https://github.com/DARPA-CRITICALMAAS), whose public work extracts features from published geologic maps. External data is encouraged when we hold the rights for competition use and sponsor evaluation (docs/STRATEGY.md). Macrostrat (https://macrostrat.org/about, tiles at https://tiles.macrostrat.org/) licenses its integrated geologic-map services CC BY 4.0 and asks for attribution to Macrostrat and the original map sources.',
            connection: 'Wave 3 track GEM-20, in progress, fetches Macrostrat type=fault lines that extend past USGS Qfaults, rasterizes them on the 100 m grid, drops pixels that are already known faults, and applies the 3 px metric decay. Those lines are a bedrock prior for interaction zones and tip extensions. They are not hidden labels. Provenance goes in docs/EXTERNAL_DATA_LEDGER.md before any training run. The ledger row is not on main yet. No CV score exists.',
            evidence: 'Status: In Progress (Wave 3). License check: Macrostrat states CC BY 4.0 on https://macrostrat.org/about. Leaderboard rank #2 / 0.4733 is the Dec 1, 4:30 PM CT snapshot, not our score. CriticalMAAS repository uncharted-ta1 describes automated extraction and georeferencing of geologic maps.',
            reference: 'docs/STRATEGY.md',
            connectedTo: ['fault-interaction-zones', 'distance-transform', 'known-fault-halo']
        },
        {
            id: 'known-fault-halo',
            label: 'Known-Fault Halo\nvs Final Round',
            cluster: 'frontier',
            status: 'guardrail',
            intuition: 'Known-fault pixels (1.18% of the valid raster) are masked with zero buffer, and thread 11516 allows new-fault truth within 300 m of those traces. A 1–2 px ring can therefore catch real re-traces and tip extensions. The same ring is a full false positive wherever no new-fault pixel exists: the organizer said the buffer does not apply to known faults. Dec 1 reconnaissance saw roughly 60 public entries packed in a 0.40–0.43 band. A halo is one plausible contributor to that pack. It is not a measured attribution.',
            connection: 'Final-round prizes are paid after experts revise the new-fault labels. A ring that only copies the training traces will move when those labels move. Submissions stay on signals a geologist can check: 10 m lidar scarps, Macrostrat bedrock faults, the multi-backbone logit blend, and 1-px across-strike thinning. The buffer-stratum audit and the map-area ratio are the local checks that a ring is inflating predicted area.',
            evidence: 'Status: Strategic Guardrail. No halo ablation has been scored. Organizer geometry is thread 11516 (pixel-exact mask; near-fault predictions fully penalized when they miss new-fault truth; new-fault pixels may lie within 300 m) and thread 11536 (continuations, splays, and parallel strands count). Final-round label changes are recorded in docs/COMPETITION.md.',
            reference: 'docs/COMPETITION.md',
            connectedTo: ['buffer-stratum-audit', 'map-area-bias', 'fault-interaction-zones']
        }
    ]
};

// Winning path: nodes that contributed to 0.1613
const winningPath = [
    'distance-tversky',
    'spatial-cv',
    'leak-free-lofo',
    'resnet18-unet',
    'tversky-loss',
    'epoch-scaling',
    'distance-weighted-loss',
    'lofo-ensembling'
];
