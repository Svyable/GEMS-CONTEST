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
            evidence: 'ens_r18_r18dt_mean: 0.1613 LOFO, helped 5/5 folds. Best measured result.',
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
