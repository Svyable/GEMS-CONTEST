# ANNA fault transfer: negative-control receipt and proposed gate

2026-11-29. Source: [ANNA](https://github.com/the-puzzler/ANNA); [Frontier Lab pilot branch](https://github.com/Svyable/frontier-lab/tree/research/anna-transfer-pilot-2026-11-29/experiments/anna-transfer-pilot). AI-generated experiment code and analysis. No new external data, competition data, checkpoints or submission assets used or committed. No paid compute.

Synthetic six-feature fault classification with curved labels, four training and four held-out domains, nuisance reverses on holdout. Eight paired seeds, 200 equal updates, baseline vs ANNA vs random neighbors. Mean holdout domain F1: baseline 0.04000, ANNA 0.04045, random 0.03556. ANNA minus baseline paired exploratory bootstrap 95% interval [-0.00365, 0.00373]. Recall 0.08885 vs 0.09025; effective rank 1.5203 vs 1.4560; training runtime ~0.131s vs 0.372s per seed. No robust gain. Not real GEMS performance; F1 is not the official distance-weighted Tversky metric.

## Decision: do not promote before submission

Existing validation/submission pipeline remains untouched. Do not trade deadline-critical work for a speculative regularizer. If real-data experiment is feasible without risking submission:
- Freeze existing spatial/component fold manifests and official input fingerprints. No random-pixel split, no test-label leakage, no leaderboard tuning.
- Same model, init, data, augmentations, threshold-fit protocol, seed and batch order: baseline, ANNA, random-neighbor control. Compute neighbor pool within training batches only; preserve rare fault pixels. Record actual runtime, memory, objective gradients and embedding effective rank; match wall-clock budget as well as steps.
- Freeze lambda/k and threshold using calibration folds alone. Primary metric existing 300 m distance-weighted Tversky (alpha=.2, beta=.8); report region-level recall, false positives, worst-fold degradation and paired spatial-block uncertainty. Gate candidate at >=0.01 absolute improvement, paired interval lower bound >0, no worst-fold loss >0.01; otherwise keep baseline. Treat insufficient folds as unverified.
- Record immutable config and hashes, seed results, failures, and AI disclosure. Rules and prize eligibility remain separate and must be verified.
