# Final submission runbook (Dec 2026)

Safe cutoff: **2026-12-03 22:00 UTC (4:00 PM CT)**, the earlier of the two
published deadlines. Uploading, rule acceptance and the §1.3/§1.4
eligibility certification are the entrant's own steps; nothing here does them.

## Why this plan

The box queue has been silent since mid-October and cannot drain before the
cutoff, so the final pick rests on evidence already measured plus one fast,
honest confirmation run.

| Evidence | Reference U-Net (5 epochs) | ResNet-18 U-Net, 20 epochs (`configs/resnet18_fold0.yaml`) |
|---|---:|---:|
| Spatial fold 0, buffer 16, raw | 0.1031 (2026-10-09, CPU box) | **0.1478** (2026-09-23, MPS) |
| Spatial 5-fold pooled / raw mean | 0.0967 / 0.0963 | not yet measured |
| Spatial 5-fold LOFO-calibrated mean | 0.1230 (helped 5 of 5 folds) | not yet measured |

Both are ResNet-18 U-Nets with Tversky loss; the 20-epoch recipe differs only
in epochs (20 vs 5) and a milder crop (scale 0.8–1.0 vs 0.5–1.0). The fold-0
gap (+0.045) is about 4.5× the reference's fold std, but it is one fold and
one seed, so the sprint measures all five folds before choosing.

The LOFO threshold is held-out evidence (each fold's cut is fitted on the
other four), and it lifted the reference on every spatial fold (+0.027 mean)
and on average on the fault and trace views too. The final cut is refitted on all five
folds of the chosen model, because a new model has its own output scale.

## Run it (training Mac, M4 Pro / MPS)

From the GEMS-CONTEST checkout that holds `data/raw/` (the four files from the
competition's data tab at https://www.drivendata.org/competitions/306/competition-doe-gems/):

```bash
git fetch origin
git checkout claude/project-thread-u6ehx8
git pull
uv sync --extra ml --extra cpu --extra dev --frozen
FAULT=1 bash scripts/final_sprint.sh
```

`FAULT=1` adds the complete-fault view as a non-regression check (five more
fold trains); drop it if time is short. The script is resumable: rerun the
same command after any interruption and finished folds are skipped.

It writes, all gitignored:

- `submissions/final-r18e20.tif`: raw probabilities, trained on all known faults
- `submissions/final-r18e20-thr.tif`: the same map binarized at the all-folds cut
- `runs/r18e20-summary.json` and the printed **FINAL SPRINT SUMMARY**

## Decide

| Summary says | Upload |
|---|---|
| `MODEL: CLEAR WIN`, threshold helped ≥ 4 of 5 folds | `submissions/final-r18e20-thr.tif` |
| `MODEL: CLEAR WIN`, threshold helped ≤ 3 of 5 folds | `submissions/final-r18e20.tif` |
| `MODEL: NOT CLEAR` | rerun with the incumbent: `bash scripts/final_sprint.sh configs/reference_unet.yaml ref5`, then apply the same threshold rule |

If `FAULT=1` ran, a candidate whose fault-view raw mean falls clearly below the
incumbent's 0.0455 is a warning against it even on a spatial win.

Last-resort fallback if nothing above finishes: `submissions/full-map-v1.tif`
from 2026-09-23 (the same 20-epoch recipe trained on all faults, template
validator passed, SHA256 `cd34abbd0b8b44feb371e34effc26dc29a73f5c3776dc69995d8beeb6f1c181b`).

## After the run

Paste the printed summary into the thread; that is enough to decide. For the
record, commit only the small score files (never rasters), in the layout
`scripts/audit_results.py` expects:

```bash
mkdir -p results/runs/r18e20-spatial-b16/scores results/runs/r18e20-final
cp runs/r18e20-spatial-b16/scores/spatial.json runs/r18e20-spatial-b16/scores/lofo-spatial.json \
   results/runs/r18e20-spatial-b16/scores/
cp runs/r18e20-summary.json runs/final-r18e20-thr.json results/runs/r18e20-final/
# only if FAULT=1 ran:
mkdir -p results/runs/r18e20-fault-b16/scores
cp runs/r18e20-fault-b16/scores/fault.json runs/r18e20-fault-b16/scores/lofo-fault.json \
   results/runs/r18e20-fault-b16/scores/
git add results/runs
git commit -m "Final sprint scores (r18e20)"
git push
```

Then log the uploaded file's SHA256 and leaderboard score in
`docs/EXPERIMENT_LOG.md`.
