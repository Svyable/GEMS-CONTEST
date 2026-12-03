# Final submission runbook (Dec 2026)

Safe cutoff: **2026-12-03 22:00 UTC (4:00 PM CT)**, the earlier of the two
published deadlines. Uploading, rule acceptance and the §1.3/§1.4
eligibility certification are the entrant's own steps; nothing here does them.

## Dec 3 status: measured ladder (read this first)

The Dec 1 two-Mac sprint measured the 5-fold spatial CV (buffer 16) for four
models plus blends. The numbers below are recorded in
`docs/data/progress.json` (PR #65); the per-run score JSONs were **not**
committed to `results/runs/`, so they are dashboard-recorded Mac measurements,
not yet in the auditable layout `scripts/audit_results.py` expects. Commit
them after the upload (see "After the run").

| Model / blend | Spatial raw mean | Spatial LOFO mean | LOFO helped | Full-map GeoTIFF |
|---|---:|---:|---|---|
| Reference U-Net (incumbent) | 0.0963 | 0.1230 | 5/5 | via `final_day.py` |
| `r18e20` ResNet-18 20ep Tversky | 0.1351 | 0.1465 | 4/5 | `final-r18e20-thr.tif` validated |
| `r18e20dt` Distance-Tversky | 0.1416 | 0.1550 | 4/5 | `final-r18e20dt-thr.tif` validated |
| 2-model mean (`r18e20`+`r18e20dt`) | 0.1340 | 0.1613 | 5/5 | **`final-w1-ens-r18-r18dt-thr.tif` validated — recommended upload** |
| `cnxv2e15dt` ConvNeXtV2 DT | 0.1475 | 0.1652 | 5/5 | `final-cnxv2e15dt.tif` complete (SHA `a362c2b0…`, cut 0.036) |
| `cnxv2e15` ConvNeXtV2 | 0.1545 | 0.1668 | 5/5 | was still training Dec 1 — confirm on the Mac |
| 4-model mean | 0.1355 | 0.1689 | 5/5 | pending `cnxv2e15` full-map |
| 4-model LOFO logit blend | — | **0.1767** | 5/5 | score-only; no GeoTIFF yet |

4-model logit details (PR #61, `gems.ensemble_blend.fit_lofo_blend`,
`calibrate_temperature=false` — the ~3.2 h temperature grid was deferred):
full-data weights `r18e20=0.2, r18e20dt=0.2, cnxv2e15=0.4, cnxv2e15dt=0.2`,
unit temperatures, full-data threshold 0.3915. It beats the 4-model mean
(0.1689) and the 2-model mean (0.1613) on all 5 folds, but it cannot be
uploaded until a blended full-map GeoTIFF is built and validated.

Validated upload files already on the Macs (validator OK, gitignored):

- **Recommended now:** `submissions/final-w1-ens-r18-r18dt-thr.tif`,
  SHA256 `b5f688f8f08ac95e35a995ac9bfe175a2288459e648d76c66984edb279e465bf`,
  threshold 0.5006, 3.82% positive.
- Raw blend twin: `submissions/final-w1-ens-r18-r18dt.tif`,
  SHA256 `02b50634512357cd27c868b83403212ce40b49d8011d285fa0eaf5a971702dfe`.
- `submissions/final-r18e20dt-thr.tif`,
  SHA256 `dac563a677fe92c7fc0c9582ff35a5b917228cf38ab7464f5e4b3315b52875cb`,
  threshold 0.044, 6.87% positive.
- `submissions/final-r18e20-thr.tif`,
  SHA256 `12750a144fa076cbb40abc4057842f91102243a6b3b4a14a585ba742e89330db`,
  threshold 0.17, 5.89% positive.

Wave 3 inputs (10 m 3DEP derivatives, Macrostrat faults, ridge-NMS assembly)
have **no CV score** — do not submit them blind. The Dec 1 public-leaderboard
snapshot (rank 1 at 0.4867, rank 50 at 0.4125) scores new expert faults with
known-fault masking and is not comparable to local spatial LOFO; treat it as
scale context only.

### Dec 3 decision

1. **Upload the recommended 2-model thresholded blend** unless step 2
   finishes with time to spare. It is the best *validated file that exists*.
2. **Upgrade only if** the `cnxv2e15` full-map finished: build the 4-model
   logit blend GeoTIFF, validate it, and upload that instead (LOFO 0.1767).
   Confirm the Mac run-dir names first (`ls runs/`); the command shape is:

   ```bash
   uv run python scripts/finalize_ensemble.py \
     --model name=r18e20,oof=runs/r18e20-spatial-b16,full=submissions/final-r18e20.tif \
     --model name=r18e20dt,oof=runs/r18e20dt-spatial-b16,full=submissions/final-r18e20dt.tif \
     --model name=cnxv2e15,oof=runs/cnxv2e15-spatial-b16,full=submissions/final-cnxv2e15.tif \
     --model name=cnxv2e15dt,oof=runs/cnxv2e15dt-spatial-b16,full=submissions/final-cnxv2e15dt.tif \
     --fold-map data/processed/cv-spatial-v1.tif \
     --truth data/raw/existing_faults.tif \
     --blend-mode logit \
     --out-prefix submissions/final-ens4-logit
   uv run python scripts/validate_submission.py \
     --submission submissions/final-ens4-logit-thr.tif \
     --template data/raw/example_submission.tif
   ```

   Do **not** add `--calibrate-temp` today (the grid alone is ~3.2 h).
   If the fitted weights differ materially from 0.2/0.2/0.4/0.2, stop and
   keep the recommended file — the 0.1767 was measured at those weights.
3. If neither file can be found on the Macs, fall back to the original
   sprint below (`FAULT=1 bash scripts/final_sprint.sh` from `main`), then
   to `submissions/full-map-v1.tif` (2026-09-23, SHA256
   `cd34abbd0b8b44feb371e34effc26dc29a73f5c3776dc69995d8beeb6f1c181b`).

## Why this plan (original Dec 1 sprint)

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
git checkout main
git pull
uv sync --extra ml --extra cpu --extra dev --frozen
FAULT=1 bash scripts/final_sprint.sh
```

(Use `main`: the sprint landed there in #48 and `main` also carries the TTA
wiring from #51. The old `claude/project-thread-u6ehx8` branch is behind
`main` and must not be used for the submission.)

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
`scripts/audit_results.py` expects. This applies to **all** Dec 1 sprint
models (`r18e20`, `r18e20dt`, `cnxv2e15`, `cnxv2e15dt`) and the ensemble
summaries — today they exist only as `docs/data/progress.json` summaries:

```bash
for m in r18e20 r18e20dt cnxv2e15 cnxv2e15dt; do
  mkdir -p results/runs/$m-spatial-b16/scores
  cp runs/$m-spatial-b16/scores/spatial.json runs/$m-spatial-b16/scores/lofo-spatial.json \
     results/runs/$m-spatial-b16/scores/ 2>/dev/null || echo "check $m run-dir name with: ls runs/"
done
mkdir -p results/runs/r18e20-final
cp runs/r18e20-summary.json runs/final-r18e20-thr.json results/runs/r18e20-final/
# only if FAULT=1 ran:
mkdir -p results/runs/r18e20-fault-b16/scores
cp runs/r18e20-fault-b16/scores/fault.json runs/r18e20-fault-b16/scores/lofo-fault.json \
   results/runs/r18e20-fault-b16/scores/
git add results/runs
git commit -m "Final sprint scores (Dec 1 Mac sprint)"
git push
```

Then log the uploaded file's SHA256 and leaderboard score in
`docs/EXPERIMENT_LOG.md`.
