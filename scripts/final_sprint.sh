#!/bin/bash
# Final-submission sprint (Dec 2026): one resumable command on the training Mac.
#
# usage: bash scripts/final_sprint.sh [CONFIG] [TAG]
#   CONFIG defaults to configs/resnet18_fold0.yaml (20-epoch ResNet-18 U-Net;
#          the fold comes from CLI flags, the file name is historical)
#   TAG    defaults to r18e20
#   FAULT=1 also trains + scores the fault-discovery view (non-regression check)
#
# Stages (each skips work already done, so a rerun resumes):
#   1. check inputs and the spatial fold map against the committed SHA256
#   2. 5-fold spatial CV at buffer 16 (same protocol as the ref-b16 incumbent)
#   3. pooled score + LOFO threshold calibration
#   4. train on all known faults -> submissions/final-TAG.tif (self-validated)
#   5. all-folds threshold -> submissions/final-TAG-thr.tif
#   6. validate both rasters against the template; print the decision summary
#
# Nothing here uploads anything. Raw data and submission GeoTIFFs stay local
# (both are gitignored); only the small score JSONs are worth committing.
set -eo pipefail
cd "$(dirname "$0")/.."
CFG=${1:-configs/resnet18_fold0.yaml}
TAG=${2:-r18e20}
export GEMS_WORKSPACE="$PWD" QUEUE_DIR="$PWD/scripts/queue"
RAW=data/raw
FEAT=$RAW/gems-geodawn-numerical-features.tif
LAB=$RAW/existing_faults.tif
TPL=$RAW/example_submission.tif
FMAP=data/processed/cv-spatial-v1.tif
FMAP_SHA=4d690ed4c69e4c86daf6df2e526cc92691d1074efc51d52ad09a98693ee519bb
FAULT_FMAP=data/processed/cv-fault-v1.tif
FAULT_FMAP_SHA=e793e03a900f6d4e0523994c5b5dbe412b7b19f5a84ae9f0d9d4ff1200466223
LABELS_SHA=7ba308ccdc4418b31a178f4f1ef21aaa6e152e4028f2f6f64b01f7eb25ae4093

# The fold trainer's memory gate reads /proc/meminfo, which macOS lacks.
if [ ! -r /proc/meminfo ]; then
  FAKE="${TMPDIR:-/tmp}/gems-meminfo"
  echo "MemAvailable: 999999999 kB" > "$FAKE"
  export GEMS_MEMINFO="$FAKE"
fi

sha() { uv run python -c "import sys; from gems.data import sha256_file; print(sha256_file(sys.argv[1]))" "$1"; }
stage() { echo; echo "=== $(date +%T) $* ==="; }

stage "1/6 inputs"
for f in "$FEAT" "$LAB" "$TPL"; do
  [ -f "$f" ] || { echo "missing $f (download it from DrivenData into $RAW/)"; exit 2; }
done
[ "$(sha "$LAB")" = "$LABELS_SHA" ] || { echo "labels SHA256 differs from data/manifests/official.json"; exit 2; }
if [ ! -f "$FMAP" ]; then
  uv run python scripts/build_cv_manifest.py --features "$FEAT" --labels "$LAB" \
    --scheme spatial --output-prefix data/processed/cv-spatial-v1
fi
[ "$(sha "$FMAP")" = "$FMAP_SHA" ] || { echo "$FMAP differs from the incumbent's fold map; scores would not be comparable"; exit 2; }
echo "inputs OK"

RUN=runs/$TAG-spatial-b16
stage "2/6 spatial CV ($CFG)"
bash scripts/queue/train_folds.sh "$RUN" "$CFG" spatial "$FMAP" 16

stage "3/6 score + LOFO threshold"
bash scripts/queue/score_view.sh "$RUN" spatial "$FMAP" "runs/gate/$TAG-b16"

if [ "${FAULT:-0}" = "1" ]; then
  stage "3b fault-discovery view"
  if [ ! -f "$FAULT_FMAP" ]; then
    uv run python scripts/build_cv_manifest.py --features "$FEAT" --labels "$LAB" \
      --scheme fault --output-prefix data/processed/cv-fault-v1
  fi
  [ "$(sha "$FAULT_FMAP")" = "$FAULT_FMAP_SHA" ] || { echo "$FAULT_FMAP differs from the incumbent's"; exit 2; }
  bash scripts/queue/train_folds.sh "runs/$TAG-fault-b16" "$CFG" fault "$FAULT_FMAP" 16
  bash scripts/queue/score_view.sh "runs/$TAG-fault-b16" fault "$FAULT_FMAP" "runs/gate/$TAG-b16"
fi

OUT=submissions/final-$TAG.tif
stage "4/6 train on all known faults -> $OUT"
mkdir -p submissions
if [ ! -f "$OUT" ]; then
  TTA_ARG=""
  [ -n "${TTA:-}" ] && TTA_ARG="--tta $TTA"
  uv run python scripts/train_full_map.py --features "$FEAT" --labels "$LAB" --template "$TPL" \
    --config "$CFG" --output "$OUT" --metrics-json "runs/final-$TAG.json" $TTA_ARG
fi

THR=submissions/final-$TAG-thr.tif
stage "5/6 all-folds threshold -> $THR"
uv run python scripts/finalize_threshold.py --run-dir "$RUN" --fold-map "$FMAP" --truth "$LAB" \
  --full-map "$OUT" --output "$THR" --output-json "runs/final-$TAG-thr.json"

stage "6/6 validate + summary"
uv run python scripts/validate_submission.py --submission "$OUT" --template "$TPL"
uv run python scripts/validate_submission.py --submission "$THR" --template "$TPL"
echo "raw       $OUT  sha256 $(sha "$OUT")"
echo "threshold $THR  sha256 $(sha "$THR")"
uv run python scripts/final_sprint_summary.py \
  --candidate-score "runs/gate/$TAG-b16/spatial.json" \
  --candidate-lofo "$RUN/scores/lofo-spatial.json" \
  --output-json "runs/$TAG-summary.json"
if [ -f "runs/gate/$TAG-b16/fault.json" ]; then
  uv run python -c "import json,sys; d=json.load(open(sys.argv[1])); r=json.load(open(sys.argv[2])); print(f'FAULT VIEW: candidate raw {d[\"macro_mean\"]:.4f} vs incumbent {r[\"macro_mean\"]:.4f}')" \
    "runs/gate/$TAG-b16/fault.json" results/runs/ref-cv-fault-full/fault.json
fi
echo
echo "Done. Paste everything from 'FINAL SPRINT SUMMARY' down into the thread."
