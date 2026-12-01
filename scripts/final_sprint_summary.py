#!/usr/bin/env python3
"""Compare a final-sprint candidate's spatial CV with the committed incumbent.

Reads the candidate's pooled spatial score (``score_cv.py`` output) and LOFO
threshold file, and the committed reference U-Net (ref-b16) equivalents, then
prints one verdict block for the final-submission decision:

* MODEL: CLEAR WIN when the candidate's stitched pooled spatial score beats the
  incumbent's by more than 1.5 x the larger per-fold std (the repo gate's
  margin at one trial); otherwise NOT CLEAR, and the incumbent stands.
* THRESHOLD: the candidate's LOFO-calibrated mean vs its raw mean, with how
  many folds the held-out threshold helped.

Protocol mismatches (fold map or truth SHA256) are hard errors: the numbers
would not be comparable. This prints evidence; the choice of what to upload
stays with the entrant.

usage: final_sprint_summary.py --candidate-score runs/gate/TAG-b16/spatial.json \
    --candidate-lofo runs/TAG-spatial-b16/scores/lofo-spatial.json [--output-json F]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
REF_SCORE = REPO / "results/runs/ref-cv-spatial-full/spatial.json"
REF_LOFO = REPO / "results/runs/ref-cv-spatial-full/lofo-spatial.json"
MARGIN_FACTOR = 1.5  # verification.py margin, 1 + 0.5*log2(1 + 1), for one trial


def summarize(ref_score: dict, ref_lofo: dict, cand_score: dict, cand_lofo: dict) -> dict:
    for key in ("fold_map_sha256", "truth_sha256"):
        a = ref_score["evaluation_protocol"][key]
        b = cand_score["evaluation_protocol"][key]
        if a != b:
            raise ValueError(f"{key} differs (incumbent {a[:12]} vs candidate {b[:12]})")
    if ref_score["scheme"] != "spatial" or cand_score["scheme"] != "spatial":
        raise ValueError("both score files must be spatial")
    margin = MARGIN_FACTOR * max(ref_score["macro_std"], cand_score["macro_std"])
    delta = cand_score["aggregate_score"] - ref_score["aggregate_score"]
    helped = sum(f["calibrated_score"] > f["raw_score"] for f in cand_lofo["folds"])
    return {
        "incumbent": {
            "pooled": ref_score["aggregate_score"],
            "raw_mean": ref_lofo["raw_mean"],
            "lofo_calibrated_mean": ref_lofo["calibrated_mean"],
        },
        "candidate": {
            "pooled": cand_score["aggregate_score"],
            "raw_mean": cand_lofo["raw_mean"],
            "raw_std": cand_lofo["raw_std"],
            "lofo_calibrated_mean": cand_lofo["calibrated_mean"],
            "lofo_thresholds": [f["threshold"] for f in cand_lofo["folds"]],
            "per_fold_raw": [f["raw_score"] for f in cand_lofo["folds"]],
        },
        "pooled_delta": delta,
        "margin": margin,
        "model_verdict": "CLEAR WIN" if delta > margin else "NOT CLEAR",
        "threshold_delta": cand_lofo["calibrated_mean"] - cand_lofo["raw_mean"],
        "threshold_helped_folds": f"{helped} of {len(cand_lofo['folds'])}",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--candidate-score", required=True)
    parser.add_argument("--candidate-lofo", required=True)
    parser.add_argument("--incumbent-score", default=str(REF_SCORE))
    parser.add_argument("--incumbent-lofo", default=str(REF_LOFO))
    parser.add_argument("--output-json")
    args = parser.parse_args()

    def load(path: str) -> dict:
        return json.loads(Path(path).read_text())

    try:
        out = summarize(
            load(args.incumbent_score),
            load(args.incumbent_lofo),
            load(args.candidate_score),
            load(args.candidate_lofo),
        )
    except ValueError as exc:
        raise SystemExit(f"NOT COMPARABLE: {exc}") from exc
    inc, cand = out["incumbent"], out["candidate"]
    print("=== FINAL SPRINT SUMMARY (spatial CV, buffer 16) ===")
    print(
        f"incumbent pooled {inc['pooled']:.4f}  raw {inc['raw_mean']:.4f}  "
        f"LOFO {inc['lofo_calibrated_mean']:.4f}"
    )
    print(
        f"candidate pooled {cand['pooled']:.4f}  raw {cand['raw_mean']:.4f}  "
        f"LOFO {cand['lofo_calibrated_mean']:.4f}"
    )
    print(
        f"MODEL: {out['model_verdict']} (pooled delta {out['pooled_delta']:+.4f}, "
        f"margin {out['margin']:.4f})"
    )
    print(
        f"THRESHOLD: LOFO minus raw {out['threshold_delta']:+.4f}, helped "
        f"{out['threshold_helped_folds']} folds"
    )
    if args.output_json:
        Path(args.output_json).write_text(json.dumps(out, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
