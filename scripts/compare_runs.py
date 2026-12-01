"""Is run B really better than run A? Paired bootstrap on the same dev examples.

Run from the repo root, after scripts/evaluate_dev.py has scored both runs on the same split:
    python scripts/compare_runs.py kbbert_d1 kbbert_d4
    python scripts/compare_runs.py kbbert_d1 kbbert_d4 --split all

Resamples the dev examples 2,000 times and recomputes B − A on each resample. Because both runs
are scored on the same resampled examples, this is much tighter than comparing two separate CIs.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_dev import ROOT, load_dev, metrics  # noqa: E402


def load_scores(name):
    path = ROOT / "results" / "runs" / name / "scores.jsonl"
    return {r["id"]: r["score"] for r in map(json.loads, open(path, encoding="utf-8"))}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("a", help="run name, e.g. kbbert_d1")
    ap.add_argument("b", help="run name, e.g. kbbert_d4")
    ap.add_argument("--split", choices=["test", "all"], default="all")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    dev = load_dev(ROOT / "data", args.split)
    sa, sb = load_scores(args.a), load_scores(args.b)
    assert {r["id"] for r in dev} <= sa.keys() & sb.keys(), "both runs must be scored on this split"
    gold = np.array([r["score"] for r in dev])
    good = np.array([r["label"] == "good" for r in dev])
    pa = np.array([sa[r["id"]] for r in dev])
    pb = np.array([sb[r["id"]] for r in dev])

    rng = np.random.default_rng(args.seed)
    diffs = []
    for _ in range(args.n):
        i = rng.integers(0, len(dev), len(dev))
        if good[i].all() or not good[i].any():
            continue
        (s_a, a_a), (s_b, a_b) = metrics(gold[i], pa[i], good[i]), metrics(gold[i], pb[i], good[i])
        diffs.append((s_b - s_a, a_b - a_a))
    diffs = np.array(diffs)
    (s_a, a_a), (s_b, a_b) = metrics(gold, pa, good), metrics(gold, pb, good)

    print(f"{args.b} − {args.a} on {args.split} ({len(dev)} examples, {len(diffs)} paired resamples)\n")
    print("| metric | A | B | B − A (95% CI) | share of resamples where B ≤ A |")
    print("|---|---|---|---|---|")
    for k, (name, x, y) in enumerate([("Spearman", s_a, s_b), ("ROC-AUC", a_a, a_b)]):
        lo, hi = np.percentile(diffs[:, k], [2.5, 97.5])
        print(f"| {name} | {x:.3f} | {y:.3f} | {y - x:+.3f} ({lo:+.3f} to {hi:+.3f}) | {np.mean(diffs[:, k] <= 0):.3f} |")
    print("\nIf the CI of B − A does not include 0, the difference is unlikely to be chance "
          "(for these examples; seed-to-seed variation is a separate question).")


if __name__ == "__main__":
    main()
