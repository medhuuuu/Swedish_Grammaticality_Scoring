"""Where does a model go wrong? Error analysis on the 598 toy texts.

Run from the repo root, after scripts/evaluate_dev.py has scored the run on --split all:
    python scripts/error_analysis.py --run electra_8k --baseline baseline

Writes results/error_analysis.md with:
  1. how well the scores follow severity (1, 2 or 3 errors) and Spearman among poor texts only
  2. missed errors: poor texts the model scores highest
  3. false alarms: good texts the model scores lowest
  4. the baseline's worst misses on the test split, and what the model scores them now
  5. score by text length
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_data import categorise, error_parts  # noqa: E402
from evaluate_dev import ROOT, load_dev  # noqa: E402


def load_scores(name):
    path = ROOT / "results" / "runs" / name / "scores.jsonl"
    return {r["id"]: r["score"] for r in map(json.loads, open(path, encoding="utf-8"))}


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def types_of(r):
    return ", ".join(sorted({categorise(p) for p in error_parts(r["error"])})) if r.get("error") else "–"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--baseline", default="baseline", help="run scored on --split test")
    ap.add_argument("--top", type=int, default=12)
    args = ap.parse_args()

    dev = load_dev(ROOT / "data", "all")
    pred = load_scores(args.run)
    for r in dev:
        r["pred"] = pred[r["id"]]
    good = [r for r in dev if r["label"] == "good"]
    poor = [r for r in dev if r["label"] == "poor"]
    out = [f"# Error analysis: {args.run}", "",
           f"{len(dev)} toy texts ({len(good)} good, {len(poor)} poor). Gold scores: good ≈ 0.95, "
           "poor 0.0–0.55 by number and type of errors.", ""]

    # 1. Severity
    by_n = defaultdict(list)
    for r in poor:
        by_n[len(error_parts(r["error"])) if r.get("error") else "?"].append(r)
    rows = [["good", len(good), f"{np.mean([r['score'] for r in good]):.2f}",
             f"{np.mean([r['pred'] for r in good]):.2f}"]]
    for n in sorted(k for k in by_n if k != "?"):
        rs = by_n[n]
        rows.append([f"poor, {n} error(s)", len(rs), f"{np.mean([r['score'] for r in rs]):.2f}",
                     f"{np.mean([r['pred'] for r in rs]):.2f}"])
    if by_n.get("?"):
        rs = by_n["?"]
        rows.append(["poor, test split (count unknown)", len(rs), f"{np.mean([r['score'] for r in rs]):.2f}",
                     f"{np.mean([r['pred'] for r in rs]):.2f}"])
    s_poor = spearmanr([r["score"] for r in poor], [r["pred"] for r in poor]).correlation
    s_good = spearmanr([r["score"] for r in good], [r["pred"] for r in good]).correlation
    out += ["## 1. Does the score follow severity?", "",
            table(["texts", "n", "gold mean", "predicted mean"], rows), "",
            f"Spearman among poor texts only: **{s_poor:.3f}**; among good texts only: {s_good:.3f}. "
            "The overall Spearman mostly comes from separating good from poor; ranking *how* poor "
            "is the harder part.", ""]

    # 2. Missed errors
    missed = sorted(poor, key=lambda r: -r["pred"])[:args.top]
    out += ["## 2. Missed errors: poor texts with the highest predicted score", "",
            table(["pred", "gold", "text", "error (train only)"],
                  [[f"{r['pred']:.2f}", r["score"], r["text"], r.get("error") or "(test split)"] for r in missed]), ""]

    # 3. False alarms
    alarms = sorted(good, key=lambda r: r["pred"])[:args.top]
    out += ["## 3. False alarms: good texts with the lowest predicted score", "",
            table(["pred", "gold", "text"], [[f"{r['pred']:.2f}", r["score"], r["text"]] for r in alarms]), ""]

    # 4. Baseline misses
    base_path = ROOT / "results" / "runs" / args.baseline / "scores.jsonl"
    if base_path.exists():
        base = load_scores(args.baseline)
        test_poor = [r for r in poor if r["id"] in base]
        caught = sorted(test_poor, key=lambda r: -base[r["id"]])
        worst = [r for r in caught if base[r["id"]] > 0.7]
        now_ok = sum(r["pred"] < 0.7 for r in worst)
        out += [f"## 4. The baseline's misses (test split, poor texts it scored > 0.7)", "",
                f"The baseline scored {len(worst)} of {len(test_poor)} poor test texts above 0.7; "
                f"{args.run} scores **{now_ok} of them below 0.7**.", "",
                table(["baseline", args.run, "gold", "text"],
                      [[f"{base[r['id']]:.2f}", f"{r['pred']:.2f}", r["score"], r["text"]] for r in worst]), ""]

    # 5. Length
    bins = [(0, 6), (6, 10), (10, 16), (16, 100)]
    rows = []
    for lo, hi in bins:
        g = [r["pred"] for r in good if lo <= len(r["text"].split()) < hi]
        p = [r["pred"] for r in poor if lo <= len(r["text"].split()) < hi]
        if g and p:
            rows.append([f"{lo}–{hi - 1 if hi < 100 else '+'}", len(g) + len(p), f"{np.mean(g):.2f}", f"{np.mean(p):.2f}"])
    out += ["## 5. Score by text length (words)", "",
            table(["words", "texts", "good: mean pred", "poor: mean pred"], rows), "",
            "In long texts one error is a smaller part of the text; check whether poor scores rise with length.", ""]

    report = "\n".join(out)
    path = ROOT / "results" / "error_analysis.md"
    path.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
