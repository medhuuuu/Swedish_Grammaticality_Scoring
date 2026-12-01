"""Measure how fast a model scores texts, the way the graders will: the whole predict.py run, model loading included.

Run from the repo root:
    python scripts/benchmark_speed.py --name kbbert_d4 --model models/kbbert_d4
    python scripts/benchmark_speed.py --name kbbert_d4 --model models/kbbert_d4 --repeats 5 --input data/test.jsonl

Runs predict.py --repeats times on the same input and reports the median, plus parameter count and
size on disk. Appends one row to results/speed.csv (one row per model and hardware).
"""

import argparse
import csv
import json
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def hardware():
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return f"CPU {platform.processor() or platform.machine()}"


def model_size(model):
    """Parameter count and size of the weight files, for a local folder."""
    folder = Path(model)
    if not folder.is_dir():
        folder = ROOT / model
    weights = sum(f.stat().st_size for f in folder.glob("*.safetensors")) if folder.is_dir() else 0
    from transformers import AutoModelForSequenceClassification
    n_params = sum(p.numel() for p in AutoModelForSequenceClassification.from_pretrained(str(folder)).parameters())
    return n_params, weights


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", required=True, help="model folder passed to predict.py --model")
    ap.add_argument("--input", default=ROOT / "data" / "test.jsonl", type=Path)
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()

    n = sum(1 for _ in open(args.input, encoding="utf-8"))
    out = ROOT / "results" / "runs" / args.name / "speed_scores.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    times = []
    for i in range(args.repeats):
        start = time.perf_counter()
        subprocess.run([sys.executable, "predict.py", "--input", str(args.input.resolve()),
                        "--output", str(out.resolve()), "--model", args.model], cwd=ROOT, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        times.append(time.perf_counter() - start)
        print(f"run {i + 1}: {times[-1]:.1f} s")
    median = statistics.median(times)
    n_params, weights = model_size(args.model)

    row = {"time": datetime.now().isoformat(timespec="seconds"), "name": args.name, "hardware": hardware(),
           "n_texts": n, "repeats": args.repeats, "median_s": round(median, 2),
           "samples_per_min": round(n / median * 60), "params_m": round(n_params / 1e6, 1),
           "weights_mb": round(weights / 1e6)}
    print(json.dumps(row, indent=2))
    path = ROOT / "results" / "speed.csv"
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


if __name__ == "__main__":
    main()
