"""Measure how fast a model scores texts, the way the graders will: the whole predict.py run, model loading included.

Run from the repo root:
    python scripts/benchmark_speed.py --name kbbert_d4 --model models/kbbert_d4
    python scripts/benchmark_speed.py --name kbbert_d4 --model models/kbbert_d4 --repeats 5 --input data/test.jsonl
    python scripts/benchmark_speed.py --name electra_small_cpu --model KBLab/electra-small-swedish-cased-discriminator --cpu

Speed does not depend on the trained weights, so a Hugging Face model ID (untrained head) gives the
same timing as the fine-tuned model. --cpu hides the GPU, to time CPU-only hardware.
Also times "startup": starting Python and importing torch + transformers, which every run pays.

Runs predict.py --repeats times on the same input and reports the median, plus parameter count and
size on disk. Appends one row to results/speed.csv (one row per model and hardware).
"""

import argparse
import csv
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def hardware(cpu):
    if cpu:
        return f"CPU ({os.cpu_count()} threads)"
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return f"CPU ({os.cpu_count()} threads, {platform.machine()})"


def model_size(model):
    """Parameter count and size of the weight files, for a local folder."""
    folder = Path(model) if Path(model).is_dir() else ROOT / model
    from transformers import AutoModelForSequenceClassification
    source = str(folder) if folder.is_dir() else model  # local folder or Hugging Face model ID
    model = AutoModelForSequenceClassification.from_pretrained(source, num_labels=1, ignore_mismatched_sizes=True)
    n_params = sum(p.numel() for p in model.parameters())
    weights = sum(f.stat().st_size for f in folder.glob("*.safetensors")) if folder.is_dir() else n_params * 4
    return n_params, weights


def timed(cmd, env):
    start = time.perf_counter()
    done = subprocess.run(cmd, cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if done.returncode != 0:
        sys.exit(f"Command failed: {' '.join(cmd)}\n{done.stderr[-3000:]}")
    return time.perf_counter() - start


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", required=True, help="model folder passed to predict.py --model")
    ap.add_argument("--input", default=ROOT / "data" / "test.jsonl", type=Path)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--cpu", action="store_true", help="hide the GPU and time on CPU only")
    ap.add_argument("--backend", default="auto", help="passed to predict.py --backend")
    args = ap.parse_args()

    n = sum(1 for _ in open(args.input, encoding="utf-8"))
    out = ROOT / "results" / "runs" / args.name / "speed_scores.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, **({"CUDA_VISIBLE_DEVICES": ""} if args.cpu else {})}
    if args.backend.startswith("onnx"):
        warm = [sys.executable, "-c", "import onnxruntime, tokenizers, numpy"]
    else:
        warm = [sys.executable, "-c", "import torch, transformers; torch.cuda.is_available()"]
    timed(warm, env)  # first call fills the disk cache; not counted
    startup = statistics.median(timed(warm, env) for _ in range(args.repeats))
    times = []
    for i in range(args.repeats):
        times.append(timed([sys.executable, "predict.py", "--input", str(args.input.resolve()),
                            "--output", str(out.resolve()), "--model", args.model,
                            "--backend", args.backend], env))
        print(f"run {i + 1}: {times[-1]:.1f} s")
    median = statistics.median(times)
    n_params, weights = model_size(args.model)

    row = {"time": datetime.now().isoformat(timespec="seconds"), "name": args.name, "hardware": hardware(args.cpu), "backend": args.backend,
           "n_texts": n, "repeats": args.repeats, "median_s": round(median, 2), "startup_s": round(startup, 2),
           "samples_per_min": round(n / median * 60), "params_m": round(n_params / 1e6, 1),
           "weights_mb": round(weights / 1e6)}
    print(json.dumps(row, indent=2))
    path = ROOT / "results" / "speed.csv"
    rows = list(csv.DictReader(open(path, encoding="utf-8"))) if path.exists() else []
    fields = list(row) + [k for r in rows for k in r if k not in row]  # older files lack some columns
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(fields)), restval="")
        w.writeheader()
        w.writerows(rows + [row])

if __name__ == "__main__":
    main()
