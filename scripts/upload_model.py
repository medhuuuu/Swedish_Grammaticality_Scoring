"""Write a model card and upload the final model to the Hugging Face Hub.

Run from the repo root, after train.py and scripts/export_onnx.py:
    python scripts/upload_model.py --model models/electra_8k --run electra_8k --dry-run
    python scripts/upload_model.py --model models/electra_8k --run electra_8k

Uploads the files predict.py needs (model.onnx, tokenizer.json) plus the PyTorch weights, config
and train_config.json, to <your-username>/swedish-grammaticality-electra. The dev scores in the
card are read from results/runs.csv (row --run) and the speeds from results/speed.csv.
"""

import argparse
import csv
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = ["model.onnx", "tokenizer.json", "model.safetensors", "config.json", "tokenizer_config.json",
         "special_tokens_map.json", "vocab.txt", "train_config.json"]


def last_row(path, name):
    rows = [r for r in csv.DictReader(open(path, encoding="utf-8")) if r["name"] == name]
    return rows[-1] if rows else None


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def card(repo_id, cfg, dev, speeds, code_url):
    f = lambda r, k: float(r[k])  # noqa: E731
    speed_rows = "\n".join(f"| {r['hardware']} | {r['backend']} | {f(r, 'median_s'):.1f} s |" for r in speeds)
    return f"""---
language:
- sv
license: cc-by-sa-4.0
library_name: onnx
pipeline_tag: text-classification
base_model: {cfg['model_name']}
datasets:
- medhuuu/swedish-grammaticality-synthetic
- sprakbanken-se/superlim-2
tags:
- grammatical-error-detection
- swedish
- electra
---

# Swedish grammaticality scorer (ELECTRA base)

Gives a Swedish text a score between 0 and 1 for grammatical correctness: about 0.95 for correct
Swedish, lower the more and the worse the errors (one error ≈ 0.4, three errors ≈ 0.1).
Fine-tuned from [{cfg['model_name']}](https://huggingface.co/{cfg['model_name']}) (125M parameters).

## Usage

With the repository's `predict.py` (ONNX Runtime, no PyTorch needed):

```bash
pip install onnxruntime tokenizers numpy huggingface_hub
python predict.py --input texts.jsonl --output scores.jsonl   # loads {repo_id}
```

Each input line is `{{"id": ..., "text": "..."}}`; each output line is `{{"id": ..., "score": ...}}`.
The score is `sigmoid` of the single logit. With PyTorch: load with
`AutoModelForSequenceClassification` and apply `torch.sigmoid` to `logits[:, 0]`.

## Results

Dev set: the 598 example texts of the assignment's starter repository (none used for training),
95% bootstrap confidence intervals.

| Spearman | ROC-AUC (good vs poor) | good/poor pairs ranked correctly |
|---|---|---|
| {f(dev, 'spearman'):.3f} ({f(dev, 'spearman_lo'):.3f}–{f(dev, 'spearman_hi'):.3f}) | {f(dev, 'auc'):.3f} ({f(dev, 'auc_lo'):.3f}–{f(dev, 'auc_hi'):.3f}) | {f(dev, 'pair_acc'):.1%} |

Baseline of the starter repository (ModernBERT-large embeddings + SVR, 120 test texts): Spearman 0.528, AUC 0.783.

Time to score 120 texts with `predict.py`, model loading included (median of 3 runs):

| hardware | backend | time |
|---|---|---|
{speed_rows}

## Training

- **Data:** [medhuuu/swedish-grammaticality-synthetic](https://huggingface.co/datasets/medhuuu/swedish-grammaticality-synthetic)
  (rule-based errors added to Swedish Wikipedia, Tatoeba and Talbanken sentences, with graded scores)
  plus DaLAJ-GED train and dev from [SuperLim 2.0](https://huggingface.co/datasets/sprakbanken-se/superlim-2)
  (learner sentences, correct = 0.95, incorrect = 0.4): {cfg['n_texts']:,} texts.
- **Objective:** one output, binary cross-entropy against the soft score.
- **Setup:** {cfg['steps']} steps × batch {cfg['batch_size']}, lr {cfg['lr']}, warmup {cfg['warmup']:.0%},
  max length {cfg['max_length']}, seed {cfg['seed']}, {('fp16 on ' + cfg['gpu']) if cfg.get('gpu') else 'CPU'}
  ({round(cfg['train_seconds'] / 60)} min).
- **Code:** {code_url} (commit `{git_commit()}`), `train.py --data synthetic dalaj --steps {cfg['steps']}`.

## Limitations

- Trained mostly on synthetic, rule-based errors; real learner errors are covered only by DaLAJ.
- Weakest on prepositions; lexical errors and calques are not in the synthetic data.
- Scores reflect error count and type as defined by the training data, not human ratings.
- Texts are cut at 512 tokens.
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, type=Path, help="folder with the final model")
    ap.add_argument("--run", required=True, help="run name in results/runs.csv for the dev scores")
    ap.add_argument("--repo-name", default="swedish-grammaticality-electra")
    ap.add_argument("--code-url", default="https://github.com/medhuuuu/Swedish_Grammaticality_Scoring")
    ap.add_argument("--speed-names", default="final_torch_gpu,final_torch_cpu,final_onnx_cpu",
                    help="rows of results/speed.csv to show in the card")
    ap.add_argument("--dry-run", action="store_true", help="write README.md only, do not upload")
    args = ap.parse_args()

    missing = [n for n in ["model.onnx", "tokenizer.json", "config.json"] if not (args.model / n).exists()]
    assert not missing, f"missing in {args.model}: {missing} (run scripts/export_onnx.py first)"
    cfg = json.loads((args.model / "train_config.json").read_text(encoding="utf-8"))
    dev = last_row(ROOT / "results" / "runs.csv", args.run)
    assert dev, f"no row '{args.run}' in results/runs.csv"
    speeds = [r for n in args.speed_names.split(",") if (r := last_row(ROOT / "results" / "speed.csv", n))]

    if args.dry_run:
        repo_id = f"<username>/{args.repo_name}"
    else:
        from huggingface_hub import HfApi
        api = HfApi()
        repo_id = f"{api.whoami()['name']}/{args.repo_name}"
    (args.model / "README.md").write_text(card(repo_id, cfg, dev, speeds, args.code_url), encoding="utf-8")
    print(f"Wrote {args.model / 'README.md'}")
    if args.dry_run:
        return

    api.create_repo(repo_id, exist_ok=True)
    files = [n for n in FILES + ["README.md"] if (args.model / n).exists()]
    api.upload_folder(folder_path=str(args.model), repo_id=repo_id, allow_patterns=files,
                      commit_message=f"Upload final model (code commit {git_commit()})")
    print(f"Uploaded {len(files)} files: https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
