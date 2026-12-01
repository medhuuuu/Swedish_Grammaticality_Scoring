"""Score Swedish texts for grammatical correctness (0 = poor, 1 = good).

    python predict.py --input test.jsonl --output scores.jsonl
    python predict.py --input test.jsonl --output scores.jsonl --model models/kbbert_d1

Each input line is {"id": ..., "text": "..."}; each output line is {"id": ..., "score": <0–1>}.
"""

import argparse
import json

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DEFAULT_MODEL = "models/final"  # becomes the Hugging Face model ID in Step 6


@torch.inference_mode()
def score(texts, model_path, batch_size=64, max_length=512):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_path)
    # num_labels=1 matches our fine-tuned models; for a plain pretrained model (speed tests) it
    # creates the same one-output head instead of the default two.
    model = AutoModelForSequenceClassification.from_pretrained(model_path, num_labels=1,
                                                               ignore_mismatched_sizes=True).to(device).eval()
    if device == "cuda":
        model.half()
    # Sort by length so each batch has texts of similar length (less padding), then restore order.
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = [0.0] * len(texts)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        enc = tok([texts[i] for i in idx], padding=True, truncation=True,
                  max_length=max_length, return_tensors="pt").to(device)
        probs = torch.sigmoid(model(**enc).logits.squeeze(-1).float()).tolist()
        for i, p in zip(idx, probs):
            out[i] = p
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", required=True, help="JSONL with one {'id', 'text'} per line")
    ap.add_argument("--output", required=True, help="JSONL to write one {'id', 'score'} per line")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="local folder or Hugging Face model ID")
    args = ap.parse_args()

    rows = [json.loads(line) for line in open(args.input, encoding="utf-8")]
    scores = score([r["text"] for r in rows], args.model)
    with open(args.output, "w", encoding="utf-8") as f:
        for r, s in zip(rows, scores):
            f.write(json.dumps({"id": r["id"], "score": float(s)}) + "\n")


if __name__ == "__main__":
    main()
