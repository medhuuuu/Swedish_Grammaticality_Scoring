"""Score Swedish texts for grammatical correctness (0 = poor, 1 = good).

    python predict.py --input test.jsonl --output scores.jsonl
    python predict.py --input test.jsonl --output scores.jsonl --model models/electra_final --backend torch

Each input line is {"id": ..., "text": "..."}; each output line is {"id": ..., "score": <0–1>}.

Backends:
    onnx-int8  ONNX Runtime with the int8 model: needs only onnxruntime, tokenizers, numpy (fast start)
    onnx       ONNX Runtime with the fp32 model (used on GPU when onnxruntime-gpu is installed)
    torch      PyTorch + transformers (any model folder, e.g. during development)
    auto       first of the above that the model folder supports (default)
torch and transformers are only imported by the torch backend, which saves several seconds at start.
"""

import argparse
import json
from pathlib import Path

DEFAULT_MODEL = "models/final"  # becomes the Hugging Face model ID in Step 6b
BATCH_SIZE, MAX_LENGTH = 64, 512


def resolve(model, filename):
    """Path to a file of a local model folder or a Hugging Face model repo, or None."""
    local = Path(model) / filename
    if Path(model).is_dir():
        return local if local.exists() else None
    from huggingface_hub import hf_hub_download
    try:
        return Path(hf_hub_download(model, filename))
    except Exception:
        return None


def batches(texts):
    """Indices in batches of similar length, so little padding is needed."""
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    for start in range(0, len(order), BATCH_SIZE):
        yield order[start:start + BATCH_SIZE]


def score_onnx(texts, onnx_path, tokenizer_path):
    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer

    providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
    sess = ort.InferenceSession(str(onnx_path), providers=providers)
    inputs = {x.name for x in sess.get_inputs()}
    tok = Tokenizer.from_file(str(tokenizer_path))
    tok.enable_truncation(MAX_LENGTH)
    tok.enable_padding()
    out = [0.0] * len(texts)
    for idx in batches(texts):
        enc = tok.encode_batch([texts[i] for i in idx])
        feed = {"input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64),
                "token_type_ids": np.array([e.type_ids for e in enc], dtype=np.int64)}
        logits = sess.run(None, {k: v for k, v in feed.items() if k in inputs})[0].reshape(-1)
        for i, p in zip(idx, 1 / (1 + np.exp(-logits))):
            out[i] = float(p)
    return out


def score_torch(texts, model_path):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_path)
    # num_labels=1 matches our fine-tuned models; for a plain pretrained model (speed tests) it
    # creates the same one-output head instead of the default two.
    model = AutoModelForSequenceClassification.from_pretrained(model_path, num_labels=1,
                                                               ignore_mismatched_sizes=True).to(device).eval()
    if device == "cuda":
        model.half()
    out = [0.0] * len(texts)
    with torch.inference_mode():
        for idx in batches(texts):
            enc = tok([texts[i] for i in idx], padding=True, truncation=True,
                      max_length=MAX_LENGTH, return_tensors="pt").to(device)
            for i, p in zip(idx, torch.sigmoid(model(**enc).logits[:, 0].float()).tolist()):
                out[i] = p
    return out


def score(texts, model, backend="auto"):
    if backend in ("auto", "onnx-int8", "onnx"):
        gpu = False
        if backend == "auto":
            try:
                import onnxruntime as ort
                gpu = "CUDAExecutionProvider" in ort.get_available_providers()
            except ImportError:
                backend = "torch"
        names = {"onnx-int8": ["model_int8.onnx"], "onnx": ["model.onnx"],
                 "auto": ["model.onnx", "model_int8.onnx"] if gpu else ["model_int8.onnx", "model.onnx"]}
        if backend != "torch":
            tokenizer = resolve(model, "tokenizer.json")
            for name in names[backend]:
                path = resolve(model, name)
                if path and tokenizer:
                    return score_onnx(texts, path, tokenizer)
            if backend != "auto":
                raise FileNotFoundError(f"{model} has no {names[backend][0]} and tokenizer.json")
    return score_torch(texts, model)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", required=True, help="JSONL with one {'id', 'text'} per line")
    ap.add_argument("--output", required=True, help="JSONL to write one {'id', 'score'} per line")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="local folder or Hugging Face model ID")
    ap.add_argument("--backend", default="auto", choices=["auto", "onnx-int8", "onnx", "torch"])
    args = ap.parse_args()

    rows = [json.loads(line) for line in open(args.input, encoding="utf-8")]
    scores = score([r["text"] for r in rows], args.model, args.backend)
    with open(args.output, "w", encoding="utf-8") as f:
        for r, s in zip(rows, scores):
            f.write(json.dumps({"id": r["id"], "score": float(s)}) + "\n")


if __name__ == "__main__":
    main()
