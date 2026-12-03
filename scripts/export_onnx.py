"""Export a fine-tuned model to ONNX (fp32 and int8) so predict.py can run without torch/transformers.

Run from the repo root (needs torch, transformers, onnx, onnxruntime):
    python scripts/export_onnx.py --model models/electra_final

Writes into the same folder:
    model.onnx        fp32, same scores as the torch model (checked below)
    model_int8.onnx   dynamically quantised to int8: ~4× smaller, faster on CPU, scores may move slightly
    tokenizer.json    fast tokenizer, read by the `tokenizers` library alone
Then scores the 598 toy texts with torch, fp32 ONNX and int8 ONNX and prints the largest differences.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent


def toy_texts():
    texts = []
    for name in ["train.jsonl", "test.jsonl"]:
        texts += [json.loads(line)["text"] for line in open(ROOT / "data" / name, encoding="utf-8")]
    return texts


class ScoreModel(torch.nn.Module):
    """Wraps the classifier so the ONNX graph outputs one logit per text."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask, token_type_ids):
        return self.model(input_ids=input_ids, attention_mask=attention_mask,
                          token_type_ids=token_type_ids).logits[:, 0]


def export(model, tok, path):
    enc = tok(["Jag förstår inte.", "Hon har en liten hund som heter Molly."], padding=True, return_tensors="pt")
    args = (enc["input_ids"], enc["attention_mask"], enc.get("token_type_ids", torch.zeros_like(enc["input_ids"])))
    names = ["input_ids", "attention_mask", "token_type_ids"]
    axes = {n: {0: "batch", 1: "sequence"} for n in names} | {"logit": {0: "batch"}}
    kwargs = dict(input_names=names, output_names=["logit"], dynamic_axes=axes, opset_version=17)
    try:  # the classic exporter handles dynamic shapes simply; newer torch versions may only have dynamo
        torch.onnx.export(ScoreModel(model), args, str(path), dynamo=False, **kwargs)
    except TypeError:
        torch.onnx.export(ScoreModel(model), args, str(path), **kwargs)


def ort_scores(path, tok_path, texts):
    import onnxruntime as ort
    from tokenizers import Tokenizer
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    tok = Tokenizer.from_file(str(tok_path))
    tok.enable_truncation(512)
    tok.enable_padding()
    out = []
    for i in range(0, len(texts), 64):
        enc = tok.encode_batch(texts[i:i + 64])
        feed = {"input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64),
                "token_type_ids": np.array([e.type_ids for e in enc], dtype=np.int64)}
        feed = {k: v for k, v in feed.items() if k in {x.name for x in sess.get_inputs()}}
        out += (1 / (1 + np.exp(-sess.run(None, feed)[0]))).tolist()
    return np.array(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="folder with the fine-tuned model")
    args = ap.parse_args()
    folder = Path(args.model)

    tok = AutoTokenizer.from_pretrained(folder)
    assert tok.is_fast, "need a fast tokenizer to write tokenizer.json"
    tok.save_pretrained(folder)  # writes tokenizer.json
    model = AutoModelForSequenceClassification.from_pretrained(folder).eval()

    # Reference scores first: tracing for the export can leave the torch model in a changed state.
    texts = toy_texts()
    with torch.inference_mode():
        ref = []
        for i in range(0, len(texts), 64):
            enc = tok(texts[i:i + 64], padding=True, truncation=True, max_length=512, return_tensors="pt")
            ref += torch.sigmoid(model(**enc).logits[:, 0]).tolist()
    ref = np.array(ref)
    export(model, tok, folder / "model.onnx")
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(str(folder / "model.onnx"), str(folder / "model_int8.onnx"), weight_type=QuantType.QInt8)

    for name in ["model.onnx", "model_int8.onnx"]:
        got = ort_scores(folder / name, folder / "tokenizer.json", texts)
        diff = np.abs(got - ref)
        size = (folder / name).stat().st_size / 1e6
        print(f"{name:16s} {size:6.0f} MB   max |score diff| {diff.max():.4f}   mean {diff.mean():.4f}")
    print("fp32 should differ by < 0.001. If int8 differs a lot, compare both with evaluate_dev.py.")


if __name__ == "__main__":
    main()
