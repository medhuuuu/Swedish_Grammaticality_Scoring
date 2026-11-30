"""Training data loaders. Every loader returns rows {"text", "score", "label", "source"}.

    synthetic  our synthetic pairs (medhuuu/swedish-grammaticality-synthetic, train split)
    dalaj      DaLAJ-GED from SuperLim 2.0: learner sentences, one error each (CC BY 4.0)
    scala      ScaLA Swedish: UD sentences with a word deleted or two words swapped (CC BY-SA 4.0)

DaLAJ and ScaLA are only labelled correct/incorrect, so they get the toy-data scores for a good
text (0.95) and for a text with one error (0.4). Texts that match the 598 toy texts are dropped.
Downloaded data is cached in data/existing/<name>.jsonl so it can be inspected.
"""

import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "existing"
SYNTHETIC_ID = "medhuuu/swedish-grammaticality-synthetic"
GOOD, POOR = 0.95, 0.4


def normalise(text):
    """Key for leakage checks: lowercase letters and digits only."""
    text = unicodedata.normalize("NFC", text).lower()
    return re.sub(r"[^0-9a-zåäöéü]+", " ", text).strip()


def toy_keys():
    keys = set()
    for name in ["train.jsonl", "test.jsonl"]:
        for line in open(ROOT / "data" / name, encoding="utf-8"):
            keys.add(normalise(json.loads(line)["text"]))
    return keys


def _binary(text, label, source):
    return {"text": text, "score": GOOD if label == "correct" else POOR,
            "label": "good" if label == "correct" else "poor", "source": source}


def _cached(name, build):
    path = CACHE / f"{name}.jsonl"
    if not path.exists():
        rows = build()
        CACHE.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def load_synthetic():
    from datasets import load_dataset
    ds = load_dataset(SYNTHETIC_ID, split="train")
    return [{"text": r["text"], "score": r["score"], "label": r["label"], "source": "synthetic"} for r in ds]


def load_dalaj():
    def build():
        from huggingface_hub import hf_hub_download
        rows = []
        for split in ["train", "dev"]:  # the DaLAJ test split is left alone
            path = hf_hub_download("sprakbanken-se/superlim-2", repo_type="dataset",
                                   filename=f"data/dalaj-ged-superlim/dalaj-ged-superlim_{split}.jsonl")
            for line in open(path, encoding="utf-8"):
                r = json.loads(line)
                assert r["label"] in ("correct", "incorrect"), r["label"]
                rows.append(_binary(r["sentence"], r["label"], "dalaj"))
        return rows
    return _cached("dalaj", build)


def load_scala():
    def build():
        from datasets import load_dataset
        rows = []
        for split in ["full_train", "val"]:  # the ScaLA test split is left alone
            for r in load_dataset("alexandrainst/scala", "sv", split=split):
                assert r["label"] in ("correct", "incorrect"), r["label"]
                rows.append(_binary(r["text"], r["label"], "scala"))
        return rows
    return _cached("scala", build)


LOADERS = {"synthetic": load_synthetic, "dalaj": load_dalaj, "scala": load_scala}


def load_training_data(names):
    """Load and combine datasets, dropping duplicates and anything that matches the toy texts."""
    toy, seen, rows, stats = toy_keys(), set(), [], {}
    for name in names:
        counts = Counter()
        for r in LOADERS[name]():
            key = (normalise(r["text"]), r["label"])
            if key[0] in toy:
                counts["toy_overlap"] += 1
            elif key in seen:
                counts["duplicate"] += 1
            else:
                seen.add(key)
                rows.append(r)
                counts[r["label"]] += 1
        stats[name] = dict(counts)
    return rows, stats
