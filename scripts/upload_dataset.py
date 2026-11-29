"""Step 3c: split the synthetic data, write a dataset card and upload both to the Hugging Face Hub.

Run from the repo root (after scripts/corrupt.py):
    python scripts/upload_dataset.py --dry-run        # write data/own/hf_dataset/ only, check it
    python scripts/upload_dataset.py                  # upload to <your-username>/swedish-grammaticality-synthetic
    python scripts/upload_dataset.py --private        # same, but private

The split is by `group`, so a good text and its corrupted copy always end up in the same split.
"""

import argparse
import json
import random
import subprocess
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEED = 0
COLUMNS = ["id", "text", "score", "label", "error", "error_types", "n_errors", "group", "source"]


def load_jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def write_jsonl(rows, path):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({k: r[k] for k in COLUMNS}, ensure_ascii=False) + "\n")


def split_by_group(rows, val_share, seed=SEED):
    groups = sorted({r["group"] for r in rows})
    random.Random(seed).shuffle(groups)
    val_groups = set(groups[:round(len(groups) * val_share)])
    train = [r for r in rows if r["group"] not in val_groups]
    val = [r for r in rows if r["group"] in val_groups]
    return train, val


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def dataset_card(repo_id, train, val, code_url, pool_size):
    everything = train + val
    poor = [r for r in everything if r["label"] == "poor"]
    sources = Counter(r["source"] for r in everything if r["label"] == "good")
    types = Counter(t for r in poor for t in r["error_types"])
    n_err = Counter(r["n_errors"] for r in poor)
    scores = Counter(r["score"] for r in poor)
    examples = []
    pronoun_moves = ("jag", "du", "han", "hon", "vi", "de", "man")
    prefer = {"word_order": lambda r: any(f"'{p} " in r["error"] for p in pronoun_moves)}
    for t in ["verb_form", "agreement", "word_order", "definiteness", "gender", "compound_split"]:
        ok = prefer.get(t, lambda r: True)
        r = next((r for r in train if r["error_types"] == [t] and len(r["text"]) < 70 and ok(r)), None)
        if r:
            good = next(g for g in train if g["group"] == r["group"] and g["label"] == "good")
            examples.append([t, good["text"], r["text"], r["score"]])

    return f"""---
language:
- sv
license: cc-by-sa-4.0
task_categories:
- text-classification
task_ids:
- acceptability-classification
size_categories:
- 100K<n<1M
pretty_name: Swedish grammaticality (synthetic good/poor pairs)
tags:
- grammatical-error-detection
- swedish
- synthetic
configs:
- config_name: default
  data_files:
  - split: train
    path: train.jsonl
  - split: validation
    path: validation.jsonl
---

# Swedish grammaticality: synthetic good/poor pairs

Pairs of Swedish texts: a correct text and a copy with 1–3 realistic grammar errors, each with a
score between 0 and 1 (higher = better Swedish). Made to train a model that grades the grammatical
correctness of Swedish text.

- **Size:** {len(everything):,} texts = {len(everything) // 2:,} good/poor pairs
  (train {len(train):,}, validation {len(val):,}; split by pair, so both texts of a pair are in the same split)
- **Code:** {code_url} (`scripts/build_clean_pool.py`, `scripts/corrupt.py`, commit `{git_commit()}`)
- **Scores are rule-based, not human ratings:** they come from the number and type of inserted errors.

```python
from datasets import load_dataset
ds = load_dataset("{repo_id}")
print(ds["train"][0])
```

## Examples

{table(["error type", "good (0.95)", "poor", "score"], examples)}

## Columns

| column | meaning |
|---|---|
| `text` | the Swedish text |
| `score` | 0.95 for good texts; 0.1–0.45 for poor texts, lower with more or worse errors |
| `label` | `good` or `poor` |
| `error` | description of each error, e.g. `wrong verb form ('förstår' -> 'förstå')` |
| `error_types` | list of error types in the text (empty for good texts) |
| `n_errors` | number of errors (0–3) |
| `group` | shared by a good text and its corrupted copy |
| `source` | where the original text comes from |

## How it was made

1. **Clean texts:** a pool of {pool_size:,} texts, of which {sum(sources.values()):,} could be corrupted and are used here
   ({", ".join(f"{k} {v:,}" for k, v in sources.most_common())}).
   Kept sentences of 3–40 words (and some 2–3 sentence paragraphs) that start with a capital letter,
   end with `.!?`, contain a verb and have no markup. Texts matching the 598 example texts of the
   assignment's starter repository were removed, so those can be used for evaluation without leakage.
2. **Parsing** with spaCy `sv_core_news_lg` (POS, morphology, lemmas, dependencies).
3. **Corruption** with 12 rule-based error types modelled on the error types in the toy data.
   Inflected forms come from a lexicon mined from the parsed texts, so every replacement is a form
   seen in real Swedish. Rules avoid changes that would stay grammatical, e.g. no bare supine in
   subordinate clauses (har-deletion), compound splits only where both parts are words of 4+ letters.
4. **Scores** follow the toy data: severity of the error type (mean toy score for one error of that
   type) times a factor for the number of errors (1 → ×1.0, 2 → ×0.58, 3 → ×0.23), rounded to 0.05.

### Error types (poor texts)

{table(["error type", "count", "share"], [[t, f"{n:,}", f"{n / sum(types.values()):.0%}"] for t, n in types.most_common()])}

Errors per poor text: {", ".join(f"{k}: {v:,}" for k, v in sorted(n_err.items()))}.
Poor scores: {", ".join(f"{s} ×{n:,}" for s, n in sorted(scores.items()))}.

## Quality

A manual check of 50 random poor texts found **47 (94%) ungrammatical**. The other three were a noun
parsed as a verb, a pancake sentence where neuter agreement is grammatical (*Kanji är inlånat*), and a
change inside a place name. In 2 of 50 texts one of two listed errors is not a real error, so the
score is slightly too low.

## Limitations

- Rule-based errors are cleaner and more regular than real learner errors; lexical errors and
  calques are not covered.
- V2 word-order errors are 5% of errors (12% in the toy data), because only about 10% of texts
  allow the inversion that the rule undoes. Verb-form errors are over-represented (24%).
- Some preposition swaps only change the meaning.
- spaCy parsing errors occasionally give odd but still ungrammatical texts
  (e.g. *Vem målade den där?* → *Vem den målade där?*).
- "Good" texts are not checked by hand: Talbanken is 1970s–80s Swedish and some Tatoeba
  sentences are written by learners.

## Intended use

Training and validating models that score or classify Swedish grammaticality. Not a benchmark of
real learner errors: for that, use human-annotated data such as DaLAJ-GED.

## License and attribution

CC BY-SA 4.0, inherited from the sources:
- [Swedish Wikipedia](https://sv.wikipedia.org) (`wikimedia/wikipedia`, 20231101.sv), CC BY-SA 4.0
- [UD Swedish-Talbanken](https://github.com/UniversalDependencies/UD_Swedish-Talbanken), CC BY-SA 4.0
- [Tatoeba](https://tatoeba.org) Swedish sentences, CC BY 2.0 FR
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=ROOT / "data" / "own" / "synthetic.jsonl", type=Path)
    ap.add_argument("--pool", default=ROOT / "data" / "own" / "clean_pool.jsonl", type=Path)
    ap.add_argument("--out-dir", default=ROOT / "data" / "own" / "hf_dataset", type=Path)
    ap.add_argument("--repo-name", default="swedish-grammaticality-synthetic")
    ap.add_argument("--code-url", default="https://github.com/medhuuuu/Swedish_Grammaticality_Scoring")
    ap.add_argument("--val-share", type=float, default=0.02, help="share of pairs in the validation split")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="write files locally, do not upload")
    args = ap.parse_args()

    rows = load_jsonl(args.data)
    train, val = split_by_group(rows, args.val_share)
    assert not {r["group"] for r in train} & {r["group"] for r in val}, "a pair is split across train and validation"

    if args.dry_run:
        repo_id = f"<username>/{args.repo_name}"
    else:
        from huggingface_hub import HfApi
        api = HfApi()
        repo_id = f"{api.whoami()['name']}/{args.repo_name}"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(train, args.out_dir / "train.jsonl")
    write_jsonl(val, args.out_dir / "validation.jsonl")
    (args.out_dir / "README.md").write_text(dataset_card(repo_id, train, val, args.code_url,
                                                                 sum(1 for _ in open(args.pool, encoding="utf-8"))), encoding="utf-8")
    print(f"train {len(train):,} | validation {len(val):,} → {args.out_dir}")

    if args.dry_run:
        print("Dry run: check README.md in that folder, then run again without --dry-run.")
        return
    api.create_repo(repo_id, repo_type="dataset", private=args.private, exist_ok=True)
    api.upload_folder(folder_path=str(args.out_dir), repo_id=repo_id, repo_type="dataset",
                      commit_message=f"Upload synthetic data (code commit {git_commit()})")
    print(f"Uploaded: https://huggingface.co/datasets/{repo_id}")


if __name__ == "__main__":
    main()
