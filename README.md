# Swedish grammaticality scoring

A model that gives a Swedish text a score between 0 and 1 for grammatical correctness: about 0.95
for correct Swedish, lower the more and the worse the errors. Built for the
[Swedish grammaticality scoring assignment](https://github.com/nicher92/swedish_correctness_classifier).

- **Model:** [medhuuu/swedish-grammaticality-electra](https://huggingface.co/medhuuu/swedish-grammaticality-electra),
  KBLab's Swedish ELECTRA base (125M parameters), fine-tuned, served as ONNX
- **Training data:** [medhuuu/swedish-grammaticality-synthetic](https://huggingface.co/datasets/medhuuu/swedish-grammaticality-synthetic)
  (our synthetic good/poor pairs) + DaLAJ-GED train/dev from [sprakbanken-se/superlim-2](https://huggingface.co/datasets/sprakbanken-se/superlim-2)

## Results

| | Spearman | ROC-AUC | 120 texts, model loading included |
|---|---|---|---|
| Starter baseline (ModernBERT-large + SVR) | 0.528 | 0.783 | 12.3 s (Kaggle T4) |
| **This model**, official `evaluate.py` (120 test texts) | **0.888** | **0.990** | **5.0 s** (Kaggle, CPU via ONNX Runtime) |
| This model, all 598 toy texts (95% CI) | 0.865 (0.847–0.880) | 0.992 (0.986–0.997) | – |

None of the 598 toy texts were used for training. The good copy of each of the 159 good/poor pairs
is scored higher than its corrupted copy in all 159 cases.

## Quick start

```bash
pip install -r requirements.txt
python predict.py --input data/test.jsonl --output scores.jsonl
python evaluate.py
```

`predict.py` downloads the model from the Hugging Face Hub on first use (500 MB) and runs it with
ONNX Runtime, so it does not need PyTorch. Each input line is `{"id": ..., "text": "..."}` and each
output line `{"id": ..., "score": ...}`. Options: `--model <folder or HF ID>`, and
`--backend onnx | torch` (`torch` needs `requirements-train.txt`).

## How it works

1. **Data.** 84,723 clean Swedish texts (Swedish Wikipedia, Tatoeba, UD Swedish-Talbanken) are
   parsed with spaCy, and 12 rule-based error types modelled on the toy data (verb form, agreement,
   V2 word order, definiteness, gender, pronouns, prepositions, adverb placement, compound splits, …)
   turn each into a good/poor pair. The poor copy's score follows the toy data's scale: severity of
   the error type, lowered for 2 or 3 errors. 94% of 50 checked corruptions were truly ungrammatical.
2. **Model.** ELECTRA base with one output, trained with binary cross-entropy on the soft score
   (8000 steps × 32, 17 min on a T4), on the synthetic pairs plus DaLAJ-GED learner sentences.
3. **Speed.** The model is exported to ONNX. `predict.py` then only imports onnxruntime and
   tokenizers (0.3 s) instead of torch and transformers (5 s), and on a CPU it runs about twice as
   fast as PyTorch does on a T4 GPU (5.0 vs 10.0 s for 120 texts), with identical scores.

### What we compared (dev = all 598 toy texts)

| question | options | chosen |
|---|---|---|
| training data (KB-BERT base) | synthetic 0.836, DaLAJ 0.723, ScaLA 0.589, synthetic + DaLAJ **0.856** | synthetic + DaLAJ |
| model (4000 steps) | ELECTRA small 0.827, KB-BERT 0.857, **ELECTRA base 0.857**, ModernBERT base 0.842, RoBERTa large 0.852, ModernBERT large 0.863 | ELECTRA base: same accuracy as ModernBERT large over 3 seeds, 3× smaller, 1.8× faster on CPU |
| extras | ranking loss (worse), int8 quantisation (Spearman −0.016), 8000 steps (+0.012, kept) | |

Numbers are Spearman. Every run, its settings and its per-error-type results are in
[`results/log.md`](results/log.md) and [`results/runs.csv`](results/runs.csv); speed measurements in
[`results/speed.csv`](results/speed.csv); the model's errors in [`results/error_analysis.md`](results/error_analysis.md).

## Reproduce from scratch

Training needs a GPU (we used a Kaggle T4); everything else runs on a laptop. All scripts use seed 0.

```bash
# 1. Synthetic dataset (laptop, ~15 min) — or skip and use the dataset on the Hub
pip install -r requirements-data.txt
python scripts/build_clean_pool.py          # → data/own/clean_pool.jsonl
python scripts/corrupt.py                   # → data/own/synthetic.jsonl
python scripts/upload_dataset.py            # → <user>/swedish-grammaticality-synthetic

# 2. Train, evaluate, export (GPU)
pip install -r requirements-train.txt
python train.py --data synthetic dalaj --run electra_8k \
    --model-name KBLab/electra-base-swedish-cased-discriminator --lr 3e-5 --steps 8000
python scripts/evaluate_dev.py --name electra_8k --split all --predict-args "--model models/electra_8k --backend torch"
python scripts/export_onnx.py --model models/electra_8k
python scripts/upload_model.py --model models/electra_8k --run electra_8k
```

`src/data.py` loads the synthetic data from the Hub and DaLAJ-GED from SuperLim. The
[`notebooks/`](notebooks) folder has the Kaggle notebooks with their outputs; GPU runs give scores
that differ in the third decimal between runs (non-deterministic GPU kernels).

## Repository

```
predict.py, evaluate.py     submission interface; evaluate.py is the starter's, unchanged
train.py                    fine-tuning (any encoder, any mix of datasets)
src/data.py                 training data loaders (synthetic, DaLAJ-GED, ScaLA)
scripts/
  analyze_data.py           toy data statistics           → results/data_analysis.md
  build_clean_pool.py       clean Swedish texts
  corrupt.py                rule-based error generation
  upload_dataset.py         dataset card + upload
  evaluate_dev.py           dev scores with CIs, pair accuracy, per error type → results/runs.csv
  compare_runs.py           paired bootstrap between two runs
  benchmark_speed.py        predict.py timing per backend/hardware → results/speed.csv
  export_onnx.py            ONNX export with a score check against PyTorch
  upload_model.py           model card + upload
  error_analysis.py         missed errors, false alarms   → results/error_analysis.md
  merge_results.py          merge result folders downloaded from Kaggle
  pin_versions.py           write pinned requirements*.txt
baselines/                  the starter's SVR baseline (train_svr.py, predict_svr.py)
data/                       the 598 toy texts (dev set; data/own and data/existing are generated)
results/                    all runs, speeds, reports and the experiment log
notebooks/                  Kaggle notebooks with outputs
```

## Limitations

The model is near perfect on morphology and word order (agreement, definiteness, gender, V2,
plural: AUC 1.000 on the toy texts) but misses errors that need lexical knowledge, which the
synthetic data does not cover: preposition choice (*bra i matematik*), superfluous *för att*,
reflexive *sig* (*tog med henne paraplyet*), pronoun reference across clauses, *mer/fler*.
Scores are ordered by severity but compressed (one error ≈ 0.45 instead of 0.39). See
[`results/error_analysis.md`](results/error_analysis.md).

## License

Code: MIT (see [`LICENSE`](LICENSE)). Model and dataset: CC BY-SA 4.0, inherited from Swedish
Wikipedia and UD Swedish-Talbanken; DaLAJ-GED is CC BY 4.0 (Språkbanken Text).
