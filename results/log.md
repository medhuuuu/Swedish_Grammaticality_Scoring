# Experiment log

## 2026-11-22: Step 0, baseline

- Baseline reproduced (ModernBERT-large mean-pool + SVR, starter code unchanged)
- Laptop: Intel Core i7-1165G7 @ 2.80GHz, 8 GB RAM, CPU only
  Spearman 0.528 | AUC 0.783 | 29.8 s | 242 samples/min
- Kaggle Tesla T4: Spearman 0.529 | AUC 0.784 | 12.3 s | 584 samples/min
  (≤0.001 diff vs CPU: float non-determinism)
- Takeaway: on 120 short texts, model loading dominates run time
  → smaller model = faster speed score

## 2026-11-22: Step 1, data analysis

Full report: results/data_analysis.md (script: scripts/analyze_data.py)

- Data: 598 examples (478 train + 120 test), 50/50 good/poor
- Pairs: 159 good + corrupted-copy pairs; 160 single texts (80 good, 80 poor)
- Score scale: good ≈ 0.95; poor with 1 error ≈ 0.39, 2 ≈ 0.23, 3 ≈ 0.09
  → synthetic data scores: good 0.95, 1/2/3 errors → 0.4/0.2/0.1
- Top error types: verb form/tense (21%), agreement (17%), V2 word order (15%),
  definiteness (13%), gender (13%); then pronoun, preposition, negation placement,
  compound split (6%)
- Lexical/calque errors judged most severe (≈0.21 with 1 error) but rare (3%)
- Errors are subtle: median 1 word changed between good and poor copy
  → mean pooling dilutes the signal; fine-tuning should help
- No length bias: good and poor have same length; ~50% poor in every length bin
- Texts short: median 8 words / 14 tokens, max 50 tokens; 0/598 > 128 tokens
  → no truncation on toy data; use max_length 256–512 in final model
    in case hidden test has longer texts

## 2026-11-23: Step 2, evaluation setup

- scripts/evaluate_dev.py: 95% bootstrap CI, pair accuracy, error-type AUC, logs to results/runs.csv
- Baseline (--split test, 120 ex): Spearman 0.528 (0.375–0.661) | AUC 0.783 (0.698–0.862) | 40.0 s | 180/min
- Takeaways:
  - CI ±0.14 on 120 examples → use --split all (598) for own-data models
  - Predictions compressed (good 0.75 vs poor 0.56; gold 0.95 vs ~0.35)
  - Laptop timing varies 30–40 s between runs → report median of 3 runs
- Baseline error analysis (test split, results/runs/baseline/scores.jsonl):
  - 22/60 poor texts scored > 0.7 → misses single-word morphology errors
    (förstå, mitt nya cykel, grannar, inlämnat, ägar, mer korta)
  - Some correct texts scored < 0.5 (e.g. "Algoritmen sorterar listan…" 0.49)
    → hypothesis: embeddings capture topic more than grammar
  - Catches texts with many errors (0.0–0.2), e.g. "Efter skolan barnen brukar lekar i park…"
  → need fine-tuning + synthetic data rich in subtle 1-word errors

## 2026-11-23: Step 3a, clean text pool

- scripts/build_clean_pool.py → data/own/clean_pool.jsonl (84,723 texts, seed 0)
- Sources: Talbanken 4,723 | Tatoeba 40,000 | Wikipedia 40,000 (first 15k articles)
  (read: 6,038 | 56,870 | 1,012,606)
- Filters: 3–40 words, capital start + .!? end, no markup/URLs, few digits, Swedish function word
- Leakage check removed 13 texts that matched toy data (11 Tatoeba, 2 Wikipedia)
- Multi-sentence texts ≈ 2.3% (toy data ≈ 3%)
- Manual check (30 random): ~28 clean; 1 verbless Wikipedia list fragment, 1 old heading-style
  → add "must contain a verb" filter in 3b (spaCy POS)
- Limitations: Talbanken is 1970s–80s Swedish; some Tatoeba sentences written by learners;
  Tatoeba reuses a few names (Tom, Mary)

## 2026-11-29: Step 3b, synthetic corruption (final)

- scripts/corrupt.py (spaCy sv_core_news_lg, seed 0) → data/own/synthetic.jsonl
- 161,646 texts = 80,823 good/poor pairs from 84,723 clean texts
  (skipped: 3,540 without a verb, 360 with no applicable error)
- 12 error types; 1/2/3 errors per poor text = 78/19/2%
- Scores: good 0.95; poor = toy severity of the error type × factor for error count
  (1 → ×1.0, 2 → ×0.58, 3 → ×0.23), rounded to 0.05; range 0.1–0.45
- Lexicon of inflected forms mined from the parsed pool (no external dictionary)
- Rules that avoid false errors: no bare supine in subordinate/relative clauses (har-deletion),
  compound parts ≥ 4 letters and no names, reflexive possessives replaced by subject number
- Manual check, 50 random poor texts: 47/50 ungrammatical (94%)
  - False positives: noun parsed as verb (gålla → gållar), pancake-sentence agreement
    (Kanji är inlånat), change inside a place name (Nya → Nye Prästhyttan)
  - Score noise: 2/50 counted 2 errors where only 1 is real
- Known gaps: V2 errors 5% vs 12% in toy data (V2 inversion possible in only ~10% of texts);
  verb form over-represented (24% vs 17%); preposition swaps sometimes only change meaning

## 2026-11-30: Step 3c, dataset on HF Hub

- https://huggingface.co/datasets/medhuuu/swedish-grammaticality-synthetic (CC BY-SA 4.0, public)
- scripts/upload_dataset.py, code commit 26d5ed1
- Split by pair (group): train 158,414 | validation 3,232 (2%), no pair in both splits
- Dataset card: examples, error-type table, manual check (47/50), limitations, intended use;
  states that scores are rule-based, not human ratings

## 2026-11-30: Step 4, fine-tuning setup

- Starter SVR baseline moved to baselines/ (train_svr.py, predict_svr.py), still reproducible
- train.py: encoder + 1 output, sigmoid, BCE on soft scores; fixed budget of 4000 steps × 32
  for every run (same compute whatever the dataset size), lr 3e-5, warmup 6%, max_length 128
- predict.py: official interface (--input/--output), length-sorted batches, fp16 on GPU,
  max_length 512; --model chooses a local folder or HF model ID
- src/data.py: loaders for synthetic (HF), DaLAJ-GED (SuperLim 2.0 train+dev) and ScaLA-sv
  (full_train+val); binary datasets get 0.95 / 0.4; toy texts removed from all training data
- scripts/compare_runs.py: paired bootstrap of B − A on the same dev texts

## 2026-12-01: Step 4, Phase A (which training data?)

Same model (KB-BERT base, KBLab/bert-base-swedish-cased) and budget for all runs;
dev = all 598 toy texts; Kaggle T4, ~8 min training per run.

| run | data | n | Spearman (95% CI) | AUC (95% CI) | pair acc | poor mean |
|---|---|---|---|---|---|---|
| D1 | synthetic | 158,402 | 0.836 (0.807–0.860) | 0.974 (0.959–0.986) | 97.5% | 0.46 |
| D2 | DaLAJ-GED train+dev | 39,209 | 0.723 (0.685–0.758) | 0.926 (0.901–0.948) | 95.6% | 0.60 |
| D3 | ScaLA-sv full_train+val | 7,690 | 0.589 (0.528–0.640) | 0.810 (0.774–0.844) | 81.8% | 0.71 |
| D4 | synthetic + DaLAJ | 197,546 | 0.856 (0.834–0.873) | 0.987 (0.979–0.992) | 99.4% | 0.46 |

- vs baseline (Spearman 0.528, AUC 0.783 on the 120 test texts): large gain from fine-tuning
- Loss plateaus at ~0.455 from step 1000; floor for these soft targets ≈ 0.44 → near converged
- Synthetic > existing data: binary datasets don't teach severity (poor mean 0.60–0.71)
- Models learn what the data contains: ScaLA (swap/delete only) → word order 0.985, missing word
  0.974, but pronoun 0.649, definiteness 0.757
- Generalisation: D1 detects lexical/calque errors (AUC 0.972) though none are in the synthetic data
- DaLAJ alone misses missing/extra word (AUC 0.510) but fixes D1's weak spots in D4:
  preposition 0.946→0.970, adverb 0.937→0.979, pronoun 0.973→0.994
- Paired bootstrap D4 − D1, seed 0 (2000 resamples): Spearman +0.020 (+0.003 to +0.041),
  AUC +0.013 (+0.002 to +0.026) → significant; separate CIs overlapped, the paired test
  removes shared example difficulty
- Seeds 0/1/2:
  | data | Spearman | AUC | pair acc |
  |---|---|---|---|
  | D1 synthetic | 0.836 / 0.838 / 0.835 (0.836 ± 0.002) | 0.974 / 0.977 / 0.975 | 97.5 / 99.4 / 98.1% |
  | D4 synthetic+DaLAJ | 0.856 / 0.840 / 0.847 (0.848 ± 0.008) | 0.987 / 0.977 / 0.986 | 99.4 / 99.4 / 100% |
- D4 ≥ D1 on every seed (Spearman +0.012, AUC +0.008 on average); gain small but consistent;
  D4 more seed-sensitive (SD 0.008 vs 0.002), likely from mixing two data distributions
- Remaining weakness: poor texts scored ~0.46 vs gold ~0.35 → severity under-estimated;
  preposition still weakest error type (AUC ~0.97, mean score ~0.61)
- Decision: train on D4 (synthetic + DaLAJ-GED train/dev) from here on

## 2026-12-02: Step 4, Phase B (which model?)

Data D4, 4000 steps × 32, seed 0; lr: small 1e-4, base 3e-5, large 1.5e-5; dev = 598 toy texts;
Kaggle T4 (training + GPU speed), Kaggle CPU 4 threads (CPU speed); speed = median of 3 runs of
predict.py on 120 texts, model loading included (scripts/benchmark_speed.py).
Notebook with all outputs: notebooks/phaseB_model_comparison.ipynb

| model | params | Spearman (95% CI) | AUC | pair acc | poor mean | train | T4 | CPU |
|---|---|---|---|---|---|---|---|---|
| ELECTRA small (KBLab) | 16M | 0.827 (0.802–0.848) | 0.980 | 98.7% | 0.47 | 3 min | 10.13 s | 10.24 s |
| KB-BERT base | 125M | 0.857 (0.835–0.874) | 0.987 | 99.4% | 0.46 | 8 min | 10.45 s | 13.67 s |
| ELECTRA base (KBLab) | 125M | 0.857 (0.837–0.872) | 0.991 | 100% | 0.42 | 8 min | 10.46 s | 12.80 s |
| ELECTRA base + rank loss 0.5 | 125M | 0.851 (0.828–0.871) | 0.983 | 100% | 0.44 | 8 min | 10.37 s | – |
| ModernBERT base (AI Sweden) | 150M | 0.842 (0.815–0.864) | 0.977 | 98.1% | 0.46 | 15 min | 10.72 s | 16.78 s |
| RoBERTa large (AI Sweden) | 355M | 0.852 (0.829–0.872) | 0.989 | 99.4% | 0.44 | 24 min | 11.61 s | 17.94 s |
| ModernBERT large (AI Sweden) | 396M | 0.863 (0.842–0.881) | 0.990 | 100% | 0.43 | 35 min | 11.48 s | 22.85 s |

- ELECTRA's replaced-token-detection pretraining suits error detection: ELECTRA base has the
  best AUC and severity of the base models; ELECTRA small (16M) still reaches AUC 0.980
- Large models are the only ones strong on prepositions (AUC 0.98–0.99 vs 0.95–0.97)
- ModernBERT base weaker and slower to train; ranking loss did not help (dropped)
- Startup (import torch + transformers) ≈ 5 s on CPU and GPU; on GPU 16M→396M adds only ~1.5 s,
  on CPU model size matters (10.2 s small → 22.9 s ModernBERT large)
  → Step 6 idea: ONNX + onnxruntime + tokenizers to skip the torch/transformers import

## 2026-12-03: Step 4, Phase B decision (ELECTRA base vs ModernBERT large, 3 seeds)

| model | Spearman s0/s1/s2 (mean ± SD) | AUC s0/s1/s2 (mean ± SD) | pair acc |
|---|---|---|---|
| ELECTRA base | 0.856 / 0.849 / 0.855 (0.853 ± 0.004) | 0.990 / 0.989 / 0.990 (0.990 ± 0.001) | 100 / 100 / 100% |
| ModernBERT large | 0.863 / 0.851 / 0.866 (0.860 ± 0.008) | 0.990 / 0.986 / 0.992 (0.989 ± 0.003) | 100 / 99.4 / 100% |

- Paired bootstrap per seed (ModernBERT large − ELECTRA base): Spearman +0.007 / +0.002 / +0.011,
  AUC −0.001 / −0.003 / +0.002; every 95% CI includes 0 → no significant difference
- Speed (120 texts, median of 3): T4 10.0 vs 10.6 s; CPU (4 threads) 12.8 vs 22.9 s;
  startup ≈ 5 s in all cases
- Size 125M / 499 MB vs 396M / 1.6 GB; training 8 vs 35 min
- Per error type (mean of 3 seeds): ModernBERT large better on prepositions (0.996 vs 0.961),
  ELECTRA base better on verb form (0.987 vs 0.968); others ≈ equal
- Decision: ELECTRA base (KBLab/electra-base-swedish-cased-discriminator) on D4 — same accuracy,
  3× smaller, ~1.8× faster on CPU, 4× faster to train, more stable across seeds
