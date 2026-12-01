# Run: kbbert_d1

Split: all (598 examples). KB-BERT base, D1 synthetic, 4000 steps

| Spearman (95% CI) | ROC-AUC (95% CI) | Pair acc | Time (s) | Samples/min |
|---|---|---|---|---|
| 0.836 (0.807–0.860) | 0.974 (0.959–0.986) | 0.975 | 10.0 | 3577 |

- **Pair acc:** share of good/poor pairs where the good text gets the higher score (159 pairs; only available with --split all).
- Mean predicted score: good 0.95, poor 0.46.

## By error type

AUC of poor texts with this error type against all good texts. 0.5 means the model cannot see this error at all.

| error type | examples | AUC | mean predicted score |
|---|---|---|---|
| verb form / tense | 49 | 0.956 | 0.49 |
| agreement | 41 | 1.000 | 0.38 |
| word order (V2, questions) | 35 | 0.983 | 0.35 |
| definiteness | 32 | 0.993 | 0.39 |
| gender | 30 | 0.990 | 0.39 |
| pronoun (sitt/deras, de/dem) | 26 | 0.973 | 0.50 |
| preposition | 21 | 0.946 | 0.61 |
| adverb / negation placement | 19 | 0.937 | 0.38 |
| compound split | 15 | 0.987 | 0.54 |
| plural form | 11 | 1.000 | 0.43 |
| missing / extra word | 8 | 0.971 | 0.51 |
| lexical / calque / unclear | 8 | 0.972 | 0.48 |
| adjective / adverb form | 2 | 1.000 | 0.41 |