# Run: kbbert_d1_s2

Split: all (598 examples). KB-BERT base, D1, seed 2

| Spearman (95% CI) | ROC-AUC (95% CI) | Pair acc | Time (s) | Samples/min |
|---|---|---|---|---|
| 0.835 (0.805–0.858) | 0.975 (0.961–0.986) | 0.981 | 10.8 | 3311 |

- **Pair acc:** share of good/poor pairs where the good text gets the higher score (159 pairs; only available with --split all).
- Mean predicted score: good 0.95, poor 0.46.

## By error type

AUC of poor texts with this error type against all good texts. 0.5 means the model cannot see this error at all.

| error type | examples | AUC | mean predicted score |
|---|---|---|---|
| verb form / tense | 49 | 0.939 | 0.48 |
| agreement | 41 | 1.000 | 0.39 |
| word order (V2, questions) | 35 | 0.988 | 0.34 |
| definiteness | 32 | 0.990 | 0.38 |
| gender | 30 | 1.000 | 0.39 |
| pronoun (sitt/deras, de/dem) | 26 | 0.986 | 0.48 |
| preposition | 21 | 0.953 | 0.63 |
| adverb / negation placement | 19 | 0.957 | 0.37 |
| compound split | 15 | 0.990 | 0.53 |
| plural form | 11 | 1.000 | 0.42 |
| missing / extra word | 8 | 0.997 | 0.50 |
| lexical / calque / unclear | 8 | 0.961 | 0.48 |
| adjective / adverb form | 2 | 1.000 | 0.39 |