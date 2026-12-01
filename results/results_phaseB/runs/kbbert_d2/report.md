# Run: kbbert_d2

Split: all (598 examples). KB-BERT base, D2 DaLAJ, 4000 steps

| Spearman (95% CI) | ROC-AUC (95% CI) | Pair acc | Time (s) | Samples/min |
|---|---|---|---|---|
| 0.723 (0.685–0.758) | 0.926 (0.901–0.948) | 0.956 | 10.0 | 3579 |

- **Pair acc:** share of good/poor pairs where the good text gets the higher score (159 pairs; only available with --split all).
- Mean predicted score: good 0.95, poor 0.60.

## By error type

AUC of poor texts with this error type against all good texts. 0.5 means the model cannot see this error at all.

| error type | examples | AUC | mean predicted score |
|---|---|---|---|
| verb form / tense | 49 | 0.964 | 0.56 |
| agreement | 41 | 0.910 | 0.52 |
| word order (V2, questions) | 35 | 0.999 | 0.50 |
| definiteness | 32 | 0.998 | 0.51 |
| gender | 30 | 0.999 | 0.48 |
| pronoun (sitt/deras, de/dem) | 26 | 0.848 | 0.76 |
| preposition | 21 | 0.848 | 0.70 |
| adverb / negation placement | 19 | 0.889 | 0.60 |
| compound split | 15 | 0.941 | 0.74 |
| plural form | 11 | 0.949 | 0.56 |
| missing / extra word | 8 | 0.510 | 0.77 |
| lexical / calque / unclear | 8 | 1.000 | 0.45 |
| adjective / adverb form | 2 | 0.995 | 0.72 |