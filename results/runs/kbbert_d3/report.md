# Run: kbbert_d3

Split: all (598 examples). KB-BERT base, D3 ScaLA, 4000 steps

| Spearman (95% CI) | ROC-AUC (95% CI) | Pair acc | Time (s) | Samples/min |
|---|---|---|---|---|
| 0.589 (0.528–0.640) | 0.810 (0.774–0.844) | 0.818 | 10.0 | 3585 |

- **Pair acc:** share of good/poor pairs where the good text gets the higher score (159 pairs; only available with --split all).
- Mean predicted score: good 0.95, poor 0.71.

## By error type

AUC of poor texts with this error type against all good texts. 0.5 means the model cannot see this error at all.

| error type | examples | AUC | mean predicted score |
|---|---|---|---|
| verb form / tense | 49 | 0.883 | 0.65 |
| agreement | 41 | 0.809 | 0.79 |
| word order (V2, questions) | 35 | 0.985 | 0.48 |
| definiteness | 32 | 0.757 | 0.73 |
| gender | 30 | 0.805 | 0.71 |
| pronoun (sitt/deras, de/dem) | 26 | 0.649 | 0.81 |
| preposition | 21 | 0.791 | 0.80 |
| adverb / negation placement | 19 | 0.769 | 0.66 |
| compound split | 15 | 0.912 | 0.67 |
| plural form | 11 | 0.711 | 0.75 |
| missing / extra word | 8 | 0.974 | 0.54 |
| lexical / calque / unclear | 8 | 0.996 | 0.59 |
| adjective / adverb form | 2 | 0.551 | 0.68 |