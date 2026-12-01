# Run: kbbert_d4

Split: all (598 examples). KBLab/bert-base-swedish-cased, D4, lr 3e-05 

| Spearman (95% CI) | ROC-AUC (95% CI) | Pair acc | Time (s) | Samples/min |
|---|---|---|---|---|
| 0.857 (0.835–0.873) | 0.987 (0.979–0.993) | 0.994 | 10.5 | 3404 |

- **Pair acc:** share of good/poor pairs where the good text gets the higher score (159 pairs; only available with --split all).
- Mean predicted score: good 0.94, poor 0.46.

## By error type

AUC of poor texts with this error type against all good texts. 0.5 means the model cannot see this error at all.

| error type | examples | AUC | mean predicted score |
|---|---|---|---|
| verb form / tense | 49 | 0.973 | 0.47 |
| agreement | 41 | 0.995 | 0.41 |
| word order (V2, questions) | 35 | 0.997 | 0.37 |
| definiteness | 32 | 0.999 | 0.39 |
| gender | 30 | 1.000 | 0.38 |
| pronoun (sitt/deras, de/dem) | 26 | 0.994 | 0.49 |
| preposition | 21 | 0.969 | 0.62 |
| adverb / negation placement | 19 | 0.979 | 0.39 |
| compound split | 15 | 0.982 | 0.53 |
| plural form | 11 | 0.996 | 0.47 |
| missing / extra word | 8 | 0.995 | 0.44 |
| lexical / calque / unclear | 8 | 0.997 | 0.45 |
| adjective / adverb form | 2 | 1.000 | 0.43 |