# Run: electra_8k_int8

Split: all (598 examples). ELECTRA base, D4, electra_8k, ONNX int8

| Spearman (95% CI) | ROC-AUC (95% CI) | Pair acc | Time (s) | Samples/min |
|---|---|---|---|---|
| 0.852 (0.831–0.870) | 0.981 (0.971–0.990) | 1.000 | 10.5 | 3403 |

- **Pair acc:** share of good/poor pairs where the good text gets the higher score (159 pairs; only available with --split all).
- Mean predicted score: good 0.94, poor 0.43.

## By error type

AUC of poor texts with this error type against all good texts. 0.5 means the model cannot see this error at all.

| error type | examples | AUC | mean predicted score |
|---|---|---|---|
| verb form / tense | 49 | 0.982 | 0.41 |
| agreement | 41 | 0.979 | 0.41 |
| word order (V2, questions) | 35 | 0.986 | 0.36 |
| definiteness | 32 | 0.999 | 0.36 |
| gender | 30 | 0.998 | 0.40 |
| pronoun (sitt/deras, de/dem) | 26 | 0.969 | 0.47 |
| preposition | 21 | 0.952 | 0.54 |
| adverb / negation placement | 19 | 0.994 | 0.37 |
| compound split | 15 | 1.000 | 0.46 |
| plural form | 11 | 1.000 | 0.36 |
| missing / extra word | 8 | 1.000 | 0.43 |
| lexical / calque / unclear | 8 | 0.990 | 0.45 |
| adjective / adverb form | 2 | 1.000 | 0.40 |