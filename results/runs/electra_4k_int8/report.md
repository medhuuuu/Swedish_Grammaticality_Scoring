# Run: electra_4k_int8

Split: all (598 examples). ELECTRA base, D4, electra_4k, ONNX int8

| Spearman (95% CI) | ROC-AUC (95% CI) | Pair acc | Time (s) | Samples/min |
|---|---|---|---|---|
| 0.838 (0.815–0.857) | 0.982 (0.972–0.990) | 0.994 | 7.2 | 4989 |

- **Pair acc:** share of good/poor pairs where the good text gets the higher score (159 pairs; only available with --split all).
- Mean predicted score: good 0.93, poor 0.44.

## By error type

AUC of poor texts with this error type against all good texts. 0.5 means the model cannot see this error at all.

| error type | examples | AUC | mean predicted score |
|---|---|---|---|
| verb form / tense | 49 | 0.975 | 0.43 |
| agreement | 41 | 0.995 | 0.42 |
| word order (V2, questions) | 35 | 0.990 | 0.38 |
| definiteness | 32 | 0.995 | 0.39 |
| gender | 30 | 0.994 | 0.39 |
| pronoun (sitt/deras, de/dem) | 26 | 0.970 | 0.48 |
| preposition | 21 | 0.928 | 0.56 |
| adverb / negation placement | 19 | 0.988 | 0.40 |
| compound split | 15 | 0.995 | 0.45 |
| plural form | 11 | 1.000 | 0.38 |
| missing / extra word | 8 | 0.988 | 0.47 |
| lexical / calque / unclear | 8 | 0.986 | 0.46 |
| adjective / adverb form | 2 | 1.000 | 0.47 |