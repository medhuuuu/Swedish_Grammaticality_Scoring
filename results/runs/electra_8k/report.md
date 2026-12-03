# Run: electra_8k

Split: all (598 examples). ELECTRA base, D4, 8000 steps, torch (final)

| Spearman (95% CI) | ROC-AUC (95% CI) | Pair acc | Time (s) | Samples/min |
|---|---|---|---|---|
| 0.865 (0.847–0.880) | 0.992 (0.986–0.996) | 1.000 | 10.1 | 3551 |

- **Pair acc:** share of good/poor pairs where the good text gets the higher score (159 pairs; only available with --split all).
- Mean predicted score: good 0.95, poor 0.41.

## By error type

AUC of poor texts with this error type against all good texts. 0.5 means the model cannot see this error at all.

| error type | examples | AUC | mean predicted score |
|---|---|---|---|
| verb form / tense | 49 | 0.985 | 0.41 |
| agreement | 41 | 1.000 | 0.37 |
| word order (V2, questions) | 35 | 1.000 | 0.34 |
| definiteness | 32 | 1.000 | 0.35 |
| gender | 30 | 1.000 | 0.38 |
| pronoun (sitt/deras, de/dem) | 26 | 0.981 | 0.45 |
| preposition | 21 | 0.977 | 0.53 |
| adverb / negation placement | 19 | 0.995 | 0.36 |
| compound split | 15 | 0.999 | 0.46 |
| plural form | 11 | 1.000 | 0.34 |
| missing / extra word | 8 | 1.000 | 0.39 |
| lexical / calque / unclear | 8 | 0.997 | 0.45 |
| adjective / adverb form | 2 | 0.997 | 0.57 |