# Run: kbbert_d4_s1

Split: all (598 examples). KB-BERT base, D4, seed 1

| Spearman (95% CI) | ROC-AUC (95% CI) | Pair acc | Time (s) | Samples/min |
|---|---|---|---|---|
| 0.840 (0.813–0.863) | 0.977 (0.964–0.988) | 0.994 | 10.2 | 3509 |

- **Pair acc:** share of good/poor pairs where the good text gets the higher score (159 pairs; only available with --split all).
- Mean predicted score: good 0.94, poor 0.47.

## By error type

AUC of poor texts with this error type against all good texts. 0.5 means the model cannot see this error at all.

| error type | examples | AUC | mean predicted score |
|---|---|---|---|
| verb form / tense | 49 | 0.935 | 0.49 |
| agreement | 41 | 0.993 | 0.43 |
| word order (V2, questions) | 35 | 0.988 | 0.36 |
| definiteness | 32 | 1.000 | 0.39 |
| gender | 30 | 1.000 | 0.40 |
| pronoun (sitt/deras, de/dem) | 26 | 0.966 | 0.53 |
| preposition | 21 | 0.965 | 0.61 |
| adverb / negation placement | 19 | 0.965 | 0.41 |
| compound split | 15 | 0.986 | 0.54 |
| plural form | 11 | 0.999 | 0.44 |
| missing / extra word | 8 | 0.996 | 0.46 |
| lexical / calque / unclear | 8 | 1.000 | 0.42 |
| adjective / adverb form | 2 | 1.000 | 0.44 |