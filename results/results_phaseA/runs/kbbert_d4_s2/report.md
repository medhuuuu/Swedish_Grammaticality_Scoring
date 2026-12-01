# Run: kbbert_d4_s2

Split: all (598 examples). KB-BERT base, D4, seed 2

| Spearman (95% CI) | ROC-AUC (95% CI) | Pair acc | Time (s) | Samples/min |
|---|---|---|---|---|
| 0.847 (0.824–0.867) | 0.986 (0.978–0.993) | 1.000 | 10.6 | 3387 |

- **Pair acc:** share of good/poor pairs where the good text gets the higher score (159 pairs; only available with --split all).
- Mean predicted score: good 0.94, poor 0.44.

## By error type

AUC of poor texts with this error type against all good texts. 0.5 means the model cannot see this error at all.

| error type | examples | AUC | mean predicted score |
|---|---|---|---|
| verb form / tense | 49 | 0.975 | 0.46 |
| agreement | 41 | 0.994 | 0.40 |
| word order (V2, questions) | 35 | 0.991 | 0.35 |
| definiteness | 32 | 1.000 | 0.37 |
| gender | 30 | 1.000 | 0.38 |
| pronoun (sitt/deras, de/dem) | 26 | 0.993 | 0.46 |
| preposition | 21 | 0.971 | 0.60 |
| adverb / negation placement | 19 | 0.955 | 0.39 |
| compound split | 15 | 0.991 | 0.51 |
| plural form | 11 | 0.998 | 0.43 |
| missing / extra word | 8 | 0.995 | 0.43 |
| lexical / calque / unclear | 8 | 1.000 | 0.43 |
| adjective / adverb form | 2 | 1.000 | 0.45 |