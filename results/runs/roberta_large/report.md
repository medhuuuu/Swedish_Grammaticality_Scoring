# Run: roberta_large

Split: all (598 examples). AI-Sweden-Models/roberta-large-1160k, D4, lr 1.5e-05 

| Spearman (95% CI) | ROC-AUC (95% CI) | Pair acc | Time (s) | Samples/min |
|---|---|---|---|---|
| 0.843 (0.821–0.862) | 0.978 (0.966–0.988) | 0.994 | 10.9 | 3282 |

- **Pair acc:** share of good/poor pairs where the good text gets the higher score (159 pairs; only available with --split all).
- Mean predicted score: good 0.95, poor 0.45.

## By error type

AUC of poor texts with this error type against all good texts. 0.5 means the model cannot see this error at all.

| error type | examples | AUC | mean predicted score |
|---|---|---|---|
| verb form / tense | 49 | 0.973 | 0.46 |
| agreement | 41 | 0.974 | 0.46 |
| word order (V2, questions) | 35 | 1.000 | 0.33 |
| definiteness | 32 | 0.999 | 0.36 |
| gender | 30 | 0.999 | 0.38 |
| pronoun (sitt/deras, de/dem) | 26 | 0.994 | 0.49 |
| preposition | 21 | 0.936 | 0.58 |
| adverb / negation placement | 19 | 1.000 | 0.37 |
| compound split | 15 | 0.967 | 0.51 |
| plural form | 11 | 0.999 | 0.43 |
| missing / extra word | 8 | 0.998 | 0.43 |
| lexical / calque / unclear | 8 | 0.998 | 0.42 |
| adjective / adverb form | 2 | 1.000 | 0.47 |