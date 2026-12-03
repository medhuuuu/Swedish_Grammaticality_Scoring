# Run: modernbert_large_s1

Split: all (598 examples). AI-Sweden-Models/ModernBERT-large, D4, lr 1.5e-05 --seed 1

| Spearman (95% CI) | ROC-AUC (95% CI) | Pair acc | Time (s) | Samples/min |
|---|---|---|---|---|
| 0.851 (0.826–0.872) | 0.986 (0.976–0.994) | 0.994 | 11.4 | 3151 |

- **Pair acc:** share of good/poor pairs where the good text gets the higher score (159 pairs; only available with --split all).
- Mean predicted score: good 0.94, poor 0.44.

## By error type

AUC of poor texts with this error type against all good texts. 0.5 means the model cannot see this error at all.

| error type | examples | AUC | mean predicted score |
|---|---|---|---|
| verb form / tense | 49 | 0.958 | 0.45 |
| agreement | 41 | 0.999 | 0.43 |
| word order (V2, questions) | 35 | 1.000 | 0.35 |
| definiteness | 32 | 1.000 | 0.36 |
| gender | 30 | 0.986 | 0.39 |
| pronoun (sitt/deras, de/dem) | 26 | 0.979 | 0.48 |
| preposition | 21 | 0.997 | 0.51 |
| adverb / negation placement | 19 | 0.987 | 0.40 |
| compound split | 15 | 1.000 | 0.43 |
| plural form | 11 | 1.000 | 0.40 |
| missing / extra word | 8 | 0.998 | 0.45 |
| lexical / calque / unclear | 8 | 0.998 | 0.48 |
| adjective / adverb form | 2 | 1.000 | 0.40 |