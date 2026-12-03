# Run: modernbert_large_s2

Split: all (598 examples). AI-Sweden-Models/ModernBERT-large, D4, lr 1.5e-05 --seed 2

| Spearman (95% CI) | ROC-AUC (95% CI) | Pair acc | Time (s) | Samples/min |
|---|---|---|---|---|
| 0.866 (0.844–0.883) | 0.992 (0.985–0.997) | 1.000 | 11.2 | 3193 |

- **Pair acc:** share of good/poor pairs where the good text gets the higher score (159 pairs; only available with --split all).
- Mean predicted score: good 0.94, poor 0.42.

## By error type

AUC of poor texts with this error type against all good texts. 0.5 means the model cannot see this error at all.

| error type | examples | AUC | mean predicted score |
|---|---|---|---|
| verb form / tense | 49 | 0.975 | 0.43 |
| agreement | 41 | 1.000 | 0.39 |
| word order (V2, questions) | 35 | 1.000 | 0.32 |
| definiteness | 32 | 1.000 | 0.34 |
| gender | 30 | 0.994 | 0.38 |
| pronoun (sitt/deras, de/dem) | 26 | 0.998 | 0.46 |
| preposition | 21 | 0.998 | 0.52 |
| adverb / negation placement | 19 | 0.995 | 0.38 |
| compound split | 15 | 1.000 | 0.43 |
| plural form | 11 | 1.000 | 0.39 |
| missing / extra word | 8 | 1.000 | 0.40 |
| lexical / calque / unclear | 8 | 1.000 | 0.47 |
| adjective / adverb form | 2 | 1.000 | 0.39 |