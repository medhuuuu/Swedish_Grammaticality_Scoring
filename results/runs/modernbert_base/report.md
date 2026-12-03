# Run: modernbert_base

Split: all (598 examples). AI-Sweden-Models/ModernBERT-base, D4, lr 3e-05 

| Spearman (95% CI) | ROC-AUC (95% CI) | Pair acc | Time (s) | Samples/min |
|---|---|---|---|---|
| 0.842 (0.815–0.864) | 0.977 (0.966–0.987) | 0.981 | 10.5 | 3417 |

- **Pair acc:** share of good/poor pairs where the good text gets the higher score (159 pairs; only available with --split all).
- Mean predicted score: good 0.93, poor 0.46.

## By error type

AUC of poor texts with this error type against all good texts. 0.5 means the model cannot see this error at all.

| error type | examples | AUC | mean predicted score |
|---|---|---|---|
| verb form / tense | 49 | 0.962 | 0.48 |
| agreement | 41 | 0.986 | 0.43 |
| word order (V2, questions) | 35 | 1.000 | 0.34 |
| definiteness | 32 | 0.997 | 0.38 |
| gender | 30 | 0.998 | 0.39 |
| pronoun (sitt/deras, de/dem) | 26 | 0.969 | 0.51 |
| preposition | 21 | 0.949 | 0.60 |
| adverb / negation placement | 19 | 0.971 | 0.38 |
| compound split | 15 | 0.995 | 0.48 |
| plural form | 11 | 0.993 | 0.51 |
| missing / extra word | 8 | 0.997 | 0.44 |
| lexical / calque / unclear | 8 | 0.990 | 0.47 |
| adjective / adverb form | 2 | 0.967 | 0.61 |