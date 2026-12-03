# Run: electra_base_rank

Split: all (598 examples). KBLab/electra-base-swedish-cased-discriminator, D4, lr 3e-05 --rank-weight 0.5

| Spearman (95% CI) | ROC-AUC (95% CI) | Pair acc | Time (s) | Samples/min |
|---|---|---|---|---|
| 0.850 (0.827–0.871) | 0.982 (0.971–0.991) | 1.000 | 10.1 | 3564 |

- **Pair acc:** share of good/poor pairs where the good text gets the higher score (159 pairs; only available with --split all).
- Mean predicted score: good 0.95, poor 0.44.

## By error type

AUC of poor texts with this error type against all good texts. 0.5 means the model cannot see this error at all.

| error type | examples | AUC | mean predicted score |
|---|---|---|---|
| verb form / tense | 49 | 0.973 | 0.40 |
| agreement | 41 | 1.000 | 0.41 |
| word order (V2, questions) | 35 | 0.976 | 0.30 |
| definiteness | 32 | 0.999 | 0.39 |
| gender | 30 | 0.995 | 0.44 |
| pronoun (sitt/deras, de/dem) | 26 | 0.973 | 0.48 |
| preposition | 21 | 0.943 | 0.59 |
| adverb / negation placement | 19 | 0.993 | 0.29 |
| compound split | 15 | 0.991 | 0.51 |
| plural form | 11 | 1.000 | 0.43 |
| missing / extra word | 8 | 1.000 | 0.40 |
| lexical / calque / unclear | 8 | 0.997 | 0.47 |
| adjective / adverb form | 2 | 0.998 | 0.60 |