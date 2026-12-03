# Run: electra_small

Split: all (598 examples). KBLab/electra-small-swedish-cased-discriminator, D4, lr 0.0001 

| Spearman (95% CI) | ROC-AUC (95% CI) | Pair acc | Time (s) | Samples/min |
|---|---|---|---|---|
| 0.827 (0.802–0.848) | 0.980 (0.970–0.989) | 0.987 | 10.0 | 3591 |

- **Pair acc:** share of good/poor pairs where the good text gets the higher score (159 pairs; only available with --split all).
- Mean predicted score: good 0.93, poor 0.47.

## By error type

AUC of poor texts with this error type against all good texts. 0.5 means the model cannot see this error at all.

| error type | examples | AUC | mean predicted score |
|---|---|---|---|
| verb form / tense | 49 | 0.990 | 0.46 |
| agreement | 41 | 0.999 | 0.42 |
| word order (V2, questions) | 35 | 0.969 | 0.43 |
| definiteness | 32 | 0.991 | 0.42 |
| gender | 30 | 0.999 | 0.37 |
| pronoun (sitt/deras, de/dem) | 26 | 0.964 | 0.51 |
| preposition | 21 | 0.970 | 0.60 |
| adverb / negation placement | 19 | 0.994 | 0.36 |
| compound split | 15 | 0.997 | 0.43 |
| plural form | 11 | 0.991 | 0.42 |
| missing / extra word | 8 | 0.898 | 0.52 |
| lexical / calque / unclear | 8 | 0.973 | 0.56 |
| adjective / adverb form | 2 | 1.000 | 0.53 |