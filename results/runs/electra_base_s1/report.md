# Run: electra_base_s1

Split: all (598 examples). KBLab/electra-base-swedish-cased-discriminator, D4, lr 3e-05 --seed 1

| Spearman (95% CI) | ROC-AUC (95% CI) | Pair acc | Time (s) | Samples/min |
|---|---|---|---|---|
| 0.849 (0.830–0.866) | 0.989 (0.981–0.996) | 1.000 | 10.1 | 3547 |

- **Pair acc:** share of good/poor pairs where the good text gets the higher score (159 pairs; only available with --split all).
- Mean predicted score: good 0.94, poor 0.43.

## By error type

AUC of poor texts with this error type against all good texts. 0.5 means the model cannot see this error at all.

| error type | examples | AUC | mean predicted score |
|---|---|---|---|
| verb form / tense | 49 | 0.983 | 0.42 |
| agreement | 41 | 1.000 | 0.39 |
| word order (V2, questions) | 35 | 0.983 | 0.37 |
| definiteness | 32 | 0.997 | 0.37 |
| gender | 30 | 0.996 | 0.38 |
| pronoun (sitt/deras, de/dem) | 26 | 0.990 | 0.48 |
| preposition | 21 | 0.961 | 0.56 |
| adverb / negation placement | 19 | 0.998 | 0.37 |
| compound split | 15 | 0.999 | 0.44 |
| plural form | 11 | 1.000 | 0.34 |
| missing / extra word | 8 | 0.997 | 0.48 |
| lexical / calque / unclear | 8 | 0.996 | 0.48 |
| adjective / adverb form | 2 | 1.000 | 0.45 |