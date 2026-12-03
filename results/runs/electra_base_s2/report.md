# Run: electra_base_s2

Split: all (598 examples). KBLab/electra-base-swedish-cased-discriminator, D4, lr 3e-05 --seed 2

| Spearman (95% CI) | ROC-AUC (95% CI) | Pair acc | Time (s) | Samples/min |
|---|---|---|---|---|
| 0.855 (0.836–0.869) | 0.990 (0.983–0.995) | 1.000 | 10.1 | 3570 |

- **Pair acc:** share of good/poor pairs where the good text gets the higher score (159 pairs; only available with --split all).
- Mean predicted score: good 0.94, poor 0.42.

## By error type

AUC of poor texts with this error type against all good texts. 0.5 means the model cannot see this error at all.

| error type | examples | AUC | mean predicted score |
|---|---|---|---|
| verb form / tense | 49 | 0.989 | 0.40 |
| agreement | 41 | 1.000 | 0.38 |
| word order (V2, questions) | 35 | 0.988 | 0.36 |
| definiteness | 32 | 0.998 | 0.38 |
| gender | 30 | 0.991 | 0.37 |
| pronoun (sitt/deras, de/dem) | 26 | 0.984 | 0.44 |
| preposition | 21 | 0.973 | 0.55 |
| adverb / negation placement | 19 | 0.994 | 0.39 |
| compound split | 15 | 0.999 | 0.45 |
| plural form | 11 | 1.000 | 0.34 |
| missing / extra word | 8 | 0.996 | 0.49 |
| lexical / calque / unclear | 8 | 0.995 | 0.48 |
| adjective / adverb form | 2 | 0.998 | 0.45 |