# Run: electra_base

Split: all (598 examples). KBLab/electra-base-swedish-cased-discriminator, D4, lr 3e-05 

| Spearman (95% CI) | ROC-AUC (95% CI) | Pair acc | Time (s) | Samples/min |
|---|---|---|---|---|
| 0.856 (0.838–0.871) | 0.992 (0.987–0.996) | 1.000 | 10.1 | 3563 |

- **Pair acc:** share of good/poor pairs where the good text gets the higher score (159 pairs; only available with --split all).
- Mean predicted score: good 0.94, poor 0.42.

## By error type

AUC of poor texts with this error type against all good texts. 0.5 means the model cannot see this error at all.

| error type | examples | AUC | mean predicted score |
|---|---|---|---|
| verb form / tense | 49 | 0.991 | 0.43 |
| agreement | 41 | 1.000 | 0.38 |
| word order (V2, questions) | 35 | 0.989 | 0.36 |
| definiteness | 32 | 1.000 | 0.36 |
| gender | 30 | 0.998 | 0.37 |
| pronoun (sitt/deras, de/dem) | 26 | 0.992 | 0.46 |
| preposition | 21 | 0.955 | 0.56 |
| adverb / negation placement | 19 | 0.997 | 0.38 |
| compound split | 15 | 1.000 | 0.45 |
| plural form | 11 | 1.000 | 0.35 |
| missing / extra word | 8 | 0.996 | 0.44 |
| lexical / calque / unclear | 8 | 1.000 | 0.45 |
| adjective / adverb form | 2 | 1.000 | 0.49 |