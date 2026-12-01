# Run: kbbert_d1_test

Split: test (120 examples). KB-BERT base, D1, test split for baseline comparison

| Spearman (95% CI) | ROC-AUC (95% CI) | Pair acc | Time (s) | Samples/min |
|---|---|---|---|---|
| 0.872 (0.806–0.910) | 0.984 (0.950–1.000) | – | 9.8 | 734 |

- **Pair acc:** share of good/poor pairs where the good text gets the higher score (0 pairs; only available with --split all).
- Mean predicted score: good 0.95, poor 0.45.
