# HumSet: mBERT, pos_weight sqrt (4 epochs) vs TF-IDF, document-grouped split

| Task | TF-IDF micro-F1 | mBERT, pos_weight sqrt micro-F1 (seed ensemble) | Seeds (mean ± SD) | TF-IDF macro-F1 | mBERT, pos_weight sqrt macro-F1 |
|---|---|---|---|---|---|
| sectors | – | 0.755 [0.744, 0.766] | 0.746 ± 0.001 | nan | 0.745 |
| pillars_1d | – | 0.668 [0.650, 0.685] | 0.653 ± 0.001 | nan | 0.644 |
| pillars_2d | – | 0.705 [0.691, 0.722] | 0.698 ± 0.002 | nan | 0.651 |
| subpillars_1d | – | 0.599 [0.581, 0.617] | 0.581 ± 0.010 | nan | 0.496 |
| subpillars_2d | – | 0.577 [0.562, 0.592] | 0.565 ± 0.002 | nan | 0.456 |

Micro-F1 per language, mBERT, pos_weight sqrt ensemble (TF-IDF in brackets):

| Task | en | es | fr |
|---|---|---|---|
| sectors | 0.767 (nan) | 0.721 (nan) | 0.756 (nan) |
| pillars_1d | 0.702 (nan) | 0.534 (nan) | 0.730 (nan) |
| pillars_2d | 0.727 (nan) | 0.669 (nan) | 0.698 (nan) |
| subpillars_1d | 0.632 (nan) | 0.460 (nan) | 0.632 (nan) |
| subpillars_2d | 0.608 (nan) | 0.524 (nan) | 0.568 (nan) |
