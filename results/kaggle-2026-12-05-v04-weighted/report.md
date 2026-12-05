# HumSet: XLM-R, pos_weight sqrt (4 epochs) vs TF-IDF, document-grouped split

| Task | TF-IDF micro-F1 | XLM-R, pos_weight sqrt micro-F1 (seed ensemble) | Seeds (mean ± SD) | TF-IDF macro-F1 | XLM-R, pos_weight sqrt macro-F1 |
|---|---|---|---|---|---|
| sectors | – | 0.753 [0.742, 0.764] | 0.745 ± 0.001 | nan | 0.744 |
| pillars_1d | – | 0.658 [0.640, 0.676] | 0.648 ± 0.003 | nan | 0.635 |
| pillars_2d | – | 0.701 [0.684, 0.717] | 0.694 ± 0.001 | nan | 0.654 |
| subpillars_1d | – | 0.573 [0.554, 0.592] | 0.554 ± 0.016 | nan | 0.494 |
| subpillars_2d | – | 0.565 [0.550, 0.581] | 0.557 ± 0.003 | nan | 0.459 |

Micro-F1 per language, XLM-R, pos_weight sqrt ensemble (TF-IDF in brackets):

| Task | en | es | fr |
|---|---|---|---|
| sectors | 0.760 (nan) | 0.733 (nan) | 0.752 (nan) |
| pillars_1d | 0.684 (nan) | 0.544 (nan) | 0.722 (nan) |
| pillars_2d | 0.719 (nan) | 0.670 (nan) | 0.695 (nan) |
| subpillars_1d | 0.607 (nan) | 0.423 (nan) | 0.624 (nan) |
| subpillars_2d | 0.591 (nan) | 0.524 (nan) | 0.555 (nan) |