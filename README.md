# crisislens-humanitarian-text-classification v0.1

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24429734.svg)](https://doi.org/10.5281/zenodo.24429734)

An open-source research prototype for organising public humanitarian reporting into civilian-centred categories while preserving source provenance and verbatim evidence.

**Scope:** humanitarian NLP, evidence management, uncertainty communication, and human-reviewed research. This is not a weapon, targeting, military-intelligence, surveillance, or autonomous aid-allocation system. Classification is not fact verification.

## v0.1: dataset audit, data governance, reproducible baseline and evaluation

The research dataset is **HumSet** (Fekih et al., Findings of EMNLP 2022; Apache-2.0): 154,104 expert-annotated excerpts (version 2.0.0: 129,268 train, 11,940 validation, 12,896 test) from humanitarian response documents in **English, French and Spanish**, labelled with five multi-label sets of the DEEP analytical framework (sectors, first- and second-level pillars and sub-pillars). It is downloaded from the Hugging Face Hub at run time and never redistributed; the download writes a manifest with the dataset revision and the SHA-256 of every file.

v0.1 answers three questions before any neural model is trained:

1. **What is in the data?** Sizes per split and language, documents and projects, label counts, labels per excerpt, excerpts with no label, prevalence by language.
2. **Can the split be trusted?** Share of validation and test excerpts whose source document, project or normalised text also occurs in training, and duplicate texts with conflicting labels.
3. **How far does a transparent baseline get?** A prior baseline and TF-IDF word and character n-grams with one-vs-rest logistic regression on all five tasks, thresholds chosen on validation only, micro- and macro-F1 with 95% intervals that resample whole documents, scores per language, on the official split and on a document-grouped re-split where no document appears in two splits.

Run on Kaggle (CPU, Internet on): notebook `notebooks/kaggle_humset_v01.ipynb`, Kaggle name **"CrisisLens HumSet Audit and Baselines (CPU)"**. Or locally:

```bash
python -m pip install -e ".[dev]"
pytest -q
crisislens humset-download --data-dir data/humset
crisislens humset-audit --data-dir data/humset --reports reports
crisislens humset-baselines --data-dir data/humset --reports reports
```

The v0.1.0 scaffold is kept: an evidence-preserving pipeline (intake, classification, evidence extraction, safety review, report assembly) on fictional smoke-test data, `crisislens train / evaluate / analyse`.

## v0.1 results (Kaggle, CPU)

Files: `results/kaggle-2026-11-21/` (audit, baselines, data manifest with file hashes). HumSet 2.0.0, Hub revision
`0dcf831`.

**The official split shares documents across splits.** 97.1% of validation and 96.9% of test excerpts come from a
document that also has excerpts in training (identical excerpt text: 2.7% and 2.9%). The official split is therefore
an excerpt-level split, and a model can learn a document's wording and topics from its training excerpts. We add a
**document-grouped re-split** (80/10/10 of documents, shuffled within each document's main language) in which no
document appears in two splits.

TF-IDF (word 1-2 and character 3-5 n-grams) with one-vs-rest logistic regression, per-label thresholds chosen on
validation; micro-F1 with 95% intervals from resampling whole documents:

| Task (classes) | Official split | Document-grouped split | Drop | Spanish vs English (grouped) |
|---|---|---|---|---|
| sectors (11) | 0.737 [0.729, 0.745] | 0.716 [0.702, 0.727] | −0.021 | 0.677 vs 0.725 |
| pillars_1d (7) | 0.691 [0.680, 0.702] | 0.617 [0.600, 0.635] | −0.074 | 0.500 vs 0.650 |
| pillars_2d (6) | 0.696 [0.686, 0.705] | 0.655 [0.638, 0.672] | −0.041 | 0.635 vs 0.669 |
| subpillars_1d (36) | 0.660 [0.648, 0.671] | 0.569 [0.552, 0.588] | −0.091 | 0.446 vs 0.598 |
| subpillars_2d (19) | 0.613 [0.603, 0.623] | 0.533 [0.516, 0.549] | −0.080 | 0.489 vs 0.561 |

What v0.1 shows:
- Document leakage inflates scores on the official split by 0.02 to 0.09 micro-F1, most on the fine-grained
  sub-pillars. Results on the official split overstate how a model does on a new document.
- Spanish is the hardest language on every task in the grouped split, although it has more training excerpts
  (27,810) than French (24,990); French is close to English.
- The data hold 4,210 duplicate texts within training and 774 duplicate texts with different sector labels, a floor on
  the label noise any model faces.
- Macro-F1 (in `baselines.md`) is well below micro-F1 for the sub-pillar tasks, so rare labels are where v0.2 has the
  most to gain.

## v0.2: XLM-R results

XLM-R base, fine-tuned with three seeds on all five tasks at once (one sigmoid output per label), on the same
document-grouped split, scored with the v0.1 procedure. Code: `src/crisislens_agentbench/neural.py`,
`crisislens humset-xlmr`. Kaggle (GPU T4 x2, Internet on, about 55 minutes per seed): `notebooks/kaggle_humset_v02.ipynb`,
Kaggle name **"CrisisLens HumSet XLM-R (GPU)"**. Run of 4 December 2026, HumSet 2.0.0 (files and checksums in
[`results/kaggle-2026-12-04-v02/`](results/kaggle-2026-12-04-v02/)).

| Task | TF-IDF micro-F1 | XLM-R micro-F1 (3-seed ensemble) | Single seeds (mean ± SD) | TF-IDF macro-F1 | XLM-R macro-F1 |
|---|---|---|---|---|---|
| sectors | 0.716 [0.703, 0.728] | 0.740 [0.727, 0.751] | 0.731 ± 0.002 | 0.707 | 0.715 |
| pillars_1d | 0.618 [0.601, 0.635] | 0.629 [0.611, 0.647] | 0.617 ± 0.003 | 0.591 | 0.590 |
| pillars_2d | 0.655 [0.639, 0.672] | 0.689 [0.672, 0.705] | 0.686 ± 0.000 | 0.581 | 0.625 |
| subpillars_1d | 0.566 [0.549, 0.584] | 0.537 [0.519, 0.555] | 0.527 ± 0.003 | 0.474 | 0.345 |
| subpillars_2d | 0.534 [0.517, 0.551] | 0.534 [0.518, 0.550] | 0.528 ± 0.003 | 0.393 | 0.366 |

The TF-IDF baseline was rerun in the same notebook and is within 0.003 of the v0.1 table.

What v0.2 shows:
- XLM-R is ahead on the coarse tasks: +0.024 micro-F1 on sectors and +0.034 on pillars_2d. The two
  intervals only just overlap, so the gain is likely but not yet shown by a paired test.
- It is not ahead on the fine-grained tasks: level on subpillars_2d and 0.029 behind on subpillars_1d. Macro-F1
  shows why: on subpillars_1d (36 labels) it falls from 0.474 to 0.345, so the rare labels are lost. A larger
  model does not fix the v0.1 weakness by itself.
- It narrows the Spanish gap on sectors (Spanish 0.726 against 0.677 for TF-IDF; English 0.743 against 0.726),
  but much less on the sub-pillars.
- Seeds agree closely (SD ≤ 0.003); the ensemble adds 0.003 to 0.012 over a single seed.

## v0.3: training length and a second encoder

Same split, data (HumSet 2.0.0, same checksums) and scoring; three seeds each. Runs of 4 December 2026:
XLM-R base for 4 epochs instead of 2 (`notebooks/kaggle_humset_v03.ipynb`, about 100 minutes per seed) and
multilingual BERT for 2 epochs (`notebooks/kaggle_humset_mbert.ipynb`). Reports in
[`results/kaggle-2026-12-04-xlmr-4ep/`](results/kaggle-2026-12-04-xlmr-4ep/) and
[`results/kaggle-2026-12-04-mbert/`](results/kaggle-2026-12-04-mbert/).

Micro-F1 of the seed ensemble (macro-F1 in brackets); 95% bootstrap intervals in the reports.

| Task | TF-IDF | XLM-R, 2 epochs | mBERT, 2 epochs | **XLM-R, 4 epochs** |
|---|---|---|---|---|
| sectors | 0.716 (0.707) | 0.740 (0.715) | 0.747 (0.724) | **0.763** (0.745) |
| pillars_1d | 0.618 (0.591) | 0.629 (0.590) | 0.652 (0.612) | **0.665** (0.636) |
| pillars_2d | 0.655 (0.581) | 0.689 (0.625) | 0.698 (0.635) | **0.707** (0.654) |
| subpillars_1d | 0.566 (**0.474**) | 0.537 (0.345) | 0.564 (0.373) | **0.578** (0.432) |
| subpillars_2d | 0.534 (0.393) | 0.534 (0.366) | 0.555 (0.383) | **0.578** (**0.415**) |

What v0.3 shows:
- **v0.2 under-trained XLM-R.** Two more epochs raise micro-F1 by 0.018 to 0.044 on every task. XLM-R at 4 epochs
  is now ahead of TF-IDF on all five tasks; on four of them (all but subpillars_1d) the 95% intervals do not overlap.
- **Rare labels are still the weak point.** On subpillars_1d (36 labels) macro-F1 is 0.432 against 0.474 for TF-IDF:
  the encoder wins on frequent labels and still loses rare ones. Class weighting or per-label thresholds are next.
- **Spanish still lags** (pillars_1d: Spanish 0.549, English 0.692, French 0.722).
- mBERT at 2 epochs beats XLM-R at 2 epochs on every task, but XLM-R at 4 epochs beats both. The encoders are
  therefore compared only at equal, short training here; which is better once both have converged is not tested
  (mBERT at 4 epochs is reported under v0.4).
- Seeds agree closely (SD ≤ 0.007).

## v0.4: class weighting for rare labels

Same split, data (same checksums), seeds 0–2, 4 epochs and validation-chosen per-label thresholds as v0.3. The only
change is a positive-class weight of √(negatives/positives) per label, clipped to [1, 30], in the loss (`--pos-weight
sqrt`; `notebooks/kaggle_humset_v04_weighted.ipynb`). Run of 5 December 2026; reports in
[`results/kaggle-2026-12-05-v04-weighted/`](results/kaggle-2026-12-05-v04-weighted/).

Seed ensemble, micro-F1 / macro-F1; the 95% bootstrap interval of the weighted macro-F1 is in brackets.

| Task (labels) | TF-IDF | XLM-R 4 ep (v0.3) | XLM-R 4 ep, weighted (v0.4) | Change in macro-F1 |
|---|---|---|---|---|
| sectors (11) | 0.716 / 0.707 | 0.763 / 0.745 | 0.753 / 0.744 [0.728, 0.757] | −0.001 |
| pillars_1d (7) | 0.618 / 0.591 | 0.665 / 0.636 | 0.658 / 0.635 [0.614, 0.654] | −0.001 |
| pillars_2d (6) | 0.655 / 0.581 | 0.707 / 0.654 | 0.701 / 0.654 [0.627, 0.679] | 0.000 |
| subpillars_1d (36) | 0.566 / 0.474 | 0.578 / 0.432 | 0.573 / **0.494** [0.470, 0.510] | **+0.062** |
| subpillars_2d (19) | 0.534 / 0.393 | 0.578 / 0.415 | 0.565 / **0.459** [0.435, 0.484] | **+0.044** |

What v0.4 shows:
- **Weighting fixes the rare-label weakness.** On the two fine-grained tasks, macro-F1 rises by 0.044 and 0.062, and
  on subpillars_1d the encoder no longer trails TF-IDF (0.494 against 0.474, though the interval still includes
  0.474). The v0.3 values lie below both new intervals.
- **The cost is small and on frequent labels.** Micro-F1 falls by 0.005 to 0.013 on every task. On the coarse tasks
  macro-F1 is unchanged.
- **Some labels are still almost never found**, for example "Shock/Event → Mitigating Factors" (F1 0.01),
  "At Risk → Number Of People At Risk" (0.00) and "Priority Interventions → Expressed By Population" (0.10). These
  need more data or label merging, not loss weights.
- **Spanish still lags** on fine-grained labels (subpillars_1d micro-F1: Spanish 0.423, English 0.607, French 0.624).
- The comparison with v0.3 is between separate runs, not a paired test on the same predictions. Seeds agree closely
  (SD ≤ 0.016).

Which setting to use depends on the goal: unweighted training for the best overall (micro) score, weighted training
when the rare categories matter, as they usually do in humanitarian analysis.

### mBERT at 4 epochs (unweighted)

Same settings as XLM-R in v0.3 (4 epochs, no class weights), run on 5 December 2026; reports in
[`results/kaggle-2026-12-05-mbert-4ep/`](results/kaggle-2026-12-05-mbert-4ep/) (files named `mbert_*`).

| Task | XLM-R 4 ep | mBERT 4 ep | XLM-R 4 ep, weighted |
|---|---|---|---|
| sectors | 0.763 / 0.745 | **0.765** / **0.747** | 0.753 / 0.744 |
| pillars_1d | 0.665 / 0.636 | **0.672** / **0.641** | 0.658 / 0.635 |
| pillars_2d | 0.707 / 0.654 | **0.710** / **0.655** | 0.701 / 0.654 |
| subpillars_1d | 0.578 / 0.432 | **0.590** / 0.440 | 0.573 / **0.494** |
| subpillars_2d | 0.578 / 0.415 | **0.585** / 0.428 | 0.565 / **0.459** |

The values are micro-F1 / macro-F1 of the three-seed ensemble.

- At equal training (4 epochs, unweighted), mBERT is slightly ahead of XLM-R on every task and both measures
  (+0.002 to +0.012 micro-F1). The intervals overlap, so the two encoders are effectively tied here.
- Class weighting matters more than the choice of encoder for rare labels: weighted XLM-R beats both unweighted
  models on macro-F1 for the two fine-grained tasks by 0.03–0.05.
- The natural next run is therefore weighted mBERT.

### Weighted mBERT (v0.4b): the 2 × 2 comparison

The run suggested above: mBERT with the same √ weights, 4 epochs, seeds 0–2, run on 6 December 2026; report in
[`results/kaggle-2026-12-06-mbert-weighted/`](results/kaggle-2026-12-06-mbert-weighted/).

| Task | XLM-R | XLM-R, weighted | mBERT | mBERT, weighted |
|---|---|---|---|---|
| sectors | 0.763 / 0.745 | 0.753 / 0.744 | **0.765** / **0.747** | 0.755 / 0.745 |
| pillars_1d | 0.665 / 0.636 | 0.658 / 0.635 | **0.672** / 0.641 | 0.668 / **0.644** |
| pillars_2d | 0.707 / 0.654 | 0.701 / 0.654 | **0.710** / **0.655** | 0.705 / 0.651 |
| subpillars_1d | 0.578 / 0.432 | 0.573 / 0.494 | 0.590 / 0.440 | **0.599** / **0.496** |
| subpillars_2d | 0.578 / 0.415 | 0.565 / **0.459** | **0.585** / 0.428 | 0.577 / 0.456 |

Micro-F1 / macro-F1 of the three-seed ensemble. Weighted mBERT intervals and per-language scores are in the report.

- **The weighting result replicates on a second encoder.** For mBERT, macro-F1 rises by 0.056 (subpillars_1d) and
  0.028 (subpillars_2d); for XLM-R by 0.062 and 0.044. Coarse tasks are unchanged within ±0.004 for both.
- **Weighted mBERT is the best single setting for the fine-grained tasks.** On subpillars_1d it has the highest
  micro-F1 (0.599) and macro-F1 (0.496) of all four, so here weighting did not cost overall accuracy at all. On
  subpillars_2d it is level with weighted XLM-R (0.456 against 0.459 macro).
- **The cost on frequent labels stays small:** micro-F1 changes by −0.010 to +0.009 against unweighted mBERT.
- **Spanish remains the weak language** (subpillars_1d micro-F1: Spanish 0.460, English 0.632, French 0.632), though
  weighted mBERT narrows the gap against weighted XLM-R (Spanish 0.423).
- The four runs are separate trainings on the same split and seeds, not a paired test on shared predictions; seeds
  agree closely (SD ≤ 0.010 for weighted mBERT).

## Critical limitations
1. Bundled data is fictional and tests software execution only.
2. Synthetic metrics are not evidence of real-world accuracy.
3. A predicted category is not proof that an event occurred.
4. Evidence sentences are verbatim excerpts from supplied text, not independently corroborated facts.
5. v0.1.0 is English-oriented, single-label, and not validated for operational decisions.
6. Human review is mandatory before publication or use.
7. Do not ingest personal identifiers or sensitive victim information.

## Roadmap

| Version | Scope |
|---|---|
| **v0.1** | Dataset audit, data governance, reproducible baseline and evaluation (done; results above) |
| v0.2 | Neural-network training and multilingual classification (XLM-R and multilingual encoders, seeds, calibration, cross-lingual transfer) |
| v0.3 | Multi-agent architecture: evidence retrieval and claim verification with provenance |
| v0.4 | Research benchmark: ablations, cross-language testing and robustness |
| v1.0 | Hugging Face model and dataset-card release, interactive demo, research paper and GitHub release |

Code: MIT. Dataset licences remain separate; check terms before use.

## How to cite

```bibtex
@software{hussain2026crisislens,
  author    = {Hussain, Muzammal},
  title     = {{crisislens-humanitarian-text-classification}: dataset audit and document-grouped baselines for multilingual
               humanitarian text classification ({HumSet})},
  year      = {2026},
  version   = {0.1.2},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24429735},
  url       = {https://doi.org/10.5281/zenodo.24429735}
}
```

Please also cite HumSet: Fekih et al. (2022), *Findings of EMNLP 2022*.
