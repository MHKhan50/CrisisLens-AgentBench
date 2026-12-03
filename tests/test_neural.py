import numpy as np
import pandas as pd

from crisislens_agentbench.neural import compare_markdown, evaluate_task, joint_targets, label_space


def _frame(n, seed):
    rng = np.random.default_rng(seed)
    labels = ["a", "b", "c"]
    rows = []
    for i in range(n):
        pick = [l for l in labels if rng.random() < 0.4]
        rows.append({"entry_id": f"e{seed}-{i}", "lead_id": f"d{i // 3}", "lang": ["en", "fr", "es"][i % 3],
                     "excerpt": "x", **{t: pick for t in ("sectors", "pillars_1d", "pillars_2d", "subpillars_1d",
                                                           "subpillars_2d")}})
    return pd.DataFrame(rows)


def test_joint_label_space_and_task_scoring():
    tr, va, te = _frame(60, 0), _frame(30, 1), _frame(30, 2)
    mlbs, slices, n = label_space(tr)
    assert n == 15 and slices["pillars_1d"] == slice(3, 6)
    yva, yte = joint_targets(va, mlbs), joint_targets(te, mlbs)
    perfect = evaluate_task("sectors", mlbs["sectors"], slices["sectors"], va, te, yva, yte, yva, yte, 20, 0)
    assert perfect["test"]["micro_f1"] == 1.0 and set(perfect["by_language"]) == {"en", "es", "fr"}


def test_compare_markdown_has_every_task():
    tasks = ("sectors", "pillars_1d", "pillars_2d", "subpillars_1d", "subpillars_2d")
    e = {"micro_f1": 0.7, "macro_f1": 0.5, "micro_ci": [0.6, 0.8], "macro_ci": [0.4, 0.6], "by_language_micro": {"en": 0.7}}
    summary = {"tasks": {t: {"ensemble": e, "seeds_micro_f1": [0.7, 0.71, 0.69], "seeds_macro_f1": [0.5] * 3} for t in tasks}}
    baseline = {t: {"tfidf_lr": e} for t in tasks}
    md = compare_markdown(summary, baseline)
    assert all(f"| {t} |" in md for t in tasks)
