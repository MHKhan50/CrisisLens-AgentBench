"""v0.2: multilingual encoders (XLM-R) on HumSet, evaluated exactly like the v0.1 baselines.

One encoder is fine-tuned per seed on all five tasks at once (one sigmoid output per label of every task); each
task is then scored on its own columns with the v0.1 procedure: per-label thresholds chosen on validation, micro-
and macro-F1 on test, 95% intervals that resample whole documents, scores per language. The ensemble averages the
seeds' probabilities. Needs a GPU, ``torch`` and ``transformers``.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.preprocessing import MultiLabelBinarizer

from .benchmark import choose_thresholds, grouped_bootstrap, scores
from .humset import TASKS


def label_space(train: pd.DataFrame, tasks=TASKS):
    """One binariser per task, fitted on training labels; column slices of each task in the joint output."""
    mlbs, slices, start = {}, {}, 0
    for task in tasks:
        mlb = MultiLabelBinarizer().fit(list(train[task]))
        mlbs[task] = mlb
        slices[task] = slice(start, start + len(mlb.classes_))
        start += len(mlb.classes_)
    return mlbs, slices, start


def joint_targets(frame: pd.DataFrame, mlbs: Dict[str, MultiLabelBinarizer]) -> np.ndarray:
    import warnings
    with warnings.catch_warnings():  # labels unseen in training are dropped, as in v0.1
        warnings.simplefilter("ignore")
        return np.hstack([mlbs[t].transform(list(frame[t])) for t in mlbs]).astype(np.float32)


class _Encoded:
    def __init__(self, enc, y=None):
        self.ids, self.y = enc["input_ids"], y

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        item = {"input_ids": self.ids[i]}
        if self.y is not None:
            item["labels"] = self.y[i]
        return item


def _loader(tok, texts: List[str], y, batch: int, max_len: int, shuffle: bool, seed: int):
    import torch
    from torch.utils.data import DataLoader
    enc = tok(texts, truncation=True, max_length=max_len)

    def collate(rows):
        out = tok.pad({"input_ids": [r["input_ids"] for r in rows]}, return_tensors="pt")
        if "labels" in rows[0]:
            out["labels"] = torch.tensor(np.stack([r["labels"] for r in rows]))
        return out

    if shuffle:  # length-bucketed shuffling: batches of similar length, random order of batches
        rng = np.random.default_rng(seed)
        lengths = np.array([len(x) for x in enc["input_ids"]])
        order = rng.permutation(len(lengths))
        chunks = [order[i:i + batch * 50] for i in range(0, len(order), batch * 50)]
        batches = []
        for ch in chunks:
            ch = ch[np.argsort(lengths[ch])]
            batches += [ch[i:i + batch].tolist() for i in range(0, len(ch), batch)]
        rng.shuffle(batches)
        return DataLoader(_Encoded(enc, y), batch_sampler=batches, collate_fn=collate, num_workers=2)
    order = np.argsort([len(x) for x in enc["input_ids"]])
    batches = [order[i:i + batch * 2].tolist() for i in range(0, len(order), batch * 2)]
    return DataLoader(_Encoded(enc, y), batch_sampler=batches, collate_fn=collate, num_workers=2), order


def label_pos_weight(y: np.ndarray, mode: str = "none", cap: float = 30.0):
    """Per-label weight on positive examples, to give rare labels more say in the loss.
    "sqrt": sqrt(negatives / positives), clipped to [1, cap]; "none": no weighting."""
    if mode == "none":
        return None
    if mode != "sqrt":
        raise ValueError(f"unknown pos_weight mode {mode!r}")
    y = np.asarray(y, dtype=float)
    pos = y.sum(axis=0)
    neg = len(y) - pos
    return np.clip(np.sqrt(neg / np.maximum(pos, 1.0)), 1.0, cap).astype(np.float32)


def train_predict(train: pd.DataFrame, evals: Dict[str, pd.DataFrame], y_train: np.ndarray, n_labels: int,
                  seed: int, model_name: str = "xlm-roberta-base", epochs: int = 2, lr: float = 3e-5,
                  batch: int = 32, max_len: int = 256, log=print, pos_weight: str = "none") -> Dict[str, np.ndarray]:
    """Fine-tune one encoder with a multi-label head; return sigmoid probabilities for every frame in ``evals``."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    torch.manual_seed(seed); np.random.seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=n_labels, problem_type="multi_label_classification").to(dev)
    if torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)
    dl = _loader(tok, train["excerpt"].tolist(), y_train, batch, max_len, True, seed)
    steps = epochs * len(dl)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    pw = label_pos_weight(y_train, pos_weight)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=None if pw is None else torch.tensor(pw, dtype=torch.float32, device=dev))
    if pw is not None:
        log(f"pos_weight={pos_weight}: min {pw.min():.2f}, median {np.median(pw):.2f}, max {pw.max():.2f}")
    model.train(); t0 = time.time(); step = 0
    for ep in range(epochs):
        for b in dl:
            b = {k: v.to(dev) for k, v in b.items()}
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                logits = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits
            loss = lossf(logits.float(), b["labels"])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step(); step += 1
            if step % 500 == 0 or step == steps:
                log(f"seed {seed} epoch {ep + 1} step {step}/{steps} loss {loss.item():.4f} "
                    f"{(time.time() - t0) / 60:.1f} min")
    model.eval(); out = {}
    for name, frame in evals.items():
        dl_e, order = _loader(tok, frame["excerpt"].tolist(), None, batch, max_len, False, seed)
        probs = np.zeros((len(frame), n_labels), np.float32); parts = []
        with torch.no_grad():
            for b in dl_e:
                b = {k: v.to(dev) for k, v in b.items()}
                with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                    parts.append(torch.sigmoid(model(**b).logits.float()).cpu().numpy())
        probs[order] = np.concatenate(parts)
        out[name] = probs
    del model; torch.cuda.empty_cache()
    return out


def evaluate_task(task: str, mlb, sl: slice, va: pd.DataFrame, te: pd.DataFrame, yva: np.ndarray, yte: np.ndarray,
                  p_va: np.ndarray, p_te: np.ndarray, n_boot: int, seed: int) -> dict:
    """The v0.1 procedure on one task's columns: validation thresholds, test scores, document bootstrap, languages."""
    yv, yt, pv, pt = yva[:, sl], yte[:, sl], p_va[:, sl], p_te[:, sl]
    th = choose_thresholds(yv, pv)
    pred = (pt >= th).astype(int)
    lang = te["lang"].to_numpy()
    return {"test": scores(yt, pred), "validation": scores(yv, (pv >= th).astype(int)),
            "test_ci": grouped_bootstrap(yt, pred, te["lead_id"].to_numpy(), n_boot, seed),
            "by_language": {l: scores(yt[lang == l], pred[lang == l]) for l in sorted(np.unique(lang))},
            "per_label_f1": {str(c): float(f1_score(yt[:, j], pred[:, j], zero_division=0))
                             for j, c in enumerate(mlb.classes_)},
            "thresholds": {str(c): float(t) for c, t in zip(mlb.classes_, th)}}


def run(df: pd.DataFrame, out_dir: str, seeds=(0, 1, 2), n_boot: int = 1000, log=print, **train_kw) -> dict:
    """Train one encoder per seed (resumable: finished seeds are reused), then score each seed and the ensemble."""
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    tr, va, te = (df[df["split"] == s] for s in ("train", "validation", "test"))
    mlbs, slices, n_labels = label_space(tr)
    ytr, yva, yte = (joint_targets(f, mlbs) for f in (tr, va, te))
    log(f"train {len(tr)}  validation {len(va)}  test {len(te)}  labels {n_labels}")
    probs = {}
    for seed in seeds:
        f = out / f"probs_seed{seed}.npz"
        if f.exists() and np.load(f)["test"].shape == (len(te), n_labels):
            z = np.load(f); probs[seed] = {"validation": z["validation"], "test": z["test"]}
            log(f"seed {seed}: reused"); continue
        t = time.time()
        probs[seed] = train_predict(tr, {"validation": va, "test": te}, ytr, n_labels, seed, log=log, **train_kw)
        np.savez_compressed(f, **probs[seed], test_entry_id=te["entry_id"].to_numpy())
        log(f"seed {seed}: {(time.time() - t) / 60:.1f} min")
    runs = {f"seed{s}": probs[s] for s in seeds}
    runs["ensemble"] = {k: np.mean([probs[s][k] for s in seeds], axis=0) for k in ("validation", "test")}
    results = {}
    for name, p in runs.items():
        results[name] = {task: evaluate_task(task, mlbs[task], slices[task], va, te, yva, yte,
                                             p["validation"], p["test"], n_boot, 0) for task in TASKS}
    summary = {"model": train_kw.get("model_name", "xlm-roberta-base"), "seeds": list(seeds),
               "n": {"train": len(tr), "validation": len(va), "test": len(te)},
               "train_settings": {k: v for k, v in train_kw.items()},
               "tasks": {task: {"ensemble": {"micro_f1": results["ensemble"][task]["test"]["micro_f1"],
                                             "macro_f1": results["ensemble"][task]["test"]["macro_f1"],
                                             "micro_ci": results["ensemble"][task]["test_ci"]["micro_f1"],
                                             "macro_ci": results["ensemble"][task]["test_ci"]["macro_f1"],
                                             "by_language_micro": {l: v["micro_f1"] for l, v in
                                                                   results["ensemble"][task]["by_language"].items()}},
                                "seeds_micro_f1": [results[f"seed{s}"][task]["test"]["micro_f1"] for s in seeds],
                                "seeds_macro_f1": [results[f"seed{s}"][task]["test"]["macro_f1"] for s in seeds]}
                         for task in TASKS}}
    (out / "xlmr_results.json").write_text(json.dumps(results, indent=2))
    (out / "xlmr_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def model_label(model_name: str) -> str:
    names = {"xlm-roberta-base": "XLM-R", "bert-base-multilingual-cased": "mBERT"}
    return names.get(model_name.split("/")[-1], model_name.split("/")[-1])


def compare_markdown(summary: dict, baseline: dict, label: str = "XLM-R") -> str:
    """Table: TF-IDF baseline vs the fine-tuned encoder's ensemble on the document-grouped split, per task."""
    rows = [f"| Task | TF-IDF micro-F1 | {label} micro-F1 (seed ensemble) | Seeds (mean ± SD) | TF-IDF macro-F1 | "
            f"{label} macro-F1 |", "|---|---|---|---|---|---|"]
    for task, s in summary["tasks"].items():
        b = baseline.get(task, {}).get("tfidf_lr", {})
        e = s["ensemble"]; sm = s["seeds_micro_f1"]
        ci = lambda v, c: f"{v:.3f} [{c[0]:.3f}, {c[1]:.3f}]"
        rows.append(f"| {task} | {ci(b['micro_f1'], b['micro_ci']) if b else '–'} | {ci(e['micro_f1'], e['micro_ci'])} | "
                    f"{np.mean(sm):.3f} ± {np.std(sm, ddof=1) if len(sm) > 1 else 0:.3f} | "
                    f"{b.get('macro_f1', float('nan')):.3f} | {e['macro_f1']:.3f} |")
    langs = sorted({l for s in summary["tasks"].values() for l in s["ensemble"]["by_language_micro"]})
    rows += ["", f"Micro-F1 per language, {label} ensemble (TF-IDF in brackets):", "",
             "| Task | " + " | ".join(langs) + " |", "|---|" + "---|" * len(langs)]
    for task, s in summary["tasks"].items():
        bl = baseline.get(task, {}).get("tfidf_lr", {}).get("by_language_micro", {})
        rows.append(f"| {task} | " + " | ".join(
            f"{s['ensemble']['by_language_micro'].get(l, float('nan')):.3f} ({bl.get(l, float('nan')):.3f})"
            for l in langs) + " |")
    return "\n".join(rows)
