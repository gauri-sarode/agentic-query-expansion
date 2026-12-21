"""EXPLORATORY external selective baseline of configs/bertqpp_baseline_precommit.json:
BERT-QPP (Arabzadeh et al., CIKM 2021), a cross-encoder over [query, BM25
top-1 document] fine-tuned with MSE, trained per fold on the main study's
fitting data with two targets: BM25 nDCG@10 (BQ_perf, routed by lowest
prediction) and Delta (BQ_delta). Folds, labels, Mono_cheap(D) and the
routing/bootstrap code are scripts/81, 87 and 89's, unchanged.

Steps:
  train CORPUS [...]  fit + score each fold, time inference;
                      writes results/bertqpp/{corpus}.json (local)
  analyze             contrasts on all 8 corpora, Holm over Mono_cheapD - BQ_delta;
                      writes rounded aggregates to docs/bertqpp_baseline.json

Usage: PYTHONPATH=. .venv/bin/python scripts/90_bertqpp_baseline.py {train CORPUS ...|analyze} [--smoke]
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, ".")


def _load(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


a89 = _load("a89", "scripts/89_depth_signal_stage2_analysis.py")
a87, a81 = a89.a87, a89.a81
a86 = _load("a86", "scripts/86_depth_signal_features.py")
STAGE1, STAGE2 = a87.CORPORA, a89.CORPORA
OUT = Path("results/bertqpp")
MAXLEN, BATCH, EPOCHS, LR, SEED = 256, 16, 2, 2e-5, 42

_frame = a81.frame


def _frame_with_b(qids, base, rankings, b, r, qrels):  # also keep BM25 nDCG@10, BQ_perf's target
    df = _frame(qids, base, rankings, b, r, qrels)
    df["b"] = b
    return df


a81.frame = _frame_with_b


def folds(c: str) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    if c in STAGE2:
        return a89.frames(c)
    return a81.nq_tripclick(c) if c in ("nq", "tripclick") else a81.beir(c)


def device():
    import torch
    return "mps" if torch.backends.mps.is_available() else "cpu"


def fit(pairs: list[tuple[str, str]], y: np.ndarray, smoke: bool):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    from src.config import CONFIG

    torch.manual_seed(SEED)
    tok = AutoTokenizer.from_pretrained(CONFIG.reranker_model)
    model = AutoModelForSequenceClassification.from_pretrained(CONFIG.reranker_model, num_labels=1)
    torch.nn.init.normal_(model.classifier.weight, std=0.02)  # fresh regression head
    torch.nn.init.zeros_(model.classifier.bias)
    model.to(device()).train()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    epochs = 1 if smoke else EPOCHS
    steps = epochs * int(np.ceil(len(pairs) / BATCH))
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    rng = np.random.default_rng(SEED)
    for _ in range(epochs):
        for i in np.array_split(rng.permutation(len(pairs)), max(1, int(np.ceil(len(pairs) / BATCH)))):
            enc = tok([pairs[j][0] for j in i], [pairs[j][1] for j in i], truncation=True, max_length=MAXLEN,
                      padding=True, return_tensors="pt").to(device())
            loss = torch.nn.functional.mse_loss(model(**enc).logits.squeeze(-1),
                                                torch.tensor(y[i], dtype=torch.float32, device=device()))
            loss.backward()
            opt.step(), sched.step(), opt.zero_grad()
        if device() == "mps":
            torch.mps.empty_cache()
    return tok, model.eval()


def predict(tok, model, pairs: list[tuple[str, str]]) -> np.ndarray:
    import torch

    out = []
    with torch.no_grad():
        for i in range(0, len(pairs), 64):
            b = pairs[i:i + 64]
            enc = tok([q for q, _ in b], [d for _, d in b], truncation=True, max_length=MAXLEN, padding=True,
                      return_tensors="pt").to(device())
            out.append(model(**enc).logits.squeeze(-1).float().cpu().numpy())
    return np.concatenate(out)


def train(c: str, smoke: bool) -> None:
    from src.retrieval import bm25_index

    rank, qtext, fit_q = a86.frames(c)
    top1 = {q: r[0][0] for q, r in rank.items() if r}
    doc = a86.doc_texts(c, set(top1.values()))
    pair = lambda q: (qtext[q], doc.get(top1.get(q), ""))  # noqa: E731  (no hit: empty document)
    preds, note = {}, []
    for k, (tr, te) in enumerate(folds(c)):
        if smoke:
            tr, te = tr.iloc[:64], te.iloc[:64]
        P_tr, P_te = [pair(q) for q in tr.index], [pair(q) for q in te.index]
        for name, target in (("BQ_perf", "b"), ("BQ_delta", "delta")):
            t = time.time()
            tok, model = fit(P_tr, tr[target].to_numpy(dtype=float), smoke)
            p = predict(tok, model, P_te)
            for q, v in zip(te.index, p):
                preds.setdefault(q, {})[name] = float(-v if name == "BQ_perf" else v)  # BQ_perf: low predicted nDCG first
            note.append(f"fold {k} {name}: {len(P_tr)} fit, {len(P_te)} test, {time.time() - t:.0f}s")
            print(c, note[-1], flush=True)
    db = f"data/{c}_bm25.sqlite3"
    sample = sorted(fit_q, key=a86._h)[:50]
    lat = []
    if Path(db).exists():  # DBPedia: index deleted, no comparable text-fetch timing
        predict(tok, model, [pair(sample[0])])
        for q in sample:
            t = time.perf_counter()
            d = bm25_index.get_texts([top1[q]], db)
            predict(tok, model, [(qtext[q], d.get(top1[q], ""))])
            lat.append(time.perf_counter() - t)
    OUT.mkdir(parents=True, exist_ok=True)
    out = {"scores": preds, "note": note, "latency_s": {"median": float(np.median(lat)), "p95": float(np.percentile(lat, 95))}
           if lat else None, "n_no_hit": sum(q not in top1 for q in rank)}
    (OUT / f"{c}{'_smoke' if smoke else ''}.json").write_text(json.dumps(out))


def mono(c: str, tr: pd.DataFrame, te: pd.DataFrame) -> dict:
    if c in STAGE1:
        cos = json.loads(Path(f"results/depth_signal/{c}_cos.json").read_text())
        pr, bm = a87.probes(c), a87.bm25(c)
        tr, te = a87.attach(tr, cos, pr, bm), a87.attach(te, cos, pr, bm)
    return {k: lgb.LGBMRegressor(**a81.LGB).fit(tr[f].to_numpy(), tr["delta"].to_numpy()).predict(te[f].to_numpy())
            for k, f in (("Mono_cheap", a87.CHEAP), ("Mono_cheapD", a87.CHEAP + a87.D))}


def analyse(c: str) -> dict:
    bq = json.loads((OUT / f"{c}.json").read_text())
    sc, tests = {k: [] for k in ("Mono_cheap", "Mono_cheapD", "BQ_perf", "BQ_delta")}, []
    for tr, te in folds(c):
        for k, v in mono(c, tr, te).items():
            sc[k].append(v)
        for k in ("BQ_perf", "BQ_delta"):
            sc[k].append(np.array([bq["scores"][q][k] for q in te.index]))
        tests.append(te)
    te = pd.concat(tests)
    d, F, R = te["delta"].to_numpy(), te["F"].to_numpy(), te["R"].to_numpy()
    sc = {k: np.concatenate(v) for k, v in sc.items()}
    sc["random"] = None
    pairs = [("Mono_cheapD", "BQ_delta"), ("Mono_cheapD", "BQ_perf"), ("BQ_delta", "random"), ("BQ_perf", "random"),
             ("BQ_delta", "Mono_cheap"), ("Mono_cheapD", "Mono_cheap")]
    contrasts, pt = a81.boot_contrasts(sc, d, pairs)
    pols = [k for k in sc if sc[k] is not None]
    return {"n_test": int(len(d)), "routing_gain": pt, "contrasts": contrasts,
            "gap_closure": {k: dict(zip(("estimate", "ci"), a87.gap_closure(sc[k], d))) for k in pols},
            "helped_auc": {k: a81.auc(d > a81.EPS, sc[k]) for k in pols},
            "reachability_auc": {k: a81.auc(R[F], sc[k][F]) if 0 < R[F].sum() < F.sum() else None for k in pols},
            "bq_latency_s": bq["latency_s"], "bq_n_no_hit": bq["n_no_hit"]}


def analyze() -> None:
    holm = _load("da50", "scripts/50_decision_analyses.py").holm
    res = {"_note": "EXPLORATORY external baseline, configs/bertqpp_baseline_precommit.json (committed before training). "
                    "Fixed-pool reranking. Aggregates only."}
    for c in (*STAGE1, *STAGE2):
        r = res[c] = analyse(c)
        k = r["contrasts"]["Mono_cheapD - BQ_delta"]
        print(f"{c:9s} cheapD-BQd {k['estimate']:+.4f} {np.round(k['ci'], 4)} | BQd-rand "
              f"{r['contrasts']['BQ_delta - random']['estimate']:+.4f} | BQp-rand {r['contrasts']['BQ_perf - random']['estimate']:+.4f}"
              f" | closure BQd {r['gap_closure']['BQ_delta']['estimate']:.3f} cheapD {r['gap_closure']['Mono_cheapD']['estimate']:.3f}",
              flush=True)
    res["primary_holm"] = holm({c: res[c]["contrasts"]["Mono_cheapD - BQ_delta"]["p"] for c in (*STAGE1, *STAGE2)})
    print("Holm:", res["primary_holm"])
    Path("docs/bertqpp_baseline.json").write_text(json.dumps(a87.rnd(res), indent=1))


if __name__ == "__main__":
    smoke = "--smoke" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--smoke"]
    if args[0] == "train":
        for c in args[1:]:
            train(c, smoke)
    else:
        analyze()
