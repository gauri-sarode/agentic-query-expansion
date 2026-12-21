"""Stage 2 (CONFIRMATORY) of configs/depth_signal_precommit.json on BEIR
SCIDOCS and BEIR Quora. Models, features, routing and bootstrap are the
Stage-1 ones (scripts/87, scripts/81), unchanged.

Steps:
  audit    label-free, run before any judgment is read: self-id check, SHA256
           of every cached Stage-2 file and of the split manifest, and the
           probe_20 timing (cross-encoder on the BM25 top 20, 50 fit queries).
           Writes docs/depth_signal_stage2_audit.json.
  analyze  the single confirmatory pass: reads qrels, labels Delta/F/R, fits
           on the fitting data, scores test once, Holm over {SCIDOCS, Quora}.
           Refuses to run if any audited file changed. Writes rounded
           aggregates to docs/depth_signal_stage2.json.

Usage: PYTHONPATH=. .venv/bin/python scripts/89_depth_signal_stage2_analysis.py {audit|analyze}
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, ".")


def _load(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


a87 = _load("a87", "scripts/87_depth_signal_analysis.py")
a81, auc, EPS, AVG, LGB = a87.a81, a87.auc, a87.EPS, a87.AVG, a87.LGB
CORPORA = ("scidocs", "quora")
QRELS = {"scidocs": ["scidocs"], "quora": ["quora-dev", "quora-test"]}
SPLIT = Path("configs/depth_signal_stage2_split.json")
AUDIT = Path("docs/depth_signal_stage2_audit.json")
FILES = ["bm25.json", "rerank.json", "telemetry.json"]


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def hashed_files() -> dict[str, str]:
    paths = [SPLIT] + [Path(f"results/{c}/{f}") for c in CORPORA for f in FILES] + \
            [Path(f"results/depth_signal/{c}_cos.json") for c in CORPORA]
    return {str(p): _sha(p) for p in paths}


def audit() -> None:
    from src.retrieval import bm25_index
    from src.retrieval.rerank import rerank as ce

    out = {"files_sha256": hashed_files(), "self_id_in_ranking": {}, "telemetry_same_ranking": {}, "probe_20_s": {}}
    split = json.loads(SPLIT.read_text())
    texts = {c: {} for c in CORPORA}
    from src.data import load_queries
    for c in CORPORA:
        for n in QRELS[c]:
            texts[c].update(load_queries(n))
        bm = json.loads(Path(f"results/{c}/bm25.json").read_text())
        rr = json.loads(Path(f"results/{c}/rerank.json").read_text())
        tel = json.loads(Path(f"results/{c}/telemetry.json").read_text())
        out["self_id_in_ranking"][c] = int(sum(any(d == q for d, _ in v["ranking"]) for src_ in (bm, rr)
                                               for q, v in src_.items()))
        out["telemetry_same_ranking"][c] = float(np.mean([v["same_ranking"] for v in tel.values()]))
        out["n"] = {**out.get("n", {}), c: {"bm25": len(bm), "rerank": len(rr), "telemetry": len(tel)}}
        fit = sorted(split[c]["fold"]) if c == "scidocs" else split[c]["fit"]
        sample = sorted(fit, key=lambda q: hashlib.sha256(f"{q}:42".encode()).hexdigest())[:50]
        db = f"data/{c}_bm25.sqlite3"
        ce(texts[c][sample[0]], list(bm25_index.get_texts([d for d, _ in bm[sample[0]]["ranking"][:20]], db).items()))
        lat = []
        for q in sample:
            t = time.perf_counter()
            docs = bm25_index.get_texts([d for d, _ in bm[q]["ranking"][:20]], db)
            ce(texts[c][q], list(docs.items()), top_k=20)
            lat.append(time.perf_counter() - t)
        out["probe_20_s"][c] = {"median": float(np.median(lat)), "p95": float(np.percentile(lat, 95))}
    AUDIT.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "files_sha256"}, indent=1))


def frames(c: str) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    from src.data import load_qrels

    ndcg = _load("iv49", "scripts/49_intervention_analysis.py").ndcg
    qrels = {}
    for n in QRELS[c]:
        qrels.update(load_qrels(n))
    bm = json.loads(Path(f"results/{c}/bm25.json").read_text())
    rr = json.loads(Path(f"results/{c}/rerank.json").read_text())
    tel = json.loads(Path(f"results/{c}/telemetry.json").read_text())
    cos = json.loads(Path(f"results/depth_signal/{c}_cos.json").read_text())
    split = json.loads(SPLIT.read_text())[c]
    qids = sorted(split["fold"]) if c == "scidocs" else split["fit"] + split["test"]
    rank = {q: bm[q]["ranking"] for q in qids}
    b = ndcg(qids, {q: [d for d, _ in rank[q]] for q in qids}, qrels)
    r = ndcg(qids, {q: [d for d, _ in rr[q]["ranking"]] for q in qids}, qrels)
    base = np.array([tel[q]["t0"] + [bm[q]["nqc"], bm[q]["qlen"]] for q in qids], dtype=float)
    df = a81.frame(qids, base, rank, b, r, qrels)
    df[a87.D] = np.array([a87.d_features(cos[q]) for q in qids])
    df[a87.P20] = np.array([a87.probe_features(rank[q], [[d, rr[q]["ce_all"].get(d, np.nan)] for d, _ in rank[q][:20]],
                                               20, n, l) for q, n, l in zip(qids, df["nqc"], df["qlen"])])
    if c == "scidocs":
        fold = np.array([split["fold"][q] for q in qids])
        return [(df[fold != k], df[fold == k]) for k in range(5)]
    test = set(split["test"])
    m = np.array([q in test for q in qids])
    return [(df[~m], df[m])]


def analyse(c: str, probe_s: float) -> dict:
    feats = {"Mono_cheap": a87.CHEAP, "Mono_cheapD": a87.CHEAP + a87.D, "Mono_full": a87.FULL,
             "Mono_fullD": a87.FULL + a87.D, "Mono_D": a87.D + ["nqc", "qlen"], "Probe20": a87.P20}
    preds, tests, imp = {k: [] for k in [*feats, "S"]}, [], []
    for tr, te in frames(c):
        for k, f in feats.items():
            m = lgb.LGBMRegressor(**LGB).fit(tr[f].to_numpy(), tr["delta"].to_numpy())
            preds[k].append(m.predict(te[f].to_numpy()))
            if k == "Mono_cheapD":
                g = m.booster_.feature_importance("gain")
                imp.append(dict(zip(f, g / g.sum())))
        y = tr["F"].to_numpy().astype(int)
        s = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression(max_iter=2000, random_state=42)).fit(tr[a81.BASE].to_numpy(), y)
        preds["S"].append(s.predict_proba(te[a81.BASE].to_numpy())[:, 1])
        tests.append(te)
    te = pd.concat(tests)
    d, F, R = te["delta"].to_numpy(), te["F"].to_numpy(), te["R"].to_numpy()
    sc = {k: np.concatenate(v) for k, v in preds.items()}
    sc["random"] = None
    pairs = [("Mono_cheapD", "Mono_cheap"), ("Mono_fullD", "Mono_full"), ("Mono_cheapD", "S"),
             ("Mono_D", "random"), ("Mono_cheapD", "Probe20")] + [(k, "random") for k in sc if k not in ("random", "Mono_D")]
    contrasts, pt = a81.boot_contrasts(sc, d, pairs)
    orc = float(np.mean([np.sort(np.clip(d, 0, None))[::-1][: int(np.floor(b * len(d)))].sum() / len(d) for b in AVG]))
    pols = [k for k in sc if sc[k] is not None]
    meta = json.loads(Path(f"results/depth_signal/{c}_meta.json").read_text())
    rr = json.loads(Path(f"results/{c}/rerank.json").read_text())
    tel = json.loads(Path(f"results/{c}/telemetry.json").read_text())
    lat = {"query_encode_median_s": meta["query_encode_s"]["median"], "query_encode_p95_s": meta["query_encode_s"]["p95"],
           "probe_20_median_s": probe_s, "rerank_median_s": float(np.median([v["ms"] for v in rr.values()])) / 1000,
           "telemetry_median_s": float(np.median([v["ms"] for v in tel.values()])) / 1000}
    return {
        "n_test": int(len(d)), "failure_rate": float(F.mean()), "reachable_among_failing": float(R[F].mean()) if F.any() else None,
        "mean_delta": float(d.mean()), "G_oracle": orc, "routing_gain": pt, "contrasts": contrasts,
        "gap_closure": {k: dict(zip(("estimate", "ci"), a87.gap_closure(sc[k], d))) for k in pols},
        "helped_auc": {k: auc(d > EPS, sc[k]) for k in pols},
        "spearman_delta": {k: float(spearmanr(sc[k], d).statistic) for k in pols},
        "reachability_auc": {k: auc(R[F], sc[k][F]) if 0 < R[F].sum() < F.sum() else None for k in pols},
        "harm_among_selected": {k: {f"b{int(b * 100)}": float((d[np.argsort(-sc[k], kind="stable")[: int(np.floor(b * len(d)))]] < -EPS).mean())
                                    for b in AVG} for k in ("Mono_cheap", "Mono_cheapD", "S")},
        "D_importance_in_Mono_cheapD": {f: float(np.mean([i[f] for i in imp])) for f in a87.D},
        "D_univariate_spearman_delta": {f: float(spearmanr(te[f], d).statistic) for f in a87.D},
        "latency": lat,
    }


def analyze() -> None:
    au = json.loads(AUDIT.read_text())
    changed = [p for p, h in au["files_sha256"].items() if _sha(Path(p)) != h]
    assert not changed, f"audited files changed since the audit: {changed}"
    assert all(v == 0 for v in au["self_id_in_ranking"].values()), "self-id found in a ranking"
    holm = _load("da50", "scripts/50_decision_analyses.py").holm
    res = {"_note": "CONFIRMATORY Stage 2 of configs/depth_signal_precommit.json; single pass after "
                    "docs/depth_signal_stage2_audit.json. Fixed-pool reranking. Aggregates only.",
           "prediction": "positive on SCIDOCS; no significant difference on Quora (fixed 2026-12-21)"}
    ps = {}
    for c in CORPORA:
        r = analyse(c, au["probe_20_s"][c]["median"])
        res[c] = r
        k = r["contrasts"]["Mono_cheapD - Mono_cheap"]
        ps[c] = k["p"]
        print(f"{c:8s} cheapD-cheap {k['estimate']:+.4f} {np.round(k['ci'], 4)} p={k['p']} | fullD-full "
              f"{r['contrasts']['Mono_fullD - Mono_full']['estimate']:+.4f} | cheapD-S {r['contrasts']['Mono_cheapD - S']['estimate']:+.4f} "
              f"| closure cheap {r['gap_closure']['Mono_cheap']['estimate']:.3f} cheapD {r['gap_closure']['Mono_cheapD']['estimate']:.3f}",
              flush=True)
    res["primary_holm"] = holm(ps)
    est = {c: res[c]["contrasts"]["Mono_cheapD - Mono_cheap"]["estimate"] for c in CORPORA}
    confirmed = [c for c in CORPORA if res["primary_holm"][c]["reject"] and est[c] > 0]
    res["decision_rule"] = {"confirmed_on": confirmed, "positive_on_both": all(v > 0 for v in est.values()),
                            "constructive_framing": bool(confirmed) and all(v > 0 for v in est.values())}
    print("Holm:", res["primary_holm"], "\ndecision:", res["decision_rule"])
    Path("docs/depth_signal_stage2.json").write_text(json.dumps(a87.rnd(res), indent=1))


if __name__ == "__main__":
    {"audit": audit, "analyze": analyze}[sys.argv[1]]()
