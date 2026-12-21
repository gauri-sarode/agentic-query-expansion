"""Stage 1 of configs/depth_signal_precommit.json (EXPLORATORY): does adding
dense-agreement-at-depth features (D, from scripts/86 cosines) to a single
pre-action benefit model improve budget-averaged routing gain for
fixed-pool reranking? Frames, labels, base/deep features, the learner and
the routing/bootstrap code are scripts/81's, unchanged.

Writes rounded aggregates only to docs/depth_signal_stage1.json and prints
the kill-rule verdict.

Usage: PYTHONPATH=. .venv/bin/python scripts/87_depth_signal_analysis.py [--smoke]
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, ".")


def _load(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


a81 = _load("a81", "scripts/81_actionability.py")
probe_features = _load("pp60", "scripts/60_partial_probe.py").probe_features
auc, route, route_at, LGB, EPS, AVG = a81.auc, a81.route, a81.route_at, a81.LGB, a81.EPS, a81.AVG
CORPORA = ("nq", "tripclick", "arguana", "fiqa", "dbpedia", "hotpotqa")
D = [f"D{i}" for i in range(1, 9)]
CHEAP, FULL = a81.CHEAP_BASE + a81.DEEP, a81.BASE + a81.DEEP
P20 = [f"p{i}" for i in range(9)]
KILL_MIN, KILL_FLOOR, KILL_COUNT = 0.005, -0.005, 3


def d_features(c: list) -> list[float]:
    c = np.array([np.nan if x is None else x for x in c[:100]], dtype=float)
    n = len(c)
    top = np.nanmax(c[:10])
    deep = c[10:] if n > 10 else np.array([np.nan])
    d2 = 0.0 if n <= 10 or np.all(np.isnan(deep)) else float(np.nanmax(deep))
    d4 = float(np.nansum(deep > top) / 90) if n > 10 else 0.0
    d5 = float(np.nanmean(c[10:30]) - np.nanmean(c[:10])) if n > 10 else 0.0
    ok = ~np.isnan(c)
    d6 = spearmanr(np.arange(n)[ok], -c[ok]).statistic if ok.sum() >= 3 else 0.0
    order = np.argsort(-np.nan_to_num(c, nan=-np.inf), kind="stable")
    return [top, d2, d2 - top, d4, d5, float(np.nan_to_num(d6)), (order[0] + 1) / 100, float((order[:10] < 10).sum() / 10)]


def probes(corpus: str) -> dict:
    p = Path("results/probes")
    if corpus in ("nq", "tripclick"):
        return {**json.loads((p / f"{corpus}_val.json").read_text()), **json.loads((p / f"{corpus}_test.json").read_text())}
    return json.loads((p / f"{corpus}_all.json").read_text())


def bm25(corpus: str) -> dict:
    if corpus in ("nq", "tripclick"):
        return {q: r for sp in ("val", "test") for q, r in
                json.loads(Path(f"results/interventions/{corpus}_{sp}_bm25.json").read_text()).items()}
    return {q: v["ranking"] for q, v in json.loads(Path(f"results/{corpus}/bm25.json").read_text()).items()}


def latency(corpus: str) -> dict:
    p = Path(f"results/{corpus}/latency.json")
    lat = json.loads(p.read_text()) if p.exists() else json.loads(Path("results/probes/latency.json").read_text())[corpus]
    meta = json.loads(Path(f"results/depth_signal/{corpus}_meta.json").read_text())
    return {"query_encode_median_s": meta["query_encode_s"]["median"], "query_encode_p95_s": meta["query_encode_s"]["p95"],
            "probe_20_median_s": lat.get("probe_20", {}).get("median_s"),
            "rerank_median_s": lat.get("full", {}).get("median_s", a81.RERANK_S.get(corpus))}


def attach(df: pd.DataFrame, cos: dict, pr: dict, bm: dict) -> pd.DataFrame:
    df = df.copy()
    df[D] = np.array([d_features(cos[q]) for q in df.index])
    df[P20] = np.array([probe_features(bm[q], pr[q], 20, n, l) for q, n, l in zip(df.index, df["nqc"], df["qlen"])])
    return df


def gap_closure(s: np.ndarray, d: np.ndarray) -> tuple[float, list]:
    def one(si, di):
        orc = np.mean([np.sort(np.clip(di, 0, None))[::-1][: int(np.floor(b * len(di)))].sum() / len(di) for b in AVG])
        rnd = np.mean(AVG) * di.mean()
        return (route(si, di) - rnd) / (orc - rnd) if orc > rnd else np.nan
    rng = np.random.default_rng(a81.SEED)
    draws = [one(s[i], d[i]) for i in (rng.integers(0, len(d), len(d)) for _ in range(min(a81.NBOOT, 2000)))]
    return float(one(s, d)), [float(np.nanquantile(draws, q)) for q in (.025, .975)]


def analyse(corpus: str) -> dict:
    folds = a81.nq_tripclick(corpus) if corpus in ("nq", "tripclick") else a81.beir(corpus)
    cos = json.loads(Path(f"results/depth_signal/{corpus}_cos.json").read_text())
    pr, bm = probes(corpus), bm25(corpus)
    feats = {"Mono_cheap": CHEAP, "Mono_cheapD": CHEAP + D, "Mono_full": FULL, "Mono_fullD": FULL + D,
             "Mono_D": D + ["nqc", "qlen"], "Probe20": P20}
    preds, tests, imp = {k: [] for k in feats}, [], []
    for tr, te in folds:
        tr, te = attach(tr, cos, pr, bm), attach(te, cos, pr, bm)
        for k, f in feats.items():
            m = lgb.LGBMRegressor(**LGB).fit(tr[f].to_numpy(), tr["delta"].to_numpy())
            preds[k].append(m.predict(te[f].to_numpy()))
            if k == "Mono_cheapD":
                g = m.booster_.feature_importance("gain")
                imp.append(dict(zip(f, g / g.sum())))
        tests.append(te)
    te = pd.concat(tests)
    d, F, R = te["delta"].to_numpy(), te["F"].to_numpy(), te["R"].to_numpy()
    sc = {k: np.concatenate(v) for k, v in preds.items()}
    sc["S"], sc["random"] = te["S"].to_numpy(), None
    pairs = [("Mono_cheapD", "Mono_cheap"), ("Mono_fullD", "Mono_full"), ("Mono_cheapD", "S"),
             ("Mono_D", "random"), ("Mono_cheapD", "Probe20")] + [(k, "random") for k in sc if k not in ("random", "Mono_D")]
    contrasts, pt = a81.boot_contrasts(sc, d, pairs)
    orc = float(np.mean([np.sort(np.clip(d, 0, None))[::-1][: int(np.floor(b * len(d)))].sum() / len(d) for b in AVG]))
    pols = [k for k in sc if sc[k] is not None]
    lat = latency(corpus)
    return {
        "n_test": int(len(d)), "failure_rate": float(F.mean()), "reachable_among_failing": float(R[F].mean()) if F.any() else None,
        "mean_delta": float(d.mean()), "G_oracle": orc, "routing_gain": pt, "contrasts": contrasts,
        "gap_closure": {k: dict(zip(("estimate", "ci"), gap_closure(sc[k], d))) for k in pols},
        "helped_auc": {k: auc(d > EPS, sc[k]) for k in pols},
        "spearman_delta": {k: float(spearmanr(sc[k], d).statistic) for k in pols},
        "reachability_auc": {k: auc(R[F], sc[k][F]) if 0 < R[F].sum() < F.sum() else None for k in pols},
        "harm_among_selected": {k: {f"b{int(b * 100)}": float((d[np.argsort(-sc[k], kind="stable")[: int(np.floor(b * len(d)))]] < -EPS).mean())
                                    for b in AVG} for k in ("Mono_cheap", "Mono_cheapD", "S")},
        "D_importance_in_Mono_cheapD": {f: float(np.mean([i[f] for i in imp])) for f in D},
        "D_univariate_spearman_delta": {f: float(spearmanr(te[f], d).statistic) for f in D},
        "latency": lat,
        "cost_at_b50_s": {"Mono_cheap": 0.5 * lat["rerank_median_s"],
                          "Mono_cheapD": lat["query_encode_median_s"] + 0.5 * lat["rerank_median_s"],
                          "Probe20": (lat["probe_20_median_s"] or np.nan) + 0.5 * lat["rerank_median_s"]},
    }


def rnd(x):
    if isinstance(x, (float, np.floating)):
        return None if np.isnan(x) else round(float(x), 4)
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, dict):
        return {k: rnd(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rnd(v) for v in x]
    return x


def main() -> None:
    smoke = "--smoke" in sys.argv
    if smoke:  # pipeline check only; never written to docs
        a81.NBOOT = 50
    corpora = [c for c in CORPORA if Path(f"results/depth_signal/{c}_cos.json").exists()] if smoke else CORPORA
    res = {"_note": "EXPLORATORY Stage 1 of configs/depth_signal_precommit.json (committed before computing). "
                    "Fixed-pool reranking. Aggregates only."}
    diffs = {}
    for c in corpora:
        r = analyse(c)
        res[c] = r
        k = r["contrasts"]["Mono_cheapD - Mono_cheap"]
        diffs[c] = k["estimate"]
        print(f"{c:9s} cheapD-cheap {k['estimate']:+.4f} {np.round(k['ci'], 4)} | fullD-full "
              f"{r['contrasts']['Mono_fullD - Mono_full']['estimate']:+.4f} | D-random {r['contrasts']['Mono_D - random']['estimate']:+.4f} "
              f"| closure cheap {r['gap_closure']['Mono_cheap']['estimate']:.3f} cheapD {r['gap_closure']['Mono_cheapD']['estimate']:.3f}",
              flush=True)
    passed = sum(v >= KILL_MIN for v in diffs.values()) >= KILL_COUNT and min(diffs.values()) >= KILL_FLOOR
    res["kill_rule"] = {"rule": f">= +{KILL_MIN} on >= {KILL_COUNT} of 6 corpora and none below {KILL_FLOOR} (point estimates)",
                        "per_corpus": diffs, "n_at_or_above": sum(v >= KILL_MIN for v in diffs.values()),
                        "min": min(diffs.values()), "verdict": "PROCEED to Stage 2" if passed else "STOP"}
    print("kill rule:", res["kill_rule"]["verdict"], res["kill_rule"]["n_at_or_above"], "corpora >= +0.005; min", round(min(diffs.values()), 4))
    if not smoke:
        Path("docs/depth_signal_stage1.json").write_text(json.dumps(rnd(res), indent=1))


if __name__ == "__main__":
    main()
