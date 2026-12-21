"""EXPLORATORY follow-up analyses of configs/depth_signal_followup_precommit.json:
(A) budget curves, (B) D feature-group ablation, (C) equal-compute
comparison with Probe20, (D) harm among selected (copied from Stages 1-2).
Folds, models, routing and bootstrap are scripts/81, 87, 89 and 90's.

Writes rounded aggregates to docs/depth_signal_followup.json.

Usage: PYTHONPATH=. .venv/bin/python scripts/91_depth_signal_followup.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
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


a90 = _load("a90", "scripts/90_bertqpp_baseline.py")
a87, a81 = a90.a87, a90.a81
STAGE1, STAGE2 = a90.STAGE1, a90.STAGE2
DREACH, DAGREE = ["D2", "D3", "D4", "D7"], ["D1", "D5", "D6", "D8"]
FEATS = {"Mono_cheap": a87.CHEAP, "Mono_cheapD": a87.CHEAP + a87.D, "Mono_cheapDreach": a87.CHEAP + DREACH,
         "Mono_cheapDagree": a87.CHEAP + DAGREE, "Probe20": a87.P20}
CURVE = np.round(np.arange(0.05, 1.0001, 0.05), 2)
CURVE_CORPORA = ("nq", "hotpotqa", "scidocs", "quora")


def scores(c: str) -> tuple[pd.DataFrame, dict]:
    bq = json.loads(Path(f"results/bertqpp/{c}.json").read_text())["scores"]
    sc, tests = {k: [] for k in [*FEATS, "S", "BQ_delta"]}, []
    for tr, te in a90.folds(c):
        if c in STAGE1:
            cos = json.loads(Path(f"results/depth_signal/{c}_cos.json").read_text())
            pr, bm = a87.probes(c), a87.bm25(c)
            tr, te = a87.attach(tr, cos, pr, bm), a87.attach(te, cos, pr, bm)
            sc["S"].append(te["S"].to_numpy())
        else:
            s = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                              LogisticRegression(max_iter=2000, random_state=42))
            sc["S"].append(s.fit(tr[a81.BASE].to_numpy(), tr["F"].to_numpy().astype(int)).predict_proba(te[a81.BASE].to_numpy())[:, 1])
        for k, f in FEATS.items():
            sc[k].append(lgb.LGBMRegressor(**a81.LGB).fit(tr[f].to_numpy(), tr["delta"].to_numpy()).predict(te[f].to_numpy()))
        sc["BQ_delta"].append(np.array([bq[q]["BQ_delta"] for q in te.index]))
        tests.append(te)
    return pd.concat(tests), {k: np.concatenate(v) for k, v in sc.items()}


def gain_at(s: np.ndarray, d: np.ndarray, frac: float) -> float:
    k = int(np.floor(max(0.0, frac) * len(d)))
    return float(d[np.argsort(-s, kind="stable")[:k]].sum() / len(d))


def oracle_at(d: np.ndarray, b: float) -> float:
    return float(np.sort(np.clip(d, 0, None))[::-1][: int(np.floor(b * len(d)))].sum() / len(d))


def latency(c: str) -> dict:
    src = json.loads(Path(f"docs/depth_signal_stage{1 if c in STAGE1 else 2}.json").read_text())[c]["latency"]
    return {"rerank": src["rerank_median_s"], "probe": src["probe_20_median_s"], "D": src["query_encode_median_s"]}


def equal_compute(sc: dict, d: np.ndarray, lat: dict) -> tuple[dict, dict]:
    rD, rP = lat["D"] / lat["rerank"], lat["probe"] / lat["rerank"]
    frac = {"Mono_cheap": lambda b: b, "Mono_cheapD": lambda b: b - rD, "Probe20": lambda b: (b - rP) / (1 - rP)}

    def value(k, i):
        return np.mean([gain_at(sc[k][i], d[i], frac[k](b)) for b in a81.AVG])

    allq = np.arange(len(d))
    pt = {k: float(value(k, allq)) for k in frac}
    rng, pairs = np.random.default_rng(a81.SEED), [("Mono_cheapD", "Probe20"), ("Mono_cheapD", "Mono_cheap")]
    draws = {p: [] for p in pairs}
    for _ in range(a81.NBOOT):
        i = rng.integers(0, len(d), len(d))
        v = {k: value(k, i) for k in frac}
        for a, b in pairs:
            draws[(a, b)].append(v[a] - v[b])
    con = {f"{a} - {b}": {"estimate": pt[a] - pt[b], "ci": [float(np.quantile(draws[(a, b)], q)) for q in (.025, .975)],
                          "p": a81.pval(np.array(draws[(a, b)]))} for a, b in pairs}
    return pt, {"cost_ratio_D": rD, "cost_ratio_probe": rP, "contrasts": con,
                "per_budget": {f"b{int(b * 100)}": {k: gain_at(sc[k], d, frac[k](b)) for k in frac} for b in a81.AVG}}


def analyse(c: str) -> dict:
    te, sc = scores(c)
    d, F, R = te["delta"].to_numpy(), te["F"].to_numpy(), te["R"].to_numpy()
    pairs = [("Mono_cheapDreach", "Mono_cheap"), ("Mono_cheapDagree", "Mono_cheap"), ("Mono_cheapDreach", "Mono_cheapDagree"),
             ("Mono_cheapD", "Mono_cheap")]
    con, pt = a81.boot_contrasts({**sc, "random": None}, d, pairs)
    eq_pt, eq = equal_compute(sc, d, latency(c))
    src = json.loads(Path(f"docs/depth_signal_stage{1 if c in STAGE1 else 2}.json").read_text())[c]
    out = {"n_test": int(len(d)), "ablation": {"routing_gain": {k: pt[k] for k in ("Mono_cheap", "Mono_cheapD", "Mono_cheapDreach", "Mono_cheapDagree")},
                                               "contrasts": con,
                                               "reachability_auc": {k: a81.auc(R[F], sc[k][F]) for k in FEATS if k != "Probe20"}},
           "equal_compute": {"routing_gain": eq_pt, **eq}, "harm_among_selected": src["harm_among_selected"]}
    if c in CURVE_CORPORA:
        out["curve"] = {"b": CURVE.tolist(), "oracle": [oracle_at(d, b) for b in CURVE], "random": [b * d.mean() for b in CURVE],
                        **{k: [gain_at(sc[k], d, b) for b in CURVE] for k in ("S", "Probe20", "Mono_cheap", "Mono_cheapD", "BQ_delta")}}
    return out


def main() -> None:
    res = {"_note": "EXPLORATORY follow-up, configs/depth_signal_followup_precommit.json (committed before computing). Aggregates only."}
    for c in (*STAGE1, *STAGE2):
        r = res[c] = analyse(c)
        a, e = r["ablation"]["contrasts"], r["equal_compute"]["contrasts"]
        print(f"{c:9s} reach-cheap {a['Mono_cheapDreach - Mono_cheap']['estimate']:+.4f} agree-cheap "
              f"{a['Mono_cheapDagree - Mono_cheap']['estimate']:+.4f} D-cheap {a['Mono_cheapD - Mono_cheap']['estimate']:+.4f} | "
              f"eqcompute cheapD-P20 {e['Mono_cheapD - Probe20']['estimate']:+.4f} {np.round(e['Mono_cheapD - Probe20']['ci'], 4)} "
              f"cheapD-cheap {e['Mono_cheapD - Mono_cheap']['estimate']:+.4f}", flush=True)
    Path("docs/depth_signal_followup.json").write_text(json.dumps(a87.rnd(res), indent=1))


if __name__ == "__main__":
    main()
