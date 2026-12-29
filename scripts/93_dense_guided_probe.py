"""EXPLORATORY feasibility check of configs/dense_guided_probe_precommit.json:
cross-encode only the k deep candidates (BM25 ranks 11-100) the bi-encoder
ranks highest, plus BM25 rank 1, and add those scores (G) to Cheap+D.
Cached MiniLM scores only (censored outside BM25 top 20 and CE top 50).
Folds, models, routing and bootstrap are scripts/81, 87, 89 and 91's.

Writes rounded aggregates to docs/dense_guided_probe.json.

Usage: PYTHONPATH=. .venv/bin/python scripts/93_dense_guided_probe.py [CORPUS ...]
"""

from __future__ import annotations

import importlib.util
import json
import sys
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


a91 = _load("a91", "scripts/91_depth_signal_followup.py")
a90, a87, a81 = a91.a90, a91.a87, a91.a81
STAGE1, STAGE2 = a91.STAGE1, a91.STAGE2
CENSORED, K, KS = -11.0, 5, (3, 10)
G = [f"g{i}" for i in range(1, 6)]


def ce_scores(c: str) -> tuple[dict, dict, dict]:
    """bm25 doc ids (top 100), censored known CE scores, uncensored (Stage 2 only)."""
    if c in STAGE1:
        bm = {q: [d for d, _ in r[:100]] for q, r in a87.bm25(c).items()}
        pr = a87.probes(c)
        if c in ("nq", "tripclick"):
            rr = {q: r for sp in ("val", "test") for q, r in
                  json.loads(Path(f"results/interventions/{c}_{sp}_rerank.json").read_text()).items()}
        else:
            rr = {q: v["ranking"] for q, v in json.loads(Path(f"results/{c}/rerank.json").read_text()).items()}
        known = {q: {**{d: s for d, s in rr.get(q, []) if s is not None}, **{d: s for d, s in pr.get(q, [])[:20] if s is not None}}
                 for q in bm}
        return bm, known, {}
    raw = json.loads(Path(f"results/{c}/rerank.json").read_text())
    bm = {q: [d for d, _ in v["ranking"][:100]] for q, v in json.loads(Path(f"results/{c}/bm25.json").read_text()).items()}
    full = {q: raw[q]["ce_all"] for q in bm if q in raw}
    known = {q: {**{d: s for d, s in raw[q]["ranking"] if s is not None}, **{d: full[q][d] for d in bm[q][:20] if d in full[q]}}
             for q in full}
    return bm, known, full


def probe_set(docs: list, cos: list, k: int, dense: bool) -> list:
    deep = list(range(10, min(len(docs), 100)))
    if dense:
        c = np.array([np.nan if x is None else x for x in cos[:len(docs)]], dtype=float)
        deep = sorted(deep, key=lambda i: (-np.nan_to_num(c[i], nan=-np.inf), i))
    return [docs[i] for i in deep[:k]]


def g_features(docs: list, cos: list, ce: dict, k: int, dense: bool) -> tuple[list[float], int]:
    if not docs:
        return [CENSORED, CENSORED, 0.0, 0.0, CENSORED], 0
    deep = probe_set(docs, cos, k, dense)
    s = np.array([ce.get(d, CENSORED) for d in deep], dtype=float) if deep else np.array([CENSORED])
    top = ce.get(docs[0], CENSORED)
    return [float(s.max()), float(s.mean()), float((s > 0).sum()), float(s.max() - top), float(top)], \
        sum(d not in ce for d in deep)


def scores(c: str) -> tuple[pd.DataFrame, dict, dict]:
    bm, known, full = ce_scores(c)
    cos = json.loads(Path(f"results/depth_signal/{c}_cos.json").read_text())
    variants = {"DG": (K, True, known), "DBG": (K, False, known), **{f"DG{k}": (k, True, known) for k in KS}}
    if full:
        variants["DGunc"] = (K, True, full)
    feats = {"Mono_cheap": a87.CHEAP, "Mono_cheapD": a87.CHEAP + a87.D, "Probe20": a87.P20,
             **{f"Mono_cheapD{v}": a87.CHEAP + a87.D + [f"{v}_{g}" for g in G] for v in variants}}
    sc, tests, cens = {k: [] for k in feats}, [], {"n": 0, "censored": 0}
    for tr, te in a90.folds(c):
        tr, te = tr.copy(), te.copy()
        if c in STAGE1:
            pr, bmr = a87.probes(c), a87.bm25(c)
            tr, te = a87.attach(tr, cos, pr, bmr), a87.attach(te, cos, pr, bmr)
        for df, is_te in ((tr, False), (te, True)):
            for v, (k, dense, ce) in variants.items():
                rows = [g_features(bm[q], cos[q], ce.get(q, {}), k, dense) for q in df.index]
                df[[f"{v}_{g}" for g in G]] = np.array([r for r, _ in rows])
                if is_te and v == "DG":
                    cens["n"] += k * len(rows)
                    cens["censored"] += sum(n for _, n in rows)
        for name, f in feats.items():
            sc[name].append(lgb.LGBMRegressor(**a81.LGB).fit(tr[f].to_numpy(), tr["delta"].to_numpy()).predict(te[f].to_numpy()))
        tests.append(te)
    return pd.concat(tests), {k: np.concatenate(v) for k, v in sc.items()}, cens


def costs(lat: dict) -> dict:
    b = (lat["rerank"] - lat["probe"]) / 80
    a = max(0.0, lat["probe"] - 20 * b)
    ce = lambda n: a + n * b  # noqa: E731
    r = lambda x: x / lat["rerank"]  # noqa: E731
    out = {"Mono_cheap": 0.0, "Mono_cheapD": r(lat["D"])}
    for v, k in (("DG", K), ("DBG", K), *((f"DG{k}", k) for k in KS), ("DGunc", K)):
        out[f"Mono_cheapD{v}"] = r(lat["D"] + ce(k + 1))
    return out


def equal_compute(sc: dict, d: np.ndarray, lat: dict, pairs: list) -> tuple[dict, dict]:
    cr, rP = costs(lat), lat["probe"] / lat["rerank"]
    frac = {k: (lambda b, x=x: b - x) for k, x in cr.items() if k in sc}
    frac["Probe20"] = lambda b: (b - rP) / (1 - rP)

    def value(k, i):
        return np.mean([a91.gain_at(sc[k][i], d[i], frac[k](b)) for b in a81.AVG])

    allq = np.arange(len(d))
    pt = {k: float(value(k, allq)) for k in frac}
    rng, draws = np.random.default_rng(a81.SEED), {p: np.empty(a81.NBOOT) for p in pairs}
    need = sorted({x for p in pairs for x in p})
    for j in range(a81.NBOOT):
        i = rng.integers(0, len(d), len(d))
        v = {k: value(k, i) for k in need}
        for a, b in pairs:
            draws[(a, b)][j] = v[a] - v[b]
    con = {f"{a} - {b}": {"estimate": pt[a] - pt[b], "ci": [float(np.quantile(draws[(a, b)], q)) for q in (.025, .975)],
                          "p": a81.pval(draws[(a, b)])} for a, b in pairs}
    return {"routing_gain": pt, "cost_ratio": {k: cr[k] for k in cr if k in sc}, "cost_ratio_probe20": rP}, con


def analyse(c: str) -> dict:
    te, sc, cens = scores(c)
    d, F, R = te["delta"].to_numpy(), te["F"].to_numpy(), te["R"].to_numpy()
    eq_pairs = [("Mono_cheapDDG", "Mono_cheapD"), ("Mono_cheapDDG", "Probe20"), ("Mono_cheapDDG", "Mono_cheap"),
                ("Mono_cheapDDG3", "Mono_cheapD"), ("Mono_cheapDDG10", "Mono_cheapD")]
    if "Mono_cheapDDGunc" in sc:
        eq_pairs.append(("Mono_cheapDDGunc", "Mono_cheapD"))
    eq, eq_con = equal_compute(sc, d, a91.latency(c), eq_pairs)
    fs_pairs = [("Mono_cheapDDG", "Mono_cheapD"), ("Mono_cheapDDG", "Mono_cheapDDBG"), ("Mono_cheapDDG", "Probe20")]
    fs_con, pt = a81.boot_contrasts({**sc, "random": None}, d, fs_pairs)
    pols = list(sc)
    return {"n_test": int(len(d)), "censored_share_of_probed": cens["censored"] / max(1, cens["n"]),
            "equal_compute": {**eq, "contrasts": eq_con},
            "fixed_share": {"routing_gain": {k: pt[k] for k in pols}, "contrasts": fs_con,
                            "gap_closure": {k: dict(zip(("estimate", "ci"), a87.gap_closure(sc[k], d)))
                                            for k in ("Mono_cheap", "Mono_cheapD", "Mono_cheapDDG", "Mono_cheapDDBG", "Probe20")}},
            "helped_auc": {k: a81.auc(d > a81.EPS, sc[k]) for k in pols},
            "reachability_auc": {k: a81.auc(R[F], sc[k][F]) if 0 < R[F].sum() < F.sum() else None for k in pols}}


def main() -> None:
    corpora = sys.argv[1:] or [*STAGE1, *STAGE2]
    out = Path("docs/dense_guided_probe.json")
    res = json.loads(out.read_text()) if out.exists() and sys.argv[1:] else {}
    res["_note"] = "EXPLORATORY, configs/dense_guided_probe_precommit.json (committed before computing). Aggregates only."
    for c in corpora:
        r = res[c] = analyse(c)
        p = r["equal_compute"]["contrasts"]["Mono_cheapDDG - Mono_cheapD"]
        print(f"{c:9s} eq DG-D {p['estimate']:+.4f} {np.round(p['ci'], 4)} | eq DG-P20 "
              f"{r['equal_compute']['contrasts']['Mono_cheapDDG - Probe20']['estimate']:+.4f} | fs DG-BG "
              f"{r['fixed_share']['contrasts']['Mono_cheapDDG - Mono_cheapDDBG']['estimate']:+.4f} | cens "
              f"{r['censored_share_of_probed']:.3f} | cost DG {r['equal_compute']['cost_ratio']['Mono_cheapDDG']:.3f}", flush=True)
        out.write_text(json.dumps(a87.rnd(res), indent=1))
    done = [c for c in (*STAGE1, *STAGE2) if c in res]
    if len(done) == len(STAGE1) + len(STAGE2):
        holm = _load("da50", "scripts/50_decision_analyses.py").holm
        res["primary_holm"] = holm({c: res[c]["equal_compute"]["contrasts"]["Mono_cheapDDG - Mono_cheapD"]["p"] for c in done})
        est = {c: res[c]["equal_compute"]["contrasts"]["Mono_cheapDDG - Mono_cheapD"]["estimate"] for c in done}
        sig = [c for c, v in res["primary_holm"].items() if (v["p_holm"] if isinstance(v, dict) else v) < 0.05 and est[c] > 0]
        res["go_rule"] = {"positive": sum(v > 0 for v in est.values()), "holm_significant_positive": len(sig),
                          "go": sum(v > 0 for v in est.values()) >= 6 and len(sig) >= 3}
        print("Holm:", res["primary_holm"], "\nGo rule:", res["go_rule"])
        out.write_text(json.dumps(a87.rnd(res), indent=1))


if __name__ == "__main__":
    main()
