#!/usr/bin/env python3
"""Stage-2 runs of configs/depth_signal_precommit.json on BEIR SCIDOCS and
BEIR Quora. Reads no relevance judgment: scripts/89 does all labelling and
the single confirmatory analysis.

Steps (per corpus):
  split      SCIDOCS 5 folds by sha256(qid + ':scidocs42') mod 5; Quora fit =
             all dev queries, test = all test queries. Label-free audits
             (exact-duplicate query texts across Quora dev/test). Writes
             configs/depth_signal_stage2_split.json.
  index      SQLite FTS5 BM25 index data/{corpus}_bm25.sqlite3 (title + text).
  bm25       top-100 with the query's own id removed, NQC, query length.
  telemetry  the 8 t0 features (retrieve_and_observe_initial, same self
             exclusion); its ranking is checked against the bm25 step.
  rerank     MiniLM cross-encoder over the BM25 top 100; reranked top 50 lead,
             remaining BM25 order follows (scripts/48 composition). Also keeps
             every candidate's cross-encoder score for the Probe20 reference.
Cosines for D: scripts/86 (same procedure as Stage 1).

Outputs (local; results/ is gitignored): results/{corpus}/{step}.json.

Usage: PYTHONPATH=. python scripts/88_depth_signal_stage2_runs.py CORPUS STEP [--limit N]
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
from src.config import CONFIG  # noqa: E402
from src.data import load_docs, load_queries  # noqa: E402
from src.retrieval import bm25_index  # noqa: E402

K = 100
SPLIT_PATH = Path("configs/depth_signal_stage2_split.json")
QUERY_SETS = {"scidocs": ["scidocs"], "quora": ["quora-dev", "quora-test"]}

_search = bm25_index.search
_self: list[str] = [""]


def _search_without_self(query: str, db_path: str, k: int = 100):
    return [h for h in _search(query, db_path, k=k + 1) if h[0] != _self[0]][:k]


bm25_index.search = _search_without_self


def queries(corpus: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for n in QUERY_SETS[corpus]:
        out.update(load_queries(n))
    return out


def nqc(scores: list[float]) -> float:
    s = np.array(scores, dtype=float)
    return float(s.std() / s.mean()) if len(s) and s.mean() else 0.0


def step_split() -> None:
    norm = lambda t: re.sub(r"\W+", " ", t.lower()).strip()  # noqa: E731
    sc = sorted(load_queries("scidocs"))
    folds = {q: int(hashlib.sha256(f"{q}:scidocs42".encode()).hexdigest(), 16) % 5 for q in sc}
    dev, test = load_queries("quora-dev"), load_queries("quora-test")
    dup = sorted({norm(t) for t in dev.values()} & {norm(t) for t in test.values()})
    SPLIT_PATH.write_text(json.dumps({
        "rule": "configs/depth_signal_precommit.json stage2.corpora",
        "scidocs": {"n": len(sc), "fold_sizes": [sum(v == k for v in folds.values()) for k in range(5)], "fold": folds},
        "quora": {"n": {"fit": len(dev), "test": len(test)}, "fit": sorted(dev), "test": sorted(test),
                  "exact_duplicate_texts_dev_test": len(dup)},
    }, indent=1))
    print("split written", SPLIT_PATH, "scidocs folds", [sum(v == k for v in folds.values()) for k in range(5)],
          "quora dev/test duplicate texts", len(dup))


def qids(corpus: str) -> list[str]:
    s = json.loads(SPLIT_PATH.read_text())[corpus]
    return sorted(s["fold"]) if corpus == "scidocs" else s["fit"] + s["test"]


def step_bm25(corpus: str, db: str, text: str, _prev) -> dict:
    t = time.time()
    hits = bm25_index.search(text, db, k=K)
    return {"ranking": [[d, s] for d, s in hits], "ms": (time.time() - t) * 1000,
            "nqc": nqc([s for _, s in hits]), "qlen": len(text.split())}


def step_telemetry(corpus: str, db: str, text: str, prev) -> dict:
    from src.agent.steps import retrieve_and_observe_initial

    t = time.time()
    init = retrieve_and_observe_initial(text, db, k=K)
    r = init.o0.retrieval
    t0 = [r.top_score, r.score_margin, r.score_entropy, r.query_term_coverage,
          r.mean_rare_term_idf, r.entity_overlap, r.result_coherence, r.ranking_stability]
    return {"t0": t0, "ms": (time.time() - t) * 1000,
            "same_ranking": [d for d, _ in init.r0] == [d for d, _ in prev["ranking"]]}


def step_rerank(corpus: str, db: str, text: str, prev) -> dict:
    from src.retrieval.rerank import rerank as ce

    t = time.time()
    bm = prev["ranking"]
    ids = [d for d, _ in bm[: CONFIG.reranker_max_candidates]]
    texts = bm25_index.get_texts(ids, db)
    scored = ce(text, [(d, texts[d]) for d in ids if d in texts], top_k=len(ids))
    top = scored[: CONFIG.reranker_top_k]
    seen = {d for d, _ in top}
    ranking = [[d, float(s)] for d, s in top] + [[d, None] for d, _ in bm if d not in seen]
    ms = (time.time() - t) * 1000
    return {"ranking": ranking, "ms": ms, "ce_all": {d: round(float(s), 5) for d, s in scored}}


def main() -> None:
    corpus, step = sys.argv[1], sys.argv[2]
    if step == "split":
        return step_split()
    db = f"data/{corpus}_bm25.sqlite3"
    if step == "index":
        if not Path(db).exists():
            bm25_index.build_index(load_docs(corpus), db)
        print("index", db, bm25_index.doc_count(db))
        return
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    out_dir = Path(f"results/{corpus}")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{step}.json"
    done = json.loads(out_path.read_text()) if out_path.exists() else {}
    prev = None if step == "bm25" else json.loads((out_dir / "bm25.json").read_text())
    fn = {"bm25": step_bm25, "telemetry": step_telemetry, "rerank": step_rerank}[step]
    texts, ids = queries(corpus), qids(corpus)
    t_start, n_new = time.time(), 0
    for i, q in enumerate(ids, 1):
        if limit is not None and n_new >= limit:
            break
        if q in done:
            continue
        _self[0] = q
        done[q] = fn(corpus, db, texts[q], prev[q] if prev else None)
        n_new += 1
        if i % 200 == 0 or i == len(ids):
            out_path.write_text(json.dumps(done))
            if step == "rerank":
                import torch
                if torch.backends.mps.is_available():
                    torch.mps.empty_cache()
            rate = (time.time() - t_start) / n_new
            print(f"{corpus} {step}: {i}/{len(ids)} ({rate:.3f}s/q, eta {rate * (len(ids) - i) / 60:.1f}min)", flush=True)
    out_path.write_text(json.dumps(done))
    n_self = sum(any(d == q for d, _ in v.get("ranking", [])) for q, v in done.items())
    print(f"{corpus} {step}: {len(done)} done, {(time.time() - t_start) / max(n_new, 1):.3f}s/q, "
          f"self-id in ranking: {n_self}", flush=True)


if __name__ == "__main__":
    main()
