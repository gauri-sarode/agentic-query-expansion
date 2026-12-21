"""Stage 1 of configs/depth_signal_precommit.json: bge-small cosine between
each query and every document of its cached BM25 top 100, in BM25 order.
The D features are derived from these lists in scripts/87.

Label-free: reads query texts, BM25 rankings and document texts/vectors,
never qrels or intervention outcomes.

Document vectors: NQ and TripClick from the existing full-corpus indexes
(data/nq_dense_embeddings.f16, data/dense_full_embeddings.f16); ArguAna,
FiQA, HotpotQA and DBPedia by encoding the union of the needed documents
(amendment 1). Queries carry BGE's retrieval prefix.

Writes (local only; results/ is gitignored):
  results/depth_signal/{corpus}_cos.json   {qid: [c_1..c_n]}
  results/depth_signal/{corpus}_meta.json  counts, encoding throughput,
                                           query-encoding latency

Usage: PYTHONPATH=. .venv/bin/python scripts/86_depth_signal_features.py CORPUS [CORPUS ...]
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from src.data import load_docs, load_queries  # noqa: E402
from src.retrieval.dense_index import _QUERY_PREFIX, EMBED_DIM, _get_model  # noqa: E402

OUT = Path("results/depth_signal")
BATCH = 64
N_LATENCY = 50
FULL_INDEX = {"nq": ("data/nq_dense_embeddings.f16", "data/nq_dense_ids.txt"),
              "tripclick": ("data/dense_full_embeddings.f16", "data/dense_full_ids.txt")}
BEIR_QUERIES = {"arguana": ["arguana"], "fiqa": ["fiqa-train", "fiqa-dev", "fiqa-test"],
                "hotpotqa": ["hotpotqa-train", "hotpotqa-dev", "hotpotqa-test"], "dbpedia": ["dbpedia-test"]}
STAGE2 = {"scidocs": ["scidocs"], "quora": ["quora-dev", "quora-test"]}


def _h(q: str) -> str:
    return hashlib.sha256(f"{q}:42".encode()).hexdigest()


def frames(corpus: str) -> tuple[dict[str, list], dict[str, str], list[str]]:
    """BM25 rankings, query texts, and the label-free latency sample (non-test qids)."""
    if corpus in FULL_INDEX:
        rank, texts, fit = {}, {}, []
        for sp in ("val", "test"):
            bm = json.loads(Path(f"results/interventions/{corpus}_{sp}_bm25.json").read_text())
            q = load_queries({"nq": "nq", "tripclick": f"tripclick-tail{'-val' if sp == 'val' else ''}"}[corpus])
            rank.update(bm)
            texts.update({k: q[k] for k in bm})
            fit += list(bm) if sp == "val" else []
        return rank, texts, fit
    if corpus in STAGE2:  # query lists from the Stage-2 split manifest (scripts/88)
        s = json.loads(Path("configs/depth_signal_stage2_split.json").read_text())[corpus]
        qids, fit = (sorted(s["fold"]), sorted(s["fold"])) if corpus == "scidocs" else (s["fit"] + s["test"], s["fit"])
        bm = json.loads(Path(f"results/{corpus}/bm25.json").read_text())
        q = {}
        for n in STAGE2[corpus]:
            q.update(load_queries(n))
        return {k: bm[k]["ranking"] for k in qids}, {k: q[k] for k in qids}, fit
    csvs = sorted(Path(f"results/{corpus}").glob(f"{corpus}_frozen*.csv"))
    fr = pd.concat([pd.read_csv(c, usecols=["query_id", "split"], dtype={"query_id": str}) for c in csvs])
    qids = sorted(set(fr.query_id))
    fit = sorted(set(fr.query_id[fr.split != "test"])) or qids
    bm = json.loads(Path(f"results/{corpus}/bm25.json").read_text())
    q = {}
    for n in BEIR_QUERIES[corpus]:
        q.update(load_queries(n))
    return {k: bm[k]["ranking"] for k in qids}, {k: q[k] for k in qids}, fit


def doc_texts(corpus: str, ids: set[str]) -> dict[str, str]:
    db = Path(f"data/{corpus}_bm25.sqlite3")
    if not db.exists():  # DBPedia: index deleted for disk space; stream the source
        return {d: t for d, t in load_docs(corpus) if d in ids}
    con, out, ids = sqlite3.connect(db), {}, sorted(ids)
    for i in range(0, len(ids), 500):
        chunk = ids[i:i + 500]
        rows = con.execute(f"SELECT doc_id, text FROM meta WHERE doc_id IN ({','.join('?' * len(chunk))})", chunk)
        out.update({d: t.replace("<eot>", " ") for d, t in rows})
    con.close()
    return out


def encode_docs(model, texts: dict[str, str]) -> tuple[dict[str, int], np.ndarray, float]:
    import torch

    ids = sorted(texts, key=lambda d: len(texts[d]))  # length-sorted batches pad less
    mat = np.empty((len(ids), EMBED_DIM), dtype=np.float16)
    t0 = time.time()
    for i in range(0, len(ids), BATCH):
        b = ids[i:i + BATCH]
        mat[i:i + len(b)] = model.encode([texts[d] for d in b], batch_size=BATCH, normalize_embeddings=True,
                                         show_progress_bar=False).astype(np.float16)
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()  # MPS leaks across differing padded lengths without this
        if (i // BATCH) % 200 == 0:
            done = i + len(b)
            print(f"  encoded {done}/{len(ids)} ({done / (time.time() - t0):.0f} docs/s)", flush=True)
    return {d: k for k, d in enumerate(ids)}, mat, len(ids) / (time.time() - t0)


def run(corpus: str) -> None:
    rank, qtext, fit = frames(corpus)
    need = {d for r in rank.values() for d, _ in r[:100]}
    print(f"{corpus}: {len(rank)} queries, {len(need)} distinct documents", flush=True)
    model = _get_model()
    meta = {"n_queries": len(rank), "n_docs_needed": len(need)}
    if corpus in FULL_INDEX:
        emb_path, ids_path = FULL_INDEX[corpus]
        all_ids = Path(ids_path).read_text().split("\n")[:-1]
        mat = np.memmap(emb_path, dtype=np.float16, mode="r", shape=(len(all_ids), EMBED_DIM))
        row = {d: k for k, d in enumerate(all_ids) if d in need}
        meta["doc_vectors"] = f"{emb_path} (full corpus, {len(all_ids)} docs)"
    else:
        texts = doc_texts(corpus, need)
        meta["n_docs_missing_text"] = len(need) - len(texts)
        row, mat, rate = encode_docs(model, texts)
        meta.update(doc_vectors="encoded union of needed documents", docs_per_s=round(rate, 1))
    missing = len(need - set(row))
    meta["n_docs_missing_vector"] = missing
    assert missing <= 0.001 * len(need), f"{missing} documents without a vector"

    qids = sorted(rank)
    qv = model.encode([_QUERY_PREFIX + qtext[q] for q in qids], batch_size=BATCH, normalize_embeddings=True,
                      show_progress_bar=False).astype(np.float32)
    cos = {}
    for q, v in zip(qids, qv):
        docs = [d for d, _ in rank[q][:100]]
        cos[q] = [round(float(np.asarray(mat[row[d]], dtype=np.float32) @ v), 5) if d in row else None for d in docs]

    sample = sorted(fit, key=_h)[:N_LATENCY]
    model.encode([_QUERY_PREFIX + qtext[sample[0]]], normalize_embeddings=True, show_progress_bar=False)  # warm
    lat = []
    for q in sample:
        t = time.perf_counter()
        model.encode([_QUERY_PREFIX + qtext[q]], normalize_embeddings=True, show_progress_bar=False)
        lat.append(time.perf_counter() - t)
    meta["query_encode_s"] = {"median": float(np.median(lat)), "p95": float(np.percentile(lat, 95)), "n": len(lat)}

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{corpus}_cos.json").write_text(json.dumps(cos))
    (OUT / f"{corpus}_meta.json").write_text(json.dumps(meta, indent=1))
    print(corpus, json.dumps(meta), flush=True)


if __name__ == "__main__":
    for c in sys.argv[1:]:
        run(c)
