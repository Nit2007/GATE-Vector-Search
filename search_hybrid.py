#!/usr/bin/env python3
"""ChromaDB vector + SQLite FTS5 hybrid search (local BGE + Gemini embeddings)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import chromadb
import requests

import search_fts
from normalize_query import normalize_for_vector

CHROMA_DIR = Path("chroma_db")
JSONL_PATH = Path("clean_questions.jsonl")
LOCAL_MODEL = "BAAI/bge-small-en-v1.5"
GEMINI_EMBED_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001"

_LOCAL_ENCODER = None


def _get_local_encoder():
    global _LOCAL_ENCODER
    if _LOCAL_ENCODER is None:
        from sentence_transformers import SentenceTransformer

        try:
            _LOCAL_ENCODER = SentenceTransformer(LOCAL_MODEL, local_files_only=True)
        except Exception:
            _LOCAL_ENCODER = SentenceTransformer(LOCAL_MODEL)
    return _LOCAL_ENCODER


def _load_keys() -> list[str]:
    p = Path(".gemini_keys")
    if not p.exists():
        raise SystemExit("Missing .gemini_keys for Gemini embeddings")
    return [k.strip() for k in p.read_text(encoding="utf-8").splitlines() if k.strip() and not k.strip().startswith("#")]


def _embed_gemini_batch(texts: list[str], task_type: str, keys: list[str], key_idx: int = 0) -> list[list[float]]:
    reqs = [
        {"model": "models/gemini-embedding-001", "content": {"parts": [{"text": t}]}, "taskType": task_type}
        for t in texts
    ]
    for attempt in range(len(keys) * 3):
        key = keys[(key_idx + attempt) % len(keys)]
        try:
            r = requests.post(f"{GEMINI_EMBED_URL}:batchEmbedContents?key={key}", json={"requests": reqs}, timeout=60)
        except requests.RequestException:
            time.sleep(1.5)
            continue
        if r.status_code == 200:
            return [e["values"] for e in r.json()["embeddings"]]
        if r.status_code in (403, 429, 500, 503):
            if r.status_code != 403:
                time.sleep(min(2.0 * (attempt // len(keys) + 1), 10.0))
            continue
        raise RuntimeError(f"Gemini embed error {r.status_code}: {r.text[:200]}")
    raise RuntimeError("Gemini batchEmbedContents failed after retries")


def _embed_gemini_query(query: str, keys: list[str]) -> list[float]:
    return _embed_gemini_batch([query], "RETRIEVAL_QUERY", keys, 0)[0]


def _load_rows(jsonl_path: Path = JSONL_PATH) -> list[dict]:
    return [json.loads(l) for l in jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]


def build_chroma(backend: str = "both", jsonl_path: Path = JSONL_PATH) -> None:
    rows = _load_rows(jsonl_path)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    ids = [r["uid"] for r in rows]
    docs = [r["embed_text"] for r in rows]
    metas = [
        {
            "uid": r["uid"],
            "id": r["id"],
            "year": int(r["year"]),
            "section": r["section"],
            "type": r["type"],
            "subject": r["subject"],
            "topic": r["topic"],
            "marks": int(r["marks"]),
            "answer_status": r["answer_status"],
            "low_confidence": bool(r.get("low_confidence", False)),
        }
        for r in rows
    ]

    if backend in ("local", "both"):
        enc = _get_local_encoder()
        print(f"Encoding {len(docs)} questions with {LOCAL_MODEL}...", file=sys.stderr)
        vecs = enc.encode(docs, normalize_embeddings=True, show_progress_bar=True).tolist()
        try:
            client.delete_collection("gate_local")
        except Exception:
            pass
        col = client.create_collection("gate_local", metadata={"hnsw:space": "cosine"})
        for i in range(0, len(ids), 200):
            col.add(ids=ids[i : i + 200], embeddings=vecs[i : i + 200], documents=docs[i : i + 200], metadatas=metas[i : i + 200])
        print(f"Indexed {len(ids)} vectors -> chroma_db/gate_local", file=sys.stderr)

    if backend in ("gemini", "both"):
        keys = _load_keys()
        print(f"Encoding {len(docs)} questions with gemini-embedding-001...", file=sys.stderr)
        vecs = []
        for i in range(0, len(docs), 100):
            batch = docs[i : i + 100]
            vecs.extend(_embed_gemini_batch(batch, "RETRIEVAL_DOCUMENT", keys, i // 100))
            print(f"  Gemini batch {min(i + 100, len(docs))}/{len(docs)}", file=sys.stderr)
        try:
            client.delete_collection("gate_gemini")
        except Exception:
            pass
        col = client.create_collection("gate_gemini", metadata={"hnsw:space": "cosine"})
        for i in range(0, len(ids), 200):
            col.add(ids=ids[i : i + 200], embeddings=vecs[i : i + 200], documents=docs[i : i + 200], metadatas=metas[i : i + 200])
        print(f"Indexed {len(ids)} vectors -> chroma_db/gate_gemini", file=sys.stderr)


def _chroma_where(subject: str | None, year: int | None, qtype: str | None, exclude_low_confidence: bool) -> dict | None:
    clauses = []
    if subject:
        clauses.append({"subject": subject})
    if year is not None:
        clauses.append({"year": int(year)})
    if qtype:
        clauses.append({"type": qtype.upper()})
    if exclude_low_confidence:
        clauses.append({"low_confidence": False})
    if not clauses:
        return None
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


def vector_search(
    query: str,
    backend: str = "local",
    subject: str | None = None,
    year: int | None = None,
    qtype: str | None = None,
    exclude_low_confidence: bool = False,
    limit: int = 20,
) -> list[dict]:
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    col_name = "gate_local" if backend == "local" else "gate_gemini"
    col = client.get_collection(col_name)

    q_norm = normalize_for_vector(query)
    if not q_norm:
        return []
    if backend == "local":
        q_vec = _get_local_encoder().encode([q_norm], normalize_embeddings=True)[0].tolist()
    else:
        q_vec = _embed_gemini_query(q_norm, _load_keys())

    where = _chroma_where(subject, year, qtype, exclude_low_confidence)
    res = col.query(query_embeddings=[q_vec], n_results=limit, where=where)
    out = []
    for uid, meta, dist, doc in zip(res["ids"][0], res["metadatas"][0], res["distances"][0], res["documents"][0]):
        out.append({
            "uid": uid,
            "id": meta["id"],
            "year": meta["year"],
            "subject": meta["subject"],
            "topic": meta["topic"],
            "type": meta["type"],
            "score": round(1.0 - float(dist), 4),
            "snippet": doc[:110],
        })
    return out


def hybrid_search(
    query: str,
    backend: str = "local",
    subject: str | None = None,
    year: int | None = None,
    qtype: str | None = None,
    exclude_low_confidence: bool = False,
    limit: int = 5,
    k_rrf: int = 60,
) -> list[dict]:
    vec_hits = vector_search(query, backend, subject, year, qtype, exclude_low_confidence, limit=30)
    bm25_hits = search_fts.search(query, subject, year, qtype, exclude_low_confidence, limit=30)

    scores: dict[str, float] = {}
    meta_by_uid: dict[str, dict] = {}
    for rank, h in enumerate(vec_hits):
        scores[h["uid"]] = scores.get(h["uid"], 0.0) + 1.0 / (k_rrf + rank + 1)
        meta_by_uid[h["uid"]] = h
    for rank, h in enumerate(bm25_hits):
        scores[h["uid"]] = scores.get(h["uid"], 0.0) + 1.0 / (k_rrf + rank + 1)
        meta_by_uid.setdefault(h["uid"], h)

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:limit]
    return [{**meta_by_uid[uid], "score": round(sc, 5)} for uid, sc in ranked]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("query", nargs="?", help="Search query")
    ap.add_argument("--index", choices=["local", "gemini", "both"], help="Build ChromaDB collection(s)")
    ap.add_argument("--backend", choices=["local", "gemini"], default="local")
    ap.add_argument("--mode", choices=["vector", "hybrid"], default="hybrid")
    ap.add_argument("--subject")
    ap.add_argument("--year", type=int)
    ap.add_argument("--type", dest="qtype")
    ap.add_argument("--exclude-low-confidence", action="store_true")
    ap.add_argument("--limit", type=int, default=5)
    args = ap.parse_args()

    if args.index:
        build_chroma(args.index)
    if args.query:
        fn = hybrid_search if args.mode == "hybrid" else vector_search
        hits = fn(
            args.query,
            backend=args.backend,
            subject=args.subject,
            year=args.year,
            qtype=args.qtype,
            exclude_low_confidence=args.exclude_low_confidence,
            limit=args.limit,
        )
        print(f"\n[{args.mode}/{args.backend}] Query: {args.query!r} -> {len(hits)} hit(s)")
        for i, h in enumerate(hits, 1):
            print(f"  {i}. {h['uid']} (score={h['score']}) [{h['subject']} / {h['topic']}] {h['snippet']}...")


if __name__ == "__main__":
    main()
