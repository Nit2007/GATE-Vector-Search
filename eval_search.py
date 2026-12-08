#!/usr/bin/env python3
"""25-query GATE CSE search benchmark measuring Recall@5 (BM25 over search_text + hybrid over cleaned embed text)."""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

QUERIES = [
    ("banker's algorithm deadlock", ["banker", "deadlock", "safe", "resource"]),
    ("LRU page replacement", ["lru", "page", "fault", "replacement"]),
    ("CIDR aggregation", ["cidr", "aggregat", "subnet", "prefix", "route"]),
    ("Dijkstra shortest path", ["dijkstra", "shortest", "path", "edge"]),
    ("B+ tree order", ["b+", "tree", "node", "key", "pointer"]),
    ("normalization 3NF BCNF", ["bcnf", "3nf", "functional dependenc", "normal"]),
    ("quicksort worst case", ["quicksort", "pivot", "partition"]),
    ("regular expression DFA", ["dfa", "regular", "automaton", "states"]),
    ("pipelining data hazard", ["pipeline", "hazard", "stall", "forwarding"]),
    ("cache direct mapped", ["direct mapped", "cache", "tag", "index", "offset"]),
    ("LR parser shift reduce", ["lr(", "shift", "reduce", "parser", "conflict"]),
    ("TCP congestion control", ["tcp", "congestion", "window", "cwnd", "aimd"]),
    ("virtual memory page fault", ["virtual", "page table", "tlb", "page fault"]),
    ("K-map boolean minimization", ["minterm", "boolean", "prime implicant", "sop"]),
    ("master theorem recurrence", ["recurrence", "t(n)", "theta", "omega"]),
    ("two-phase locking", ["2pl", "two-phase", "serializab", "lock"]),
    ("semaphore producer consumer", ["semaphore", "wait(", "signal(", "mutex"]),
    ("halting problem undecidable", ["undecidable", "decidable", "turing", "recursively"]),
    ("context-free grammar ambiguity", ["ambiguous", "context-free", "cfg", "derivation"]),
    ("IEEE 754 floating point", ["ieee", "754", "mantissa", "exponent", "single precision"]),
    ("carry lookahead adder", ["carry", "adder", "propagate", "generate"]),
    ("relational algebra natural join", ["relational algebra", "join", "projection", "tuple"]),
    ("IPv4 subnet mask", ["subnet", "ip", "broadcast", "mask", "hosts"]),
    ("topological sort DAG", ["topological", "dag", "acyclic"]),
    ("hashing linear probing", ["hash", "probing", "collision", "slot"]),
]


def tokenize(s: str) -> list[str]:
    return re.findall(r"[a-z0-9_+]+", s.lower())


def build_embed_text(q: dict) -> str:
    opts = " ".join(f"{k}) {v}" for k, v in sorted(q.get("options", {}).items()) if v)
    base = f"{q.get('topic', q.get('subject', ''))}. {q['text']}"
    return f"{base} Options: {opts}" if opts else base


def bm25_rank(docs: list[list[str]], query_toks: list[str], k1: float = 1.5, b: float = 0.75) -> list[int]:
    N = len(docs)
    avgdl = sum(len(d) for d in docs) / max(1, N)
    df = Counter()
    for d in docs:
        for t in set(d):
            df[t] += 1
    scores = []
    for i, d in enumerate(docs):
        tf = Counter(d)
        dl = len(d)
        s = 0.0
        for qt in query_toks:
            if qt not in tf:
                continue
            idf = math.log((N - df[qt] + 0.5) / (df[qt] + 0.5) + 1.0)
            freq = tf[qt]
            s += idf * (freq * (k1 + 1)) / (freq + k1 * (1 - b + b * dl / avgdl))
        scores.append((s, i))
    scores.sort(reverse=True)
    return [i for _, i in scores]


def tfidf_cosine_rank(docs: list[list[str]], query_toks: list[str]) -> list[int]:
    N = len(docs)
    df = Counter()
    for d in docs:
        for t in set(d):
            df[t] += 1
    q_tf = Counter(query_toks)
    q_vec = {t: (1 + math.log(c)) * math.log(N / max(1, df[t])) for t, c in q_tf.items() if df[t]}
    q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0
    scores = []
    for i, d in enumerate(docs):
        tf = Counter(d)
        dot, d_norm_sq = 0.0, 0.0
        for t, c in tf.items():
            w = (1 + math.log(c)) * math.log(N / max(1, df[t]))
            d_norm_sq += w * w
            if t in q_vec:
                dot += w * q_vec[t]
        scores.append((dot / (q_norm * (math.sqrt(d_norm_sq) or 1.0)), i))
    scores.sort(reverse=True)
    return [i for _, i in scores]


def rrf_fuse(rank_a: list[int], rank_b: list[int], k: int = 60) -> list[int]:
    pos_a = {idx: r for r, idx in enumerate(rank_a)}
    pos_b = {idx: r for r, idx in enumerate(rank_b)}
    fused = [(1.0 / (k + pos_a[i]) + 1.0 / (k + pos_b[i]), i) for i in range(len(rank_a))]
    fused.sort(reverse=True)
    return [i for _, i in fused]


def is_relevant(q: dict, must_terms: list[str]) -> bool:
    blob = (q.get("topic", "") + " " + q.get("search_text", q["text"])).lower()
    return sum(1 for t in must_terms if t in blob) >= min(2, len(must_terms))


def eval_recall_at_5(rows: list[dict], mode: str) -> float:
    search_docs = [tokenize(q.get("search_text", q["text"])) for q in rows]
    embed_docs = [tokenize(build_embed_text(q)) for q in rows]
    raw_docs = [tokenize(q["text"]) for q in rows]

    hits = 0
    for query, must_terms in QUERIES:
        qtoks = tokenize(query)
        rel_indices = {i for i, q in enumerate(rows) if is_relevant(q, must_terms)}
        if not rel_indices:
            continue
        if mode == "raw_bm25":
            top5 = bm25_rank(raw_docs, qtoks)[:5]
        elif mode == "search_text_bm25":
            top5 = bm25_rank(search_docs, qtoks)[:5]
        else:
            r1 = bm25_rank(search_docs, qtoks)
            r2 = tfidf_cosine_rank(embed_docs, qtoks)
            top5 = rrf_fuse(r1, r2)[:5]
        if any(i in rel_indices for i in top5):
            hits += 1
    return hits / len(QUERIES)


def main() -> None:
    rows = json.loads(Path("gate_cse.json").read_text(encoding="utf-8"))
    print(f"Dataset: {len(rows)} questions | Benchmark: {len(QUERIES)} queries")
    for mode in ("raw_bm25", "search_text_bm25", "hybrid_rrf"):
        r5 = eval_recall_at_5(rows, mode)
        print(f"  {mode:<18} Recall@5 = {r5:.2%} ({int(round(r5 * len(QUERIES)))}/{len(QUERIES)})")


if __name__ == "__main__":
    main()
