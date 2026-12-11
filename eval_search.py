#!/usr/bin/env python3
"""25-query Recall@5 benchmark comparing FTS5 BM25, Local BGE, Gemini Embeddings, and Hybrid RRF."""
from __future__ import annotations

import json
from pathlib import Path

import search_fts
import search_hybrid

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


def is_relevant(q: dict, must_terms: list[str]) -> bool:
    blob = f"{q.get('topic', '')} {q.get('question_text', '')} {q.get('embed_text', '')}".lower()
    return sum(1 for t in must_terms if t in blob) >= min(2, len(must_terms))


def eval_mode(rows_by_uid: dict[str, dict], mode: str, backend: str = "local") -> float:
    hits = 0
    for query, must_terms in QUERIES:
        rel_uids = {uid for uid, q in rows_by_uid.items() if is_relevant(q, must_terms)}
        if not rel_uids:
            continue
        if mode == "bm25":
            res = search_fts.search(query, limit=5)
        elif mode == "vector":
            res = search_hybrid.vector_search(query, backend=backend, limit=5)
        else:
            res = search_hybrid.hybrid_search(query, backend=backend, limit=5)
        if any(h["uid"] in rel_uids for h in res):
            hits += 1
    return hits / len(QUERIES)


def main() -> None:
    rows = [json.loads(l) for l in Path("clean_questions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    rows_by_uid = {r["uid"]: r for r in rows}
    print(f"Dataset: {len(rows)} questions | Benchmark: {len(QUERIES)} queries")
    for label, mode, backend in [
        ("fts5_bm25", "bm25", "local"),
        ("chroma_local", "vector", "local"),
        ("chroma_gemini", "vector", "gemini"),
        ("hybrid_local", "hybrid", "local"),
        ("hybrid_gemini", "hybrid", "gemini"),
    ]:
        r5 = eval_mode(rows_by_uid, mode, backend)
        print(f"  {label:<16} Recall@5 = {r5:.2%} ({int(round(r5 * len(QUERIES)))}/{len(QUERIES)})")


if __name__ == "__main__":
    main()
