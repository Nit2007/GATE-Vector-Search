#!/usr/bin/env python3
"""Classify each GATE CSE question one-by-one into its official GATE subject using rolling Gemini API keys."""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

SUBJECTS = [
    "General Aptitude",
    "Engineering Mathematics",
    "Digital Logic",
    "Computer Organization and Architecture",
    "Programming and Data Structures",
    "Algorithms",
    "Theory of Computation",
    "Compiler Design",
    "Operating System",
    "Databases",
    "Computer Networks",
]

MODEL = "gemini-3.5-flash-lite"
ENDPOINT = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"

SYSTEM_PROMPT = (
    "You are a GATE Computer Science (CS) subject-matter expert. "
    "Classify the given single GATE question into EXACTLY ONE official GATE CSE subject from the allowed enum:\n"
    + "\n".join(f"- {s}" for s in SUBJECTS)
    + "\n\nRules:\n"
    "- If section is GA (General Aptitude), always return 'General Aptitude'.\n"
    "- Discrete Mathematics (logic, sets, graphs, combinatorics, probability, linear algebra, calculus) -> 'Engineering Mathematics'.\n"
    "- C programming, pointers, recursion, arrays, trees, heaps, hashing, linked lists, stacks, queues -> 'Programming and Data Structures'.\n"
    "- Asymptotic analysis, sorting/searching complexity, greedy, DP, divide-and-conquer, graph algorithms (MST, shortest path, DFS/BFS) -> 'Algorithms'.\n"
    "- DFA/NFA, regex, CFG, PDA, Turing machines, decidability, NP-completeness -> 'Theory of Computation'.\n"
    "- Lexing, parsing (LL/LR), SDT, intermediate code, liveness/dataflow, code optimization -> 'Compiler Design'.\n"
    "- Boolean algebra, K-map, combinational/sequential circuits, flip-flops, number representation -> 'Digital Logic'.\n"
    "- Pipelining, cache/virtual memory mapping, ALU, ISA, addressing modes, I/O -> 'Computer Organization and Architecture'.\n"
    "- Processes, threads, CPU scheduling, synchronization/deadlocks, paging/page replacement, file systems -> 'Operating System'.\n"
    "- ER model, relational algebra, SQL, normalization, transactions/concurrency, B/B+ trees -> 'Databases'.\n"
    "- OSI/TCP-IP, IPv4/CIDR/subnetting, routing, TCP/UDP, congestion control, MAC/Ethernet, DNS/HTTP -> 'Computer Networks'."
)


def progress_bar(done: int, total: int, label: str, width: int = 28) -> None:
    frac = done / total if total else 1.0
    filled = int(width * frac)
    bar = "#" * filled + "-" * (width - filled)
    print(f"\r[{bar}] {int(frac * 100):3d}% | {done}/{total} | {label:<45}", file=sys.stderr, end="", flush=True)


def classify_one(q: dict, keys: list[str], start_idx: int) -> tuple[str, str]:
    if q.get("section") == "GA":
        return q["hash"], "General Aptitude"

    opts = "\n".join(f"({k}) {v}" for k, v in sorted(q.get("options", {}).items()))
    user_text = f"Section: {q.get('section')}\nQuestion: {q['text']}\n" + (f"Options:\n{opts}" if opts else "")

    payload = {
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"parts": [{"text": user_text}]}],
        "generationConfig": {
            "temperature": 0.0,
            "responseMimeType": "application/json",
            "responseSchema": {
                "type": "OBJECT",
                "properties": {"subject": {"type": "STRING", "enum": SUBJECTS}},
                "required": ["subject"],
            },
        },
    }

    last_err = ""
    for attempt in range(len(keys) * 3):
        key = keys[(start_idx + attempt) % len(keys)]
        try:
            r = requests.post(f"{ENDPOINT}?key={key}", json=payload, timeout=30)
            if r.status_code == 200:
                data = r.json()
                raw = data["candidates"][0]["content"]["parts"][0]["text"]
                subj = json.loads(raw)["subject"]
                if subj in SUBJECTS:
                    return q["hash"], subj
            last_err = f"HTTP {r.status_code}: {r.text[:120]}"
            if r.status_code in (429, 500, 503):
                time.sleep(min(2.0 * (attempt // len(keys) + 1), 8.0))
                continue
        except Exception as e:
            last_err = str(e)
            time.sleep(1.0)
    raise RuntimeError(f"Failed {q['id']} after retries: {last_err}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", default="gate_cse.json")
    ap.add_argument("--jsonl", default="gate_cse.jsonl")
    ap.add_argument("--out-dir", default="json")
    ap.add_argument("--cache", default="raw/.subject_cache.json")
    ap.add_argument("--keys", nargs="+", help="Gemini API keys (or set GEMINI_API_KEYS comma-separated)")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    keys = args.keys or [k.strip() for k in os.environ.get("GEMINI_API_KEYS", "").split(",") if k.strip()]
    if not keys:
        raise SystemExit("Provide API keys via --keys or GEMINI_API_KEYS")

    rows = json.loads(Path(args.json).read_text(encoding="utf-8"))
    cache_path = Path(args.cache)
    cache: dict[str, str] = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}

    todo = [(i, q) for i, q in enumerate(rows) if q["hash"] not in cache]
    done_count = len(rows) - len(todo)
    progress_bar(done_count, len(rows), "Starting...")

    lock = threading.Lock()
    if todo:
        with ThreadPoolExecutor(max_workers=min(args.workers, len(keys))) as pool:
            futures = {pool.submit(classify_one, q, keys, i): q for i, q in todo}
            for fut in as_completed(futures):
                q = futures[fut]
                h, subj = fut.result()
                with lock:
                    cache[h] = subj
                    done_count += 1
                    progress_bar(done_count, len(rows), f"{q['id']} -> {subj}")
                    if done_count % 20 == 0 or done_count == len(rows):
                        cache_path.parent.mkdir(parents=True, exist_ok=True)
                        cache_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")

    print(file=sys.stderr)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")

    # Update gate_cse.json, gate_cse.jsonl, and per-PDF json/*.json
    for q in rows:
        q["subject"] = cache[q["hash"]]

    Path(args.json).write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    with open(args.jsonl, "w", encoding="utf-8") as f:
        for q in rows:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    out_dir = Path(args.out_dir)
    if out_dir.exists():
        for p in sorted(out_dir.glob("*.json")):
            pq = json.loads(p.read_text(encoding="utf-8"))
            for q in pq:
                if q["hash"] in cache:
                    q["subject"] = cache[q["hash"]]
            p.write_text(json.dumps(pq, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Classified {len(rows)} questions -> {args.json}, {args.jsonl}, {out_dir}/", file=sys.stderr)


if __name__ == "__main__":
    main()
