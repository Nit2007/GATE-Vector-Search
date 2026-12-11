#!/usr/bin/env python3
"""SQLite FTS5 + BM25 keyword search over clean_questions.jsonl with subject/year filters."""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
from pathlib import Path

from normalize_query import normalize_for_fts

DB_PATH = Path("gate_search.db")
JSONL_PATH = Path("clean_questions.jsonl")


def build_index(jsonl_path: Path = JSONL_PATH, db_path: Path = DB_PATH) -> int:
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE questions (
            uid TEXT PRIMARY KEY,
            id TEXT NOT NULL,
            year INTEGER NOT NULL,
            paper_set INTEGER NOT NULL,
            section TEXT NOT NULL,
            number INTEGER NOT NULL,
            type TEXT NOT NULL,
            subject TEXT NOT NULL,
            topic TEXT NOT NULL,
            marks INTEGER NOT NULL,
            answer_status TEXT NOT NULL,
            low_confidence INTEGER NOT NULL,
            question_text TEXT NOT NULL,
            embed_text TEXT NOT NULL
        )
        """
    )
    cur.execute(
        """
        CREATE VIRTUAL TABLE questions_fts USING fts5(
            subject,
            topic,
            body,
            content='',
            tokenize='porter unicode61'
        )
        """
    )

    rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for r in rows:
        cur.execute(
            """
            INSERT INTO questions (
                uid, id, year, paper_set, section, number, type, subject, topic,
                marks, answer_status, low_confidence, question_text, embed_text
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                r["uid"],
                r["id"],
                r["year"],
                r["set"],
                r["section"],
                r["number"],
                r["type"],
                r["subject"],
                r["topic"],
                r["marks"],
                r["answer_status"],
                1 if r.get("low_confidence") else 0,
                r["question_text"],
                r["embed_text"],
            ),
        )
        rowid = cur.lastrowid
        opts = " ".join(f"{k}) {v}" for k, v in sorted((r.get("options") or {}).items()) if v)
        diag = (r.get("diagram") or {}).get("description", "")
        body = f"{r['question_text']} {opts} {diag}".strip()
        cur.execute(
            "INSERT INTO questions_fts (rowid, subject, topic, body) VALUES (?, ?, ?, ?)",
            (rowid, r["subject"], r["topic"], body),
        )

    conn.commit()
    conn.close()
    return len(rows)


def _fts_query(query: str, operator: str = "AND") -> str:
    tokens = re.findall(r"[a-z0-9_]+", normalize_for_fts(query))
    if not tokens:
        return ""
    return f" {operator} ".join(f'"{t}"' for t in tokens)


def search(
    query: str,
    subject: str | None = None,
    year: int | None = None,
    qtype: str | None = None,
    exclude_low_confidence: bool = False,
    limit: int = 10,
    db_path: Path = DB_PATH,
) -> list[dict]:
    if not db_path.exists():
        build_index(JSONL_PATH, db_path)

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row

    where = ["questions_fts MATCH ?"]
    params_base: list = []
    if subject:
        where.append("q.subject = ?")
        params_base.append(subject)
    if year is not None:
        where.append("q.year = ?")
        params_base.append(year)
    if qtype:
        where.append("q.type = ?")
        params_base.append(qtype.upper())
    if exclude_low_confidence:
        where.append("q.low_confidence = 0")

    sql = f"""
        SELECT
            q.uid,
            q.id,
            q.year,
            q.subject,
            q.topic,
            q.type,
            q.answer_status,
            bm25(questions_fts, 1.5, 2.5, 1.0) AS bm25_score,
            q.question_text
        FROM questions_fts
        JOIN questions q ON q.rowid = questions_fts.rowid
        WHERE {' AND '.join(where)}
        ORDER BY bm25_score ASC
        LIMIT ?
    """

    # Try strict AND first; if empty on multi-word query, fall back to OR
    for op in ("AND", "OR"):
        fts_q = _fts_query(query, op)
        if not fts_q:
            return []
        rows = conn.execute(sql, [fts_q, *params_base, limit]).fetchall()
        if rows or op == "OR":
            conn.close()
            return [
                {
                    "uid": r["uid"],
                    "id": r["id"],
                    "year": r["year"],
                    "subject": r["subject"],
                    "topic": r["topic"],
                    "type": r["type"],
                    "score": round(-r["bm25_score"], 4),
                    "snippet": r["question_text"][:110],
                }
                for r in rows
            ]
    conn.close()
    return []


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("query", nargs="?", help="Search query (omit to run starter benchmark queries)")
    ap.add_argument("--rebuild", action="store_true", help="Rebuild gate_search.db from clean_questions.jsonl")
    ap.add_argument("--subject", help="Filter by canonical subject")
    ap.add_argument("--year", type=int, help="Filter by GATE year")
    ap.add_argument("--type", dest="qtype", help="Filter by MCQ/MSQ/NAT")
    ap.add_argument("--exclude-low-confidence", action="store_true")
    ap.add_argument("--limit", type=int, default=5)
    args = ap.parse_args()

    if args.rebuild or not DB_PATH.exists():
        n = build_index()
        print(f"Indexed {n} questions -> {DB_PATH}")

    queries = [args.query] if args.query else [
        "deadlock",
        "Dijkstra shortest path",
        "cache mapping",
        "relational algebra",
    ]
    for q in queries:
        hits = search(
            q,
            subject=args.subject,
            year=args.year,
            qtype=args.qtype,
            exclude_low_confidence=args.exclude_low_confidence,
            limit=args.limit,
        )
        print(f"\nQuery: {q!r} -> {len(hits)} hit(s)")
        for i, h in enumerate(hits, 1):
            print(f"  {i}. {h['uid']} (score={h['score']}) [{h['subject']} / {h['topic']}] {h['snippet']}...")


if __name__ == "__main__":
    main()
