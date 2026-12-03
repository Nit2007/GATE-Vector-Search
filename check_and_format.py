#!/usr/bin/env python3
"""Verify & format all 778 GATE CSE questions against their PDF pages using rolling Gemini Vision API keys."""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pymupdf
import requests

MODEL = "gemini-3.5-flash-lite"
ENDPOINT = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"

SESSION_RE = re.compile(r"^\s*SESSION\s*-\s*(\d+)\s*$", re.M | re.I)

SYSTEM_PROMPT = """You are a strict GATE CSE dataset verifier and formatter.
You are given:
1. The rendered PDF page(s) containing a specific GATE question.
2. The currently extracted JSON for that question (which may have broken math equations, OCR typos, missing options, or a missing diagram).

Your job:
- Locate the exact question (by its number/section) on the provided PDF page image(s).
- Fix all broken math, subscripts, superscripts, fractions, matrices, and OCR artifacts into clean LaTeX ($...$ inline, $$...$$ display).
- Recover ALL 4 options (A, B, C, D) accurately for MCQ/MSQ (keep {} for NAT).
- If the question has a diagram, graph, tree, automaton, circuit, flowchart, or table:
  - Set diagram.type appropriately.
  - For graphs/trees/automata: set diagram.directed (false for undirected, true for directed), diagram.nodes, and diagram.edges (include weights/labels).
  - For tables/circuits/flowcharts: capture all rows/gates/connections in diagram.description (and nodes/edges where applicable).
  - Set diagram.needs_image = true ONLY if the figure is purely visual/spatial/geometric (e.g. paper folding, shaded regions, visual pattern options) that cannot be fully represented in text + nodes/edges. Otherwise set needs_image = false.
- If there is NO diagram/figure/table, set diagram.type = "none", needs_image = false, nodes = [], edges = [], description = "".
- Return pure, valid JSON matching the schema."""

RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "text": {"type": "STRING"},
        "options": {
            "type": "OBJECT",
            "properties": {
                "A": {"type": "STRING"},
                "B": {"type": "STRING"},
                "C": {"type": "STRING"},
                "D": {"type": "STRING"},
            },
        },
        "diagram": {
            "type": "OBJECT",
            "properties": {
                "type": {
                    "type": "STRING",
                    "enum": ["none", "graph", "tree", "automaton", "circuit", "table", "flowchart", "figure"],
                },
                "directed": {"type": "BOOLEAN"},
                "nodes": {"type": "ARRAY", "items": {"type": "STRING"}},
                "edges": {"type": "ARRAY", "items": {"type": "STRING"}},
                "description": {"type": "STRING"},
                "needs_image": {"type": "BOOLEAN"},
            },
            "required": ["type", "directed", "nodes", "edges", "description", "needs_image"],
        },
    },
    "required": ["text", "options", "diagram"],
}


def progress_bar(done: int, total: int, label: str, width: int = 28) -> None:
    frac = done / total if total else 1.0
    filled = int(width * frac)
    bar = "#" * filled + "-" * (width - filled)
    print(f"\r[{bar}] {int(frac * 100):3d}% | {done}/{total} | {label:<45}", file=sys.stderr, end="", flush=True)


def build_page_index(src_dir: Path) -> dict[tuple[str, int], list[tuple[int, str]]]:
    """Map (pdf_name, set_num) -> list of (page_idx, page_text) using PDF text or OCR cache."""
    index: dict[tuple[str, int], list[tuple[int, str]]] = {}
    for pdf in sorted(src_dir.glob("*.pdf")):
        with pymupdf.open(pdf) as doc:
            pages_text = [p.get_text() for p in doc]
        # Check if 2021 multi-session
        session_starts = [i for i, t in enumerate(pages_text) if SESSION_RE.match(t.strip())]
        if session_starts:
            for idx_s, start_p in enumerate(session_starts):
                s_num = int(SESSION_RE.match(pages_text[start_p].strip()).group(1))
                end_p = session_starts[idx_s + 1] if idx_s + 1 < len(session_starts) else len(pages_text)
                index[(pdf.name, s_num)] = [(p, pages_text[p]) for p in range(start_p, end_p)]
        else:
            # Map both default set (0, 1, 2) to same pages for easy lookup
            pts = list(enumerate(pages_text))
            for s in (0, 1, 2):
                index[(pdf.name, s)] = pts
    return index


def find_question_pages(
    q: dict,
    page_index: dict[tuple[str, int], list[tuple[int, str]]],
    ocr_pages: dict[str, list[str]],
) -> list[int]:
    """Find 1-2 PDF page indices most likely containing question q."""
    pages = page_index.get((q["source"], q["set"])) or page_index.get((q["source"], 0), [])
    if not pages:
        return [0]

    num = q["number"]
    # Prefer matching exact Q marker in text layer
    pat = re.compile(rf"(?:^|\s)Q(?:[.:]|\.?No\.?)\s*{num}(?!\d)", re.M)
    hits = [p for p, txt in pages if pat.search(txt)]

    if hits:
        p0 = hits[0]
        all_p = [p for p, _ in pages]
        idx = all_p.index(p0)
        return [p0] + ([all_p[idx + 1]] if idx + 1 < len(all_p) else [])

    # Fallback for image-only PDFs (2019, 2021): estimate page from section + number
    n_pages = len(pages)
    if q["section"] == "GA":
        est = min(n_pages - 1, max(0, int((num - 1) / 10 * min(4, n_pages))))
    else:
        cs_start = min(3, n_pages - 1)
        cs_span = max(1, n_pages - cs_start)
        est = min(n_pages - 1, cs_start + int((num - 1) / 55 * cs_span))
    lo = max(0, est - 1)
    hi = min(n_pages, est + 2)
    return [pages[k][0] for k in range(lo, hi)]


def render_pages_b64(pdf_path: Path, page_nums: list[int], dpi: int = 130) -> list[str]:
    out = []
    with pymupdf.open(pdf_path) as doc:
        for p in page_nums:
            if 0 <= p < len(doc):
                pix = doc[p].get_pixmap(dpi=dpi)
                out.append(base64.b64encode(pix.tobytes("jpeg", jpg_quality=82)).decode("ascii"))
    return out


def check_one(
    q: dict,
    src_dir: Path,
    img_dir: Path,
    page_index: dict[tuple[str, int], list[tuple[int, str]]],
    ocr_pages: dict[str, list[str]],
    keys: list[str],
    start_idx: int,
) -> tuple[str, dict]:
    p_nums = find_question_pages(q, page_index, ocr_pages)
    b64_imgs = render_pages_b64(src_dir / q["source"], p_nums)

    parts = [{"inlineData": {"mimeType": "image/jpeg", "data": b}} for b in b64_imgs]
    prompt = (
        f"Question ID: {q['id']} | Section: {q['section']} | Number: Q.{q['number']} | Type: {q['type']}\n"
        f"Current extracted text: {q['text']}\n"
        f"Current extracted options: {json.dumps(q['options'], ensure_ascii=False)}\n\n"
        "Verify against the attached PDF page image(s) and return the clean, complete JSON."
    )
    parts.append({"text": prompt})

    payload = {
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"parts": parts}],
        "generationConfig": {
            "temperature": 0.0,
            "responseMimeType": "application/json",
            "responseSchema": RESPONSE_SCHEMA,
        },
    }

    last_err = ""
    for attempt in range(len(keys) * 3):
        key = keys[(start_idx + attempt) % len(keys)]
        try:
            r = requests.post(f"{ENDPOINT}?key={key}", json=payload, timeout=45)
            if r.status_code == 200:
                raw = r.json()["candidates"][0]["content"]["parts"][0]["text"]
                res = json.loads(raw)
                if q["type"] == "NAT":
                    res["options"] = {}
                img_path = None
                if res["diagram"]["needs_image"] and p_nums:
                    img_dir.mkdir(parents=True, exist_ok=True)
                    out_png = img_dir / f"{q['id']}.png"
                    with pymupdf.open(src_dir / q["source"]) as doc:
                        doc[p_nums[0]].get_pixmap(dpi=150).save(str(out_png))
                    img_path = f"{img_dir.name}/{q['id']}.png"
                res["image"] = img_path
                return q["hash"], res
            last_err = f"HTTP {r.status_code}: {r.text[:120]}"
            if r.status_code in (429, 500, 503):
                time.sleep(min(2.0 * (attempt // len(keys) + 1), 8.0))
                continue
        except Exception as e:
            last_err = str(e)
            time.sleep(1.0)
    raise RuntimeError(f"Failed {q['id']}: {last_err}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default="raw")
    ap.add_argument("--json", default="gate_cse.json")
    ap.add_argument("--jsonl", default="gate_cse.jsonl")
    ap.add_argument("--out-dir", default="json")
    ap.add_argument("--img-dir", default="images")
    ap.add_argument("--cache", default="raw/.check_cache.json")
    ap.add_argument("--keys", nargs="+", help="Gemini API keys (or GEMINI_API_KEYS env)")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    keys = args.keys or [k.strip() for k in os.environ.get("GEMINI_API_KEYS", "").split(",") if k.strip()]
    if not keys:
        raise SystemExit("Provide API keys via --keys or GEMINI_API_KEYS")

    src_dir = Path(args.src)
    img_dir = Path(args.img_dir)
    rows = json.loads(Path(args.json).read_text(encoding="utf-8"))

    page_index = build_page_index(src_dir)
    ocr_pages: dict[str, list[str]] = {}
    for txt_file in (src_dir / ".ocr_cache").glob("*.txt") if (src_dir / ".ocr_cache").exists() else []:
        ocr_pages[f"{txt_file.stem}.pdf"] = txt_file.read_text(encoding="utf-8").split("\n")

    cache_path = Path(args.cache)
    cache: dict[str, dict] = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}

    todo = [(i, q) for i, q in enumerate(rows) if q["hash"] not in cache]
    done_count = len(rows) - len(todo)
    progress_bar(done_count, len(rows), "Starting PDF-page verification...")

    lock = threading.Lock()
    if todo:
        with ThreadPoolExecutor(max_workers=min(args.workers, len(keys))) as pool:
            futures = {
                pool.submit(check_one, q, src_dir, img_dir, page_index, ocr_pages, keys, i): q
                for i, q in todo
            }
            for fut in as_completed(futures):
                q = futures[fut]
                h, res = fut.result()
                with lock:
                    cache[h] = res
                    done_count += 1
                    d_tag = res["diagram"]["type"]
                    progress_bar(done_count, len(rows), f"{q['id']} ({d_tag})")
                    if done_count % 15 == 0 or done_count == len(rows):
                        cache_path.parent.mkdir(parents=True, exist_ok=True)
                        cache_path.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")

    print(file=sys.stderr)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")

    for q in rows:
        res = cache[q["hash"]]
        q["text"] = res["text"]
        q["options"] = res["options"]
        q["diagram"] = res["diagram"] if res["diagram"]["type"] != "none" else None
        q["image"] = res["image"]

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
                    res = cache[q["hash"]]
                    q["text"] = res["text"]
                    q["options"] = res["options"]
                    q["diagram"] = res["diagram"] if res["diagram"]["type"] != "none" else None
                    q["image"] = res["image"]
            p.write_text(json.dumps(pq, indent=2, ensure_ascii=False), encoding="utf-8")

    with_diag = sum(1 for q in rows if q.get("diagram"))
    with_img = sum(1 for q in rows if q.get("image"))
    print(f"Verified {len(rows)} Qs ({with_diag} diagrams, {with_img} images) -> {args.json}, {args.jsonl}, {out_dir}/", file=sys.stderr)


if __name__ == "__main__":
    main()
