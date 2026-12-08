#!/usr/bin/env python3
"""Audit, clean, and re-verify GATE CSE JSON against raw PDFs, official keys, and .gemini_keys."""
from __future__ import annotations

import argparse
import base64
import difflib
import json
import os
import re
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pymupdf
import requests

import extract_gate as eg

MODEL = "gemini-3.5-flash-lite"
ENDPOINT = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
SESSION_RE = re.compile(r"^\s*SESSION\s*-\s*(\d+)\s*$", re.M | re.I)


def load_keys(path: Path = Path(".gemini_keys")) -> list[str]:
    if path.exists():
        keys = [k.strip() for k in path.read_text(encoding="utf-8").splitlines() if k.strip() and not k.strip().startswith("#")]
        if keys:
            return keys
    env = [k.strip() for k in os.environ.get("GEMINI_API_KEYS", "").split(",") if k.strip()]
    if env:
        return env
    raise SystemExit("No API keys found in .gemini_keys or GEMINI_API_KEYS")


def fix_literal_newlines(s: str) -> str:
    """Convert literal \\n to real newline and strip stray LaTeX debris without breaking commands."""
    if not s:
        return s
    if "\\n" in s:
        s = re.sub(
            r"\\n(?!(?:eq|u|ot|otin|abla|i|mid|eg|leq|geq|exists|less|gtr|rightarrow|subseteq)(?![a-zA-Z]))",
            "\n",
            s,
        )
    s = re.sub(r"\\rule\{[^}]*\}\{[^}]*\}", "____", s)
    s = s.replace("\\\\\\\\", "\n")
    return s


def make_search_text(text: str, options: dict[str, str], diagram: dict | None = None) -> str:
    """Map LaTeX commands to searchable words and include verified diagram description."""
    diag_desc = f" {diagram['description']}" if diagram and diagram.get("description") else ""
    combined = text + " " + " ".join(options.values()) + diag_desc
    s = combined.replace("$$", " ").replace("$", " ").replace("\\;", "")
    s = re.sub(r"\\frac\{([^}]*)\}\{([^}]*)\}", r"\1/\2", s)
    s = re.sub(r"\\(?:over)?bar\{([^}]*)\}", r"not \1", s)
    s = re.sub(r"\\overline\{([^}]*)\}", r"not \1", s)
    for pat, rep in [
        (r"\\neq(?![a-zA-Z])", "!="),
        (r"\\leq?(?![a-zA-Z])", "<="),
        (r"\\geq?(?![a-zA-Z])", ">="),
        (r"\\times(?![a-zA-Z])", "x"),
        (r"\\cdot(?![a-zA-Z])", "*"),
        (r"\\(?:rightarrow|to)(?![a-zA-Z])", "->"),
        (r"\\in(?![a-zA-Z])", "in"),
        (r"\\infty(?![a-zA-Z])", "infinity"),
        (r"\\cup(?![a-zA-Z])", "union"),
        (r"\\cap(?![a-zA-Z])", "intersection"),
        (r"\\oplus(?![a-zA-Z])", "XOR"),
        (r"\\mid(?![a-zA-Z])", "divides"),
        (r"\\(?:left|right)(?![a-zA-Z])", ""),
    ]:
        s = re.sub(pat, f" {rep} ", s)
    # Map remaining commands (\Theta -> Theta, \lambda -> lambda, \pi -> pi, etc.)
    s = re.sub(r"\\([a-zA-Z]+)", r" \1 ", s)
    s = re.sub(r"[{}\\]", " ", s)
    return " ".join(s.split())


def simplify_words(s: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", s.lower()).split())


def fuzzy_score(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, simplify_words(a), simplify_words(b)).ratio()


def build_raw_index(src_dir: Path) -> dict[str, dict]:
    raw_by_id: dict[str, dict] = {}
    for pdf in sorted(src_dir.glob("*.pdf")):
        prof = eg.PROFILES.get(pdf.name)
        if not prof:
            continue
        txt = eg.patch_pdf_quirks(pdf.name, eg.extract_pdf_text(pdf, prof.use_ocr, 0))
        for pset, sec in eg.split_sessions(txt, prof):
            for q in eg.parse_section_questions(
                sec, prof.year, pset, pdf.name, prof.use_ocr, prof.dual_section_reset
            ):
                raw_by_id.setdefault(q["id"], q)
    return raw_by_id


def find_exact_pages(q: dict, src_dir: Path) -> list[int]:
    """Find the exact 1-2 pages for question q, respecting GA vs CS sections in 2019-2021."""
    pdf_path = src_dir / q["source"]
    with pymupdf.open(pdf_path) as doc:
        pages_text = [p.get_text() for p in doc]

    # Restrict to session slice for 2021
    start_p, end_p = 0, len(pages_text)
    session_starts = [i for i, t in enumerate(pages_text) if SESSION_RE.match(t.strip())]
    if session_starts:
        for idx_s, sp in enumerate(session_starts):
            s_num = int(SESSION_RE.match(pages_text[sp].strip()).group(1))
            if s_num == q["set"]:
                start_p = sp
                end_p = session_starts[idx_s + 1] if idx_s + 1 < len(session_starts) else len(pages_text)
                break

    sub_pages = list(range(start_p, end_p))
    num = q["number"]

    # For 2019-2021 dual-section papers, GA is in first ~4 pages, CS is after
    if q["year"] in (2019, 2020, 2021):
        if q["section"] == "GA":
            sub_pages = sub_pages[: min(4, len(sub_pages))]
        else:
            cs_off = 5 if q["year"] == 2021 else 3
            sub_pages = sub_pages[min(cs_off, len(sub_pages) - 1) :]

    pat = re.compile(rf"(?:^|\s)Q(?:[.:]|\.?No\.?)\s*{num}(?!\d)", re.M)
    hits = [p for p in sub_pages if pat.search(pages_text[p])]

    # Fallback: match against OCR cache for 2019/2021
    if not hits:
        n = len(sub_pages)
        if q["section"] == "GA":
            est = min(n - 1, max(0, int((num - 1) / 10 * n)))
        else:
            est = min(n - 1, max(0, int((num - 1) / 55 * n)))
        lo, hi = max(0, est - 1), min(n, est + 2)
        return [sub_pages[k] for k in range(lo, hi)]

    p0 = hits[0]
    next_pat = re.compile(rf"(?:^|\s)Q(?:[.:]|\.?No\.?)\s*{num + 1}(?!\d)", re.M)
    idx = sub_pages.index(p0)
    if not next_pat.search(pages_text[p0]) and idx + 1 < len(sub_pages):
        return [p0, sub_pages[idx + 1]]
    return [p0]


REFUSAL_RE = re.compile(r"(?i)(?:cover page|image provided|cannot transcribe|unable to|no question|not visible)")


def reverify_one(q: dict, raw_q: dict, src_dir: Path, img_dir: Path, keys: list[str], idx: int) -> dict:
    p_nums = find_exact_pages(q, src_dir)
    imgs_b64 = []
    with pymupdf.open(src_dir / q["source"]) as doc:
        for p in p_nums:
            pix = doc[p].get_pixmap(dpi=140)
            imgs_b64.append(base64.b64encode(pix.tobytes("jpeg", jpg_quality=85)).decode("ascii"))

    raw_empty_opts = sum(1 for v in raw_q.get("options", {}).values() if not v.strip()) >= 3
    prompt = (
        f"Locate ONLY Question Q.{q['number']} (Section: {q['section']}, ID: {q['id']}, Type: {q['type']}).\n"
        f"Ground-truth raw text anchor: {raw_q['text'][:220]}\n"
        "CRITICAL RULES:\n"
        "1. Transcribe ONLY Q.{num} — NEVER copy another question (like Q.1) from the page.\n"
        "2. Use real newlines (not literal \\n) and clean LaTeX ($...$ / $$...$$).\n"
        "3. If options A-D in the PDF are figures/images (not text), return empty strings {\"A\":\"\",\"B\":\"\",\"C\":\"\",\"D\":\"\"} and set needs_image=true. NEVER invent text descriptions for figure options.\n"
    ).replace("{num}", str(q["number"]))

    schema = {
        "type": "OBJECT",
        "properties": {
            "text": {"type": "STRING"},
            "options": {
                "type": "OBJECT",
                "properties": {"A": {"type": "STRING"}, "B": {"type": "STRING"}, "C": {"type": "STRING"}, "D": {"type": "STRING"}},
            },
            "needs_image": {"type": "BOOLEAN"},
        },
        "required": ["text", "options", "needs_image"],
    }
    payload = {
        "contents": [{"parts": [{"inlineData": {"mimeType": "image/jpeg", "data": b}} for b in imgs_b64] + [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json", "responseSchema": schema},
    }

    last_err = ""
    for attempt in range(len(keys) * 4):
        key = keys[(idx + attempt) % len(keys)]
        try:
            r = requests.post(f"{ENDPOINT}?key={key}", json=payload, timeout=60)
            if r.status_code == 200:
                cand = r.json().get("candidates", [{}])[0]
                parts = cand.get("content", {}).get("parts", [])
                if not parts or "text" not in parts[0]:
                    last_err = f"empty parts ({cand.get('finishReason', 'unknown')})"
                    continue
                res = json.loads(parts[0]["text"])
                if REFUSAL_RE.search(res.get("text", "")):
                    last_err = "LLM refusal"
                    continue
                if fuzzy_score(res.get("text", ""), raw_q["text"]) < 0.50:
                    last_err = "low fuzzy match vs raw anchor"
                    continue
                if q["type"] == "NAT":
                    res["options"] = {}
                elif raw_empty_opts or res["needs_image"]:
                    img_dir.mkdir(parents=True, exist_ok=True)
                    with pymupdf.open(src_dir / q["source"]) as doc:
                        doc[p_nums[0]].get_pixmap(dpi=150).save(str(img_dir / f"{q['id']}.png"))
                    res["image"] = f"{img_dir.name}/{q['id']}.png"
                    if raw_empty_opts:
                        res["options"] = {"A": "", "B": "", "C": "", "D": ""}
                else:
                    res["image"] = q.get("image")
                return res
            last_err = f"HTTP {r.status_code}: {r.text[:160]}"
            if r.status_code in (429, 500, 503):
                time.sleep(min(3.0 * (attempt // len(keys) + 1), 15.0))
        except Exception as e:
            last_err = str(e)
            time.sleep(2.0)
    print(f"\n[warn] {q['id']} reverify failed ({last_err}); falling back to raw PDF text", file=sys.stderr)
    return {"text": raw_q["text"], "options": raw_q["options"], "image": q.get("image")}


CANONICAL_TOPICS = [
    "General Aptitude",
    "Verbal Aptitude",
    "Quantitative Aptitude",
    "Analytical & Spatial Aptitude",
    "Propositional & First-Order Logic",
    "Sets, Relations & Functions",
    "Graph Theory",
    "Combinatorics",
    "Linear Algebra",
    "Calculus",
    "Probability & Statistics",
    "Boolean Algebra",
    "Combinational Circuits",
    "Sequential Circuits",
    "Number Representation",
    "Instruction Set Architecture",
    "ALU & Datapath",
    "Pipelining",
    "Cache Memory",
    "Main & Secondary Memory",
    "I/O & DMA",
    "C Programming & Pointers",
    "Recursion",
    "Arrays, Stacks & Queues",
    "Linked Lists",
    "Trees & Binary Search Trees",
    "Heaps",
    "Hashing",
    "Graphs & Traversals",
    "Asymptotic Analysis",
    "Sorting & Searching",
    "Greedy Algorithms",
    "Dynamic Programming",
    "Divide and Conquer",
    "Shortest Paths & MST",
    "Regular Languages & Finite Automata",
    "Context-Free Languages & PDA",
    "Turing Machines & Decidability",
    "NP-Completeness",
    "Lexical Analysis",
    "Parsing (LL/LR)",
    "Syntax-Directed Translation",
    "Intermediate Code & Optimization",
    "Liveness & Dataflow Analysis",
    "Processes & Threads",
    "CPU Scheduling",
    "Concurrency & Synchronization",
    "Deadlocks",
    "Virtual Memory & Paging",
    "Page Replacement",
    "File Systems & Disk Scheduling",
    "ER Model & Relational Model",
    "Relational Algebra & Calculus",
    "SQL",
    "Normalization",
    "Transactions & Concurrency Control",
    "Indexing & B/B+ Trees",
    "OSI & TCP/IP Layers",
    "Data Link & MAC",
    "IPv4, Subnetting & CIDR",
    "Routing Protocols",
    "TCP, UDP & Congestion Control",
    "Application Layer (DNS/HTTP/SMTP)",
]


def classify_topic(q: dict, keys: list[str], idx: int) -> str:
    if q.get("section") == "GA":
        return "General Aptitude"
    prompt = (
        f"Subject: {q.get('subject')}\nQuestion: {q['text'][:500]}\n"
        "Select the single best-matching GATE CSE topic from the allowed enum."
    )
    schema = {"type": "OBJECT", "properties": {"topic": {"type": "STRING", "enum": CANONICAL_TOPICS}}, "required": ["topic"]}
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json", "responseSchema": schema},
    }
    for attempt in range(len(keys) * 3):
        key = keys[(idx + attempt) % len(keys)]
        try:
            r = requests.post(f"{ENDPOINT}?key={key}", json=payload, timeout=30)
            if r.status_code == 200:
                return json.loads(r.json()["candidates"][0]["content"]["parts"][0]["text"])["topic"].strip()
            if r.status_code in (429, 500, 503):
                time.sleep(min(2.0 * (attempt // len(keys) + 1), 8.0))
        except Exception:
            time.sleep(1.0)
    return q.get("subject", "General")


def progress(done: int, total: int, label: str) -> None:
    w = 26
    f = done / total if total else 1.0
    bar = "#" * int(w * f) + "-" * (w - int(w * f))
    print(f"\r[{bar}] {int(f * 100):3d}% | {done}/{total} | {label:<40}", file=sys.stderr, end="", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-topics", action="store_true", help="Skip Gemini topic tagging")
    ap.add_argument("--skip-reverify", action="store_true", help="Skip Gemini re-verification of low-match/duplicate Qs")
    args = ap.parse_args()

    keys = load_keys()
    src_dir, img_dir = Path("raw"), Path("images")
    rows = [q for q in json.loads(Path("gate_cse.json").read_text(encoding="utf-8")) if 1 <= q["number"] <= 65]
    raw_by_id = build_raw_index(src_dir)

    # 0. Insert any missing questions recovered from raw PDFs (e.g. 2023-s0-q35, 2023-s0-q65)
    existing_ids = {q["id"] for q in rows}
    for qid, rq in raw_by_id.items():
        if qid not in existing_ids:
            rows.append({**rq, "subject": "Programming and Data Structures", "diagram": None, "image": None, "answer": None})
            existing_ids.add(qid)

    FIG_REF_RE = re.compile(r"\b(?:figure|diagram|shown|given below|circuit|flowchart|graph|tree|table|shaded|network|matrix)\b", re.I)

    # 1. Deterministic fixes: marks, negative_marks, literal \n, image-only options, leaked diagrams
    for q in rows:
        dual = q["year"] in (2019, 2020, 2021)
        q["marks"] = eg.infer_marks(q["number"], q["section"], dual)
        q["negative_marks"] = 0.0 if q["type"] != "MCQ" else (-0.33 if q["marks"] == 1 else -0.67)
        q["text"] = fix_literal_newlines(q["text"])
        q["options"] = {k: fix_literal_newlines(v) for k, v in q.get("options", {}).items()}
        if q.get("diagram") and not FIG_REF_RE.search(q["text"]):
            q["diagram"] = None

        raw_q = raw_by_id.get(q["id"])
        if raw_q and q["type"] in ("MCQ", "MSQ"):
            raw_empty = sum(1 for v in raw_q.get("options", {}).values() if not v.strip())
            if raw_empty >= 3:
                q["options"] = {"A": "", "B": "", "C": "", "D": ""}
                if not q.get("image"):
                    p_nums = find_exact_pages(q, src_dir)
                    img_dir.mkdir(parents=True, exist_ok=True)
                    with pymupdf.open(src_dir / q["source"]) as doc:
                        doc[p_nums[0]].get_pixmap(dpi=150).save(str(img_dir / f"{q['id']}.png"))
                    q["image"] = f"{img_dir.name}/{q['id']}.png"

    # 2. Identify duplicates within same paper + low fuzzy-match questions
    by_paper = defaultdict(list)
    for q in rows:
        by_paper[(q["year"], q["set"], q["source"])].append(q)

    bad_ids: set[str] = set()
    for _, qs in by_paper.items():
        seen_t: dict[str, str] = {}
        for q in qs:
            norm = simplify_words(q["text"])[:100]
            if norm in seen_t:
                bad_ids.add(seen_t[norm])
                bad_ids.add(q["id"])
            seen_t[norm] = q["id"]

    for q in rows:
        raw_q = raw_by_id.get(q["id"])
        if REFUSAL_RE.search(q["text"]) or (raw_q and fuzzy_score(q["text"], raw_q["text"]) < 0.55):
            bad_ids.add(q["id"])

    print(f"Flagged {len(bad_ids)} questions (duplicate or low fuzzy match).", file=sys.stderr)

    # 3. Re-verify flagged questions via Gemini Vision using grounded raw anchor (with checkpoint cache)
    rev_cache_path = Path("raw/.reverify_cache.json")
    rev_cache: dict[str, dict] = json.loads(rev_cache_path.read_text(encoding="utf-8")) if rev_cache_path.exists() else {}
    if not args.skip_reverify and bad_ids:
        todo = [(i, q) for i, q in enumerate(rows) if q["id"] in bad_ids and q["id"] in raw_by_id and q["id"] not in rev_cache]
        done, lock = len(bad_ids) - len(todo), threading.Lock()
        if todo:
            with ThreadPoolExecutor(max_workers=min(3, len(keys))) as pool:
                futs = {pool.submit(reverify_one, q, raw_by_id[q["id"]], src_dir, img_dir, keys, i): q for i, q in todo}
                for fut in as_completed(futs):
                    q = futs[fut]
                    res = fut.result()
                    with lock:
                        rev_cache[q["id"]] = res
                        done += 1
                        progress(done, len(bad_ids), f"Re-verified {q['id']}")
                        if done % 10 == 0 or done == len(bad_ids):
                            rev_cache_path.write_text(json.dumps(rev_cache, indent=2, ensure_ascii=False), encoding="utf-8")
            print(file=sys.stderr)
        rev_cache_path.write_text(json.dumps(rev_cache, indent=2, ensure_ascii=False), encoding="utf-8")

    for q in rows:
        if q["id"] in rev_cache:
            res = rev_cache[q["id"]]
            q["text"] = fix_literal_newlines(res["text"])
            q["options"] = {k: fix_literal_newlines(v) for k, v in res["options"].items()}
            if res.get("image"):
                q["image"] = res["image"]

    # 4. Topic tagging (cached)
    topic_cache_path = Path("raw/.topic_cache.json")
    topic_cache: dict[str, str] = json.loads(topic_cache_path.read_text(encoding="utf-8")) if topic_cache_path.exists() else {}
    if not args.skip_topics:
        todo_t = [(i, q) for i, q in enumerate(rows) if q["hash"] not in topic_cache]
        done, lock = len(rows) - len(todo_t), threading.Lock()
        if todo_t:
            with ThreadPoolExecutor(max_workers=len(keys)) as pool:
                futs = {pool.submit(classify_topic, q, keys, i): q for i, q in todo_t}
                for fut in as_completed(futs):
                    q = futs[fut]
                    topic = fut.result()
                    with lock:
                        topic_cache[q["hash"]] = topic
                        done += 1
                        progress(done, len(rows), f"Topic {q['id']} -> {topic}")
                        if done % 25 == 0 or done == len(rows):
                            topic_cache_path.write_text(json.dumps(topic_cache, indent=2), encoding="utf-8")
            print(file=sys.stderr)
        topic_cache_path.write_text(json.dumps(topic_cache, indent=2), encoding="utf-8")

    TOPIC_CANON = {
        "context-free grammars": "Context-Free Languages",
        "context free grammars": "Context-Free Languages",
        "context-free languages": "Context-Free Languages",
        "cache organization": "Cache Memory",
        "cpu caches": "Cache Memory",
        "cache memory": "Cache Memory",
        "multiplexer": "Multiplexers",
        "multiplexers": "Multiplexers",
    }

    # 5. Add topic + search_text, recompute content hash, sort, check for duplicates
    for q in rows:
        raw_topic = topic_cache.get(q["hash"], q.get("subject", ""))
        q["topic"] = raw_topic if raw_topic in CANONICAL_TOPICS else TOPIC_CANON.get(raw_topic.lower(), q.get("subject", "General Aptitude"))
        q["hash"] = eg.content_hash(q["text"], q.get("options", {}))
        q["search_text"] = make_search_text(q["text"], q.get("options", {}), q.get("diagram"))

    rows.sort(key=lambda q: (q["year"], q["set"], 0 if q["section"] == "GA" else 1, q["number"]))

    hashes = [q["hash"] for q in rows]
    if len(set(hashes)) != len(hashes):
        raise RuntimeError(f"Build failed: {len(hashes) - len(set(hashes))} hash collisions")

    # Build gate: fail if any duplicate (year, set, normalized text) remains
    seen_paper_text: dict[tuple[int, int, str], str] = {}
    dup_errors = []
    for q in rows:
        norm = simplify_words(q["text"])[:120]
        k = (q["year"], q["set"], norm)
        if k in seen_paper_text:
            dup_errors.append((q["year"], q["set"], seen_paper_text[k], q["id"]))
        seen_paper_text[k] = q["id"]
    if dup_errors:
        raise RuntimeError(f"Build failed: {len(dup_errors)} duplicate questions remain: {dup_errors[:10]}")

    Path("gate_cse.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    with open("gate_cse.jsonl", "w", encoding="utf-8") as f:
        for q in rows:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    # Sync to web/public/
    import shutil
    Path("web/public").mkdir(parents=True, exist_ok=True)
    shutil.copy2("gate_cse.json", "web/public/gate_cse.json")
    if img_dir.exists():
        shutil.copytree(img_dir, Path("web/public/images"), dirs_exist_ok=True)

    print(f"Cleaned & synced {len(rows)} questions -> gate_cse.json & web/public/", file=sys.stderr)


if __name__ == "__main__":
    main()
