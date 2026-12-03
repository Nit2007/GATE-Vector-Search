#!/usr/bin/env python3
"""GATE CSE PYQ pipeline: official PDFs -> structured JSONL.

  pip install requests beautifulsoup4 pymupdf

  # 1. discover + download CS question papers (PDFs, or CS members of bulk ZIPs)
  python gate_pyq.py fetch --index <official GATE "Download" page URL> [--index <more>] --out raw/

  # 2. parse every PDF in a folder into one question per JSONL line
  python gate_pyq.py parse --src raw/ --out gate_cse.jsonl

Official GATE sites change hosts every year (IISc / IITs rotate), so index pages are
passed in rather than hardcoded. Already have the bulk ZIP/PDFs? Skip `fetch`, drop
them into raw/ and run `parse`.

pip install requests beautifulsoup4 pymupdf
python gate_pyq.py fetch --index <official GATE download page> --out raw/
python gate_pyq.py parse --src raw/ --out gate_cse.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path
from urllib.parse import unquote, urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# --- filters -----------------------------------------------------------------
CS_RE = re.compile(r"(?i)(?<![a-z])cs(?:e|\d)?(?![a-z])|computer[\s_-]*science")
SKIP_RE = re.compile(r"(?i)key|answer|solution|sample")
YEAR_RE = re.compile(r"(?<!\d)(20[0-2]\d)(?!\d)")
SHORT_YEAR_RE = re.compile(r"(?i)cs\d?(\d{2})s\d")
SET_RE = re.compile(r"(?i)(?:set[\s_-]*(\d)|^cs([12])(?=\b|\d{2}s\d|\d{4}))")
ORG_YEARS = {
    "iit guwahati": 2026,
    "iit roorkee": 2025,
    "iisc": 2024,
    "iit kanpur": 2023,
    "iit kharagpur": 2022,
}

# --- question structure ------------------------------------------------------
HEADER = re.compile(r"^\s*Q\.?\s*\d+\s*[–—-]\s*Q\.?\s*\d+.*?\bcarry\s+(one|two|1|2)\s+marks?", re.I)
QSTART = re.compile(r"^\s*Q(?:[.:]|\.?No\.?)\s*(\d{1,2})\b[\s.:–-]*", re.M)
OPTION = re.compile(r"^\s*\(([A-D])\)\s*", re.M)
SESSION_RE = re.compile(r"^\s*SESSION\s*-\s*(\d+)\s*$", re.M | re.I)
NOISE = re.compile(
    r"^\s*(?:"
    r"Organizing Institute:.*"
    r"|Organising Institute.*"
    r"|Computer Science\s+(?:&|and)\s+Information Technology(?:\s+Set\s*\d)?\s*\(CS\d?\)"
    r"|GATE\s+20\d{2}\s+(?:General Aptitude|Computer Science).*"
    r"|CS,\s*Set-\d+\s*-\s*Copyright.*"
    r"|END OF (?:THE )?(?:QUESTION )?PAPER"
    r"|(?:CS\d?\s*)?(?:\d+\s*/\s*\d+|Page\s+\d+\s+of\s+\d+)"
    r")\s*$",
    re.M | re.I,
)


# --- fetch -------------------------------------------------------------------
def make_session() -> requests.Session:
    s = requests.Session()
    retry = Retry(total=4, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))
    s.mount("https://", HTTPAdapter(max_retries=retry))
    s.mount("http://", HTTPAdapter(max_retries=retry))
    s.headers["User-Agent"] = "Mozilla/5.0 (personal research; gate-pyq-fetcher)"
    return s


def discover(s: requests.Session, index_urls: list[str]) -> list[str]:
    """CS PDFs, plus any ZIP bundles (filtered to CS members at download time)."""
    urls: dict[str, None] = {}
    for page in index_urls:
        soup = BeautifulSoup(s.get(page, timeout=30).text, "html.parser")
        for a in soup.find_all("a", href=True):
            url = urljoin(page, a["href"])
            path = unquote(urlparse(url).path)
            low = path.lower()
            label = f"{a.get_text(' ', strip=True)} {path}"
            if low.endswith(".zip") or (
                low.endswith(".pdf") and CS_RE.search(label) and not SKIP_RE.search(label)
            ):
                urls[url] = None
    return list(urls)


def download(s: requests.Session, url: str, out: Path) -> None:
    name = Path(unquote(urlparse(url).path)).name
    dest = out / name
    if dest.exists():
        return
    with s.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with dest.open("wb") as f:
            for chunk in r.iter_content(1 << 16):
                f.write(chunk)
    if dest.suffix.lower() == ".zip":
        with zipfile.ZipFile(dest) as z:
            for m in z.namelist():
                if m.lower().endswith(".pdf") and CS_RE.search(m) and not SKIP_RE.search(m):
                    flat = m.replace("/", "_")  # keep year folders in the name
                    (out / flat).write_bytes(z.read(m))


def cmd_fetch(args: argparse.Namespace) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    s = make_session()
    urls = discover(s, args.index)
    print(f"found {len(urls)} candidate file(s)", file=sys.stderr)
    for i, url in enumerate(urls, 1):
        print(f"[{i}/{len(urls)}] {url}", file=sys.stderr)
        try:
            download(s, url, out)
        except (requests.RequestException, zipfile.BadZipFile) as e:
            print(f"  skipped: {e}", file=sys.stderr)
        time.sleep(args.delay)


# --- parse -------------------------------------------------------------------
_OCR = None


def _get_ocr():
    global _OCR
    if _OCR is None:
        from rapidocr_onnxruntime import RapidOCR

        _OCR = RapidOCR()
    return _OCR


def progress_bar(done: int, total: int, label: str, width: int = 24) -> None:
    frac = done / total if total else 1.0
    filled = int(width * frac)
    bar = "#" * filled + "-" * (width - filled)
    print(f"\r[{bar}] {int(frac * 100):3d}% | {label:<55}", file=sys.stderr, end="", flush=True)


def extract_text(pdf: Path, force_ocr: bool = False, total_qs: int = 0) -> str:
    import pymupdf

    if force_ocr:
        cache = pdf.parent / ".ocr_cache" / f"{pdf.stem}.txt"
        if cache.exists():
            return cache.read_text(encoding="utf-8")
        ocr = _get_ocr()
        pages = []
        with pymupdf.open(pdf) as doc:
            for i, page in enumerate(doc):
                progress_bar(i + 1, len(doc), f"{pdf.name} | OCR page {i + 1}/{len(doc)} | {total_qs} Qs")
                txt = page.get_text().strip()
                if SESSION_RE.match(txt):
                    pages.append(txt)
                    continue
                res, _ = ocr(page.get_pixmap(dpi=150).tobytes("png"))
                pages.append("\n".join(r[1] for r in (res or [])))
        print(file=sys.stderr)
        out = "\n".join(pages)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(out, encoding="utf-8")
        return out

    with pymupdf.open(pdf) as doc:
        return "\n".join(page.get_text() for page in doc)


def split_sessions(text: str, default_set: int) -> list[tuple[int, str]]:
    matches = list(SESSION_RE.finditer(text))
    if not matches:
        return [(default_set, text)]
    sections = []
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        sections.append((int(m.group(1)), text[m.end():end]))
    return sections


def infer_year(name: str, text: str) -> int | None:
    if ym := YEAR_RE.search(name):
        return int(ym.group(1))
    if sm := SHORT_YEAR_RE.search(name):
        return 2000 + int(sm.group(1))
    low = text[:3000].lower()
    for org, yr in ORG_YEARS.items():
        if org in low:
            return yr
    if ym := YEAR_RE.search(text[:3000]):
        return int(ym.group(1))
    return None


def clean(t: str) -> str:
    return " ".join(t.split())


def split_questions(text: str) -> list[dict]:
    text = NOISE.sub("", text)
    starts = list(QSTART.finditer(text))
    marks, out = None, []
    for i, m in enumerate(starts):
        end = starts[i + 1].start() if i + 1 < len(starts) else len(text)
        chunk = text[m.start():end]
        h = HEADER.match(chunk)
        if h:  # "Q.1 - Q.25 carry one mark each" sets marks for what follows
            marks = 1 if h.group(1).lower() in ("one", "1") else 2
            continue
        body = chunk[m.end() - m.start():]
        o = OPTION.search(body)
        options = []
        if o:
            options = [clean(t) for t in OPTION.split(body[o.start():])[2::2]]
        stem = clean(body[: o.start()] if o else body)
        if not stem:
            continue
        kind = "NAT" if not options else ("MSQ" if "one or more" in stem.lower() else "MCQ")
        out.append({"number": int(m.group(1)), "marks": marks, "type": kind,
                    "text": stem, "options": options})
    return out


def cmd_parse(args: argparse.Namespace) -> None:
    pdfs = sorted(Path(args.src).glob("*.pdf"))
    seen, total = set(), 0
    with open(args.out, "w", encoding="utf-8") as f:
        for idx, pdf in enumerate(pdfs, 1):
            progress_bar(idx - 1, len(pdfs), f"Reading {pdf.name} | {total} Qs")
            text = extract_text(pdf)
            sm = SET_RE.search(pdf.stem)
            default_set = int(sm.group(1) or sm.group(2)) if sm else 0
            if len(split_questions(text)) < 20:
                text = extract_text(pdf, force_ocr=True, total_qs=total)
            year = infer_year(pdf.name, text)
            for paper_set, sec in split_sessions(text, default_set):
                qs = split_questions(sec)
                nums = [q["number"] for q in qs]
                dupes = [n for n, c in Counter(nums).items() if c > 1]
                gaps = sorted(set(range(1, max(nums, default=0) + 1)) - set(nums))
                flag = f"  gaps={gaps} dupes={dupes}" if gaps or dupes else ""
                tag = f"{pdf.name} (set {paper_set})" if paper_set else pdf.name
                print(f"\r{tag}: {len(qs)} questions{flag}" + " " * 30, file=sys.stderr)
                paper_seen = set()
                for q in qs:
                    n = q["number"]
                    if n in paper_seen:  # 2019 resets from GA (1-10) to CS (1-55)
                        qid = f"{year}-s{paper_set}-cs-q{n}"
                    else:
                        paper_seen.add(n)
                        qid = f"{year}-s{paper_set}-q{n}"
                    if qid in seen:  # same paper present twice (zip + direct link)
                        continue
                    seen.add(qid)
                    f.write(json.dumps({"id": qid, "year": year, "set": paper_set,
                                        **q, "source": pdf.name}, ensure_ascii=False) + "\n")
                    total += 1
        progress_bar(len(pdfs), len(pdfs), f"Done | {total} Qs -> {args.out}")
        print(file=sys.stderr)
    print(f"wrote {total} questions -> {args.out}", file=sys.stderr)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch", help="discover and download CS papers")
    f.add_argument("--index", action="append", required=True, help="official download page URL (repeatable)")
    f.add_argument("--out", default="raw")
    f.add_argument("--delay", type=float, default=1.0, help="seconds between downloads")
    f.set_defaults(fn=cmd_fetch)

    q = sub.add_parser("parse", help="PDFs -> JSONL")
    q.add_argument("--src", default="raw")
    q.add_argument("--out", default="gate_cse.jsonl")
    q.set_defaults(fn=cmd_parse)

    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()