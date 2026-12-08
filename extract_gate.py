#!/usr/bin/env python3
"""Per-PDF GATE CSE extractor -> structured JSON (json/*.json + gate_cse.json + gate_cse.jsonl)."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PdfProfile:
    year: int
    default_set: int
    use_ocr: bool
    dual_section_reset: bool  # 2019-2021 number GA 1..10 and CS 1..55 separately
    multi_session: bool = False


PROFILES: dict[str, PdfProfile] = {
    "CS1.pdf": PdfProfile(2026, 1, use_ocr=False, dual_section_reset=False),
    "CS2.pdf": PdfProfile(2026, 2, use_ocr=False, dual_section_reset=False),
    "CS12025.pdf": PdfProfile(2025, 1, use_ocr=False, dual_section_reset=False),
    "CS22025.pdf": PdfProfile(2025, 2, use_ocr=False, dual_section_reset=False),
    "CS124S5.pdf": PdfProfile(2024, 1, use_ocr=False, dual_section_reset=False),
    "CS224S6.pdf": PdfProfile(2024, 2, use_ocr=False, dual_section_reset=False),
    "cs_2023.pdf": PdfProfile(2023, 0, use_ocr=False, dual_section_reset=False),
    "cs_2022.pdf": PdfProfile(2022, 0, use_ocr=False, dual_section_reset=False),
    "cs_2021.pdf": PdfProfile(2021, 1, use_ocr=True, dual_section_reset=True, multi_session=True),
    "cs_2020.pdf": PdfProfile(2020, 0, use_ocr=True, dual_section_reset=True),
    "cs_2019.pdf": PdfProfile(2019, 0, use_ocr=True, dual_section_reset=True),
}

HEADER_RE = re.compile(
    r"^\s*Q\.?\s*\d+\s*[–—-]\s*Q\.?\s*\d+.*?\bcarry\s+(one|two|1|2)\s+marks?",
    re.I | re.M,
)
QSTART_RE = re.compile(
    r"^[ \t]*(?:Q(?:[.:]|\.?No\.?)\s*(\d{1,2})(?!\d)|Q(\d{1,2})[ \t]*$)[ \t.:]*",
    re.M,
)
OPTION_RE = re.compile(r"^\s*\(([A-D])\)\s*", re.M)
SESSION_RE = re.compile(r"^\s*SESSION\s*-\s*(\d+)\s*$", re.M | re.I)
NOISE_RE = re.compile(
    r"^\s*(?:"
    r"Organizing Institute:.*"
    r"|Organising Institute.*"
    r"|Computer Science\s+(?:&|and)\s+Information Technology(?:\s+Set\s*\d)?\s*\(CS\d?\)"
    r"|GATE\s*20\d{2}\s+(?:General Aptitude|Computer Science).*"
    r"|CS,\s*Set-\d+\s*-\s*Copyright.*"
    r"|END OF (?:THE )?(?:QUESTION )?PAPER"
    r"|(?:CS\d?\s*)?(?:\d+\s*/\s*\d+|Page\s+\d+\s+of\s+\d+)"
    r")\s*$",
    re.M | re.I,
)

_OCR = None


def _get_ocr():
    global _OCR
    if _OCR is None:
        from rapidocr_onnxruntime import RapidOCR

        _OCR = RapidOCR()
    return _OCR


def progress_bar(done: int, total: int, label: str, width: int = 28) -> None:
    frac = done / total if total else 1.0
    filled = int(width * frac)
    bar = "#" * filled + "-" * (width - filled)
    print(f"\r[{bar}] {int(frac * 100):3d}% | {label:<58}", file=sys.stderr, end="", flush=True)


def clean(t: str) -> str:
    return " ".join(t.split())


def content_hash(text: str, options: dict[str, str]) -> str:
    payload = text + "\x00" + "\x00".join(f"{k}:{v}" for k, v in sorted(options.items()))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def extract_pdf_text(pdf: Path, use_ocr: bool, total_qs: int) -> str:
    import pymupdf

    if not use_ocr:
        with pymupdf.open(pdf) as doc:
            use_sort = pdf.name == "cs_2023.pdf"
            return "\n".join(page.get_text(sort=use_sort) for page in doc)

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


def patch_pdf_quirks(name: str, text: str) -> str:
    """Apply targeted fixes for known OCR/source quirks in specific PDFs."""
    if name == "cs_2020.pdf" and not re.search(r"Q\.No\.\s*33\b", text):
        # OCR dropped the 'Q.No. 33' label before 'Consider the productions APQ'
        text = text.replace(
            "Consider the productions APQ",
            "Q.No. 33\nConsider the productions APQ",
            1,
        )
    return text


def infer_marks(number: int, section: str, dual_reset: bool) -> int:
    if dual_reset:
        if section == "GA":
            return 1 if number <= 5 else 2
        return 1 if number <= 25 else 2
    if number <= 5:
        return 1
    if number <= 10:
        return 2
    if number <= 35:
        return 1
    return 2


def parse_section_questions(
    text: str,
    year: int,
    paper_set: int,
    source: str,
    use_ocr: bool,
    dual_reset: bool,
) -> list[dict]:
    cleaned = NOISE_RE.sub("", text)
    # Collect header positions so we know the active mark value at any offset
    headers = [
        (m.start(), 1 if m.group(1).lower() in ("one", "1") else 2)
        for m in HEADER_RE.finditer(cleaned)
    ]
    starts = list(QSTART_RE.finditer(cleaned))
    out: list[dict] = []
    seen_nums: set[int] = set()
    in_cs_after_reset = False

    for i, m in enumerate(starts):
        # Skip matches that are actually part of a range header ("Q.1 - Q.5 carry...")
        head = cleaned[m.start() : m.start() + 140].lstrip()
        if HEADER_RE.match(head) or re.match(r"^Q\.?\s*\d+\s*[–—-]", head):
            continue

        num = int(m.group(1) or m.group(2))
        if dual_reset and not in_cs_after_reset and num == 1 and len(seen_nums) >= 8:
            in_cs_after_reset = True
        seen_nums.add(num)

        if dual_reset:
            section = "CS" if in_cs_after_reset else "GA"
        else:
            section = "GA" if num <= 10 else "CS"

        end = starts[i + 1].start() if i + 1 < len(starts) else len(cleaned)
        body = cleaned[m.end() : end]

        opt_match = OPTION_RE.search(body)
        options: dict[str, str] = {}
        if opt_match:
            parts = OPTION_RE.split(body[opt_match.start() :])[1:]
            for k, v in zip(parts[0::2], parts[1::2]):
                options[k] = clean(v)
        stem = clean(body[: opt_match.start()] if opt_match else body)
        if not stem:
            continue

        # Determine marks from nearest preceding header, else GATE's fixed scheme
        hdr_marks = [mk for pos, mk in headers if pos < m.start()]
        marks = hdr_marks[-1] if hdr_marks else infer_marks(num, section, dual_reset)

        kind = "NAT" if not options else ("MSQ" if "one or more" in stem.lower() else "MCQ")
        neg = 0.0 if kind != "MCQ" else (-0.33 if marks == 1 else -0.67)
        sec_tag = f"-{section.lower()}" if dual_reset else ""
        qid = f"{year}-s{paper_set}{sec_tag}-q{num}"

        out.append(
            {
                "hash": content_hash(stem, options),
                "id": qid,
                "year": year,
                "set": paper_set,
                "section": section,
                "number": num,
                "marks": marks,
                "negative_marks": neg,
                "type": kind,
                "text": stem,
                "options": options,
                "ocr_used": use_ocr,
                "source": source,
            }
        )
    return out


def split_sessions(text: str, profile: PdfProfile) -> list[tuple[int, str]]:
    if not profile.multi_session:
        return [(profile.default_set, text)]
    matches = list(SESSION_RE.finditer(text))
    if not matches:
        return [(profile.default_set, text)]
    return [
        (int(m.group(1)), text[m.end() : matches[i + 1].start() if i + 1 < len(matches) else len(text)])
        for i, m in enumerate(matches)
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default="raw", help="folder containing GATE PDFs")
    ap.add_argument("--out-dir", default="json", help="per-PDF JSON output folder")
    ap.add_argument("--out", default="gate_cse.json", help="combined JSON array file")
    ap.add_argument("--jsonl", default="gate_cse.jsonl", help="combined JSONL file")
    args = ap.parse_args()

    src = Path(args.src)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pdfs = sorted(src.glob("*.pdf"))
    all_questions: list[dict] = []
    seen_ids: set[str] = set()

    for idx, pdf in enumerate(pdfs, 1):
        profile = PROFILES.get(pdf.name)
        if profile is None:
            print(f"\n[skip] no profile for {pdf.name}", file=sys.stderr)
            continue

        mode = "OCR" if profile.use_ocr else "text"
        progress_bar(idx - 1, len(pdfs), f"{pdf.name} ({mode}) | {len(all_questions)} Qs")

        raw_text = extract_pdf_text(pdf, profile.use_ocr, len(all_questions))
        raw_text = patch_pdf_quirks(pdf.name, raw_text)

        paper_questions: list[dict] = []
        for paper_set, sec_text in split_sessions(raw_text, profile):
            qs = parse_section_questions(
                sec_text,
                year=profile.year,
                paper_set=paper_set,
                source=pdf.name,
                use_ocr=profile.use_ocr,
                dual_reset=profile.dual_section_reset,
            )
            paper_questions.extend(qs)

            # Report per-session coverage cleanly
            nums = [q["number"] for q in qs]
            dupes = [n for n, c in Counter(nums).items() if c > 1 and not profile.dual_section_reset]
            expected_max = 65 if not profile.dual_section_reset else 55
            gaps = sorted(set(range(1, expected_max + 1)) - set(nums))
            tag = f"{pdf.name} (set {paper_set})" if profile.multi_session or paper_set else pdf.name
            flag = f"  gaps={gaps}" if gaps else ""
            if dupes:
                flag += f"  dupes={dupes}"
            print(f"\r{tag}: {len(qs)} Qs{flag}" + " " * 35, file=sys.stderr)

        # Write per-PDF JSON file
        per_pdf_path = out_dir / f"{pdf.stem}.json"
        per_pdf_path.write_text(json.dumps(paper_questions, indent=2, ensure_ascii=False), encoding="utf-8")

        for q in paper_questions:
            if q["id"] not in seen_ids:
                seen_ids.add(q["id"])
                all_questions.append(q)

    progress_bar(len(pdfs), len(pdfs), f"Done | {len(all_questions)} Qs -> {args.out}")
    print(file=sys.stderr)

    hashes = [q["hash"] for q in all_questions]
    if len(set(hashes)) != len(hashes):
        raise ValueError(f"hash collision detected: {len(hashes) - len(set(hashes))} duplicates")

    Path(args.out).write_text(json.dumps(all_questions, indent=2, ensure_ascii=False), encoding="utf-8")
    with open(args.jsonl, "w", encoding="utf-8") as f:
        for q in all_questions:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    print(f"wrote {len(all_questions)} questions -> {args.out}, {args.jsonl}, and {out_dir}/", file=sys.stderr)


if __name__ == "__main__":
    main()
