#!/usr/bin/env python3
"""Parse official GATE CS answer key PDFs (2021-2026) and merge 'answer' into gate_cse.json."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pymupdf

KEY_FILES = [
    (2026, 1, "Keys_CS1_Keys.pdf"),
    (2026, 2, "Keys_CS2_Keys.pdf"),
    (2025, 1, "2025_Key_CS1_Keys.pdf"),
    (2025, 2, "2025_Key_CS2_Keys.pdf"),
    (2024, 1, "2024_CS1FinalAnswerKey.pdf"),
    (2024, 2, "2024_CS2FinalAnswerKey.pdf"),
    (2023, 0, "Answer_keys2023_CS_ANS_GATE2023.pdf"),
    (2022, 0, "Answer_keys2022_cs_2022.pdf"),
]

ROW_RE = re.compile(
    r"(?:^|\n)\s*(\d{1,2})\s+\d+\s+(MCQ|MSQ|NAT)\s+(?:GA|CS(?:-[12])?)\s+([^\n]+?)\s+(1|2)\s*(?=\n|$)"
)


def parse_text_key(pdf_path: Path) -> dict[int, tuple[str, str]]:
    with pymupdf.open(pdf_path) as doc:
        text = "\n".join(p.get_text() for p in doc)
    # Normalize multi-line table cells into single lines where needed
    out: dict[int, tuple[str, str]] = {}
    for m in ROW_RE.finditer(text):
        num = int(m.group(1))
        qtype = m.group(2).upper()
        ans = " ".join(m.group(3).split())
        out[num] = (qtype, ans)
    return out


def parse_2021_ocr(pdf_path: Path) -> dict[tuple[int, str, int], tuple[str, str]]:
    from rapidocr_onnxruntime import RapidOCR

    cache = pdf_path.parent / "cs_2021_keys.ocr.txt"
    if cache.exists():
        pages = cache.read_text(encoding="utf-8").split("\n===PAGE===\n")
    else:
        ocr = RapidOCR()
        pages = []
        with pymupdf.open(pdf_path) as doc:
            for p in doc:
                res, _ = ocr(p.get_pixmap(dpi=160).tobytes("png"))
                pages.append("\n".join(r[1] for r in (res or [])))
        cache.write_text("\n===PAGE===\n".join(pages), encoding="utf-8")

    # Pages 0-2 are Set 1 (65 Qs), pages 3-5 are Set 2 (65 Qs)
    out: dict[tuple[int, str, int], tuple[str, str]] = {}
    row_21 = re.compile(r"\b(\d{1,2})\s+(MCQ|MSQ|NAT)\s+(GA|CS)\s+([A-Za-z0-9.;\-\s]+?)\s+(1|2)\b")
    for p_idx, page_txt in enumerate(pages):
        paper_set = 1 if p_idx < 3 else 2
        flat = " ".join(page_txt.split())
        for m in row_21.finditer(flat):
            num = int(m.group(1))
            qtype = m.group(2).upper()
            sec = m.group(3).upper()
            ans = m.group(4).strip()
            out[(paper_set, sec, num)] = (qtype, ans)
    return out


def main() -> None:
    keys_dir = Path("raw/keys")
    lookup: dict[tuple[int, int, str, int], tuple[str, str]] = {}

    for year, pset, fname in KEY_FILES:
        parsed = parse_text_key(keys_dir / fname)
        print(f"{year} s{pset} ({fname}): {len(parsed)} keys")
        for num, val in parsed.items():
            sec = "GA" if num <= 10 else "CS"
            lookup[(year, pset, sec, num)] = val

    p21 = keys_dir / "Answer_keys2021_cs_merged_2021.pdf"
    if p21.exists():
        k21 = parse_2021_ocr(p21)
        print(f"2021 OCR keys: {len(k21)}")
        for (pset, sec, num), val in k21.items():
            lookup[(2021, pset, sec, num)] = val

    rows = json.loads(Path("gate_cse.json").read_text(encoding="utf-8"))
    matched = 0
    for q in rows:
        k = (q["year"], q["set"], q["section"], q["number"])
        if k in lookup:
            qtype, ans = lookup[k]
            q["type"] = qtype
            q["answer"] = ans
            matched += 1
        else:
            q["answer"] = None

    print(f"Matched official answers: {matched}/{len(rows)}")
    Path("gate_cse.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    with open("gate_cse.jsonl", "w", encoding="utf-8") as f:
        for q in rows:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    out_dir = Path("json")
    if out_dir.exists():
        by_id = {q["id"]: q for q in rows}
        for p in sorted(out_dir.glob("*.json")):
            pq = json.loads(p.read_text(encoding="utf-8"))
            for q in pq:
                if q["id"] in by_id:
                    q["type"] = by_id[q["id"]]["type"]
                    q["answer"] = by_id[q["id"]]["answer"]
            p.write_text(json.dumps(pq, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
