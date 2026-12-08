#!/usr/bin/env python3
"""Parse official GATE CS answer key PDFs (2021-2026), normalize formats & answer_norm, and merge into gate_cse.json."""
from __future__ import annotations

import base64
import json
import re
from pathlib import Path

import pymupdf
import requests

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
    r"(?:^|\s)(\d{1,2})\s+\d+\s+(MCQ|MSQ|NAT)\s+(?:GA|CS(?:-[12])?)\s+(.+?)\s+(1|2)(?=\s+\d{1,2}\s+\d+\s+(?:MCQ|MSQ|NAT)|\s*$)",
    re.S,
)


def normalize_answer(qtype: str, raw: str) -> str:
    ans = " ".join(raw.split())
    if ans.upper() == "MTA":
        return "MTA"
    if qtype == "MCQ":
        return ans.upper()
    if qtype == "MSQ":
        alts = re.split(r"\s+\bor\b\s+", ans, flags=re.I)
        norm_alts = []
        for alt in alts:
            letters = sorted({c for c in re.findall(r"[A-D]", alt.upper())})
            if letters:
                norm_alts.append(";".join(letters))
        return " OR ".join(norm_alts) if norm_alts else ans.upper()
    ans = re.sub(r"\s+\bor\b\s+", " OR ", ans, flags=re.I)
    ans = re.sub(r"\s+to\s+", " to ", ans, flags=re.I)
    return ans


def to_answer_norm(qtype: str, ans: str | None) -> dict | None:
    if not ans:
        return None
    if ans.upper() == "MTA":
        return {"type": qtype, "answer": "MTA"}
    if qtype == "MCQ":
        return {"type": "MCQ", "answer": ans.strip().upper()}
    if qtype == "MSQ":
        alts = [sorted(re.findall(r"[A-D]", p.upper())) for p in re.split(r"\s+OR\s+", ans)]
        if len(alts) == 1:
            return {"type": "MSQ", "answer": alts[0]}
        return {"type": "MSQ", "answer": alts[0], "alternatives": alts}
    # NAT
    ranges = []
    for part in re.split(r"\s+OR\s+", ans):
        m = re.match(r"^(-?\d+(?:\.\d+)?)\s*to\s*(-?\d+(?:\.\d+)?)$", part.strip(), re.I)
        if m:
            ranges.append({"min": float(m.group(1)), "max": float(m.group(2))})
        else:
            try:
                v = float(part.strip())
                ranges.append({"min": v, "max": v})
            except ValueError:
                pass
    if len(ranges) == 1:
        return {"type": "NAT", **ranges[0]}
    return {"type": "NAT", "ranges": ranges} if ranges else None


def split_answer_fields(qtype: str, ans: str | None) -> dict:
    if not ans:
        return {"answer_type": None, "answer_options": None, "answer_range": None, "answer_notes": ""}
    if ans.upper() == "MTA":
        return {"answer_type": "MTA", "answer_options": None, "answer_range": None, "answer_notes": "MTA (Marks to All)"}
    if qtype == "MCQ":
        return {"answer_type": "MCQ", "answer_options": [ans.strip().upper()], "answer_range": None, "answer_notes": ""}
    if qtype == "MSQ":
        parts = [p.strip() for p in re.split(r"\s+OR\s+", ans)]
        first = sorted(re.findall(r"[A-D]", parts[0].upper()))
        notes = f"OR: {' OR '.join(parts[1:])}" if len(parts) > 1 else ""
        return {"answer_type": "MSQ", "answer_options": first, "answer_range": None, "answer_notes": notes}
    parts = [p.strip() for p in re.split(r"\s+OR\s+", ans)]
    m = re.match(r"^(-?\d+(?:\.\d+)?)\s*to\s*(-?\d+(?:\.\d+)?)$", parts[0], re.I)
    if m:
        rng = [float(m.group(1)), float(m.group(2))]
    else:
        try:
            v = float(parts[0])
            rng = [v, v]
        except ValueError:
            rng = None
    notes = f"OR: {' OR '.join(parts[1:])}" if len(parts) > 1 else ""
    return {"answer_type": "NAT", "answer_options": None, "answer_range": rng, "answer_notes": notes}


def parse_text_key(pdf_path: Path) -> dict[int, tuple[str, str]]:
    with pymupdf.open(pdf_path) as doc:
        text = "\n".join(p.get_text() for p in doc)
    text = re.sub(
        r"(?im)^.*(?:GATE\s*20\d{2}|Page\s+\d+\s+of\s+\d+|Q\.\s*No\.|Question\s*Type|Q\.\s*Type|Key/Range|Subject\s*Name|Answer Key|Computer Science\s*(?:&|and)\s*Information Technology).*$",
        "",
        text,
    )
    text = re.sub(
        r"(?im)^\s*(?:Q\.?\s*No\.?|Session|Question|Type|Section|Key/Range|Marks?|Subject|Name)\s*$",
        "",
        text,
    )
    out: dict[int, tuple[str, str]] = {}
    for m in ROW_RE.finditer(text):
        num = int(m.group(1))
        qtype = m.group(2).upper()
        ans = normalize_answer(qtype, m.group(3))
        out[num] = (qtype, ans)
    return out


def parse_2021_vision(pdf_path: Path) -> dict[tuple[int, str, int], tuple[str, str]]:
    cache = pdf_path.parent / "cs_2021_keys.json"
    if cache.exists():
        raw_list = json.loads(cache.read_text(encoding="utf-8"))
    else:
        keys_file = Path(".gemini_keys")
        if not keys_file.exists():
            return {}
        keys = [k.strip() for k in keys_file.read_text(encoding="utf-8").splitlines() if k.strip()]
        schema = {
            "type": "OBJECT",
            "properties": {
                "rows": {
                    "type": "ARRAY",
                    "items": {
                        "type": "OBJECT",
                        "properties": {
                            "number": {"type": "INTEGER"},
                            "type": {"type": "STRING", "enum": ["MCQ", "MSQ", "NAT"]},
                            "section": {"type": "STRING", "enum": ["GA", "CS"]},
                            "answer": {"type": "STRING"},
                        },
                        "required": ["number", "type", "section", "answer"],
                    },
                }
            },
            "required": ["rows"],
        }
        raw_list = []
        with pymupdf.open(pdf_path) as doc:
            for pi, page in enumerate(doc):
                pset = 1 if pi < 3 else 2
                b64 = base64.b64encode(page.get_pixmap(dpi=160).tobytes("jpeg", jpg_quality=88)).decode("ascii")
                payload = {
                    "contents": [{
                        "parts": [
                            {"inlineData": {"mimeType": "image/jpeg", "data": b64}},
                            {"text": "Extract every row from this GATE 2021 CS Answer Key table (number, type MCQ/MSQ/NAT, section GA/CS, answer Key/Range)."},
                        ]
                    }],
                    "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json", "responseSchema": schema},
                }
                r = requests.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent?key={keys[pi % len(keys)]}",
                    json=payload,
                    timeout=45,
                )
                if r.status_code == 200:
                    rows = json.loads(r.json()["candidates"][0]["content"]["parts"][0]["text"])["rows"]
                    for row in rows:
                        raw_list.append({"set": pset, **row})
        cache.write_text(json.dumps(raw_list, indent=2), encoding="utf-8")

    out: dict[tuple[int, str, int], tuple[str, str]] = {}
    for row in raw_list:
        ans = normalize_answer(row["type"], row["answer"])
        out[(row["set"], row["section"], row["number"])] = (row["type"], ans)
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
        k21 = parse_2021_vision(p21)
        print(f"2021 Vision keys: {len(k21)} (s1={sum(1 for k in k21 if k[0]==1)}, s2={sum(1 for k in k21 if k[0]==2)})")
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
            q["answer_norm"] = to_answer_norm(qtype, ans)
            q.update(split_answer_fields(qtype, ans))
            matched += 1
        else:
            q["answer"] = None
            q["answer_norm"] = None
            q.update(split_answer_fields("", None))

    bad = [
        (q["id"], q["answer"])
        for q in rows
        if q["answer"] and (re.search(r"\bto\s*$", q["answer"], re.I) or len(q["answer"]) > 30)
    ]
    print(f"Matched official answers: {matched}/{len(rows)} | Malformed: {len(bad)} {bad}")

    Path("gate_cse.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    with open("gate_cse.jsonl", "w", encoding="utf-8") as f:
        for q in rows:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    import shutil
    if Path("web/public").exists():
        shutil.copy2("gate_cse.json", "web/public/gate_cse.json")


if __name__ == "__main__":
    main()
