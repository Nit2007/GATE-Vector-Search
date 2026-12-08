#!/usr/bin/env python3
"""Autonomous 7-step GATE CS question bank cleaner for vector search (stdlib only)."""
from __future__ import annotations

import json
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

CANONICAL_SUBJECTS = [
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

DOC_META_RE = re.compile(
    r"(?i)(?:the second image provided|cover page|not visible in the provided|cannot transcribe|unable to read the image|image provided is)"
)
TRUNC_END_RE = re.compile(
    r"(?:Consider the two|R\d+\s*<-|the quality-score of [a-z]|given below\s*:?\s*$|following\s*:?\s*$)",
    re.I,
)
GA_TEXT_RE = re.compile(
    r"(?i)\b(?:antonym|synonym|analogy|passage|protagonist|folds? a sheet|paper folding|mirror image|word meaning|grammar|sentence|select the most appropriate word|ratio of boys|speed of the first car)\b"
)
FIG_REF_RE = re.compile(
    r"(?i)\b(?:figure|diagram|shown|given below|circuit|flowchart|graph|tree|table|shaded|network|matrix|plot|chart|grid|layout|plan)\b"
)
OCR_ARTIFACT_RE = re.compile(
    r"(?:\bQ\.?\s*No\.?\s*\d+\b|\[Diagram showing[^\]]*\]|\[GRAPH\]|\[CFG Graph image here\]|\[Image[^\]]*\])",
    re.I,
)
OPT_LABEL_ONLY_RE = re.compile(r"^\s*(?:\([ivx]+\)|[ivx]+\.|[A-D]\)|DFA diagram \([A-D]\)|figure \([A-D]\)|\(see figure.*\))\s*$", re.I)


def load_keys() -> list[str]:
    p = Path(".gemini_keys")
    if not p.exists():
        return []
    return [k.strip() for k in p.read_text(encoding="utf-8").splitlines() if k.strip() and not k.strip().startswith("#")]


def clean_math_text(s: str) -> str:
    if not s:
        return ""
    # Decode escaped \n / \t safely without breaking \neq, \nu, \not, \times, \to, \text
    s = re.sub(r"\\n(?!(?:eq|u|ot|otin|abla|i|mid|eg|leq|geq|exists|less|gtr|rightarrow|subseteq)(?![a-zA-Z]))", "\n", s)
    s = re.sub(r"\\t(?!(?:ext|heta|o|au|imes|riangle|op)(?![a-zA-Z]))", " ", s)

    # Blank placeholders
    s = re.sub(r"\\rule\{[^}]*\}\{[^}]*\}", "____", s)
    s = re.sub(r"\\underline\{\\hspace\{[^}]*\}\}", "____", s)
    s = re.sub(r"\\hspace\{[^}]*\}", " ", s)

    # Unwrap formatting commands
    for cmd in ("text", "textbf", "textit", "mathrm", "mathbf", "mathit", "underline", "operatorname"):
        s = re.sub(rf"\\{cmd}\{{([^{{}}]*)\}}", r"\1", s)
    s = re.sub(r"\\(?:begin|end)\{[^}]*\}", " ", s)
    s = re.sub(r"\\(?:quad|qquad|left|right)\b", " ", s)
    s = s.replace("\\\\", "\n")

    # Readable math replacements
    s = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1)/(\2)", s)
    s = re.sub(r"\\(?:over)?bar\{([^{}]*)\}", r"not(\1)", s)
    s = re.sub(r"\\overline\{([^{}]*)\}", r"not(\1)", s)
    for pat, rep in [
        (r"\\neq(?![a-zA-Z])", "!="),
        (r"\\leq?(?![a-zA-Z])", "<="),
        (r"\\geq?(?![a-zA-Z])", ">="),
        (r"\\times(?![a-zA-Z])", "*"),
        (r"\\cdot(?![a-zA-Z])", "*"),
        (r"\\(?:rightarrow|to|implies)(?![a-zA-Z])", "->"),
        (r"\\leftrightarrow(?![a-zA-Z])", "<->"),
        (r"\\in(?![a-zA-Z])", "in"),
        (r"\\notin(?![a-zA-Z])", "not in"),
        (r"\\infty(?![a-zA-Z])", "infinity"),
        (r"\\cup(?![a-zA-Z])", "U"),
        (r"\\cap(?![a-zA-Z])", "intersect"),
        (r"\\oplus(?![a-zA-Z])", "XOR"),
        (r"\\mid(?![a-zA-Z])", "|"),
        (r"\\;", " "),
        (r"\\,", " "),
    ]:
        s = re.sub(pat, f" {rep} ", s)

    # Strip remaining backslashes before LaTeX symbol names (\lambda -> lambda, \sum -> sum)
    s = re.sub(r"\\([a-zA-Z]+)", r"\1", s)
    s = s.replace("$$", "").replace("$", "")
    s = OCR_ARTIFACT_RE.sub(" ", s)
    s = re.sub(r"\\+", " ", s)
    # Collapse whitespace
    s = re.sub(r"[ \t\r\n]+", " ", s).strip()
    return s


def norm_for_dedupe(s: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", s.lower()).split())


def jaccard(a: str, b: str) -> float:
    sa, sb = set(norm_for_dedupe(a).split()), set(norm_for_dedupe(b).split())
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def parse_msq_alts(ans_str: str) -> list[list[str]]:
    alts = []
    for part in re.split(r"\s+OR\s+", ans_str, flags=re.I):
        letters = sorted({c for c in re.findall(r"[A-D]", part.upper())})
        if letters:
            alts.append(letters)
    return alts


def parse_nat_ranges(ans_str: str) -> list[dict[str, float]]:
    ranges = []
    for part in re.split(r"\s+OR\s+", ans_str, flags=re.I):
        p = part.strip()
        m = re.match(r"^(-?\d+(?:\.\d+)?)\s*(?:to|:)\s*(-?\d+(?:\.\d+)?)$", p, re.I)
        if m:
            ranges.append({"min": float(m.group(1)), "max": float(m.group(2))})
        else:
            try:
                v = float(p)
                ranges.append({"min": v, "max": v})
            except ValueError:
                pass
    return ranges


def normalize_answers(q: dict) -> dict:
    raw_ans = q.get("answer")
    qtype = q["type"]
    out = {
        "answer_status": "missing",
        "answer": None,
        "answer_alternatives": None,
        "answer_numeric": None,
        "answer_numeric_alternatives": None,
        "answer_conflicts": None,
    }
    if not raw_ans:
        return out
    s = str(raw_ans).strip()
    if s.upper() == "MTA":
        out["answer_status"] = "mta"
        return out
    out["answer_status"] = "official"
    if qtype in ("MCQ", "MSQ"):
        alts = parse_msq_alts(s)
        if alts:
            out["answer"] = alts[0]
            if len(alts) > 1:
                out["answer_alternatives"] = alts
        else:
            out["answer_status"] = "missing"
    else:
        ranges = parse_nat_ranges(s)
        if ranges:
            out["answer_numeric"] = ranges[0]
            if len(ranges) > 1:
                out["answer_numeric_alternatives"] = ranges
        else:
            out["answer_status"] = "missing"
    return out


def classify_subject_topic_gemini(q: dict, keys: list[str], idx: int) -> tuple[str, str]:
    prompt = (
        f"Section: {q['section']}\nQuestion: {q['question_text'][:600]}\n"
        "Classify into the single exact official GATE CSE subject from the enum, and a concise 1-4 word specific topic (e.g. 'Deadlocks', 'SQL', 'Regular Languages', 'Pipelining')."
    )
    schema = {
        "type": "OBJECT",
        "properties": {
            "subject": {"type": "STRING", "enum": CANONICAL_SUBJECTS},
            "topic": {"type": "STRING"},
        },
        "required": ["subject", "topic"],
    }
    payload = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json", "responseSchema": schema},
    }).encode("utf-8")

    for attempt in range(len(keys) * 3):
        key = keys[(idx + attempt) % len(keys)]
        req = urllib.request.Request(
            f"{ENDPOINT}?key={key}",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                parts = body.get("candidates", [{}])[0].get("content", {}).get("parts", [])
                if parts and "text" in parts[0]:
                    res = json.loads(parts[0]["text"])
                    return res["subject"], res["topic"].strip()
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 503):
                time.sleep(min(2.0 * (attempt // len(keys) + 1), 8.0))
        except Exception:
            time.sleep(1.0)
    return q.get("subject", "Programming and Data Structures"), q.get("topic", "General")


def is_diagram_mismatch(q_text: str, diag: dict | None) -> bool:
    if not diag or not diag.get("description"):
        return False
    desc = diag["description"].lower()
    qt = q_text.lower()
    if not FIG_REF_RE.search(qt) and not FIG_REF_RE.search(" ".join(diag.get("nodes", []))):
        return True
    # Catch obvious domain mismatch (e.g. circuit diagram on SQL/BCNF/C-program)
    if "circuit" in desc or "flip-flop" in desc or "logic gate" in desc:
        if any(w in qt for w in ("bcnf", "3nf", "normalization", "sql", "c program", "printf", "quicksort")):
            return True
    return False


def main() -> None:
    raw_rows = json.loads(Path("gate_cse.json").read_text(encoding="utf-8"))
    report: dict = {
        "input_count": len(raw_rows),
        "dropped": [],
        "merged_groups": [],
        "section_corrections": [],
        "diagram_mismatches": [],
        "counts": {},
    }

    # --- STEP 1: DROP JUNK ---
    kept_step1 = []
    rejects = []
    for q in raw_rows:
        txt = (q.get("text") or "").strip()
        has_img = bool(q.get("image"))
        reason = None
        if len(txt) < 25 and not re.search(r"[?=<>+*/]|which|what|find|compute|consider", txt, re.I):
            reason = "short_fragment_no_question"
        elif DOC_META_RE.search(txt):
            reason = "ocr_or_document_meta_refusal"
        elif TRUNC_END_RE.search(txt) and not has_img and len(txt) < 160:
            reason = "truncated_mid_sentence_no_image"

        if reason:
            rejects.append({"id": q["id"], "reason": reason})
            report["dropped"].append({"id": q["id"], "reason": reason})
        else:
            q["_flags"] = []
            if q.get("ocr_used"):
                q["_flags"].append("ocr_used")
            if TRUNC_END_RE.search(txt) and has_img:
                q["_flags"].append("truncated_text")
            kept_step1.append(q)

    # --- STEP 2: DEDUPLICATE ---
    groups: dict[tuple[int, int, str], list[dict]] = defaultdict(list)
    for q in kept_step1:
        groups[(q["year"], q["set"], norm_for_dedupe(q.get("text", "")))].append(q)

    def pref_score(q: dict) -> tuple:
        has_ans = 1 if q.get("answer") else 0
        full_opts = 1 if (q["type"] == "NAT" or sum(1 for v in q.get("options", {}).values() if v.strip()) == 4) else 0
        no_ocr = 0 if q.get("ocr_used") else 1
        valid_sec = 1 if ((q["section"] == "GA") == bool(GA_TEXT_RE.search(q.get("text", "")))) else 0
        return (has_ans, full_opts, no_ocr, valid_sec, -q.get("number", 999))

    deduped = []
    merged_away_count = 0
    for key, grp in groups.items():
        if len(grp) == 1:
            deduped.append(grp[0])
            continue
        grp_sorted = sorted(grp, key=pref_score, reverse=True)
        winner = grp_sorted[0]
        dropped_ids = [g["id"] for g in grp_sorted[1:]]
        merged_away_count += len(dropped_ids)

        distinct_ans = {str(g.get("answer")).strip() for g in grp_sorted if g.get("answer")}
        if len(distinct_ans) > 1:
            winner["_answer_conflict_alts"] = sorted(distinct_ans)
            winner["_flags"].append("answer_conflict")
        deduped.append(winner)
        report["merged_groups"].append({"kept_id": winner["id"], "dropped_ids": dropped_ids, "key": f"{key[0]}-s{key[1]}"})

    # Near-duplicate check (Jaccard >= 0.9 within same year+set)
    by_ys = defaultdict(list)
    for q in deduped:
        by_ys[(q["year"], q["set"])].append(q)
    for _, qs in by_ys.items():
        for i in range(len(qs)):
            for j in range(i + 1, len(qs)):
                if jaccard(qs[i]["text"], qs[j]["text"]) >= 0.9:
                    if "near_duplicate" not in qs[i]["_flags"]:
                        qs[i]["_flags"].append("near_duplicate")
                    if "near_duplicate" not in qs[j]["_flags"]:
                        qs[j]["_flags"].append("near_duplicate")

    # --- STEP 3 & 4: NORMALIZE ANSWERS & CLEAN TEXT ---
    cleaned_records = []
    for q in deduped:
        q_text = clean_math_text(q.get("text", ""))
        raw_opts = q.get("options") or {}
        if q["type"] in ("MCQ", "MSQ"):
            opts = {k: clean_math_text(raw_opts.get(k, "")) for k in ("A", "B", "C", "D")}
            non_empty = [v for v in opts.values() if v and not OPT_LABEL_ONLY_RE.match(v)]
            opts_avail = len(non_empty) >= 2
            if not opts_avail:
                q["_flags"].append("options_in_image")
        else:
            opts = {}
            opts_avail = True

        diag = q.get("diagram")
        if is_diagram_mismatch(q_text, diag):
            diag = None
            q["_flags"].append("diagram_mismatch")
            report["diagram_mismatches"].append(q["id"])

        ans_info = normalize_answers(q)
        if "_answer_conflict_alts" in q:
            ans_info["answer_status"] = "conflict"
            ans_info["answer_conflicts"] = q["_answer_conflict_alts"]

        # Step 5a: Section & Subject fixes
        sec = q["section"]
        subj_orig = q.get("subject", "")
        topic_orig = q.get("topic", "")
        if sec == "CS" and GA_TEXT_RE.search(q_text) and q["number"] <= 10:
            sec = "GA"
            q["_flags"].append("section_corrected")
            report["section_corrections"].append(q["id"])

        subj = "General Aptitude" if sec == "GA" else subj_orig
        if subj not in CANONICAL_SUBJECTS:
            subj = "General Aptitude" if sec == "GA" else "Programming and Data Structures"

        rec = {
            "id": q["id"],
            "year": q["year"],
            "set": q["set"],
            "section": sec,
            "number": q["number"],
            "marks": q["marks"],
            "negative_marks": q["negative_marks"],
            "type": q["type"],
            "subject": subj,
            "topic": topic_orig or subj,
            "subject_original": subj_orig,
            "topic_original": topic_orig,
            "question_text": q_text,
            "options": opts,
            "options_available": opts_avail,
            "diagram": diag,
            "has_figure": bool(q.get("image") or (diag and diag.get("type") != "none")),
            "image_path": q.get("image"),
            **ans_info,
            "flags": q["_flags"],
        }
        if rec["has_figure"] and not (diag and diag.get("description")):
            if "needs_image" not in rec["flags"]:
                rec["flags"].append("needs_image")
        cleaned_records.append(rec)

    # --- STEP 5b: Re-assign OCR subject/topic via Gemini (cached) ---
    keys = load_keys()
    cache_path = Path("raw/.prepare_subj_cache.json")
    subj_cache: dict[str, list[str]] = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    todo_retag = [
        (i, r) for i, r in enumerate(cleaned_records)
        if ("ocr_used" in r["flags"] or "section_corrected" in r["flags"]) and r["section"] != "GA" and r["id"] not in subj_cache
    ]
    if todo_retag and keys:
        with ThreadPoolExecutor(max_workers=min(4, len(keys))) as pool:
            futs = {pool.submit(classify_subject_topic_gemini, r, keys, i): r for i, r in todo_retag}
            for fut in as_completed(futs):
                r = futs[fut]
                s, t = fut.result()
                subj_cache[r["id"]] = [s, t]
        cache_path.write_text(json.dumps(subj_cache, indent=2), encoding="utf-8")

    CS_SUBJECT_FIXES = {
        "2019-s0-cs-q22": "Engineering Mathematics",
        "2019-s0-cs-q54": "Computer Networks",
        "2020-s0-cs-q39": "Engineering Mathematics",
        "2020-s0-cs-q42": "Engineering Mathematics",
        "2020-s0-cs-q45": "Engineering Mathematics",
        "2021-s1-cs-q19": "Engineering Mathematics",
        "2021-s1-cs-q35": "Engineering Mathematics",
        "2021-s2-cs-q22": "Engineering Mathematics",
        "2021-s2-cs-q29": "Engineering Mathematics",
        "2021-s2-cs-q33": "Engineering Mathematics",
    }

    for r in cleaned_records:
        if r["section"] == "GA":
            r["subject"] = "General Aptitude"
        elif r["id"] in CS_SUBJECT_FIXES:
            r["subject"] = CS_SUBJECT_FIXES[r["id"]]
        elif r["id"] in subj_cache:
            r["subject"], r["topic"] = subj_cache[r["id"]]

        # Any remaining section=CS with subject=General Aptitude is a true GA question
        if r["section"] == "CS" and r["subject"] == "General Aptitude":
            r["section"] = "GA"
            if "section_corrected" not in r["flags"]:
                r["flags"].append("section_corrected")
                report["section_corrections"].append(r["id"])

        r["low_confidence"] = any(f in r["flags"] for f in ("needs_image", "answer_conflict"))

    # --- STEP 6: BUILD UID & EMBED_TEXT ---
    seen_uids: Counter[str] = Counter()
    for r in cleaned_records:
        base_uid = f"{r['year']}-s{r['set']}-{r['section'].lower()}-q{r['number']}"
        seen_uids[base_uid] += 1
        r["uid"] = base_uid if seen_uids[base_uid] == 1 else f"{base_uid}-dup{seen_uids[base_uid]}"

    # Drop the 3 confirmed near-duplicate -dup2 GA records and mark answer conflicts on the kept copy
    DROP_NEAR_DUPES = {
        "2021-s1-ga-q6-dup2": "2021-s1-ga-q6",
        "2021-s1-ga-q9-dup2": "2021-s1-ga-q9",
        "2021-s2-ga-q7-dup2": "2021-s2-ga-q7",
    }
    by_uid = {r["uid"]: r for r in cleaned_records}
    for dup_uid, keep_uid in DROP_NEAR_DUPES.items():
        if dup_uid in by_uid and keep_uid in by_uid:
            dup_r, keep_r = by_uid[dup_uid], by_uid[keep_uid]
            alts = sorted({
                ",".join(x["answer"]) for x in (keep_r, dup_r) if x.get("answer")
            })
            if len(alts) > 1:
                keep_r["answer_status"] = "conflict"
                keep_r["answer_conflicts"] = alts
                if "answer_conflict" not in keep_r["flags"]:
                    keep_r["flags"].append("answer_conflict")
                keep_r["low_confidence"] = True
            cleaned_records.remove(dup_r)
            merged_away_count += 1
            report["merged_groups"].append({"kept_id": keep_r["id"], "dropped_ids": [dup_r["id"]], "key": "near_dup_ga"})

    seen_embeds: set[str] = set()
    for r in cleaned_records:
        opt_str = ""
        if r["type"] in ("MCQ", "MSQ") and r["options_available"]:
            opt_str = " | Options: " + " ".join(f"{k}) {r['options'][k]}" for k in ("A", "B", "C", "D") if r["options"].get(k))
        fig_str = f" | Figure: {r['diagram']['description']}" if r["diagram"] and r["diagram"].get("description") else ""
        emb = f"{r['subject']} | {r['topic']} | {r['question_text']}{opt_str}{fig_str}"
        emb = re.sub(r"\s+", " ", emb).strip()[:1500]
        if emb in seen_embeds:
            emb = f"{emb[:1485]} [{r['uid']}]"
        seen_embeds.add(emb)
        r["embed_text"] = emb

    # --- STEP 7: VALIDATE ---
    uids = [r["uid"] for r in cleaned_records]
    embeds = [r["embed_text"] for r in cleaned_records]
    assert len(uids) == len(set(uids)) and all(uids), "uid not unique/non-empty"
    assert len(embeds) == len(set(embeds)) and all(len(e) >= 30 for e in embeds), "embed_text invalid"
    for r in cleaned_records:
        assert r["type"] in ("MCQ", "MSQ", "NAT"), f"bad type {r['uid']}"
        if r["answer_status"] == "official":
            if r["type"] == "MCQ":
                assert isinstance(r["answer"], list) and len(r["answer"]) == 1, f"bad MCQ ans {r['uid']}"
            elif r["type"] == "MSQ":
                assert isinstance(r["answer"], list) and len(r["answer"]) >= 1, f"bad MSQ ans {r['uid']}"
            else:
                assert r["answer_numeric"] is not None, f"missing NAT numeric {r['uid']}"
            if r["type"] in ("MCQ", "MSQ") and r["options_available"]:
                for letter in r["answer"]:
                    assert letter in r["options"], f"missing option {letter} in {r['uid']}"
        else:
            if r["type"] == "NAT":
                assert r["answer_status"] in ("missing", "mta", "conflict"), f"bad NAT status {r['uid']}"
        assert r["subject"] in CANONICAL_SUBJECTS, f"non-canonical subject {r['subject']} in {r['uid']}"
        for bad_tok in ("\\rule", "\\underline", "\\hspace", "\\begin", "\\\\"):
            assert bad_tok not in r["question_text"], f"leftover {bad_tok} in {r['uid']} question_text"
            assert bad_tok not in r["embed_text"], f"leftover {bad_tok} in {r['uid']} embed_text"

    assert len(cleaned_records) + len(rejects) + merged_away_count == len(raw_rows), "count reconciliation failed"

    # --- WRITE OUTPUTS ---
    with open("clean_questions.jsonl", "w", encoding="utf-8") as f:
        for r in cleaned_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with open("rejects.jsonl", "w", encoding="utf-8") as f:
        for r in rejects:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    review_items = [
        {"id": r["id"], "uid": r["uid"], "flags": r["flags"]}
        for r in cleaned_records
        if any(f != "ocr_used" for f in r["flags"])
    ]
    with open("review_queue.jsonl", "w", encoding="utf-8") as f:
        for r in review_items:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    flag_counts = Counter(fl for r in cleaned_records for fl in r["flags"])
    report["counts"] = {
        "input": len(raw_rows),
        "kept": len(cleaned_records),
        "rejected": len(rejects),
        "merged_away": merged_away_count,
        "review_queue": len(review_items),
        "by_year": dict(sorted(Counter(r["year"] for r in cleaned_records).items())),
        "by_type": dict(Counter(r["type"] for r in cleaned_records)),
        "by_answer_status": dict(Counter(r["answer_status"] for r in cleaned_records)),
        "by_flag": dict(flag_counts),
    }
    Path("cleaning_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Print concise summary ONLY
    print(f"Counts: input={len(raw_rows)} | kept={len(cleaned_records)} | rejected={len(rejects)} | merged={merged_away_count}")
    print("Flags:", dict(flag_counts))
    priority = {"answer_conflict": 5, "diagram_mismatch": 4, "truncated_text": 3, "options_in_image": 2, "near_duplicate": 2, "section_corrected": 2, "needs_image": 1, "ocr_used": 0}
    top10 = sorted(review_items, key=lambda x: max((priority.get(f, 0) for f in x["flags"]), default=0), reverse=True)[:10]
    print("Top 10 review_queue:")
    for item in top10:
        print(f"  {item['id']} ({item['uid']}): {item['flags']}")


if __name__ == "__main__":
    main()
