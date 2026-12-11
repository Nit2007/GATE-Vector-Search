# GATE CSE PYQ Bank (2019–2026)

763 cleaned GATE CSE previous year questions (2019–2026) with a React practice app, SQLite FTS5 keyword search, and ChromaDB hybrid search.

## What's Inside
- `extract_gate.py` — Extracts questions from official PDFs in `raw/` (with RapidOCR for 2019–2021).
- `merge_answer_keys.py` — Parses official GATE CS answer keys (`raw/keys/`) into normalized fields.
- `prepare_vector_bank.py` — Cleans, deduplicates, validates, and writes `clean_questions.jsonl`, `review_queue.jsonl`, `rejects.jsonl`, and `cleaning_report.json`.
- `search_fts.py` — SQLite FTS5 + BM25 keyword search (`gate_search.db`).
- `search_hybrid.py` — ChromaDB vector search (`BAAI/bge-small-en-v1.5` local + `gemini-embedding-001`) fused with BM25 via RRF.
- `eval_search.py` — 25-query `Recall@5` benchmark comparing BM25, local vectors, Gemini vectors, and hybrid RRF.
- `web/` — Vite + React + KaTeX daily PYQ practice UI with instant Green/Red answer-key feedback.

## Run Commands (PowerShell)
```powershell
# 1. Clean & validate dataset
C:\Python314\python.exe prepare_vector_bank.py

# 2. Build/query keyword search (SQLite FTS5)
C:\Python314\python.exe search_fts.py --rebuild
C:\Python314\python.exe search_fts.py "deadlock" --subject "Operating System" --year 2026

# 3. Query hybrid search (ChromaDB + BM25; both collections are already indexed in chroma_db/)
C:\Python314\python.exe search_hybrid.py "banker's algorithm deadlock" --backend local --mode hybrid
C:\Python314\python.exe search_hybrid.py "banker's algorithm deadlock" --backend gemini --mode hybrid

# 4. Run 25-query Recall@5 benchmark
C:\Python314\python.exe eval_search.py

# 5. Start React practice UI
cd web; npm run dev -- --port 5173
```
