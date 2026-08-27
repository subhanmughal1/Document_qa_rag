# Document Q&A RAG Agent

Upload a PDF and query it in natural language — fast policy and manual
lookups without manually searching long documents. The same architecture
also powers a **Product Knowledge RAG Bot** variant for pre-sales and
technical queries (see below).

## How it works
1. `/upload` accepts a PDF, extracts its text page-by-page (`pdf_utils.py`),
   and splits it into overlapping ~200-word chunks so a key sentence never
   gets cut in half at a chunk boundary.
2. Each document gets its own isolated TF-IDF index (`retriever.py`), keyed
   by a `doc_id`, so multiple uploaded documents never bleed into each
   other's answers.
3. `/ask` retrieves the top-k most relevant chunks for a question and asks
   Claude to answer using only that context. Without an `ANTHROPIC_API_KEY`
   it falls back to returning the best-matching raw excerpt.

## Run it
```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...   # optional
uvicorn app:app --reload --port 8002
```

## Try it
```bash
curl -F "file=@policy.pdf" http://127.0.0.1:8002/upload
# -> {"doc_id": "b8bb2ae9", "filename": "policy.pdf", "chunks_indexed": 4}

curl -X POST http://127.0.0.1:8002/ask \
  -H "Content-Type: application/json" \
  -d '{"doc_id": "b8bb2ae9", "question": "how many paid leave days do employees get?"}'
```

## Product Knowledge RAG Bot mode
Call `preload_product_docs("./product_manuals")` at startup (already wired
in `app.py`) to index a folder of product manuals under fixed `doc_id`s, so
sales/support teams can query them via `/ask` immediately — no upload step.

## Possible extensions I added ideas for
- Persist chunks + a real vector index (pgvector/Qdrant) instead of in-memory
  TF-IDF, so documents survive a restart and search is semantic, not just
  keyword-based.
- Add per-page citation so answers link back to the exact page number.
- Support DOCX/TXT/HTML uploads in addition to PDF.
