"""
Document Q&A RAG Agent
-----------------------
Upload a PDF, then ask natural-language questions about it — fast policy
and manual lookups without manually searching long documents.

The same architecture (upload -> chunk -> embed -> retrieve -> answer) also
powers the "Product Knowledge RAG Bot" variant: just pre-load product manuals
at startup instead of taking uploads, and point sales/support teams at
/ask with a fixed doc_id. See `preload_product_docs()` below for that mode.

Each uploaded document gets its own isolated TF-IDF index, stored in memory
under a doc_id, so multiple documents/users don't bleed into each other.
"""

import os
import uuid
from typing import Optional

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

from pdf_utils import extract_text_from_pdf, chunk_text
from retriever import TfidfRetriever

app = FastAPI(title="Document Q&A RAG Agent")

# In-memory store: doc_id -> {"filename": ..., "retriever": TfidfRetriever}
DOCUMENT_STORE = {}


class UploadResponse(BaseModel):
    doc_id: str
    filename: str
    chunks_indexed: int


class AskRequest(BaseModel):
    doc_id: str
    question: str
    top_k: int = 4


class AskResponse(BaseModel):
    answer: str
    sources: list
    used_llm: bool


@app.post("/upload", response_model=UploadResponse)
async def upload(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported in this demo.")

    file_bytes = await file.read()
    text = extract_text_from_pdf(file_bytes)
    chunks = chunk_text(text, chunk_size=200, overlap=40)

    if not chunks:
        raise HTTPException(422, "Could not extract any text from this PDF.")

    doc_id = str(uuid.uuid4())[:8]
    retriever = TfidfRetriever()
    retriever.fit(
        [{"id": f"{doc_id}-{i}", "text": c, "chunk_index": i} for i, c in enumerate(chunks)]
    )
    DOCUMENT_STORE[doc_id] = {"filename": file.filename, "retriever": retriever}

    return UploadResponse(doc_id=doc_id, filename=file.filename, chunks_indexed=len(chunks))


def call_claude(question: str, context_chunks) -> Optional[str]:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return None
    try:
        import anthropic

        client = anthropic.Anthropic(api_key=api_key)
        context_text = "\n\n---\n\n".join(c.text for c in context_chunks)
        prompt = (
            "Answer the question using ONLY the document excerpts below. "
            "If the answer isn't in the excerpts, say so plainly.\n\n"
            f"Document excerpts:\n{context_text}\n\nQuestion: {question}"
        )
        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=500,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text
    except Exception as e:  # pragma: no cover
        return f"(LLM call failed, showing raw excerpts instead: {e})"


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    doc = DOCUMENT_STORE.get(req.doc_id)
    if not doc:
        raise HTTPException(404, "Unknown doc_id. Upload a document first.")

    chunks = doc["retriever"].search(req.question, top_k=req.top_k)
    llm_answer = call_claude(req.question, chunks)

    if llm_answer:
        answer = llm_answer
        used_llm = True
    else:
        answer = chunks[0].text if chunks else "No relevant content found."
        used_llm = False

    return AskResponse(
        answer=answer,
        sources=[
            {"chunk_index": c.metadata.get("chunk_index"), "relevance": round(c.score, 3), "excerpt": c.text[:200]}
            for c in chunks
        ],
        used_llm=used_llm,
    )


@app.get("/documents")
def list_documents():
    return [
        {"doc_id": k, "filename": v["filename"], "chunks": len(v["retriever"].documents)}
        for k, v in DOCUMENT_STORE.items()
    ]


# ---------------------------------------------------------------------------
# Product Knowledge RAG Bot mode — same architecture, pre-loaded documents.
# ---------------------------------------------------------------------------
def preload_product_docs(folder_path: str):
    """Call at startup to pre-index a folder of product manuals (PDFs) under
    a fixed doc_id, so sales/support can query them without any upload step."""
    import glob

    for path in glob.glob(os.path.join(folder_path, "*.pdf")):
        with open(path, "rb") as f:
            file_bytes = f.read()
        text = extract_text_from_pdf(file_bytes)
        chunks = chunk_text(text)
        doc_id = os.path.splitext(os.path.basename(path))[0]
        retriever = TfidfRetriever()
        retriever.fit([{"id": f"{doc_id}-{i}", "text": c, "chunk_index": i} for i, c in enumerate(chunks)])
        DOCUMENT_STORE[doc_id] = {"filename": os.path.basename(path), "retriever": retriever}


@app.get("/health")
def health():
    return {"status": "ok", "documents_loaded": len(DOCUMENT_STORE)}
