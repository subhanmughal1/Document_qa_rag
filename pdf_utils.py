"""
PDF text extraction + chunking utilities.

Keeps retrieval accurate across large, multi-page files by splitting text
into overlapping word-based chunks (overlap prevents an answer's key
sentence from being cut in half at a chunk boundary).
"""

from io import BytesIO
from typing import List
from pypdf import PdfReader


def extract_text_from_pdf(file_bytes: bytes) -> str:
    reader = PdfReader(BytesIO(file_bytes))
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        pages.append(f"[Page {i + 1}] {text}")
    return "\n".join(pages)


def chunk_text(text: str, chunk_size: int = 200, overlap: int = 40) -> List[str]:
    """Word-based sliding window chunking."""
    words = text.split()
    if not words:
        return []
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        if end >= len(words):
            break
        start = end - overlap
    return chunks
