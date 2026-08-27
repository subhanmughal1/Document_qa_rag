"""
Lightweight TF-IDF vector retriever.

Uses scikit-learn's TfidfVectorizer + cosine similarity instead of a heavyweight
embedding model, so the project runs anywhere with no model download and no
GPU. Swap this out for a real vector DB (Pinecone / Qdrant / pgvector) by
replacing `fit()` / `search()` — the rest of the app doesn't need to change.
"""

from dataclasses import dataclass
from typing import List
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class RetrievedChunk:
    id: str
    text: str
    score: float
    metadata: dict


class TfidfRetriever:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = None
        self.documents: List[dict] = []

    def fit(self, documents: List[dict], text_key: str = "text"):
        """documents: list of dicts, each must contain `text_key` plus any metadata."""
        self.documents = documents
        corpus = [d[text_key] for d in documents]
        self.matrix = self.vectorizer.fit_transform(corpus)

    def search(self, query: str, top_k: int = 3) -> List[RetrievedChunk]:
        if self.matrix is None:
            raise RuntimeError("Call fit() before search().")
        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.matrix)[0]
        ranked = sorted(
            range(len(scores)), key=lambda i: scores[i], reverse=True
        )[:top_k]
        results = []
        for i in ranked:
            doc = self.documents[i]
            results.append(
                RetrievedChunk(
                    id=doc.get("id", str(i)),
                    text=doc["text"],
                    score=float(scores[i]),
                    metadata={k: v for k, v in doc.items() if k != "text"},
                )
            )
        return results
