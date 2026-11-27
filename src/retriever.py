import os
from typing import Any

from qdrant_client import QdrantClient
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

QDRANT_PATH = os.getenv("QDRANT_PATH", "./qdrant_storage")
COLLECTION = os.getenv("QDRANT_COLLECTION", "finsight")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")


class HybridRetriever:
    def __init__(self):
        self.embedder = SentenceTransformer(EMBEDDING_MODEL)
        self.reranker = CrossEncoder(RERANK_MODEL)
        self.client = QdrantClient(path=QDRANT_PATH)
        
    def retrieve(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        query_vector = self.embedder.encode(query, normalize_embeddings=True).tolist()
        hits = self.client.query_points(
            collection_name=COLLECTION,
            query=query_vector,
            limit=max(limit * 3, 15),
            with_payload=True,
        ).points
        candidates = [hit.payload for hit in hits if hit.payload]
        if not candidates:
            return []

        tokenized = [doc["text"].lower().split() for doc in candidates]
        bm25 = BM25Okapi(tokenized)
        bm25_scores = bm25.get_scores(query.lower().split())

        merged = []
        for rank, (doc, bm25_score) in enumerate(zip(candidates, bm25_scores)):
            vector_score = float(hits[rank].score)
            merged.append({**doc, "score": 0.6 * vector_score + 0.4 * bm25_score})

        merged.sort(key=lambda item: item["score"], reverse=True)
        top_candidates = merged[: max(limit * 2, 10)]
        pairs = [(query, item["text"]) for item in top_candidates]
        rerank_scores = self.reranker.predict(pairs)
        for item, rerank_score in zip(top_candidates, rerank_scores):
            item["rerank_score"] = float(rerank_score)

        top_candidates.sort(key=lambda item: item["rerank_score"], reverse=True)
        return top_candidates[:limit]
