import os
from pathlib import Path
from typing import Iterable

from pypdf import PdfReader
from qdrant_client import QdrantClient
from qdrant_client.http import models
from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
QDRANT_PATH = os.getenv("QDRANT_PATH", "./qdrant_storage")
COLLECTION = os.getenv("QDRANT_COLLECTION", "finsight")


def extract_pdf_pages(pdf_path: str) -> list[dict]:
    reader = PdfReader(pdf_path)
    chunks = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        words = text.split()
        for index in range(0, len(words), 180):
            chunk_words = words[index:index + 220]
            chunks.append({
                "text": " ".join(chunk_words),
                "source": Path(pdf_path).name,
                "page": page_number,
            })
    return chunks


def ingest_pdfs(data_dir: str = "data") -> int:
    model = SentenceTransformer(EMBEDDING_MODEL)
    client = QdrantClient(path=QDRANT_PATH)
    documents = []
    for pdf_path in sorted(Path(data_dir).glob("*.pdf")):
        documents.extend(extract_pdf_pages(str(pdf_path)))

    if not documents:
        return 0

    vector_size = model.get_sentence_embedding_dimension()
    client.recreate_collection(
        collection_name=COLLECTION,
        vectors_config=models.VectorParams(size=vector_size, distance=models.Distance.COSINE),
    )
    vectors = model.encode([doc["text"] for doc in documents], normalize_embeddings=True).tolist()
    client.upload_points(
        collection_name=COLLECTION,
        points=[
            models.PointStruct(
                id=index,
                vector=vectors[index],
                payload={"text": doc["text"], "source": doc["source"], "page": doc["page"]},
            )
            for index, doc in enumerate(documents)
        ],
    )
    return len(documents)


if __name__ == "__main__":
    print(f"Indexed {ingest_pdfs()} chunks")
