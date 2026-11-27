# Finsight AI

A local financial-document RAG assistant for annual reports and policy PDFs. It combines dense vector search, BM25 lexical search, cross-encoder reranking, citation-aware answers, and a basic calculator route.

## Architecture

```mermaid
flowchart LR
    PDF[PDF documents] --> I[ingest.py]
    I --> Q[(Qdrant)]
    U[Streamlit UI] --> API[FastAPI API]
    API --> A[Query agent]
    A -->|calculator| C[Python arithmetic]
    A -->|RAG| R[Hybrid retriever]
    R --> Q
    R --> B[BM25]
    R --> X[CrossEncoder reranker]
    X --> A
```

## Quick start

```powershell
cd finsight-ai
python -m pip install -r requirements.txt
docker compose up -d qdrant
python src/ingest.py
uvicorn src.api:app --reload --port 8000
```

In a second terminal:

```powershell
streamlit run app.py
```

Open `http://localhost:8501`. Put PDF files in `data/` before ingestion.

## Docker

```powershell
docker compose up --build
```

- API: `http://localhost:8000`
- UI: `http://localhost:8501`
- Qdrant: `http://localhost:6333/dashboard`

## Tests

```powershell
pytest -q
ruff check src tests app.py
```

## Evaluation

`src/evaluate.py` provides a lightweight heuristic faithfulness/relevancy harness; it does not produce Ragas scores. Put labeled question, answer, and retrieved-context records in `data/eval_samples.json`, then run `python src/evaluate.py`. The script saves per-sample results and aggregate scores to `data/eval_results.json`, which the Streamlit dashboard reads. Add `expected_route` and `predicted_route` fields to a sample to include it in the route confusion matrix. Live queries are evaluated with the same heuristic where applicable and appear in the current Streamlit session's audit table; this live audit is not persisted across sessions. Empty datasets produce no scores rather than misleading zero-valued results. The target evaluation fields are:

| Metric | Meaning |
|---|---|
| Faithfulness | Answer claims remain grounded in retrieved evidence |
| Relevancy | Retrieved evidence addresses the user question |

Record production metrics against a fixed held-out question set for reproducible comparisons.
