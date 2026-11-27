import os

from fastapi import FastAPI
from pydantic import BaseModel

from src.agent import FinsightAgent

app = FastAPI(title="Finsight AI", version="1.0.0")
agent: FinsightAgent | None = None


class QueryRequest(BaseModel):
    query: str


@app.on_event("startup")
def startup():
    global agent
    agent = FinsightAgent()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/query")
def query(request: QueryRequest):
    if agent is None:
        return {"answer": "The service is starting.", "citations": [], "route": "unavailable"}
    return agent.answer(request.query)
