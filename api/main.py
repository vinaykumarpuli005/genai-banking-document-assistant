import logging

import requests
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field
from rag.config import LLM_API_KEY, LLM_MODEL, TOP_K
from rag.pipeline import RAGPipeline

logger = logging.getLogger(__name__)

app = FastAPI(title="GenAI Banking Document Assistant API", version="1.1.0")
pipeline = RAGPipeline()
try:
    pipeline.load_index()
except FileNotFoundError:
    pass


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    top_k: int = Field(default=TOP_K, ge=1, le=10)


@app.get("/health")
def health():
    return {"status": "ok", "index_loaded": pipeline.index.index is not None}


@app.get("/ready")
def ready():
    if pipeline.index.index is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Index is not loaded. Run python -m scripts.ingest first.",
        )
    if not LLM_API_KEY or not LLM_MODEL:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Answer service is not configured.",
        )
    return {"status": "ready"}


@app.post("/ask")
def ask(request: AskRequest):
    if pipeline.index.index is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Index is not loaded. Run python -m scripts.ingest first.",
        )
    try:
        return pipeline.ask(request.question, request.top_k)
    except RuntimeError as exc:
        logger.exception("Answer service is not configured")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Answer service is not configured.",
        ) from exc
    except requests.Timeout as exc:
        logger.exception("Answer service timed out")
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="Answer service timed out. Please try again.",
        ) from exc
    except requests.RequestException as exc:
        logger.exception("Answer service request failed")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Answer service request failed. Please try again.",
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected error while answering question")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to answer the question right now.",
        ) from exc
