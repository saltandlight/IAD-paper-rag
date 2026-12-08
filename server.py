"""
rag_day1.py의 RAG 파이프라인을 HTTP API로 제공하는 FastAPI 서버.

설치:
    pip install fastapi "uvicorn[standard]"

실행 (rag_day1.py, chroma_db/ 와 같은 폴더에서):
    uvicorn server:app --host 0.0.0.0 --port 8000

확인:
    브라우저에서 http://localhost:8000/docs  → 화면에서 바로 질문을 보내 볼 수 있음
"""

import time
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

try:  # .env 파일이 있으면 API 키 등 설정을 읽어 옴 (Docker에서는 --env-file로 전달)
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import rag_day1 as rag

app = FastAPI(
    title="IAD Paper RAG API",
    description="산업 이상 탐지(IAD) 최신 논문 30편을 근거로 답하는 RAG API",
    version="0.1.0",
)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, examples=["How do recent zero-shot methods use CLIP for anomaly detection?"])
    top_k: int = Field(rag.TOP_K, ge=1, le=20, description="검색할 청크 수")
    show_context: bool = Field(False, description="검색된 청크도 같이 돌려받을지")


class Source(BaseModel):
    title: str
    page: int
    score: float
    venue: str = ""
    text: Optional[str] = None


class AskResponse(BaseModel):
    answer: str
    sources: List[Source]
    retrieve_ms: int
    generate_ms: int


@app.get("/health")
def health():
    """서버와 벡터 DB 상태 확인 (모니터링·배포 확인용)."""
    try:
        count = rag.get_collection().count()
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"벡터 DB를 열 수 없어요: {e}")
    return {
        "status": "ok",
        "chunks": count,
        "embed_model": rag.EMBED_MODEL,
        "llm_model": rag.os.getenv("LLM_MODEL", ""),
    }


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    t0 = time.perf_counter()
    try:
        hits = rag.retrieve(req.question, k=req.top_k)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"검색 실패: {e}")
    t1 = time.perf_counter()

    if not hits:
        raise HTTPException(status_code=404, detail="검색된 자료가 없어요. ingest를 먼저 실행했는지 확인하세요.")

    try:
        answer = rag.generate(req.question, hits)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"LLM 호출 실패: {e}")
    t2 = time.perf_counter()

    sources = [
        Source(
            title=h["meta"].get("title", ""),
            page=int(h["meta"].get("page", 0)),
            score=round(float(h["score"]), 4),
            venue=h["meta"].get("venue", ""),
            text=h["text"] if req.show_context else None,
        )
        for h in hits
    ]
    return AskResponse(
        answer=answer,
        sources=sources,
        retrieve_ms=int((t1 - t0) * 1000),
        generate_ms=int((t2 - t1) * 1000),
    )