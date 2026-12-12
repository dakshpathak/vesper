import secrets
from datetime import date
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.responses import FileResponse

from app import __version__
from app.container import Container

router = APIRouter()
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


def get_container(request: Request) -> Container:
    return request.app.state.container


ContainerDep = Annotated[Container, Depends(get_container)]


def require_admin(
    container: ContainerDep, x_admin_key: Annotated[str | None, Header()] = None
) -> None:
    expected = container.settings.admin_api_key
    if expected and not (x_admin_key and secrets.compare_digest(x_admin_key, expected)):
        raise HTTPException(status_code=401, detail="invalid admin key")


AdminOnly = [Depends(require_admin)]


@router.get("/", include_in_schema=False)
def test_console() -> FileResponse:
    """Browser test console: talk to the agent with your mic, or type."""
    return FileResponse(STATIC_DIR / "index.html")


@router.get("/health")
def health(container: ContainerDep) -> dict:
    return {
        "status": "ok",
        "version": __version__,
        "llm_providers": [
            {"name": p.name, "available": container.llm.breakers[p.name].available()}
            for p in container.llm.providers
        ],
        "tts": container.settings.tts_provider,
        "voice_input": bool(container.settings.groq_api_key),
        "admin_protected": bool(container.settings.admin_api_key),
        "knowledge": (
            {"chunks": len(container.knowledge.chunks),
             "embedder": container.knowledge.embedder.model_id,
             "reranker": container.knowledge.reranker.model_id
             if container.knowledge.reranker else None}
            if container.knowledge else None
        ),
    }


@router.get("/metrics", dependencies=AdminOnly)
def metrics(container: ContainerDep) -> dict:
    return container.metrics.snapshot()


@router.get("/api/bookings", dependencies=AdminOnly)
def bookings(container: ContainerDep, day: date | None = None) -> dict:
    return {"bookings": [b.as_dict() for b in container.repo.list_bookings(day)]}


@router.get("/api/schedule", dependencies=AdminOnly)
def schedule(container: ContainerDep, day: date | None = None) -> dict:
    now = container.now()
    day = day or now.date()
    return {"date": day.isoformat(), "schedule": container.repo.schedule(day, now)}


@router.get("/api/diagnostics", dependencies=AdminOnly)
async def diagnostics(container: ContainerDep) -> dict:
    from app.diagnostics import run_diagnostics

    return await run_diagnostics(container)


@router.get("/api/doctors")
def doctors(container: ContainerDep) -> dict:
    return {"doctors": [d.__dict__ for d in container.repo.list_doctors()]}


@router.get("/api/knowledge/search")
def knowledge_search(container: ContainerDep, q: str, k: int = 3) -> dict:
    """The same hybrid retrieval the agent uses, exposed for debugging and demos."""
    if container.knowledge is None:
        raise HTTPException(status_code=404, detail="knowledge base is disabled")
    result = container.knowledge.search(q, top_k=max(1, min(k, 10)))
    return {
        "query": result.query,
        "grounded": result.grounded,
        "latency_ms": round(result.latency_ms, 1),
        "embedder": container.knowledge.embedder.model_id,
        "reranker": container.knowledge.reranker.model_id if container.knowledge.reranker
        else None,
        "passages": [
            {**p.as_tool_result(), "score": round(p.score, 4),
             "vector_similarity": p.vector_similarity, "bm25": p.bm25_score,
             "rerank": p.rerank_score}
            for p in result.passages
        ],
    }
