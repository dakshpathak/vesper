"""Builds the retriever from Settings. Falls back gracefully: if the neural embedding model
cannot be loaded (no network on first run, missing package), Vesper still starts with the
keyword-capable hashing embedder and logs why, instead of failing the whole phone line."""

import logging

from app.config import Settings
from app.knowledge.documents import load_directory
from app.knowledge.embeddings import Embedder, FastEmbedEmbedder, HashingEmbedder, OllamaEmbedder
from app.knowledge.rerank import CrossEncoderReranker, Reranker
from app.knowledge.retriever import HybridRetriever
from app.knowledge.store import ChromaVectorStore, MemoryVectorStore, VectorStore

log = logging.getLogger("vesper.knowledge")


def build_embedder(settings: Settings) -> tuple[Embedder, float]:
    """Returns the embedder and the similarity threshold that suits it."""
    kind = settings.rag_embedder
    try:
        if kind == "fastembed":
            return (FastEmbedEmbedder(settings.rag_embedding_model, settings.rag_model_cache),
                    settings.rag_min_similarity)
        if kind == "ollama":
            return (OllamaEmbedder(settings.rag_ollama_embedding_model,
                                   settings.ollama_base_url), settings.rag_min_similarity)
    except Exception as exc:  # noqa: BLE001 - any load failure should degrade, not crash
        log.warning("embedder %r unavailable (%s); falling back to hashing embedder", kind, exc)
    # Hashing vectors are lexical, so their similarities run lower than neural ones.
    return HashingEmbedder(), 0.3


def build_reranker(settings: Settings) -> Reranker | None:
    if not settings.rag_rerank:
        return None
    try:
        return CrossEncoderReranker(settings.rag_rerank_model, settings.rag_model_cache)
    except Exception as exc:  # noqa: BLE001
        log.warning("reranker unavailable (%s); continuing without it", exc)
        return None


def build_store(settings: Settings) -> VectorStore:
    if settings.rag_vector_store == "chroma":
        try:
            return ChromaVectorStore(settings.rag_chroma_path)
        except Exception as exc:  # noqa: BLE001
            log.warning("ChromaDB unavailable (%s); using in-memory vector store", exc)
    return MemoryVectorStore()


def build_retriever(settings: Settings) -> HybridRetriever | None:
    if not settings.rag_enabled:
        return None
    embedder, min_sim = build_embedder(settings)
    retriever = HybridRetriever(
        embedder, build_store(settings), reranker=build_reranker(settings),
        candidates=settings.rag_candidates, top_k=settings.rag_top_k,
        min_similarity=min_sim, min_rerank_score=settings.rag_min_rerank_score,
    )
    chunks = load_directory(settings.rag_knowledge_dir)
    if not chunks:
        log.warning("no knowledge documents found in %s", settings.rag_knowledge_dir)
    retriever.index(chunks)
    return retriever
