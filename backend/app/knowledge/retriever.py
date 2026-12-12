"""Hybrid retrieval: vector search + BM25, fused with Reciprocal Rank Fusion, then an optional
cross-encoder rerank, then a relevance gate.

The gate matters more than any of the ranking: for a voice agent, "I don't have that
information, let me connect you to staff" is a correct answer, and a confident answer
built from an unrelated passage is the failure that hurts. So weak matches return nothing.
"""

import logging
import time
from dataclasses import dataclass, field

from app.knowledge.bm25 import BM25Index
from app.knowledge.documents import Chunk, fingerprint
from app.knowledge.embeddings import Embedder
from app.knowledge.rerank import Reranker
from app.knowledge.store import VectorStore

log = logging.getLogger("vesper.knowledge")


@dataclass(frozen=True)
class Passage:
    chunk: Chunk
    score: float  # final score used for ranking (rerank score if reranked, else RRF)
    vector_similarity: float | None = None
    bm25_score: float | None = None
    rerank_score: float | None = None

    def as_tool_result(self) -> dict:
        return {"id": self.chunk.id, "source": self.chunk.citation, "text": self.chunk.text}


@dataclass
class SearchResult:
    query: str
    passages: list[Passage]
    grounded: bool  # True if at least one passage cleared the relevance gate
    latency_ms: float
    candidates: list[str] = field(default_factory=list)  # fused ids before the gate, for debugging


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    """RRF (Cormack et al., 2009): sum of 1/(k + rank). Uses ranks only, so the very
    different score scales of cosine similarity and BM25 never need calibrating."""
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank)
    return fused


class HybridRetriever:
    def __init__(
        self,
        embedder: Embedder,
        store: VectorStore,
        *,
        reranker: Reranker | None = None,
        candidates: int = 12,
        top_k: int = 3,
        min_similarity: float = 0.55,
        min_rerank_score: float = 0.2,
        min_bm25_score: float = 2.0,
    ) -> None:
        self.embedder = embedder
        self.store = store
        self.reranker = reranker
        self.candidates = candidates
        self.top_k = top_k
        self.min_similarity = min_similarity
        self.min_rerank_score = min_rerank_score
        self.min_bm25_score = min_bm25_score
        self.bm25 = BM25Index()
        self.chunks: dict[str, Chunk] = {}

    # --- indexing ---

    def index(self, chunks: list[Chunk]) -> bool:
        """Builds the BM25 index and, if the documents or model changed, re-embeds into the
        vector store. Returns True if embeddings were (re)computed."""
        self.chunks = {c.id: c for c in chunks}
        self.bm25.build([c.id for c in chunks], [c.embed_text for c in chunks])
        fp = fingerprint(chunks, self.embedder.model_id)
        if self.store.fingerprint() == fp and self.store.count() == len(chunks):
            log.info("knowledge index up to date (%d chunks)", len(chunks))
            return False
        started = time.perf_counter()
        vectors = (self.embedder.embed_documents([c.embed_text for c in chunks])
                   if chunks else None)
        self.store.replace(chunks, vectors, fp)
        log.info("indexed %d chunks with %s in %.0f ms", len(chunks), self.embedder.model_id,
                 (time.perf_counter() - started) * 1000)
        return True

    # --- search ---

    def search(self, query: str, top_k: int | None = None) -> SearchResult:
        started = time.perf_counter()
        top_k = top_k or self.top_k
        query = " ".join(query.split())
        if not query or not self.chunks:
            return SearchResult(query, [], False, 0.0)

        vec_hits = self.store.query(self.embedder.embed_query(query), self.candidates)
        kw_hits = self.bm25.search(query, self.candidates)
        sims = dict(vec_hits)
        bm25 = dict(kw_hits)
        fused = reciprocal_rank_fusion([[i for i, _ in vec_hits], [i for i, _ in kw_hits]])
        order = sorted(fused, key=lambda i: -fused[i])[: self.candidates]
        order = [i for i in order if i in self.chunks]

        passages: list[Passage]
        if self.reranker and order:
            scores = self.reranker.score(query, [self.chunks[i].embed_text for i in order])
            ranked = sorted(zip(order, scores, strict=True), key=lambda x: -x[1])
            # The reranker orders well, but MS MARCO cross-encoders give near-zero scores to
            # many correct answers to conversational questions, so either signal may pass
            # a passage through the gate (measured with `evaluate --sweep`).
            passages = [
                Passage(self.chunks[i], s, sims.get(i), bm25.get(i), s)
                for i, s in ranked
                if s >= self.min_rerank_score or sims.get(i, 0.0) >= self.min_similarity
            ]
        else:
            passages = [
                Passage(self.chunks[i], fused[i], sims.get(i), bm25.get(i))
                for i in order
                if (sims.get(i, 0.0) >= self.min_similarity
                    or bm25.get(i, 0.0) >= self.min_bm25_score)
            ]

        passages = passages[:top_k]
        latency = (time.perf_counter() - started) * 1000
        return SearchResult(query, passages, bool(passages), latency, order)
