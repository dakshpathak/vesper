"""Retrieval-augmented generation for clinic questions (fees, insurance, parking, lab prep...).

Pipeline: Markdown documents -> heading-aware chunks -> embeddings in a vector store, plus a
BM25 keyword index -> hybrid search fused with Reciprocal Rank Fusion -> optional
cross-encoder rerank -> relevance gate -> cited passages handed to the LLM as a tool result.
"""

from app.knowledge.documents import Chunk, chunk_markdown, load_directory
from app.knowledge.retriever import HybridRetriever, Passage, SearchResult

__all__ = ["Chunk", "HybridRetriever", "Passage", "SearchResult", "chunk_markdown",
           "load_directory"]
