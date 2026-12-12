"""Vector stores. ChromaVectorStore persists to disk with ChromaDB; MemoryVectorStore is a
brute-force NumPy index for tests and tiny corpora. Both store precomputed, normalised
embeddings, so the embedding model stays a choice of the retriever, not of the database."""

from typing import Any, Protocol

import numpy as np

from app.knowledge.documents import Chunk


class VectorStore(Protocol):
    def fingerprint(self) -> str | None: ...

    def replace(self, chunks: list[Chunk], vectors: np.ndarray, fingerprint: str) -> None: ...

    def query(self, vector: np.ndarray, k: int) -> list[tuple[str, float]]: ...

    def count(self) -> int: ...


class MemoryVectorStore:
    def __init__(self) -> None:
        self._ids: list[str] = []
        self._matrix = np.zeros((0, 0), dtype=np.float32)
        self._fingerprint: str | None = None

    def fingerprint(self) -> str | None:
        return self._fingerprint

    def replace(self, chunks: list[Chunk], vectors: np.ndarray, fingerprint: str) -> None:
        self._ids = [c.id for c in chunks]
        self._matrix = np.asarray(vectors, dtype=np.float32)
        self._fingerprint = fingerprint

    def query(self, vector: np.ndarray, k: int) -> list[tuple[str, float]]:
        if not self._ids:
            return []
        sims = self._matrix @ vector
        top = np.argsort(-sims)[:k]
        return [(self._ids[i], float(sims[i])) for i in top]

    def count(self) -> int:
        return len(self._ids)


class ChromaVectorStore:
    def __init__(self, path: str, collection: str = "clinic_knowledge") -> None:
        import chromadb  # lazy: optional at test time

        self._client = chromadb.PersistentClient(path=path)
        self._name = collection
        self._col = self._client.get_or_create_collection(
            collection, metadata={"hnsw:space": "cosine"})

    def fingerprint(self) -> str | None:
        meta = self._col.metadata or {}
        return meta.get("fingerprint")

    def replace(self, chunks: list[Chunk], vectors: np.ndarray, fingerprint: str) -> None:
        self._client.delete_collection(self._name)
        self._col = self._client.create_collection(
            self._name, metadata={"hnsw:space": "cosine", "fingerprint": fingerprint})
        if not chunks:
            return
        metadatas: list[dict[str, Any]] = [
            {"source": c.source, "section": c.section, "title": c.title} for c in chunks]
        self._col.add(ids=[c.id for c in chunks], embeddings=vectors.tolist(),
                      documents=[c.text for c in chunks], metadatas=metadatas)

    def query(self, vector: np.ndarray, k: int) -> list[tuple[str, float]]:
        n = self._col.count()
        if n == 0:
            return []
        res = self._col.query(query_embeddings=[vector.tolist()], n_results=min(k, n))
        # Chroma returns cosine *distance*; report similarity like the other store.
        return [(i, 1.0 - float(d)) for i, d in zip(res["ids"][0], res["distances"][0],
                                                     strict=True)]

    def count(self) -> int:
        return self._col.count()
