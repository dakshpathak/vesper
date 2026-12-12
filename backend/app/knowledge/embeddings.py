"""Text embedders. All return L2-normalised float32 vectors, so cosine similarity is a dot
product.

- FastEmbedEmbedder: BAAI/bge-small-en-v1.5 (384 dims) through ONNX Runtime. Runs on CPU,
  free, no API key; the model (~130 MB) downloads once on first use.
- OllamaEmbedder: any Ollama embedding model, e.g. nomic-embed-text.
- HashingEmbedder: deterministic feature hashing of words and character n-grams. No model
  download, so tests and offline demos work anywhere. Lexical only, not semantic.
"""

import hashlib
import re
from typing import Protocol

import httpx
import numpy as np

_WORD = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    model_id: str

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def _normalise(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


class FastEmbedEmbedder:
    # BGE models are trained to embed queries with this instruction prefix.
    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5", cache_dir: str | None = None):
        from fastembed import TextEmbedding  # imported lazily: heavy, optional at test time

        self.model_id = f"fastembed:{model}"
        self._model = TextEmbedding(model_name=model, cache_dir=cache_dir)
        self._prefix = self.QUERY_PREFIX if "bge" in model.lower() else ""

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return _normalise(np.stack(list(self._model.embed(texts))))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalise(np.stack(list(self._model.embed([self._prefix + text]))))[0]


class OllamaEmbedder:
    def __init__(self, model: str = "nomic-embed-text",
                 base_url: str = "http://localhost:11434", timeout_s: float = 30.0):
        self.model_id = f"ollama:{model}"
        self._model = model
        self._url = base_url.rstrip("/").removesuffix("/v1") + "/api/embed"
        self._timeout = timeout_s

    def _embed(self, texts: list[str]) -> np.ndarray:
        r = httpx.post(self._url, json={"model": self._model, "input": texts},
                       timeout=self._timeout)
        r.raise_for_status()
        return _normalise(np.array(r.json()["embeddings"]))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts)

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([text])[0]


class HashingEmbedder:
    def __init__(self, dims: int = 512) -> None:
        self.dims = dims
        self.model_id = f"hashing:{dims}"

    def _vector(self, text: str) -> np.ndarray:
        v = np.zeros(self.dims, dtype=np.float32)
        words = _WORD.findall(text.lower())
        features = words + [w[i:i + 4] for w in words if len(w) > 4 for i in range(len(w) - 3)]
        for f in features:
            digest = hashlib.blake2b(f.encode(), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dims
            v[idx] += 1.0 if digest[4] & 1 else -1.0
        return v

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return _normalise(np.stack([self._vector(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalise(self._vector(text))
