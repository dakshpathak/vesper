"""Second-stage reranking. A cross-encoder reads the query and each candidate together, which
is slower than comparing embeddings but much better at deciding which passage actually
answers the question. It only runs on the handful of candidates that hybrid search found."""

from typing import Protocol

import numpy as np


class Reranker(Protocol):
    model_id: str

    def score(self, query: str, passages: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    def __init__(self, model: str = "Xenova/ms-marco-MiniLM-L-6-v2",
                 cache_dir: str | None = None) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.model_id = f"cross-encoder:{model}"
        self._model = TextCrossEncoder(model_name=model, cache_dir=cache_dir)

    def score(self, query: str, passages: list[str]) -> list[float]:
        logits = np.array(list(self._model.rerank(query, passages)), dtype=np.float32)
        # Squash logits to 0..1 so a relevance threshold means the same thing for any model.
        return (1.0 / (1.0 + np.exp(-logits))).tolist()
