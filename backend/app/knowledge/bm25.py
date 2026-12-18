"""Okapi BM25 keyword search. Vectors miss exact terms such as "UPI", "ICICI" or "lipid",
which BM25 catches; BM25 misses paraphrases, which vectors catch. Hybrid search uses both."""

import math
import re
from collections import Counter

_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from",
    "have", "how", "i", "in", "is", "it", "me", "my", "of", "on", "or", "the", "to", "what",
    "when", "where", "which", "with", "you", "your", "there", "this", "that", "will",
})


def _strip(token: str, suffix: str, replacement: str = "") -> str:
    if token.endswith(suffix) and len(token) - len(suffix) + len(replacement) >= 3:
        return token[: -len(suffix)] + replacement
    return token


def stem(token: str) -> str:
    """A deliberately tiny suffix stripper, so "parking" matches "park" and "tests" matches
    "test". Good enough for short clinic documents; swap in Snowball for bigger corpora.

    Steps run in order so every form of a word lands on the same stem: plural first
    ("timings" -> "timing", "pharmacies" -> "pharmacy"), then -ing/-ed ("timing" -> "tim"),
    then a final silent e ("time" -> "tim", "charge"/"charges"/"charged" -> "charg")."""
    if token.endswith("ies"):
        token = _strip(token, "ies", "y")
    elif token.endswith("s") and not token.endswith("ss"):
        token = _strip(token, "s")
    if token.endswith("ied"):
        token = _strip(token, "ied", "y")
    elif token.endswith("ing") or token.endswith("ed"):
        token = _strip(token, "ing" if token.endswith("ing") else "ed")
    return _strip(token, "e")


def tokenize(text: str) -> list[str]:
    return [stem(t) for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.ids: list[str] = []
        self._tf: list[Counter[str]] = []
        self._len: list[int] = []
        self._idf: dict[str, float] = {}
        self._avg_len = 0.0

    def build(self, ids: list[str], texts: list[str]) -> None:
        self.ids = list(ids)
        docs = [tokenize(t) for t in texts]
        self._tf = [Counter(d) for d in docs]
        self._len = [len(d) for d in docs]
        self._avg_len = (sum(self._len) / len(docs)) if docs else 0.0
        df: Counter[str] = Counter()
        for tf in self._tf:
            df.update(tf.keys())
        n = len(docs)
        self._idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        terms = [t for t in tokenize(query) if t in self._idf]
        if not terms:
            return []
        scores = []
        for i, tf in enumerate(self._tf):
            s = 0.0
            norm = self.k1 * (1 - self.b + self.b * self._len[i] / (self._avg_len or 1))
            for t in terms:
                f = tf.get(t, 0)
                if f:
                    s += self._idf[t] * f * (self.k1 + 1) / (f + norm)
            if s > 0:
                scores.append((self.ids[i], s))
        scores.sort(key=lambda x: -x[1])
        return scores[:k]
