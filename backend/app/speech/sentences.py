"""Splits a token stream into speakable sentences.

TTS starts on the first complete sentence instead of waiting for the whole reply, which is
the single biggest win for perceived latency in a voice agent.
"""

import re

_BOUNDARY = re.compile(r"(?<=[.!?])\s+|\n+")
_ABBREVIATIONS = ("dr.", "mr.", "mrs.", "ms.", "st.", "no.")


def _ends_with_abbreviation(text: str) -> bool:
    words = text.rstrip().split()
    return bool(words) and words[-1].lower() in _ABBREVIATIONS


class SentenceChunker:
    def __init__(self, min_chars: int = 12, max_chars: int = 160) -> None:
        self.min_chars = min_chars
        self.max_chars = max_chars
        self._buf = ""

    def feed(self, delta: str) -> list[str]:
        self._buf += delta
        out: list[str] = []
        while True:
            match = None
            for m in _BOUNDARY.finditer(self._buf):
                head = self._buf[: m.start()]
                if len(head.strip()) >= self.min_chars and not _ends_with_abbreviation(head):
                    match = m
                    break
            if match:
                out.append(self._buf[: match.start()].strip())
                self._buf = self._buf[match.end():]
                continue
            if len(self._buf) > self.max_chars:
                # No sentence end in sight: cut at the last comma or space to keep audio flowing.
                cut = max(self._buf.rfind(",", 0, self.max_chars),
                          self._buf.rfind(" ", 0, self.max_chars))
                if cut <= 0:
                    cut = self.max_chars
                out.append(self._buf[: cut + 1].strip())
                self._buf = self._buf[cut + 1:]
                continue
            break
        return [s for s in out if s]

    def flush(self) -> list[str]:
        rest, self._buf = self._buf.strip(), ""
        return [rest] if rest else []
