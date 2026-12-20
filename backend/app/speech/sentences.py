"""Splits a token stream into speakable sentences.

TTS starts on the first complete sentence instead of waiting for the whole reply, which is
the single biggest win for perceived latency in a voice agent.
"""

import re

_BOUNDARY = re.compile(r"(?<=[.!?])\s+|\n+")
# Never the end of a sentence: a name or an amount always follows ("Dr. Mehta", "Rs. 500").
_ABBREVIATIONS = ("dr.", "mr.", "mrs.", "ms.", "st.", "rs.")
# Sometimes the end of a sentence. The next character decides: "10 a.m. on Monday" and
# "room no. 5" carry on, "We close at 5 p.m. Shall I book?" and "Sadly, no. Sorry." do not.
_CONTINUES_IF = {
    "a.m.": re.compile(r"[a-z0-9]"),
    "p.m.": re.compile(r"[a-z0-9]"),
    "no.": re.compile(r"[0-9]"),
}


def _is_sentence_end(head: str, rest: str) -> bool | None:
    """Whether a sentence ends between `head` and `rest`. None means it depends on text that
    has not been streamed yet."""
    words = head.split()
    last = words[-1].lower().lstrip("(\"'") if words else ""
    if last in _ABBREVIATIONS:
        return False
    continues = _CONTINUES_IF.get(last)
    if continues is None:
        return True
    if not rest:
        return None
    return not continues.match(rest)


def split_sentences(text: str) -> list[str]:
    """Split complete text into sentences with the same abbreviation rules as the streaming
    chunker, so "Dr. Mehta" or "Rs. 500" is never cut in two."""
    out: list[str] = []
    start = 0
    for m in _BOUNDARY.finditer(text):
        # With the whole text known, an ambiguous abbreviation at the very end is an end.
        if _is_sentence_end(text[start: m.start()], text[m.end():]) is not False:
            out.append(text[start: m.start()].strip())
            start = m.end()
    out.append(text[start:].strip())
    return [s for s in out if s]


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
                if len(head.strip()) >= self.min_chars and _is_sentence_end(
                        head, self._buf[m.end():]):
                    match = m
                    break
            if match:
                out.append(self._buf[: match.start()].strip())
                self._buf = self._buf[match.end():]
                continue
            if len(self._buf) > self.max_chars:
                # No sentence end in sight: cut at the last space to keep audio flowing. Not at a
                # comma, which could be inside an amount such as "12,500".
                cut = self._buf.rfind(" ", 0, self.max_chars)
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
