"""Loading and chunking the knowledge base.

Documents are Markdown files. They are split on `##` headings first, so a chunk never mixes
two topics, and long sections are split again into overlapping windows of whole sentences.
Each chunk keeps its document title and section heading, which are prepended to the text
that gets embedded: "Parking" alone is a weak signal, "Clinic information > Parking" is not.
"""

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

from app.speech.sentences import split_sentences


@dataclass(frozen=True)
class Chunk:
    id: str  # stable: "<doc-stem>#<section-slug>[-<n>]"
    source: str  # file name, e.g. "fees-and-payments.md"
    title: str  # document title (the "# " heading)
    section: str  # section heading (the "## " heading)
    text: str  # the passage itself
    metadata: dict[str, str] = field(default_factory=dict)

    @property
    def embed_text(self) -> str:
        return f"{self.title} > {self.section}\n{self.text}"

    @property
    def citation(self) -> str:
        return f"{self.source} > {self.section}"


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "section"


def _windows(sentences: list[str], max_chars: int, overlap: int) -> list[str]:
    """Greedy windows of whole sentences, each at most ~max_chars, repeating the last
    `overlap` sentences of a window at the start of the next one."""
    out: list[str] = []
    start = 0
    while start < len(sentences):
        end, size = start, 0
        while end < len(sentences) and (end == start or size + len(sentences[end]) <= max_chars):
            size += len(sentences[end]) + 1
            end += 1
        out.append(" ".join(sentences[start:end]))
        if end >= len(sentences):
            break
        start = max(end - overlap, start + 1)
    return out


def _unique(chunk_id: str, seen: set[str]) -> str:
    """A repeated heading ("## Notes" twice) or one that slugifies like a window suffix
    ("## Long 2" next to a split "## Long") would reuse an id. The retriever keys chunks by
    id and Chroma rejects duplicate ids, so the later chunk gets a "~2", "~3" tag instead."""
    candidate, n = chunk_id, 1
    while candidate in seen:
        n += 1
        candidate = f"{chunk_id}~{n}"
    seen.add(candidate)
    return candidate


def chunk_markdown(
    markdown: str, source: str, *, max_chars: int = 600, overlap_sentences: int = 1
) -> list[Chunk]:
    title = Path(source).stem.replace("-", " ").capitalize()
    sections: list[tuple[str, list[str]]] = []
    current: tuple[str, list[str]] | None = None
    for line in markdown.splitlines():
        if line.lstrip().startswith("<!--"):
            continue  # editor notes are not knowledge
        if line.startswith("# "):
            title = line[2:].strip()
        elif line.startswith("## "):
            current = (line[3:].strip(), [])
            sections.append(current)
        elif line.strip():
            if current is None:
                current = ("Overview", [])
                sections.append(current)
            current[1].append(line.strip())

    stem = Path(source).stem
    chunks: list[Chunk] = []
    seen: set[str] = set()
    for heading, lines in sections:
        body = " ".join(lines)
        if not body:
            continue
        sentences = split_sentences(body)
        parts = _windows(sentences, max_chars, overlap_sentences)
        for i, part in enumerate(parts):
            suffix = f"-{i + 1}" if len(parts) > 1 else ""
            chunk_id = _unique(f"{stem}#{slugify(heading)}{suffix}", seen)
            chunks.append(Chunk(
                id=chunk_id, source=source, title=title, section=heading, text=part,
            ))
    return chunks


def load_directory(path: str | Path, **chunk_kwargs: int) -> list[Chunk]:
    root = Path(path)
    if not root.is_dir():
        return []
    chunks: list[Chunk] = []
    for file in sorted(root.glob("*.md")):
        chunks.extend(chunk_markdown(file.read_text(encoding="utf-8"), file.name, **chunk_kwargs))
    return chunks


def fingerprint(chunks: list[Chunk], model_id: str) -> str:
    """Changes whenever any chunk or the embedding model changes, so the index knows when
    it must be rebuilt instead of serving stale vectors."""
    h = hashlib.sha256(model_id.encode())
    for c in chunks:
        h.update(c.id.encode())
        h.update(c.embed_text.encode())
    return h.hexdigest()[:16]
