"""Word windows and sentence-embedding topic boundaries with character offsets."""

import re
from dataclasses import asdict, dataclass
from math import isfinite
from typing import Callable

import numpy as np

from lib.search_utils import ChunkConfig


@dataclass(frozen=True)
class Chunk:
    index: int
    start: int
    end: int
    text: str

    def to_dict(self):
        return asdict(self)


def validate_chunks(text: str, chunks: list[Chunk]) -> None:
    if not chunks:
        raise ValueError("a document must have at least one chunk")
    previous_end = 0
    for index, chunk in enumerate(chunks):
        if (chunk.index != index or not 0 <= chunk.start <= chunk.end <= len(text)
                or chunk.text != text[chunk.start:chunk.end]
                or chunk.start > previous_end and text[previous_end:chunk.start].strip()
                or index > 0 and chunk.end <= previous_end):
            raise ValueError("chunks must cover the source text in order with valid offsets")
        previous_end = chunk.end
    if text[previous_end:].strip():
        raise ValueError("chunks must cover the full source text")


def _unit_vector(value):
    vector = np.asarray(value, dtype=np.float32)
    if vector.ndim != 1 or not np.isfinite(vector).all() or not np.any(vector):
        raise RuntimeError("semantic chunking requires finite, nonzero sentence embeddings")
    norm = float(np.linalg.norm(vector))
    if not isfinite(norm) or norm == 0:
        raise RuntimeError("invalid sentence embedding norm")
    return vector / norm


def _find_sentence_ends(text: str, words: list[re.Match[str]]) -> list[int]:
    """Return word indices after punctuation, newlines, and the final word."""
    ends = []
    for i, word in enumerate(words, 1):
        gap = text[word.end():words[i].start()] if i < len(words) else ""
        if i == len(words) or re.search(r"[.!?][\"')\]]*$", word.group()) or "\n" in gap:
            ends.append(i)
    return ends


def _sentence_units(
    text: str, words: list[re.Match[str]], sentence_ends: list[int], max_words: int,
) -> list[tuple[int, str]]:
    """Split oversized sentences into bounded inputs for the embedding model."""
    units = []
    start = 0
    for end in sentence_ends:
        while start < end:
            stop = min(start + max_words, end)
            units.append((stop, text[words[start].start():words[stop - 1].end()]))
            start = stop
    return units


class Chunker:
    def __init__(self, config: ChunkConfig | None = None):
        self.config = config or ChunkConfig()

    def split(self, text: str, *, embed: Callable | None = None) -> list[Chunk]:
        if not isinstance(text, str):
            raise ValueError("chunk content must be a string")
        words = list(re.finditer(r"\S+", text))
        if len(words) <= self.config.min_words or (
            self.config.strategy == "fixed" and len(words) <= self.config.max_words
        ):
            return [Chunk(0, 0, len(text), text)]

        sentence_ends = _find_sentence_ends(text, words)
        topic_breaks = self._find_topic_breaks(text, words, sentence_ends, embed)
        return self._build_chunks(text, words, sentence_ends, sorted(topic_breaks))

    def _find_topic_breaks(
        self, text: str, words: list[re.Match[str]], sentence_ends: list[int],
        embed: Callable | None,
    ) -> set[int]:
        """Find boundaries where neighboring sentence embeddings change topic."""
        if self.config.strategy != "semantic" or len(sentence_ends) <= 1:
            return set()
        if embed is None:
            raise ValueError("semantic chunking requires a sentence embedding function")

        units = _sentence_units(text, words, sentence_ends, self.config.max_words)
        topic_breaks = set()
        previous = _unit_vector(embed(units[0][1]))
        for i in range(1, len(units)):
            current = _unit_vector(embed(units[i][1]))
            if previous.shape != current.shape:
                raise RuntimeError("sentence embedding dimensions changed")
            if float(np.dot(previous, current)) < self.config.similarity_threshold:
                topic_breaks.add(units[i - 1][0])
            previous = current
        return topic_breaks

    def _select_chunk_end(
        self, start: int, previous_end: int, word_count: int,
        sentence_ends: list[int], topic_breaks: list[int],
    ) -> int:
        """Prefer a topic change, then a sentence end, within the word budget."""
        end = min(start + self.config.max_words, word_count)
        if self.config.strategy == "fixed":
            return end

        lower_bound = max(previous_end, start + self.config.min_words - 1)
        candidates = [boundary for boundary in topic_breaks if lower_bound < boundary <= end]
        if candidates:
            return candidates[0]
        if end < word_count:
            natural = [boundary for boundary in sentence_ends if lower_bound < boundary <= end]
            if natural:
                return natural[-1]
        return end

    def _build_chunks(
        self, text: str, words: list[re.Match[str]],
        sentence_ends: list[int], topic_breaks: list[int],
    ) -> list[Chunk]:
        """Construct source slices and advance each window with overlap."""
        chunks = []
        start = previous_end = 0
        while start < len(words):
            end = self._select_chunk_end(start, previous_end, len(words), sentence_ends, topic_breaks)
            char_start = 0 if start == 0 else words[start].start()
            char_end = len(text) if end == len(words) else words[end - 1].end()
            chunks.append(Chunk(len(chunks), char_start, char_end, text[char_start:char_end]))
            if end == len(words):
                break
            previous_end = end
            start = max(start + 1, end - self.config.overlap_words)
        return chunks or [Chunk(0, 0, len(text), text)]


def chunk_hit(document: dict, chunk: dict, score: float) -> dict:
    return {"document": document, "chunk": chunk, "score": float(score)}


def collapse_hits(hits: list[dict], limit: int, *, include_chunks=False) -> list[dict]:
    """Keep the best chunk per message; callers provide hits ordered by score."""
    if limit == 0:
        return []
    results = []
    seen = set()
    for hit in hits:
        document = hit["document"]
        if document["id"] in seen:
            continue
        seen.add(document["id"])
        result = dict(document, score=hit["score"])
        if include_chunks:
            result["matched_chunk"] = hit["chunk"]
        results.append(result)
        if len(results) == limit:
            break
    return results
