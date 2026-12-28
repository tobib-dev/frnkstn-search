"""Shared search configuration, validation, and text normalization."""

import re
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

DEFAULT_SEARCH_LIMIT = 10
STOPWORDS_PATH = Path(__file__).resolve().parents[1] / "data" / "stopwords.txt"
STOPWORDS = frozenset(STOPWORDS_PATH.read_text(encoding="utf-8").casefold().split())
TOKEN_PATTERN = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)


@dataclass(frozen=True)
class ChunkConfig:
    strategy: str = "semantic"
    max_words: int = 160
    overlap_words: int = 32
    min_words: int = 40
    similarity_threshold: float = 0.65

    def __post_init__(self):
        if self.strategy not in ("fixed", "semantic"):
            raise ValueError("chunk strategy must be fixed or semantic")
        if type(self.max_words) is not int or self.max_words < 1:
            raise ValueError("max_words must be a positive integer")
        if type(self.overlap_words) is not int or not 0 <= self.overlap_words < self.max_words:
            raise ValueError("overlap_words must be between zero and max_words - 1")
        if type(self.min_words) is not int or not 1 <= self.min_words <= self.max_words:
            raise ValueError("min_words must be between one and max_words")
        if not isfinite(self.similarity_threshold) or not -1 <= self.similarity_threshold <= 1:
            raise ValueError("similarity_threshold must be between -1 and 1")


def tokenize(text: str) -> list[str]:
    return [term for term in TOKEN_PATTERN.findall(text.casefold()) if term not in STOPWORDS]


def validate_document(document: dict) -> None:
    if not isinstance(document, dict):
        raise ValueError("document must be a JSON object")
    if not isinstance(document.get("id"), str) or not document["id"].strip():
        raise ValueError("document id must be a nonempty string")
    if not isinstance(document.get("content"), str):
        raise ValueError("document content must be a string")


def validate_search(query: str, limit: int) -> None:
    if not isinstance(query, str):
        raise ValueError("query must be a string")
    if type(limit) is not int or limit < 0:
        raise ValueError("limit must be a nonnegative integer")
