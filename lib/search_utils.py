"""Shared lexical-search defaults and text normalization."""

import re
from pathlib import Path

DEFAULT_SEARCH_LIMIT = 10
STOPWORDS_PATH = Path(__file__).resolve().parents[1] / "data" / "stopwords.txt"
STOPWORDS = frozenset(STOPWORDS_PATH.read_text(encoding="utf-8").casefold().split())
TOKEN_PATTERN = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)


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
