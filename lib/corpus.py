"""Message corpus contract, client lookup metadata, and JSONL import."""

import argparse
import json
import os
from contextlib import ExitStack
from pathlib import Path
from uuid import UUID


def _uuid(document: dict, field: str) -> str:
    value = document.get(field)
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a UUID string")
    try:
        return str(UUID(value))
    except ValueError:
        raise ValueError(f"{field} must be a UUID string") from None


def normalize_message(message: dict) -> dict:
    """Validate routing metadata and derive a stable, scoped search document ID.

    Input matches the fields of DirectMessageItem or MessageItem, with an
    explicit message_type discriminator. Extra JSON metadata is retained.
    """
    if not isinstance(message, dict):
        raise ValueError("message must be a JSON object")
    if not isinstance(message.get("content"), str):
        raise ValueError("message content must be a string")
    kind = message.get("message_type")
    if kind == "direct_message":
        fields = ("dm_id", "message_id", "author_id", "receiver_id")
        forbidden = ("server_id", "channel_id")
        scope = ("dm_id", "message_id")
    elif kind == "channel_message":
        fields = ("server_id", "channel_id", "message_id", "author_id")
        forbidden = ("dm_id", "receiver_id")
        scope = ("server_id", "channel_id", "message_id")
    else:
        raise ValueError("message_type must be direct_message or channel_message")
    if any(field in message for field in forbidden):
        raise ValueError("message contains routing metadata for a different message type")
    document = message.copy()
    for field in fields:
        document[field] = _uuid(message, field)
    document_id = ":".join((kind, *(document[field] for field in scope)))
    if "id" in message and message["id"] != document_id:
        raise ValueError("id does not match the message type and lookup identifiers")
    document["id"] = document_id
    # Reject non-JSON metadata and nonfinite numbers before writing either index.
    try:
        json.dumps(document, allow_nan=False)
    except (TypeError, ValueError):
        raise ValueError("message metadata must be finite JSON values") from None
    return document


def client_fetch(message: dict) -> dict:
    """Return the existing gRPC method and request needed to fetch a search hit.

    The client supplies its authenticated session; search metadata is not proof
    of permission to read a message.
    """
    document = normalize_message(message)
    if document["message_type"] == "direct_message":
        return {
            "method": "dms.v1.DMService/GetMessage",
            "request": {"item": {field: document[field] for field in ("dm_id", "message_id")}},
        }
    return {
        "method": "servers.v1.ServerService/GetMessage",
        "request": {
            field: document[field] for field in ("server_id", "channel_id", "message_id")
        },
    }


def read_corpus(path: str | Path) -> list[dict]:
    """Validate the entire JSONL corpus before importing; line numbers identify errors."""
    documents = []
    ids = set()
    with Path(path).open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                document = normalize_message(json.loads(line))
                if document["id"] in ids:
                    raise ValueError("duplicate message in corpus")
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from None
            ids.add(document["id"])
            documents.append(document)
    return documents


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate or index a message JSONL corpus")
    parser.add_argument("path", type=Path)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--keyword-only", action="store_true", help="index without Postgres or embeddings")
    args = parser.parse_args()
    try:
        documents = read_corpus(args.path)
    except (OSError, UnicodeError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    if args.validate_only:
        print(f"Validated {len(documents)} messages")
        return

    from lib.chunking import Chunker
    from lib.search_utils import ChunkConfig
    from lib.inverted_index import InvertedIndex
    from lib.search import SearchIndex
    from lib.semantic_search import SemanticSearch

    with ExitStack() as stack:
        keyword = stack.enter_context(InvertedIndex(
            os.environ.get("TANTIVY_INDEX_PATH", "data/tantivy"),
            chunker=Chunker(ChunkConfig(strategy="fixed")),
        ))
        index = keyword
        if not args.keyword_only:
            index = SearchIndex(keyword, stack.enter_context(SemanticSearch()))
        for document in documents:
            index.add_document(document)
    print(f"Indexed {len(documents)} messages")


if __name__ == "__main__":
    main()
