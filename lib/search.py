"""Shared ingestion and a command-line search entry point."""

import argparse
import json
import os
from contextlib import ExitStack

from lib.corpus import normalize_message
from lib.inverted_index import InvertedIndex
from lib.semantic_search import SemanticSearch


class SearchIndex:
    def __init__(self, keyword: InvertedIndex, semantic: SemanticSearch):
        self.keyword = keyword
        self.semantic = semantic

    def add_document(self, document: dict) -> None:
        document = normalize_message(document)
        # Backend failures propagate so replay can repair a partial write.
        self.semantic.add_document(document)
        self.keyword.add_document(document)

    def remove_document(self, document_id: str) -> bool:
        semantic_removed = self.semantic.remove_document(document_id)
        keyword_removed = self.keyword.remove_document(document_id)
        return semantic_removed or keyword_removed


def main() -> None:
    parser = argparse.ArgumentParser(description="Search indexed messages")
    parser.add_argument("mode", choices=("keyword", "semantic"))
    parser.add_argument("query")
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be nonnegative")
    with ExitStack() as stack:
        if args.mode == "keyword":
            index = InvertedIndex(os.environ.get("TANTIVY_INDEX_PATH", "data/tantivy"), read_only=True)
        else:
            index = SemanticSearch()
        stack.enter_context(index)
        print(json.dumps(index.search(args.query, args.limit), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
