"""Chunked ingestion, query preparation, and hybrid message retrieval with RRF."""

import argparse
import json
import logging
import os
from contextlib import ExitStack
from math import isfinite

from lib.chunking import Chunker
from lib.corpus import normalize_message
from lib.fusion import reciprocal_rank_fusion
from lib.inverted_index import InvertedIndex
from lib.query import QueryProcessor
from lib.timing import log_duration
from lib.search_utils import DEFAULT_SEARCH_LIMIT, tokenize, validate_search
from lib.semantic_search import SemanticSearch


class SearchIndex:
    def __init__(self, keyword: InvertedIndex | None, semantic: SemanticSearch | None, *,
                 chunker: Chunker | None = None, processor: QueryProcessor | None = None):
        self.keyword = keyword
        self.semantic = semantic
        self.chunker = chunker or Chunker()
        self.processor = processor or QueryProcessor()

    def add_document(self, document: dict) -> None:
        if self.keyword is None or self.semantic is None:
            raise RuntimeError("ingestion requires both keyword and semantic backends")
        document = normalize_message(document)
        chunks = self.chunker.split(document["content"], embed=self.semantic.embedder.document)
        # Each backend replaces all chunks atomically; replay repairs partial writes
        # between the two independent stores.
        self.semantic.add_document(document, chunks=chunks)
        self.keyword.add_document(document, chunks=chunks)

    def remove_document(self, document_id: str) -> bool:
        if self.keyword is None or self.semantic is None:
            raise RuntimeError("deletion requires both keyword and semantic backends")
        semantic_removed = self.semantic.remove_document(document_id)
        keyword_removed = self.keyword.remove_document(document_id)
        return semantic_removed or keyword_removed

    def prepare_query(self, query: str, *, correct=True, rewrite=True):
        return self.processor.prepare(query, correct=correct, rewrite=rewrite)

    @log_duration("search", include_in_result=True)
    def search(self, query: str, limit: int = DEFAULT_SEARCH_LIMIT, *, mode="hybrid",
               candidate_limit: int = 50, rrf_k: float = 60, keyword_weight: float = 1,
               semantic_weight: float = 1, correct=True, rewrite=True, explain=False):
        validate_search(query, limit)
        if mode not in ("keyword", "semantic", "hybrid"):
            raise ValueError("mode must be keyword, semantic, or hybrid")
        if type(candidate_limit) is not int or candidate_limit < 1:
            raise ValueError("candidate_limit must be a positive integer")
        if not isfinite(rrf_k) or rrf_k <= 0:
            raise ValueError("RRF k must be finite and positive")
        if any(not isfinite(weight) or weight < 0 for weight in (keyword_weight, semantic_weight)):
            raise ValueError("retrieval weights must be finite and nonnegative")
        if mode == "hybrid" and keyword_weight + semantic_weight == 0:
            raise ValueError("at least one retrieval weight must be positive")
        should_search = limit > 0 and bool(tokenize(query))
        if should_search:
            if mode in ("keyword", "hybrid") and self.keyword is None:
                raise RuntimeError("keyword backend is required")
            if mode in ("semantic", "hybrid") and self.semantic is None:
                raise RuntimeError("semantic backend is required")
        plan = self.prepare_query(query, correct=correct and should_search, rewrite=rewrite and should_search)
        results = []
        if should_search:
            depth = max(limit, candidate_limit) if mode == "hybrid" else limit
            keyword, semantic = [], []
            if mode in ("keyword", "hybrid") and (mode != "hybrid" or keyword_weight > 0):
                keyword = self.keyword.search(plan.keyword, depth, include_chunks=True)
            if mode in ("semantic", "hybrid") and (mode != "hybrid" or semantic_weight > 0):
                semantic = self.semantic.search(plan.semantic, depth, include_chunks=True)
            if mode == "hybrid":
                results = reciprocal_rank_fusion(
                    {"keyword": keyword, "semantic": semantic}, k=rrf_k,
                    weights={"keyword": keyword_weight, "semantic": semantic_weight}, limit=limit,
                )
            else:
                results = keyword if mode == "keyword" else semantic
        return {"query": plan.to_dict(), "results": results} if explain else results


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Search messages with correction, rewriting, and hybrid RRF")
    parser.add_argument("mode", choices=("keyword", "semantic", "hybrid"))
    parser.add_argument("query")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--candidate-limit", type=int, default=50)
    parser.add_argument("--rrf-k", type=float, default=60)
    parser.add_argument("--keyword-weight", type=float, default=1)
    parser.add_argument("--semantic-weight", type=float, default=1)
    parser.add_argument("--no-spell-correction", action="store_true")
    parser.add_argument("--no-rewrite", action="store_true")
    parser.add_argument("--explain", action="store_true")
    args = parser.parse_args()
    if args.limit < 0 or args.candidate_limit < 1:
        parser.error("--limit must be nonnegative and --candidate-limit must be positive")
    if not isfinite(args.rrf_k) or args.rrf_k <= 0:
        parser.error("--rrf-k must be finite and positive")
    if any(not isfinite(weight) or weight < 0 for weight in (args.keyword_weight, args.semantic_weight)):
        parser.error("weights must be finite and nonnegative")
    if args.mode == "hybrid" and args.keyword_weight + args.semantic_weight == 0:
        parser.error("at least one weight must be positive")
    with ExitStack() as stack:
        path = os.environ.get("TANTIVY_INDEX_PATH", "data/tantivy")
        keyword = semantic = None
        if args.mode in ("keyword", "hybrid"):
            keyword = stack.enter_context(InvertedIndex(path, read_only=True))
        if args.mode in ("semantic", "hybrid"):
            semantic = stack.enter_context(SemanticSearch())
        result = SearchIndex(keyword, semantic).search(
            args.query, args.limit, mode=args.mode, candidate_limit=args.candidate_limit,
            rrf_k=args.rrf_k, keyword_weight=args.keyword_weight, semantic_weight=args.semantic_weight,
            correct=not args.no_spell_correction, rewrite=not args.no_rewrite, explain=True,
        )
        if not args.explain:
            result.pop("query", None)
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
