"""Chunked ingestion, query preparation, and hybrid message retrieval with RRF."""

import argparse
import json
import logging
import os
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from pathlib import Path
from time import perf_counter

from lib.chunking import Chunker
from lib.corpus import normalize_message
from lib.fusion import reciprocal_rank_fusion
from lib.inverted_index import InvertedIndex
from lib.query import QueryPlan, QueryProcessor
from lib.phases import SearchPhases, SearchPhaseTimeout, with_search_deadline
from lib.reranking import CrossEncoderReranker
from lib.timing import log_duration
from lib.search_utils import (
    DEFAULT_BATCH_SIZE, DEFAULT_CANDIDATE_LIMIT, DEFAULT_RRF_K,
    DEFAULT_SEARCH_LIMIT, SEARCH_MODES, ENHANCEMENT_METHODS, RERANK_METHODS,
    BatchSearchOptions, EnhancementMethod, RerankMethod, RRFOptions,
    SearchMethod, SearchOptions, SearchTimeoutConfig, tokenize, validate_search,
)
from lib.semantic_search import SemanticSearch


class SearchIndex:
    def __init__(self, keyword: InvertedIndex | None, semantic: SemanticSearch | None, *,
                 chunker: Chunker | None = None, processor: QueryProcessor | None = None,
                 reranker: CrossEncoderReranker | None = None, timeouts: SearchTimeoutConfig | None = None):
        self.timeouts = timeouts or SearchTimeoutConfig()
        self.keyword = keyword
        self.semantic = semantic
        self.chunker = chunker or Chunker()
        self.processor = processor or QueryProcessor()
        self.reranker = reranker or CrossEncoderReranker()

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

    def _prepare_query(self, query, method, phases):
        if not query.strip() or method is None:
            return self.processor.prepare(query, method=method)
        try:
            with phases.phase("llm_generation") as event:
                plan = self.processor.prepare(query, method=method)
                if plan.enhancement.get("status") == "unavailable":
                    event["status"] = "fallback"
                return plan
        except SearchPhaseTimeout as exc:
            if exc.phase != "llm_generation":
                raise
            return QueryPlan(query, query, " ".join(tokenize(query)), query, {}, [], {
                "status": "timed_out", "phase": exc.phase, "error": str(exc),
            })

    def _check_backends(self, method):
        if method.uses_keyword and self.keyword is None:
            raise RuntimeError("keyword backend is required")
        if method.uses_semantic and self.semantic is None:
            raise RuntimeError("semantic backend is required")

    def _retrieve(self, plan, options, phases):
        keyword, semantic = [], []
        vector = None
        if options.uses_semantic:
            with phases.phase("embedding"):
                vector = self.semantic.embed_query(plan.semantic)
        with phases.phase("retrieval"):
            if options.uses_keyword:
                keyword = self.keyword.search(plan.keyword, options.candidate_depth, include_chunks=True)
            if options.uses_semantic:
                semantic = self.semantic.search_by_vector(vector, options.candidate_depth, include_chunks=True)
        if options.method == SearchMethod.HYBRID:
            with phases.phase("fusion"):
                return reciprocal_rank_fusion(
                    {"keyword": keyword, "semantic": semantic}, k=options.fusion.k,
                    weights=options.fusion.weights, limit=options.candidate_depth,
                )
        return keyword if options.method == SearchMethod.KEYWORD else semantic

    @log_duration("search", include_in_result=True)
    @with_search_deadline
    def search(self, query: str, options: SearchOptions | None = None):
        options = options if options is not None else SearchOptions()
        if not isinstance(options, SearchOptions):
            raise ValueError("options must be SearchOptions")
        validate_search(query, options.limit)
        should_search = options.limit > 0 and bool(tokenize(query))
        if should_search:
            self._check_backends(options.method)
        phases = SearchPhases(self.timeouts)
        method = options.enhancement if should_search else None
        plan = self._prepare_query(query, method, phases)
        results = []
        if should_search:
            results = self._retrieve(plan, options, phases)
            if options.rerank == RerankMethod.CROSS_ENCODER:
                with phases.phase("reranking"):
                    results = self.reranker.rerank(plan.corrected, results, limit=options.limit)
            else:
                results = results[:options.limit]
        if options.explain:
            return {"query": plan.to_dict(), "results": results, "phases": phases.events}
        return results

    def _rerank_group(self, group, starts, options):
        began = perf_counter()
        phases = SearchPhases(self.timeouts)
        with phases.phase("reranking", scope="batch"):
            results = self.reranker.rerank_batch([
                (response["query"]["corrected"], response["results"]) for response in group
            ], limit=options.limit)
        completed = perf_counter()
        for response, hits, started in zip(group, results, starts):
            response["phases"].extend(event.copy() for event in phases.events)
            response["retrieval_duration_ms"] = response["duration_ms"]
            response["rerank_batch_duration_ms"] = round((completed - began) * 1000, 3)
            response["duration_ms"] = round((completed - started) * 1000, 3)
            response["results"] = hits

    @log_duration("batch_search", include_in_result=True)
    @with_search_deadline
    def search_batch(self, queries: list[str], options: BatchSearchOptions | None = None) -> dict:
        options = options if options is not None else BatchSearchOptions()
        if not isinstance(options, BatchSearchOptions):
            raise ValueError("options must be BatchSearchOptions")
        if not isinstance(queries, list):
            raise ValueError("queries must be a list of strings")
        for query in queries:
            validate_search(query, options.search.limit)
        search = options.search
        request = replace(search, explain=True, rerank=None)
        if search.rerank is not None:
            request = replace(request, limit=search.candidate_depth)
        responses = []
        for start in range(0, len(queries), options.batch_size):
            group, starts = [], []
            for query in queries[start:start + options.batch_size]:
                starts.append(perf_counter())
                group.append(self.search(query, request))
            if search.rerank == RerankMethod.CROSS_ENCODER:
                self._rerank_group(group, starts, search)
            responses.extend(group)
        return {"results": responses}


@contextmanager
def open_search_index(method: SearchMethod):
    method = SearchMethod(method)
    with ExitStack() as stack:
        keyword = semantic = None
        if method.uses_keyword:
            keyword = stack.enter_context(InvertedIndex(
                os.environ.get("TANTIVY_INDEX_PATH", "data/tantivy"), read_only=True,
            ))
        if method.uses_semantic:
            semantic = stack.enter_context(SemanticSearch())
        yield SearchIndex(keyword, semantic)


def read_batch_queries(path: str | Path) -> list[tuple[str, str]]:
    records, seen = [], set()
    with Path(path).open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                query = item if isinstance(item, str) else item["query"]
                query_id = str(line_number) if isinstance(item, str) else item.get("id", str(line_number))
                validate_search(query, 0)
                if not isinstance(query_id, str) or not query_id.strip() or query_id in seen:
                    raise ValueError("query IDs must be unique nonempty strings")
            except (ValueError, KeyError, TypeError):
                raise ValueError(f"{path}:{line_number}: invalid batch query") from None
            seen.add(query_id)
            records.append((query_id, query))
    return records


def _cli_search_options(args):
    enhancement = EnhancementMethod.optional(args.enhancement_method)
    if args.enhancement_method is None:
        enhancement = EnhancementMethod.from_flags(
            correct=not args.no_spell_correction, rewrite=not args.no_rewrite,
        )
    rerank = RerankMethod.CROSS_ENCODER if args.rerank else RerankMethod.optional(args.rerank_method)
    return SearchOptions(
        method=SearchMethod(args.mode), limit=args.limit, candidate_limit=args.candidate_limit,
        fusion=RRFOptions(args.rrf_k, args.keyword_weight, args.semantic_weight),
        enhancement=enhancement, rerank=rerank, explain=True,
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Search messages with declared retrieval and enhancement methods")
    parser.add_argument("mode", choices=SEARCH_MODES)
    parser.add_argument("query", nargs="?")
    parser.add_argument("--batch-file", type=Path, help="JSONL query strings or {id, query} objects")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--rerank", action="store_true", help="alias for --rerank-method cross_encoder")
    parser.add_argument("--rerank-method", choices=RERANK_METHODS)
    parser.add_argument("--enhancement-method", choices=ENHANCEMENT_METHODS)
    parser.add_argument("--limit", type=int, default=DEFAULT_SEARCH_LIMIT)
    parser.add_argument("--candidate-limit", type=int, default=DEFAULT_CANDIDATE_LIMIT)
    parser.add_argument("--rrf-k", type=float, default=DEFAULT_RRF_K)
    parser.add_argument("--keyword-weight", type=float, default=1)
    parser.add_argument("--semantic-weight", type=float, default=1)
    parser.add_argument("--no-spell-correction", action="store_true")
    parser.add_argument("--no-rewrite", action="store_true")
    parser.add_argument("--explain", action="store_true")
    args = parser.parse_args()
    if (args.query is None) == (args.batch_file is None):
        parser.error("provide a query or --batch-file, but not both")
    if args.enhancement_method is not None and (args.no_spell_correction or args.no_rewrite):
        parser.error("use --enhancement-method or the legacy enhancement flags, not both")
    if args.rerank_method is not None and args.rerank:
        parser.error("use --rerank-method or --rerank, not both")
    try:
        options = _cli_search_options(args)
        batch_options = BatchSearchOptions(options, args.batch_size)
        records = read_batch_queries(args.batch_file) if args.batch_file is not None else None
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    try:
        with open_search_index(options.method) as index:
            if records is not None:
                result = index.search_batch([query for _, query in records], batch_options)
                for (query_id, _), response in zip(records, result["results"]):
                    response["query_id"] = query_id
                    if not args.explain:
                        response["query"] = response["query"]["original"]
            else:
                result = index.search(args.query, options)
                if not args.explain:
                    result.pop("query", None)
            print(json.dumps(result, ensure_ascii=False, indent=2))
    except SearchPhaseTimeout as exc:
        parser.exit(1, json.dumps({"error": exc.to_dict()}) + "\n")


if __name__ == "__main__":
    main()
