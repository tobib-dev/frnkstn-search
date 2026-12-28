"""Graded, message-level retrieval evaluation against explicit relevance labels."""

import argparse
import json
import logging
from dataclasses import dataclass, replace
from math import isfinite, log2
from pathlib import Path
from statistics import mean

from lib.search import open_search_index
from lib.search_utils import (
    DEFAULT_BATCH_SIZE, DEFAULT_CANDIDATE_LIMIT, DEFAULT_EVAL_PATH,
    EVAL_CUTOFFS, MAX_RELEVANCE_GRADE, SEARCH_MODES, BatchSearchOptions,
    EnhancementMethod, EvaluationOptions, RerankMethod, SearchMethod, SearchOptions, validate_search,
)
from lib.timing import log_duration


def _validate_relevance(relevance: dict) -> None:
    if not isinstance(relevance, dict):
        raise ValueError("relevance must map message IDs to integer grades")
    for document_id, grade in relevance.items():
        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError("relevance IDs must be nonempty strings")
        if type(grade) is not int or not 0 <= grade <= MAX_RELEVANCE_GRADE:
            raise ValueError(f"relevance grades must be integers from 0 to {MAX_RELEVANCE_GRADE}")


@dataclass(frozen=True)
class EvaluationCase:
    id: str
    query: str
    relevance: dict[str, int]

    def __post_init__(self):
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("evaluation ID must be a nonempty string")
        validate_search(self.query, 0)
        if not self.query.strip():
            raise ValueError("evaluation query must be nonempty")
        _validate_relevance(self.relevance)


def read_evaluation_cases(path: str | Path) -> list[EvaluationCase]:
    cases, seen = [], set()
    with Path(path).open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                case = EvaluationCase(item["id"], item["query"], item["relevance"])
                if case.id in seen:
                    raise ValueError("duplicate evaluation ID")
            except (TypeError, KeyError, ValueError) as exc:
                raise ValueError(f"{path}:{line_number}: invalid evaluation case ({type(exc).__name__})") from None
            seen.add(case.id)
            cases.append(case)
    if not cases:
        raise ValueError("evaluation requires at least one query")
    return cases


def _cutoffs(values) -> tuple[int, ...]:
    values = tuple(values)
    if not values or any(type(value) is not int or value < 1 for value in values):
        raise ValueError("evaluation cutoffs must be positive integers")
    return tuple(sorted(set(values)))


def ranking_metrics(ids: list[str], relevance: dict[str, int], k: int) -> dict[str, float]:
    """Duplicates occupy rank positions but receive no additional relevance credit."""
    _cutoffs((k,))
    _validate_relevance(relevance)
    positives = sum(grade > 0 for grade in relevance.values())
    seen, relevant = set(), 0
    reciprocal_rank = average_precision = dcg = 0.0
    for rank, document_id in enumerate(ids[:k], 1):
        grade = relevance.get(document_id, 0) if document_id not in seen else 0
        seen.add(document_id)
        if grade > 0:
            relevant += 1
            reciprocal_rank = reciprocal_rank or 1 / rank
            average_precision += relevant / rank
        dcg += (2 ** grade - 1) / log2(rank + 1)
    ideal = sorted(relevance.values(), reverse=True)[:k]
    idcg = sum((2 ** grade - 1) / log2(rank + 1) for rank, grade in enumerate(ideal, 1))
    return {
        f"precision@{k}": relevant / k,
        f"recall@{k}": relevant / positives if positives else 0.0,
        f"mrr@{k}": reciprocal_rank,
        f"ap@{k}": average_precision / min(positives, k) if positives else 0.0,
        f"ndcg@{k}": dcg / idcg if idcg else 0.0,
    }


def _percentile(values: list[float], fraction: float):
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def evaluate_results(cases: list[EvaluationCase], responses, *, cutoffs=EVAL_CUTOFFS) -> dict:
    cutoffs = _cutoffs(cutoffs)
    if not cases or len({case.id for case in cases}) != len(cases):
        raise ValueError("evaluation queries must be nonempty with unique IDs")
    if isinstance(responses, dict):
        responses = responses.get("results")
    if not isinstance(responses, list) or len(responses) != len(cases):
        raise ValueError("one search response is required for every evaluation query")
    if any(not isinstance(response, dict) for response in responses):
        raise ValueError("invalid evaluation search response")
    if any("query_id" in response for response in responses):
        by_id = {response.get("query_id"): response for response in responses}
        if len(by_id) != len(cases) or set(by_id) != {case.id for case in cases}:
            raise ValueError("result query IDs must exactly match evaluation IDs")
        responses = [by_id[case.id] for case in cases]
    rows, durations, statuses = [], [], {}
    for case, response in zip(cases, responses):
        query = response.get("query")
        original = query.get("original") if isinstance(query, dict) else query
        if original != case.query:
            raise ValueError("result query text does not match evaluation case")
        hits = response.get("results")
        if not isinstance(hits, list) or any(
            not isinstance(hit, dict) or not isinstance(hit.get("id"), str) or not hit["id"].strip()
            for hit in hits
        ):
            raise ValueError("search results must contain message IDs")
        ids = [hit["id"] for hit in hits]
        metrics = {}
        for k in cutoffs:
            metrics.update(ranking_metrics(ids, case.relevance, k))
        duration = response.get("duration_ms")
        if duration is not None:
            if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not isfinite(duration) or duration < 0:
                raise ValueError("result duration must be finite and nonnegative")
            durations.append(duration)
        status = query.get("enhancement", {}).get("status", "unknown") if isinstance(query, dict) else "unknown"
        statuses[status] = statuses.get(status, 0) + 1
        rows.append({"id": case.id, "query": case.query, "metrics": metrics,
                     "duration_ms": duration, "retrieved_ids": ids[:max(cutoffs)]})
    aggregate = {}
    for key in rows[0]["metrics"]:
        name = key.replace("ap@", "map@") if key.startswith("ap@") else key
        aggregate[name] = mean(row["metrics"][key] for row in rows)
    return {
        "query_count": len(cases), "cutoffs": list(cutoffs), "metrics": aggregate,
        "latency_ms": {"count": len(durations), "mean": mean(durations) if durations else None,
                       "p50": _percentile(durations, 0.5), "p95": _percentile(durations, 0.95)},
        "enhancement_status": statuses, "per_query": rows,
    }


@log_duration("search_evaluation", include_in_result=True)
def run_evaluation(index, cases: list[EvaluationCase], options: EvaluationOptions | None = None) -> dict:
    options = options if options is not None else EvaluationOptions()
    if not isinstance(options, EvaluationOptions):
        raise ValueError("options must be EvaluationOptions")
    if not cases or len({case.id for case in cases}) != len(cases):
        raise ValueError("evaluation queries must be nonempty with unique IDs")
    search = replace(options.search, limit=max(options.cutoffs), explain=True)
    batch = index.search_batch(
        [case.query for case in cases], BatchSearchOptions(search, options.batch_size),
    )
    if len(batch["results"]) != len(cases):
        raise ValueError("search returned an unexpected number of query responses")
    for case, response in zip(cases, batch["results"]):
        response["query_id"] = case.id
    report = evaluate_results(cases, batch, cutoffs=options.cutoffs)
    report["search_duration_ms"] = batch["duration_ms"]
    report["configuration"] = {
        "mode": search.method.value, "rerank": search.rerank is not None,
        "enhance": search.enhancement is not None, "candidate_limit": search.candidate_limit,
        "rerank_method": search.rerank.value if search.rerank is not None else None,
        "enhancement_method": search.enhancement.value if search.enhancement is not None else None,
    }
    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Evaluate message retrieval using graded relevance judgments")
    parser.add_argument("--queries", type=Path, default=DEFAULT_EVAL_PATH)
    parser.add_argument("--mode", choices=SEARCH_MODES, default="hybrid")
    parser.add_argument("--cutoffs", type=int, nargs="+", default=EVAL_CUTOFFS)
    parser.add_argument("--candidate-limit", type=int, default=DEFAULT_CANDIDATE_LIMIT)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--rerank", action="store_true")
    parser.add_argument("--compare", action="store_true", help="compare retrieval with and without reranking")
    parser.add_argument("--enhance", action="store_true", help="enable live OpenRouter query enhancement")
    parser.add_argument("--results-file", type=Path, help="evaluate saved batch search JSON without accessing indexes")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.rerank and args.compare:
        parser.error("--rerank and --compare are mutually exclusive")
    if args.results_file and (args.rerank or args.compare or args.enhance):
        parser.error("--results-file evaluates existing results; do not combine it with search flags")
    if args.batch_size < 1 or args.candidate_limit < 1:
        parser.error("batch size and candidate limit must be positive")
    try:
        cases = read_evaluation_cases(args.queries)
        cutoffs = _cutoffs(args.cutoffs)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.results_file:
        report = evaluate_results(cases, json.loads(args.results_file.read_text()), cutoffs=cutoffs)
    else:
        search = SearchOptions(
            method=SearchMethod(args.mode), candidate_limit=args.candidate_limit,
            enhancement=EnhancementMethod.OPENROUTER if args.enhance else None,
            rerank=RerankMethod.CROSS_ENCODER if args.rerank else None, explain=True,
        )
        options = EvaluationOptions(search=search, cutoffs=cutoffs, batch_size=args.batch_size)
        with open_search_index(search.method) as index:
            if args.compare:
                baseline = run_evaluation(index, cases, options)
                reranked = run_evaluation(index, cases, replace(
                    options, search=replace(search, rerank=RerankMethod.CROSS_ENCODER),
                ))
                report = {"baseline": baseline, "reranked": reranked, "metric_delta": {
                    key: reranked["metrics"][key] - value for key, value in baseline["metrics"].items()
                }}
            else:
                report = run_evaluation(index, cases, options)
    encoded = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n")
    else:
        print(encoded)


if __name__ == "__main__":
    main()
