"""Grounded result generation, summaries, and question answering with citations."""

import argparse
import json
import logging
from dataclasses import replace
from time import perf_counter

from lib.corpus import client_fetch, normalize_message
from lib.openrouter import OpenRouterClient, OpenRouterError
from lib.phases import SearchPhases, SearchPhaseTimeout, with_search_deadline
from lib.search import open_search_index
from lib.search_utils import (
    CITATION_METADATA_FIELDS, DEFAULT_CANDIDATE_LIMIT, DEFAULT_SEARCH_LIMIT,
    ENHANCEMENT_METHODS, GENERATION_CITATION_PATTERN, GENERATION_METHODS,
    GENERATION_PROMPT, GENERATION_SCHEMA, INSUFFICIENT_EVIDENCE_TEXT,
    RERANK_METHODS, SEARCH_MODES, EnhancementMethod, GenerationConfig,
    GenerationMethod, GenerationOptions, SearchMethod,
    SearchOptions, validate_document, validate_search,
)
from lib.timing import log_duration


class GenerationError(OpenRouterError):
    """The model response could not be validated as a cited result."""


class ResultGenerator:
    def __init__(self, index, *, config: GenerationConfig | None = None, client=None):
        self.index = index
        self.timeouts = index.timeouts
        self.config = config or GenerationConfig()
        if not isinstance(self.config, GenerationConfig):
            raise ValueError("config must be GenerationConfig")
        self.client = client or OpenRouterClient(config=self.config.request)

    def _excerpt(self, hit, allowance):
        content = hit["content"]
        start = 0
        if len(content) > allowance:
            # Prefer the retrieved/reranked passage over a long message's prefix.
            rerank = hit.get("rerank")
            passage = rerank.get("passage") if isinstance(rerank, dict) else None
            if not isinstance(passage, str) or not passage or passage not in content:
                chunk = hit.get("matched_chunk")
                passage = chunk.get("text") if isinstance(chunk, dict) else None
            if isinstance(passage, str) and passage and passage in content:
                start = content.index(passage)
        end = min(len(content), start + allowance)
        return content[start:end], start, end

    def _sources(self, hits):
        sources, seen, characters = [], set(), 0
        for hit in hits:
            validate_document(hit)
            if hit["id"] in seen:
                continue
            seen.add(hit["id"])
            if not hit["content"].strip():
                continue
            remaining = self.config.max_context_chars - characters
            if len(sources) >= self.config.max_sources or remaining <= 0:
                break
            excerpt, start, end = self._excerpt(hit, min(remaining, self.config.max_source_chars))
            if not excerpt.strip():
                continue
            number = len(sources) + 1
            source = {"source": f"S{number}", "number": number, "marker": f"[{number}]",
                      "id": hit["id"], "content": excerpt, "start": start, "end": end,
                      "truncated": start > 0 or end < len(hit["content"]), "client_fetch": None}
            # Validate lookup IDs locally; never let the model construct client routes.
            if "message_type" in hit:
                document = normalize_message(hit)
                source.update({key: document[key] for key in CITATION_METADATA_FIELDS if key in document})
                source["client_fetch"] = client_fetch(document)
            sources.append(source)
            characters += len(excerpt)
        return sources

    def _payload(self, query, method, sources):
        return {
            "model": self.config.request.model,
            "messages": [{"role": "system", "content": GENERATION_PROMPT},
                         {"role": "user", "content": json.dumps({
                             "query": query, "task": method.value,
                             "requested_sections": (["answer"] if method.includes_answer else [])
                                                   + (["summary"] if method.includes_summary else []),
                             "sources": [{"id": source["source"], "content": source["content"]}
                                         for source in sources],
                         })}],
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "grounded_search_result", "strict": True, "schema": GENERATION_SCHEMA}},
            "provider": {"require_parameters": True}, "temperature": 0,
            "reasoning": {"effort": "none", "exclude": True},
            "max_tokens": self.config.request.max_tokens,
        }

    def _evidence(self, evidence, sources):
        if not isinstance(evidence, list) or not evidence or len(evidence) > self.config.max_sources:
            raise GenerationError("generation requires source evidence for every statement")
        citations, quotes = [], []
        for item in evidence:
            if not isinstance(item, dict) or set(item) != {"source", "quote"}:
                raise GenerationError("generation returned invalid evidence fields")
            key, quote = item["source"], item["quote"]
            if not isinstance(key, str) or key not in sources:
                raise GenerationError("generation cited an unknown source")
            source = sources[key]
            if (not isinstance(quote, str) or not quote.strip() or len(quote) > self.config.max_quote_chars
                    or quote not in source["content"]):
                raise GenerationError("generation evidence must be an exact quote from the supplied source")
            number = source["number"]
            if number not in citations:
                citations.append(number)
            start = source["start"] + source["content"].index(quote)
            quotes.append({"citation": number, "quote": quote, "start": start, "end": start + len(quote)})
        return {"citations": citations, "evidence": quotes}

    def _statements(self, items, sources):
        if not isinstance(items, list) or len(items) > self.config.max_statements:
            raise GenerationError("generation returned an invalid statement list")
        statements = []
        for item in items:
            if not isinstance(item, dict) or set(item) != {"text", "evidence"}:
                raise GenerationError("generation returned invalid statement fields")
            text = item["text"]
            if (not isinstance(text, str) or not text.strip() or len(text) > self.config.max_statement_chars
                    or GENERATION_CITATION_PATTERN.search(text)):
                raise GenerationError("generation returned invalid statement text")
            statements.append({"text": text.strip(), **self._evidence(item["evidence"], sources)})
        return statements

    def _validate(self, result, method, sources):
        if not isinstance(result, dict) or set(result) != set(GENERATION_SCHEMA["required"]):
            raise GenerationError("generation returned unexpected response fields")
        insufficient = result["insufficient_evidence"]
        if type(insufficient) is not bool:
            raise GenerationError("generation returned an invalid evidence status")
        lookup = {source["source"]: source for source in sources}
        answer = self._statements(result["answer"], lookup)
        summary = self._statements(result["summary"], lookup)
        if (not method.includes_answer and answer) or (not method.includes_summary and summary):
            raise GenerationError("generation returned a section excluded by the selected method")
        if not insufficient and ((method.includes_answer and not answer) or (method.includes_summary and not summary)):
            raise GenerationError("generation claimed support without supplying cited statements")
        used = {number for item in answer + summary for number in item["citations"]}
        return {"answer_statements": answer, "summary_statements": summary,
                "insufficient_evidence": insufficient,
                "citations": [dict(source) for source in sources if source["number"] in used]}

    def _request_result(self, query, method, sources):
        payload = self._payload(query, method, sources)
        for attempt in range(1, self.config.max_attempts + 1):
            result, model = self.client.request(payload)
            try:
                return self._validate(result, method, sources), model, attempt
            except GenerationError as exc:
                if attempt == self.config.max_attempts:
                    raise
                # Repair validation failures inside the same generation deadline.
                # Do not feed model prose back as instructions or log source text.
                payload = self._payload(query, method, sources)
                data = json.loads(payload["messages"][1]["content"])
                data["validation_error"] = str(exc)
                payload["messages"][1]["content"] = json.dumps(data)

    def _generation_phases(self, response):
        budget = self.timeouts.llm_generation_seconds
        if budget is None:
            return SearchPhases(self.timeouts)
        consumed = sum(event["duration_ms"] for event in response["phases"]
                       if event["phase"] == "llm_generation") / 1000
        if consumed >= budget:
            raise SearchPhaseTimeout("llm_generation", budget, consumed * 1000)
        return SearchPhases(replace(self.timeouts, llm_generation_seconds=budget - consumed))

    @staticmethod
    def _render(statements, *, bullets=False):
        lines = [item["text"] + " " + " ".join(f"[{number}]" for number in item["citations"])
                 for item in statements]
        return ("\n".join("- " + line for line in lines) if bullets else " ".join(lines)) or INSUFFICIENT_EVIDENCE_TEXT

    @log_duration("result_generation", include_in_result=True)
    @with_search_deadline
    def generate(self, query: str, options: GenerationOptions | None = None) -> dict:
        options = options if options is not None else GenerationOptions()
        if not isinstance(options, GenerationOptions):
            raise ValueError("options must be GenerationOptions")
        validate_search(query, options.search.limit)
        if not query.strip():
            raise ValueError("generation requires a nonempty query")
        response = self.index.search(query, replace(options.search, explain=True))
        started = perf_counter()
        sources = self._sources(response["results"])
        phases, model, attempts = None, None, 0
        if sources:
            phases = self._generation_phases(response)
            with phases.phase("llm_generation", scope="generation"):
                generated, model, attempts = self._request_result(query, options.method, sources)
            supported = bool(generated["answer_statements"] or generated["summary_statements"])
            status = ("partial" if supported else "insufficient_evidence") if generated["insufficient_evidence"] else "applied"
        else:
            generated = {"answer_statements": [], "summary_statements": [],
                         "citations": [], "insufficient_evidence": True}
            status = "no_results"
        return {
            **response, **generated,
            "answer": self._render(generated["answer_statements"]) if options.method.includes_answer else None,
            "summary": self._render(generated["summary_statements"], bullets=True) if options.method.includes_summary else None,
            "search_duration_ms": response["duration_ms"],
            "generation_duration_ms": round((perf_counter() - started) * 1000, 3),
            "phases": response["phases"] + (phases.events if phases is not None else []),
            "generation": {
                "provider": "openrouter", "requested_model": self.config.request.model, "model": model,
                "method": options.method.value, "status": status, "attempts": attempts,
                "context": {"source_count": len(sources), "included_ids": [source["id"] for source in sources],
                            "omitted_count": len({hit["id"] for hit in response["results"]}) - len(sources),
                            "truncated_ids": [source["id"] for source in sources if source["truncated"]],
                            "character_count": sum(len(source["content"]) for source in sources)},
            },
        }

    def answer(self, question: str, options: GenerationOptions | None = None) -> dict:
        options = options if options is not None else GenerationOptions()
        return self.generate(question, replace(options, method=GenerationMethod.ANSWER))

    def summarize(self, query: str, options: GenerationOptions | None = None) -> dict:
        options = options if options is not None else GenerationOptions()
        return self.generate(query, replace(options, method=GenerationMethod.SUMMARY))


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Generate cited answers and summaries from message search")
    parser.add_argument("query")
    parser.add_argument("--method", choices=GENERATION_METHODS, default=GenerationMethod.RESULT)
    parser.add_argument("--mode", choices=SEARCH_MODES, default=SearchMethod.HYBRID)
    parser.add_argument("--limit", type=int, default=DEFAULT_SEARCH_LIMIT)
    parser.add_argument("--candidate-limit", type=int, default=DEFAULT_CANDIDATE_LIMIT)
    parser.add_argument("--enhancement-method", choices=ENHANCEMENT_METHODS, default=EnhancementMethod.OPENROUTER)
    parser.add_argument("--rerank-method", choices=RERANK_METHODS, default="none")
    args = parser.parse_args()
    try:
        options = GenerationOptions(method=args.method, search=SearchOptions(
            method=args.mode, limit=args.limit, candidate_limit=args.candidate_limit,
            enhancement=args.enhancement_method, rerank=args.rerank_method,
        ))
    except ValueError as exc:
        parser.error(str(exc))
    try:
        with open_search_index(options.search.method) as index:
            result = ResultGenerator(index).generate(args.query, options)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    except SearchPhaseTimeout as exc:
        parser.exit(1, json.dumps({"error": exc.to_dict()}) + "\n")
    except OpenRouterError as exc:
        parser.exit(1, json.dumps({"error": {"type": type(exc).__name__, "message": str(exc)}}) + "\n")


if __name__ == "__main__":
    main()
