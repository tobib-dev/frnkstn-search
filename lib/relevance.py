"""Rank-blind OpenRouter relevance grading over an explicit message pool."""
import json
from lib.openrouter import OpenRouterClient, OpenRouterError
from lib.phases import SearchPhases
from lib.search_utils import (
    MAX_RELEVANCE_GRADE, RELEVANCE_PROMPT, RELEVANCE_SCHEMA, RelevanceJudgeConfig,
)
from lib.timing import log_duration


class RelevanceJudge:
    def __init__(self, *, config=None, api_key=None, transport=None):
        self.config = config or RelevanceJudgeConfig()
        self.client = OpenRouterClient(config=self.config.request, api_key=api_key, transport=transport)

    def _payload(self, query, documents):
        return {
            "model": self.config.request.model,
            "messages": [{"role": "system", "content": RELEVANCE_PROMPT},
                         {"role": "user", "content": json.dumps({"query": query, "documents": documents})}],
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "message_relevance", "strict": True, "schema": RELEVANCE_SCHEMA}},
            "provider": {"require_parameters": True}, "temperature": 0,
            "reasoning": {"effort": "none", "exclude": True},
            "max_tokens": self.config.request.max_tokens,
        }

    def _validate(self, result, expected):
        if set(result) != {"judgments"} or not isinstance(result["judgments"], list):
            raise OpenRouterError("OpenRouter returned invalid relevance judgments")
        judgments = {}
        for item in result["judgments"]:
            if not isinstance(item, dict) or set(item) != {"id", "grade", "explanation"}:
                raise OpenRouterError("OpenRouter returned invalid relevance fields")
            identifier, grade, explanation = item["id"], item["grade"], item["explanation"]
            if (not isinstance(identifier, str) or identifier not in expected or identifier in judgments
                or type(grade) is not int or not 0 <= grade <= MAX_RELEVANCE_GRADE
                or not isinstance(explanation, str) or not explanation.strip() or len(explanation) > 4096):
                raise OpenRouterError("OpenRouter returned an invalid relevance judgment")
            judgments[identifier] = {"grade": grade, "explanation": explanation.strip()}
        if set(judgments) != set(expected):
            raise OpenRouterError("OpenRouter did not judge every supplied message")
        return judgments

    @log_duration("relevance_judging", include_in_result=True)
    def judge(self, query, documents):
        if not documents:
            raise ValueError("relevance evaluation requires a nonempty document pool")
        identifiers = sorted(documents)
        phases, judgments, models = SearchPhases(), {}, []
        for start in range(0, len(identifiers), self.config.batch_size):
            ids = identifiers[start:start + self.config.batch_size]
            # Opaque IDs and content only: no ranking, scores, or personal metadata.
            mapping = {f"doc-{offset}": identifier for offset, identifier in enumerate(ids)}
            supplied = [{"id": opaque, "content": documents[identifier]} for opaque, identifier in mapping.items()]
            with phases.phase("llm_generation", scope="evaluation"):
                result, model = self.client.request(self._payload(query, supplied))
                validated = self._validate(result, mapping)
            models.append(model)
            judgments.update({mapping[key]: dict(value, model=model) for key, value in validated.items()})
        return {"provider": "openrouter", "requested_model": self.config.request.model,
                "models": list(dict.fromkeys(models)), "pool_size": len(identifiers),
                "judgments": judgments, "phases": phases.events}
