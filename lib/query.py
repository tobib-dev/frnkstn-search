"""OpenRouter free-model spelling correction and query rewriting."""

import json
import logging
import os
from dataclasses import asdict, dataclass, field


from lib.search_utils import (
    QUERY_SCHEMA, SYSTEM_PROMPT,
    EnhancementMethod, QueryEnhancementConfig, tokenize,
)
from lib.timing import log_duration
from lib.openrouter import OpenRouterClient, OpenRouterError

logger = logging.getLogger(__name__)


QueryEnhancementError = OpenRouterError

@dataclass(frozen=True)
class QueryPlan:
    original: str
    corrected: str
    keyword: str
    semantic: str
    corrections: dict[str, str]
    expansions: list[str]
    enhancement: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


def _required_text(value) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > 4096:
        raise QueryEnhancementError("OpenRouter returned an invalid query field")
    return value.strip()


class QueryProcessor:
    def __init__(self, *, config: QueryEnhancementConfig | None = None,
                 api_key: str | None = None, transport=None):
        self.config = config or QueryEnhancementConfig()
        self.api_key = (api_key if api_key is not None else os.environ.get("OPENROUTER_API_KEY", "")).strip()
        self.transport = transport

    def _request(self, query: str, method: EnhancementMethod) -> tuple[dict, str]:
        if not self.api_key.strip():
            raise QueryEnhancementError("OPENROUTER_API_KEY is not configured")
        payload = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps({
                    "query": query, "spell_correction": method.corrects_spelling, "rewrite": method.rewrites_query,
                })},
            ],
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "search_query_plan", "strict": True, "schema": QUERY_SCHEMA,
            }},
            "provider": {"require_parameters": True},
            "temperature": 0,
            "reasoning": {"effort": "none", "exclude": True},
            "max_tokens": self.config.max_tokens,
        }
        return OpenRouterClient(config=self.config, api_key=self.api_key, transport=self.transport).request(payload)

    def _plan(self, query: str, result: dict, model: str, method: EnhancementMethod) -> QueryPlan:
        if set(result) != set(QUERY_SCHEMA["required"]):
            raise QueryEnhancementError("OpenRouter returned unexpected query fields")
        corrected = _required_text(result["corrected"])
        keyword = _required_text(result["keyword"])
        semantic = _required_text(result["semantic"])
        pairs, expansions = result["corrections"], result["expansions"]
        if not isinstance(pairs, list) or len(pairs) > 32:
            raise QueryEnhancementError("OpenRouter returned invalid spelling corrections")
        if not isinstance(expansions, list) or len(expansions) > 16:
            raise QueryEnhancementError("OpenRouter returned invalid query expansions")
        expansions = [_required_text(expansion) for expansion in expansions]
        corrections = {}
        for pair in pairs:
            if not isinstance(pair, dict) or set(pair) != {"original", "corrected"}:
                raise QueryEnhancementError("OpenRouter returned invalid spelling corrections")
            original, replacement = _required_text(pair["original"]), _required_text(pair["corrected"])
            if original not in query or replacement not in corrected:
                raise QueryEnhancementError("OpenRouter returned inconsistent spelling corrections")
            corrections[original] = replacement
        if not method.corrects_spelling:
            corrected, corrections = query, {}
        if not method.rewrites_query:
            keyword, semantic, expansions = corrected, corrected, []
        # Preserve the original lexical interpretation alongside model suggestions.
        keyword = " ".join(dict.fromkeys(tokenize(" ".join([query, corrected, keyword, *expansions]))))
        return QueryPlan(query, corrected, keyword, semantic, corrections, expansions, {
            "provider": "openrouter", "requested_model": self.config.model,
            "model": model, "method": method.value, "status": "applied",
        })

    @log_duration("query_enhancement")
    def prepare(self, query: str, method: EnhancementMethod | None = EnhancementMethod.OPENROUTER) -> QueryPlan:
        if not isinstance(query, str):
            raise ValueError("query must be a string")
        method = EnhancementMethod.optional(method)
        if not query.strip() or method is None:
            return QueryPlan(query, query, " ".join(tokenize(query)), query, {}, [], {"status": "disabled"})
        try:
            result, model = self._request(query, method)
            return self._plan(query, result, model, method)
        except QueryEnhancementError as exc:
            # Availability failures preserve the user's query, not manual rules.
            logger.warning("query_enhancement unavailable: %s; using the original query", exc)
            return QueryPlan(query, query, " ".join(tokenize(query)), query, {}, [], {
                "provider": "openrouter", "requested_model": self.config.model,
                "status": "unavailable", "error": str(exc),
            })
