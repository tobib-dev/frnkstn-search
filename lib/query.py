"""OpenRouter free-model spelling correction and query rewriting."""

import json
import logging
import os
from dataclasses import asdict, dataclass, field
from http.client import HTTPException
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from lib.search_utils import API_URL, QUERY_SCHEMA, SYSTEM_PROMPT, QueryEnhancementConfig, tokenize
from lib.timing import log_duration

logger = logging.getLogger(__name__)


class QueryEnhancementError(RuntimeError):
    """A provider or validation failure with a message safe to log."""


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
        self.transport = transport or urlopen

    def _request(self, query: str, *, correct: bool, rewrite: bool) -> tuple[dict, str]:
        if not self.api_key.strip():
            raise QueryEnhancementError("OPENROUTER_API_KEY is not configured")
        payload = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps({
                    "query": query, "spell_correction": correct, "rewrite": rewrite,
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
        request = Request(
            API_URL, data=json.dumps(payload).encode("utf-8"), method="POST",
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
        )
        try:
            with self.transport(request, timeout=self.config.timeout_seconds) as response:
                body = response.read(1_000_001)
            if len(body) > 1_000_000:
                raise QueryEnhancementError("OpenRouter response exceeded the size limit")
            envelope = json.loads(body)
        except HTTPError as exc:
            raise QueryEnhancementError(f"OpenRouter returned HTTP {exc.code}") from None
        except (URLError, TimeoutError, OSError, HTTPException):
            raise QueryEnhancementError("OpenRouter request failed or timed out") from None
        except (ValueError, UnicodeError):
            raise QueryEnhancementError("OpenRouter returned invalid JSON") from None
        try:
            if not isinstance(envelope, dict):
                raise QueryEnhancementError("OpenRouter returned an invalid query response")
            if "error" in envelope:
                raise QueryEnhancementError("OpenRouter returned a provider error")
            choice = envelope["choices"][0]
            if not isinstance(choice, dict):
                raise QueryEnhancementError("OpenRouter returned an invalid query response")
            if choice.get("finish_reason") == "length":
                raise QueryEnhancementError("OpenRouter query response was truncated")
            content = choice["message"]["content"]
            result = json.loads(content)
            model = envelope["model"]
            if not isinstance(result, dict) or not isinstance(model, str) or not model.strip():
                raise QueryEnhancementError("OpenRouter returned an invalid query response")
            return result, model
        except (KeyError, IndexError, TypeError, ValueError):
            raise QueryEnhancementError("OpenRouter returned an invalid query response") from None

    def _plan(self, query: str, result: dict, model: str, *, correct: bool, rewrite: bool) -> QueryPlan:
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
        if not correct:
            corrected, corrections = query, {}
        if not rewrite:
            keyword, semantic, expansions = corrected, corrected, []
        # Preserve the original lexical interpretation alongside model suggestions.
        keyword = " ".join(dict.fromkeys(tokenize(" ".join([query, corrected, keyword, *expansions]))))
        return QueryPlan(query, corrected, keyword, semantic, corrections, expansions, {
            "provider": "openrouter", "requested_model": self.config.model,
            "model": model, "status": "applied",
        })

    @log_duration("query_enhancement")
    def prepare(self, query: str, *, correct=True, rewrite=True) -> QueryPlan:
        if not isinstance(query, str):
            raise ValueError("query must be a string")
        if not query.strip() or not correct and not rewrite:
            return QueryPlan(query, query, " ".join(tokenize(query)), query, {}, [], {"status": "disabled"})
        try:
            result, model = self._request(query, correct=correct, rewrite=rewrite)
            return self._plan(query, result, model, correct=correct, rewrite=rewrite)
        except QueryEnhancementError as exc:
            # Availability failures preserve the user's query, not manual rules.
            logger.warning("query_enhancement unavailable: %s; using the original query", exc)
            return QueryPlan(query, query, " ".join(tokenize(query)), query, {}, [], {
                "provider": "openrouter", "requested_model": self.config.model,
                "status": "unavailable", "error": str(exc),
            })
