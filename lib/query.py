"""OpenRouter free-model spelling correction and query rewriting."""

import json
import logging
import os
from dataclasses import asdict, dataclass, field

import httpx

from lib.search_utils import (
    API_URL, MAX_ENHANCEMENT_RESPONSE_BYTES, QUERY_SCHEMA, SYSTEM_PROMPT,
    EnhancementMethod, QueryEnhancementConfig, tokenize,
)
from lib.timing import log_duration
from lib.phases import remaining_seconds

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
        remaining = remaining_seconds()
        def io_budget(seconds):
            return min(seconds, remaining) if remaining is not None else seconds

        timeout = httpx.Timeout(
            connect=io_budget(self.config.connect_timeout_seconds),
            read=io_budget(self.config.read_timeout_seconds),
            write=io_budget(self.config.write_timeout_seconds),
            pool=io_budget(self.config.pool_timeout_seconds),
        )
        try:
            # Each phase has its own inactivity budget, not a total deadline.
            with httpx.Client(timeout=timeout, transport=self.transport) as client:
                with client.stream(
                    "POST", API_URL, json=payload,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                ) as response:
                    response.raise_for_status()
                    body = bytearray()
                    for chunk in response.iter_bytes():
                        remaining_seconds()
                        if len(body) + len(chunk) > MAX_ENHANCEMENT_RESPONSE_BYTES:
                            raise QueryEnhancementError("OpenRouter response exceeded the size limit")
                        body.extend(chunk)
            envelope = json.loads(body)
        except httpx.TimeoutException as exc:
            phase = type(exc).__name__.removesuffix("Timeout").lower()
            if phase not in ("connect", "read", "write", "pool"):
                phase = "request"
            raise QueryEnhancementError(f"OpenRouter {phase} phase timed out") from None
        except httpx.HTTPStatusError as exc:
            raise QueryEnhancementError(f"OpenRouter returned HTTP {exc.response.status_code}") from None
        except httpx.RequestError:
            raise QueryEnhancementError("OpenRouter request failed") from None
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
