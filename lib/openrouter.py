"""Shared bounded OpenRouter structured-response transport."""
import json
import os
import httpx
from lib.search_utils import API_URL, MAX_ENHANCEMENT_RESPONSE_BYTES, QueryEnhancementConfig
from lib.phases import remaining_seconds


class OpenRouterError(RuntimeError):
    """Provider failure safe to log without credentials or response bodies."""


class OpenRouterClient:
    def __init__(self, *, config=None, api_key=None, transport=None):
        self.config = config or QueryEnhancementConfig()
        self.api_key = (api_key if api_key is not None else os.environ.get("OPENROUTER_API_KEY", "")).strip()
        self.transport = transport

    def request(self, payload):
        if not self.api_key:
            raise OpenRouterError("OPENROUTER_API_KEY is not configured")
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
                            raise OpenRouterError("OpenRouter response exceeded the size limit")
                        body.extend(chunk)
            envelope = json.loads(body)
        except httpx.TimeoutException as exc:
            phase = type(exc).__name__.removesuffix("Timeout").lower()
            if phase not in ("connect", "read", "write", "pool"):
                phase = "request"
            raise OpenRouterError(f"OpenRouter {phase} phase timed out") from None
        except httpx.HTTPStatusError as exc:
            raise OpenRouterError(f"OpenRouter returned HTTP {exc.response.status_code}") from None
        except httpx.RequestError:
            raise OpenRouterError("OpenRouter request failed") from None
        except (ValueError, UnicodeError):
            raise OpenRouterError("OpenRouter returned invalid JSON") from None
        try:
            if not isinstance(envelope, dict):
                raise OpenRouterError("OpenRouter returned an invalid query response")
            if "error" in envelope:
                raise OpenRouterError("OpenRouter returned a provider error")
            choice = envelope["choices"][0]
            if not isinstance(choice, dict):
                raise OpenRouterError("OpenRouter returned an invalid query response")
            if choice.get("finish_reason") == "length":
                raise OpenRouterError("OpenRouter query response was truncated")
            content = choice["message"]["content"]
            result = json.loads(content)
            model = envelope["model"]
            if not isinstance(result, dict) or not isinstance(model, str) or not model.strip():
                raise OpenRouterError("OpenRouter returned an invalid query response")
            return result, model
        except (KeyError, IndexError, TypeError, ValueError):
            raise OpenRouterError("OpenRouter returned an invalid query response") from None

