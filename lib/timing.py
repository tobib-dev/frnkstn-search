"""Monotonic duration logging without recording queries or document contents."""

import logging
from functools import wraps
from time import perf_counter


def log_duration(operation: str, *, include_in_result=False):
    def decorate(function):
        logger = logging.getLogger(function.__module__)

        @wraps(function)
        def measured(*args, **kwargs):
            started = perf_counter()
            try:
                result = function(*args, **kwargs)
            except Exception as exc:
                logger.warning(
                    "%s duration_ms=%.3f status=error error_type=%s",
                    operation, (perf_counter() - started) * 1000, type(exc).__name__,
                )
                raise
            duration_ms = (perf_counter() - started) * 1000
            if include_in_result and isinstance(result, dict):
                result["duration_ms"] = round(duration_ms, 3)
            hits = result.get("results") if isinstance(result, dict) else result
            count = len(hits) if isinstance(hits, list) else None
            logger.info("%s duration_ms=%.3f status=ok result_count=%s", operation, duration_ms, count)
            return result

        return measured

    return decorate
