"""Independent search-stage deadlines, cancellation checks, and timing records."""

import logging
import signal
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from time import perf_counter

from lib.search_utils import SearchTimeoutConfig

logger = logging.getLogger(__name__)
_active_phase = ContextVar("active_search_phase", default=None)
_active_search = ContextVar("active_search_deadline", default=None)
_alarm_owner = ContextVar("search_alarm_owner", default=None)


class SearchPhaseTimeout(RuntimeError):
    def __init__(self, phase: str, timeout_seconds: float, duration_ms: float):
        self.phase = phase
        self.timeout_seconds = timeout_seconds
        self.duration_ms = round(duration_ms, 3)
        super().__init__(f"search phase '{phase}' exceeded its {timeout_seconds:g}s budget")

    def to_dict(self):
        return {"type": type(self).__name__, "phase": self.phase,
                "timeout_seconds": self.timeout_seconds, "duration_ms": self.duration_ms}


class _Deadline:
    def __init__(self, name, seconds):
        self.name = name
        self.seconds = seconds
        self.started = perf_counter()
        self.ends = self.started + seconds if seconds is not None else None

    def remaining(self):
        if self.ends is None:
            return None
        remaining = self.ends - perf_counter()
        if remaining <= 0:
            self.expire()
        return remaining

    def expire(self, *_):
        raise SearchPhaseTimeout(self.name, self.seconds, (perf_counter() - self.started) * 1000)


def _earliest(*deadlines):
    deadlines = [deadline for deadline in deadlines if deadline is not None]
    finite = [deadline for deadline in deadlines if deadline.ends is not None]
    return min(finite, key=lambda deadline: deadline.ends) if finite else next(iter(deadlines), None)


def remaining_seconds():
    """Return the tighter of the current stage and the end-to-end allowance."""
    deadline = _earliest(_active_phase.get(), _active_search.get())
    return deadline.remaining() if deadline is not None else None


def check_deadline():
    remaining_seconds()


@contextmanager
def _alarm(deadline):
    # Nested search-owned timers can be shortened, then restore the outer timer's
    # remaining allowance. Timers owned by unrelated code are left untouched.
    supported = (deadline.seconds is not None and threading.current_thread() is threading.main_thread()
                 and hasattr(signal, "setitimer") and hasattr(signal, "SIGALRM"))
    previous_timer = signal.getitimer(signal.ITIMER_REAL) if supported else (0, 0)
    owner = _alarm_owner.get()
    supported = supported and (previous_timer[0] == 0 or owner is not None)
    armed = False
    previous_handler = None
    token = None
    started = perf_counter()
    try:
        if supported:
            previous_handler = signal.getsignal(signal.SIGALRM)
            seconds = deadline.remaining()
            if previous_handler is not None:
                signal.signal(signal.SIGALRM, deadline.expire)
                armed = True
                token = _alarm_owner.set(deadline)
                signal.setitimer(signal.ITIMER_REAL, seconds)
        yield
    finally:
        if armed:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous_handler)
            _alarm_owner.reset(token)
            remaining = previous_timer[0] - (perf_counter() - started)
            if previous_timer[0] > 0 and remaining > 0:
                signal.setitimer(signal.ITIMER_REAL, remaining, previous_timer[1])


def with_search_deadline(function):
    @wraps(function)
    def measured(self, *args, **kwargs):
        with SearchPhases(self.timeouts).search():
            result = function(self, *args, **kwargs)
        if isinstance(result, dict):
            result["end_to_end_timeout_seconds"] = self.timeouts.end_to_end_seconds
        return result
    return measured


class SearchPhases:
    def __init__(self, config: SearchTimeoutConfig | None = None):
        self.config = config or SearchTimeoutConfig()
        self.events = []

    @contextmanager
    def search(self):
        deadline = _Deadline("end_to_end", self.config.end_to_end_seconds)
        effective = _earliest(deadline, _active_search.get(), _active_phase.get())
        token = _active_search.set(effective)
        try:
            with _alarm(effective):
                yield
                check_deadline()
        finally:
            _active_search.reset(token)

    @contextmanager
    def phase(self, name: str, *, scope="query"):
        seconds = self.config.budget(name)
        parent = _active_phase.get()
        if parent is not None:
            parent.remaining()
        deadline = _Deadline(name, seconds)
        effective = _earliest(deadline, parent, _active_search.get())
        token = _active_phase.set(effective)
        event = {"phase": name, "scope": scope, "timeout_seconds": seconds, "status": "ok"}
        try:
            with _alarm(effective):
                yield event
                check_deadline()
        except SearchPhaseTimeout:
            event["status"] = "timed_out"
            raise
        except Exception:
            event["status"] = "error"
            raise
        finally:
            event["duration_ms"] = round((perf_counter() - deadline.started) * 1000, 3)
            self.events.append(event)
            _active_phase.reset(token)
            logger.info("search_phase phase=%s duration_ms=%.3f budget_seconds=%s status=%s scope=%s",
                        name, event["duration_ms"], seconds, event["status"], scope)
