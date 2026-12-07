"""
Which Gemini model answers a request, and what to tell the user when none can.

Why this exists: in a real test run the configured model answered every
request with 503 "high demand" and then 429 "quota exceeded" for a free key,
so a 60-second video could not be translated at all, while a lighter model
on the same key worked at once. A production run should not depend on one
model being available.

How it works:
  - Models are tried in order: GEMINI_MODEL, then GEMINI_FALLBACK_MODELS.
  - A model that fails with an "unavailable now" error (429, 5xx, 404 model
    not found) is put on a cooldown and the same request goes straight to the
    next model, so the user does not wait through a backoff for a model that
    will keep failing.
  - Errors that no other model can fix (bad key, invalid request) are raised
    at once.
  - If every model is cooling down, the one that recovers first is tried, so
    the caller's own retry and backoff still apply.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import httpx
from google.genai import errors as genai_errors

logger = logging.getLogger(__name__)

# How long a model is skipped after each kind of failure, in seconds.
OVERLOADED_COOLDOWN = 60.0          # 5xx: "high demand", usually minutes
RATE_LIMIT_COOLDOWN = 60.0          # 429 per-minute limit
QUOTA_COOLDOWN = 60.0 * 60          # 429 with a quota message: daily/plan quota
MISSING_COOLDOWN = float("inf")     # 404: model not served to this key


def error_code(exc: Exception) -> int | None:
    code = getattr(exc, "code", None)
    return code if isinstance(code, int) else None


def _message(exc: Exception) -> str:
    return str(getattr(exc, "message", "") or exc).lower()


def is_quota_exhausted(exc: Exception) -> bool:
    """
    429 because a daily quota is used up, not a per-minute burst.

    Gemini words both the same way ("You exceeded your current quota"); only
    the quota id in the error details says PerDay or PerMinute.
    """
    if error_code(exc) != 429:
        return False
    text = _message(exc).replace(" ", "")
    return "perday" in text


def cooldown_for(exc: Exception) -> float | None:
    """Seconds to skip the model after `exc`, or None if switching models cannot help."""
    code = error_code(exc)
    if isinstance(exc, genai_errors.ServerError) or (code is not None and code >= 500):
        return OVERLOADED_COOLDOWN
    if code == 429:
        return QUOTA_COOLDOWN if is_quota_exhausted(exc) else RATE_LIMIT_COOLDOWN
    if code == 404:
        return MISSING_COOLDOWN
    if code == 408 or isinstance(exc, (httpx.TransportError, TimeoutError, ConnectionError)):
        return OVERLOADED_COOLDOWN
    return None


def describe_error(exc: Exception, models: list[str] | None = None) -> str:
    """One sentence a user can act on, for the page and the log."""
    code = error_code(exc)
    tried = f" (tried: {', '.join(models)})" if models else ""
    if isinstance(exc, genai_errors.ServerError) or (code is not None and code >= 500):
        return (f"Gemini is overloaded right now{tried}. This is on Google's side and usually passes "
                "within minutes; try again shortly or add another model to GEMINI_FALLBACK_MODELS in .env.")
    if code == 429 and is_quota_exhausted(exc):
        return (f"Your Gemini API key has used up its daily quota{tried}. Wait for it to reset, enable billing, "
                "or add a model with quota left to GEMINI_FALLBACK_MODELS in .env.")
    if code == 429:
        return (f"Gemini's request limit for this key was reached{tried}. Wait a minute and try again, "
                "or enable billing for higher limits.")
    if code in (401, 403):
        return "Gemini rejected the API key. Check GEMINI_API_KEY in .env (create one at https://aistudio.google.com/apikey)."
    if code == 404:
        return (f"The Gemini model was not found for this key{tried}. "
                "Set GEMINI_MODEL in .env to a model your key can use.")
    if code == 400:
        return f"Gemini refused the request as invalid: {exc}"
    if isinstance(exc, (httpx.TransportError, TimeoutError, ConnectionError)):
        return "Could not reach Gemini. Check the internet connection, VPN or proxy and try again."
    return f"Gemini request failed: {exc}"


@dataclass
class ModelChain:
    """Ordered models with per-model cooldowns. One chain per process."""
    models: list[str]
    clock: Callable[[], float] = time.monotonic
    _until: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        seen: list[str] = []
        for name in self.models:
            name = name.strip()
            if name and name not in seen:
                seen.append(name)
        if not seen:
            raise ValueError("At least one Gemini model is required")
        self.models = seen

    @property
    def primary(self) -> str:
        return self.models[0]

    def order(self) -> list[str]:
        """Models to try now: available ones first, then the soonest to recover."""
        now = self.clock()
        ready = [m for m in self.models if self._until.get(m, 0.0) <= now]
        if ready:
            return ready
        waiting = sorted(
            (m for m in self.models if self._until[m] != float("inf")), key=lambda m: self._until[m]
        )
        return waiting[:1]

    def mark_failed(self, model: str, exc: Exception) -> bool:
        """Cool `model` down after `exc`. False if another model would not help."""
        seconds = cooldown_for(exc)
        if seconds is None:
            return False
        self._until[model] = self.clock() + seconds
        logger.warning("Gemini model %s unavailable (%s); skipping it for %s", model, error_code(exc) or type(exc).__name__,
                       "this session" if seconds == float("inf") else f"{seconds:.0f}s")
        return True

    def reset(self) -> None:
        self._until.clear()

    def call(self, request: Callable[[str], Any]) -> Any:
        """
        Run `request(model)` on the first model that answers.

        Raises the last error when every model failed, so the caller's retry
        policy decides whether to wait and try again.
        """
        last: Exception | None = None
        candidates = self.order()
        if not candidates:
            raise RuntimeError("No Gemini model is available (all were not found for this key).")
        for model in candidates:
            try:
                result = request(model)
            except Exception as exc:  # noqa: BLE001 - classified below
                if not self.mark_failed(model, exc):
                    raise
                last = exc
                continue
            if model != self.primary:
                logger.info("Answered by fallback model %s", model)
            return result
        assert last is not None
        raise last
