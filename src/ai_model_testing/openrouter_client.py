"""Shared OpenRouter access for the benchmark harnesses, backed by the official
``openrouter`` SDK (``pip install openrouter``).

The harnesses persist raw response dicts to JSONL/SQLite, so these helpers return
``model_dump(by_alias=True)`` dicts that reproduce the OpenRouter wire JSON rather
than exposing typed SDK objects. That keeps every downstream parser and the
SQLite schema unchanged while routing all traffic through the SDK.

Contract (unchanged from the old hand-rolled ``request_json`` helpers):
    (data, elapsed, err)
where ``err`` is ``None`` on success, ``"HTTP <code>"`` on an API error (with the
error surfaced under ``data["error"]``), or ``repr(exc)`` on a transport failure.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

from openrouter import OpenRouter, RetryConfig
from openrouter.utils.retries import BackoffStrategy

# SDK error wrappers carry a ``.status_code``; these are the transient ones worth
# retrying. This module owns 100% of the retry policy (see _NO_RETRY below) --
# these are OUR retryable statuses, not a mirror of any SDK-internal behavior.
RETRYABLE_STATUSES = {429, 500, 502, 503, 504}

# The SDK's default retry_config silently retries 5XX/connection errors inside
# a single client.chat.send() call, with exponential backoff up to 60s between
# attempts, for up to `max_elapsed_time` (its default: 3,600,000ms -- a full
# hour) -- entirely invisible to send_chat's own attempts/backoff_base. That's
# real stacking: a persistently-erroring endpoint can silently occupy a worker
# thread for up to an hour before send_chat ever sees an exception, on top of
# whatever retries send_chat then does itself. Observed live: a 28-minute,
# 0%-CPU "hang" on z-ai/glm-5.2 via wafer/fp4 that was diagnosed as a wedged
# connection was almost certainly this backoff loop instead (0% CPU is exactly
# what a blocking time.sleep() between retries looks like from outside).
# strategy="none" makes the SDK's retry() call the request function exactly
# once and return, regardless of the (otherwise-unused) backoff parameters --
# so send_chat's own attempts/backoff_base is the only retry logic that ever
# runs, and every retry decision is visible to and made by our own code.
_NO_RETRY = RetryConfig("none", BackoffStrategy(0, 0, 0, 0), False)

# Kwargs the old harnesses put in the request body that the SDK's chat.send does
# not accept. ``include_reasoning`` has no chat.send equivalent (reasoning echo is
# controlled differently now); it is dropped and reported so callers can adapt.
_UNSUPPORTED_CHAT_PARAMS = {"include_reasoning"}


def make_client(api_key: str | None = None, timeout_ms: int = 120_000) -> OpenRouter:
    """Construct an SDK client from an explicit key or ``OPENROUTER_API_KEY``.

    ``timeout_ms`` bounds every individual HTTP attempt. ``retry_config`` is
    pinned to ``_NO_RETRY`` so the SDK never silently retries on its own --
    see ``_NO_RETRY`` for why that matters. Together these mean one HTTP
    attempt, capped at ``timeout_ms``, full stop -- no attempt (SDK-internal
    or ours) can silently run longer than that.
    """
    key = api_key or os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise SystemExit("OPENROUTER_API_KEY is missing. Add it to .env or export it.")
    return OpenRouter(api_key=key, timeout_ms=timeout_ms, retry_config=_NO_RETRY)


def _body_error_code(exc: Exception) -> int | None:
    """Recover a provider error code embedded in a response body.

    Some providers (observed with Google Vertex) return HTTP 200 with a
    malformed body that itself encodes the real failure, e.g.
    ``{"error": {"code": 502, "message": "..."}}``. The SDK can't unmarshal
    that into a ChatCompletion and raises ``ResponseValidationError`` whose
    ``.status_code`` is the genuine (but misleading) wire status of 200 --
    masking a retryable 502 as a non-retryable success-looking status. Read
    the embedded code from ``exc.body`` (the raw response text the SDK's
    ``OpenRouterError`` base class stores) so retry classification isn't
    fooled by it.
    """
    body = getattr(exc, "body", None)
    if not body:
        return None
    try:
        parsed = json.loads(body)
    except (TypeError, ValueError):
        return None
    error = parsed.get("error") if isinstance(parsed, dict) else None
    if not isinstance(error, dict):
        return None
    try:
        return int(error.get("code"))
    except (TypeError, ValueError):
        return None


def _status_code(exc: Exception) -> int | None:
    status = getattr(exc, "status_code", None)
    if status is None or status < 400:
        body_code = _body_error_code(exc)
        if body_code is not None:
            return body_code
    return status


def _error_data(exc: Exception, status: int | None) -> dict[str, Any]:
    return {"error": {"message": str(exc), "code": status}}


def _is_retryable_status(status: int | None) -> bool:
    """Whether an HTTP status that surfaced as an *error* is worth retrying
    inside send_chat/send_response.

    ``status < 400`` here means the call raised despite a 2xx/3xx wire status --
    i.e. the SDK could not unmarshal the body into a ChatCompletion (a
    malformed or truncated response; see ``_body_error_code``). That is a
    transient provider glitch, not a client error, so it is retried. Plus the
    usual 429/5xx. Genuine 4xx client errors (other than 429) are terminal.
    ``None`` (a transport error with no status) is NOT retried here -- that is
    left to the resume layer via ``is_retry_worthy`` -- preserving existing
    single-attempt behavior for transport failures.
    """
    if status is None:
        return False
    if status in RETRYABLE_STATUSES:
        return True
    return status < 400


def is_retry_worthy(status_error: str | None) -> bool:
    """Whether a recorded error *string* is plausibly transient and worth one
    retry on a resumed run. Single source of truth shared by the harnesses.

    Transient (True): HTTP 429, any 5xx, an anomalous 2xx/3xx that still raised
    (a provider returning e.g. HTTP 200 with a malformed/truncated body
    surfaces here as ``"HTTP 200"``), and non-HTTP transport failures
    (timeouts, connection resets, captured as ``repr(exc)``).
    Terminal (False): genuine 4xx client errors other than 429
    (400/401/403/404/422/...), which fail identically on retry.
    """
    if not status_error:
        return False
    if status_error.startswith("HTTP "):
        try:
            code = int(status_error.split()[1])
        except (IndexError, ValueError):
            return True
        return not (400 <= code < 500 and code != 429)
    return True


def send_chat(
    client: OpenRouter,
    *,
    model: str,
    messages: list[dict[str, Any]],
    attempts: int = 4,
    backoff_base: float = 2.0,
    **params: Any,
) -> tuple[dict[str, Any], float, str | None]:
    """Send a chat/completions request and return (data, elapsed, err).

    ``params`` accepts the standard OpenRouter generation knobs (provider,
    max_tokens, temperature, reasoning, response_format, seed, top_p, top_k,
    min_p, frequency_penalty, presence_penalty, repetition_penalty, logprobs,
    top_logprobs, max_completion_tokens, reasoning_effort). Keys the SDK cannot
    accept are dropped.
    """
    for unsupported in _UNSUPPORTED_CHAT_PARAMS:
        params.pop(unsupported, None)

    data: dict[str, Any] = {}
    elapsed = 0.0
    err: str | None = None
    for attempt in range(attempts):
        start = time.perf_counter()
        try:
            resp = client.chat.send(model=model, messages=messages, **params)
            elapsed = time.perf_counter() - start
            return resp.model_dump(by_alias=True), elapsed, None
        except Exception as exc:  # noqa: BLE001 - errors are recorded, not raised
            elapsed = time.perf_counter() - start
            status = _status_code(exc)
            err = f"HTTP {status}" if status is not None else repr(exc)
            data = _error_data(exc, status) if status is not None else {}
            if _is_retryable_status(status) and attempt < attempts - 1:
                time.sleep(backoff_base * (attempt + 1))
                continue
            break
    return data, elapsed, err


def send_response(
    client: OpenRouter,
    *,
    model: str,
    input: Any,
    attempts: int = 4,
    backoff_base: float = 2.0,
    **params: Any,
) -> tuple[dict[str, Any], float, str | None]:
    """Send a Responses-API request (used by the $5 benchmark) -> (data, elapsed, err).

    The Responses API lives under ``client.beta.responses`` in the SDK (0.11.3).
    """
    data: dict[str, Any] = {}
    elapsed = 0.0
    err: str | None = None
    for attempt in range(attempts):
        start = time.perf_counter()
        try:
            resp = client.beta.responses.send(model=model, input=input, **params)
            elapsed = time.perf_counter() - start
            return resp.model_dump(by_alias=True), elapsed, None
        except Exception as exc:  # noqa: BLE001
            elapsed = time.perf_counter() - start
            status = _status_code(exc)
            err = f"HTTP {status}" if status is not None else repr(exc)
            data = _error_data(exc, status) if status is not None else {}
            if _is_retryable_status(status) and attempt < attempts - 1:
                time.sleep(backoff_base * (attempt + 1))
                continue
            break
    return data, elapsed, err


def get_credit_balance(client: OpenRouter) -> float | None:
    """Return remaining OpenRouter credit balance in USD (purchased minus used),
    or None if it cannot be fetched. This is the true hard spend limit — distinct
    from any per-key monthly spend cap."""
    try:
        data = client.credits.get_credits().model_dump(by_alias=True)
    except Exception:  # noqa: BLE001 - a missing balance should not crash a run
        return None
    inner = data.get("data", data)
    total, used = inner.get("total_credits"), inner.get("total_usage")
    if total is None or used is None:
        return None
    return float(total) - float(used)


def chat_text(data: dict[str, Any]) -> str:
    """Extract assistant text from a chat/completions response dict."""
    try:
        return data["choices"][0]["message"].get("content") or ""
    except Exception:  # noqa: BLE001 - any shape mismatch means "no text"
        return ""


def fetch_generation(
    client: OpenRouter,
    generation_id: str | None,
    *,
    attempts: int = 5,
    backoff_base: float = 2.0,
) -> dict[str, Any]:
    """Fetch generation metadata, retrying while it propagates.

    Returns the inner metadata dict on success (``provider_name``,
    ``generation_time``, ``native_tokens_*``, ``total_cost``, ``latency``,
    ``finish_reason``, ``native_finish_reason``, ...), ``{}`` for a missing id, or
    ``{"metadata_error": ...}`` if it never became available.
    """
    if not generation_id:
        return {}
    err: str | None = None
    for idx in range(attempts):
        try:
            resp = client.generations.get_generation(id=generation_id)
            dumped = resp.model_dump(by_alias=True)
            return dumped.get("data", dumped)
        except Exception as exc:  # noqa: BLE001
            status = _status_code(exc)
            err = f"HTTP {status}" if status is not None else repr(exc)
        time.sleep(backoff_base + idx)
    return {"metadata_error": err or "not_found"}
