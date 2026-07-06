"""Offline unit tests for openrouter_testing.openrouter_client.

No real network calls are made. All SDK interactions are stubbed with plain
duck-typed objects / unittest.mock so the tests are fast and deterministic.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest

from openrouter_testing import openrouter_client as oc


class DummyResp:
    """Duck-typed stand-in for an SDK response object."""

    def __init__(self, dump: dict[str, Any]) -> None:
        self._dump = dump

    def model_dump(self, by_alias: bool = True) -> dict[str, Any]:
        return self._dump


class StatusError(Exception):
    def __init__(self, status_code: int, message: str = "boom", body: str | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.body = body


def make_send_stub(side_effects):
    """Return a MagicMock whose successive calls follow ``side_effects``.

    Each item in ``side_effects`` is either an Exception instance (raised) or
    a dict (wrapped in DummyResp and returned).
    """
    results = []
    for item in side_effects:
        if isinstance(item, Exception):
            results.append(item)
        else:
            results.append(DummyResp(item))

    mock = MagicMock(side_effect=results)
    return mock


# ---------------------------------------------------------------------------
# send_chat
# ---------------------------------------------------------------------------


def test_send_chat_success():
    expected = {"choices": [{"message": {"content": "hi"}}]}
    client = MagicMock()
    client.chat.send = make_send_stub([expected])

    data, elapsed, err = oc.send_chat(
        client,
        model="gpt-x",
        messages=[{"role": "user", "content": "hello"}],
        temperature=0.5,
    )

    assert data == expected
    assert err is None
    assert isinstance(elapsed, float)
    assert elapsed >= 0

    client.chat.send.assert_called_once_with(
        model="gpt-x",
        messages=[{"role": "user", "content": "hello"}],
        temperature=0.5,
    )


def test_send_chat_drops_include_reasoning():
    expected = {"choices": [{"message": {"content": "hi"}}]}
    client = MagicMock()
    client.chat.send = make_send_stub([expected])

    oc.send_chat(
        client,
        model="gpt-x",
        messages=[{"role": "user", "content": "hi"}],
        include_reasoning=True,
        provider={"order": ["foo"]},
        max_tokens=128,
    )

    _, kwargs = client.chat.send.call_args
    assert "include_reasoning" not in kwargs
    assert kwargs["provider"] == {"order": ["foo"]}
    assert kwargs["max_tokens"] == 128


def test_send_chat_non_retryable_error_no_retry(monkeypatch):
    sleep_mock = MagicMock()
    monkeypatch.setattr(oc.time, "sleep", sleep_mock)

    client = MagicMock()
    client.chat.send = make_send_stub([StatusError(400, "bad request")])

    data, elapsed, err = oc.send_chat(
        client, model="m", messages=[], attempts=4
    )

    assert client.chat.send.call_count == 1
    assert err == "HTTP 400"
    assert data == {"error": {"message": "bad request", "code": 400}}
    sleep_mock.assert_not_called()


def test_send_chat_retryable_then_success(monkeypatch):
    sleep_mock = MagicMock()
    monkeypatch.setattr(oc.time, "sleep", sleep_mock)

    expected = {"choices": [{"message": {"content": "ok"}}]}
    client = MagicMock()
    client.chat.send = make_send_stub([StatusError(503), expected])

    data, elapsed, err = oc.send_chat(client, model="m", messages=[])

    assert client.chat.send.call_count == 2
    assert data == expected
    assert err is None
    sleep_mock.assert_called_once()


def test_send_chat_exhausts_retries(monkeypatch):
    sleep_mock = MagicMock()
    monkeypatch.setattr(oc.time, "sleep", sleep_mock)

    client = MagicMock()
    client.chat.send = make_send_stub(
        [StatusError(503), StatusError(503), StatusError(503)]
    )

    data, elapsed, err = oc.send_chat(client, model="m", messages=[], attempts=3)

    assert client.chat.send.call_count == 3
    assert err == "HTTP 503"
    assert sleep_mock.call_count == 2  # slept between attempts 1->2 and 2->3


def test_send_chat_transport_error_no_status_code(monkeypatch):
    sleep_mock = MagicMock()
    monkeypatch.setattr(oc.time, "sleep", sleep_mock)

    exc = ValueError("boom")
    client = MagicMock()
    client.chat.send = make_send_stub([exc])

    data, elapsed, err = oc.send_chat(client, model="m", messages=[])

    assert client.chat.send.call_count == 1
    assert err == repr(exc)
    assert err.startswith("ValueError")
    assert data == {}
    sleep_mock.assert_not_called()


def test_send_chat_retries_malformed_2xx_without_embedded_code(monkeypatch):
    # A provider can return HTTP 200 with a body the SDK cannot unmarshal and
    # that carries NO embedded error code (e.g. a truncated response: "EOF
    # while parsing"). That surfaces as status 200 with no recoverable code.
    # It is a transient provider glitch, not a client error, so send_chat must
    # retry it rather than record it as a terminal "HTTP 200".
    sleep_mock = MagicMock()
    monkeypatch.setattr(oc.time, "sleep", sleep_mock)

    expected = {"choices": [{"message": {"content": "ok"}}]}
    client = MagicMock()
    client.chat.send = make_send_stub(
        [StatusError(200, "Response validation failed: EOF while parsing", body="not json at all"), expected]
    )

    data, elapsed, err = oc.send_chat(client, model="m", messages=[])

    assert client.chat.send.call_count == 2
    assert data == expected
    assert err is None
    sleep_mock.assert_called_once()


# ---------------------------------------------------------------------------
# is_retry_worthy -- single source of truth shared by the harnesses.
# ---------------------------------------------------------------------------


def test_is_retry_worthy_none_and_empty():
    assert oc.is_retry_worthy(None) is False
    assert oc.is_retry_worthy("") is False


def test_is_retry_worthy_429_and_5xx():
    assert oc.is_retry_worthy("HTTP 429") is True
    for code in (500, 502, 503, 504, 599):
        assert oc.is_retry_worthy(f"HTTP {code}") is True


def test_is_retry_worthy_genuine_4xx_is_terminal():
    for code in (400, 401, 403, 404, 422):
        assert oc.is_retry_worthy(f"HTTP {code}") is False


def test_is_retry_worthy_anomalous_2xx_3xx_is_transient():
    # A "successful" wire status that still produced an error string means the
    # body could not be parsed -- transient, retry it. This is the HTTP 200 fix.
    for code in (200, 204, 301, 302):
        assert oc.is_retry_worthy(f"HTTP {code}") is True


def test_is_retry_worthy_unparseable_and_transport_default_to_retry():
    assert oc.is_retry_worthy("HTTP") is True
    assert oc.is_retry_worthy("TimeoutError('timed out')") is True


def test_send_chat_recovers_masked_error_from_response_body(monkeypatch):
    # Observed live: Google Vertex returns HTTP 200 with a body that itself
    # encodes a provider error. The SDK can't unmarshal that into a
    # ChatCompletion and raises with status_code=200 (the genuine wire
    # status), which would otherwise mask a retryable 502 as a non-retryable
    # "success" status.
    sleep_mock = MagicMock()
    monkeypatch.setattr(oc.time, "sleep", sleep_mock)

    body = '{"error": {"code": 502, "message": "Provider returned error... response"}}'
    expected = {"choices": [{"message": {"content": "ok"}}]}
    client = MagicMock()
    client.chat.send = make_send_stub(
        [StatusError(200, "Response validation failed", body=body), expected]
    )

    data, elapsed, err = oc.send_chat(client, model="m", messages=[])

    assert client.chat.send.call_count == 2
    assert data == expected
    assert err is None
    sleep_mock.assert_called_once()


def test_send_chat_masked_error_exhausts_retries_as_502(monkeypatch):
    sleep_mock = MagicMock()
    monkeypatch.setattr(oc.time, "sleep", sleep_mock)

    body = '{"error": {"code": 502, "message": "Provider returned error... response"}}'
    client = MagicMock()
    client.chat.send = make_send_stub([StatusError(200, body=body)] * 4)

    data, elapsed, err = oc.send_chat(client, model="m", messages=[], attempts=4)

    assert client.chat.send.call_count == 4
    assert err == "HTTP 502"
    assert data == {"error": {"message": "boom", "code": 502}}


def test_send_chat_status_200_no_body_is_retried_then_surfaces(monkeypatch):
    # A status_code=200 exception with no parseable embedded error is a
    # malformed/truncated response -> transient -> retried (the HTTP 200 fix).
    # If every attempt fails it still surfaces as "HTTP 200", and must not
    # crash on a missing body.
    sleep_mock = MagicMock()
    monkeypatch.setattr(oc.time, "sleep", sleep_mock)

    client = MagicMock()
    client.chat.send = make_send_stub([StatusError(200, "weird", body=None)] * 3)

    data, elapsed, err = oc.send_chat(client, model="m", messages=[], attempts=3)

    assert client.chat.send.call_count == 3
    assert err == "HTTP 200"
    assert sleep_mock.call_count == 2


def test_send_chat_status_200_non_json_body_is_retried_then_surfaces(monkeypatch):
    sleep_mock = MagicMock()
    monkeypatch.setattr(oc.time, "sleep", sleep_mock)

    client = MagicMock()
    client.chat.send = make_send_stub([StatusError(200, "weird", body="not json")] * 3)

    data, elapsed, err = oc.send_chat(client, model="m", messages=[], attempts=3)

    assert client.chat.send.call_count == 3
    assert err == "HTTP 200"
    assert sleep_mock.call_count == 2


# ---------------------------------------------------------------------------
# send_response
# ---------------------------------------------------------------------------


def test_send_response_success():
    expected = {"output": [{"content": [{"text": "hi"}]}]}
    client = MagicMock()
    client.beta.responses.send = make_send_stub([expected])

    data, elapsed, err = oc.send_response(client, model="m", input="hello")

    assert data == expected
    assert err is None
    client.beta.responses.send.assert_called_once_with(model="m", input="hello")


def test_send_response_non_retryable_error():
    client = MagicMock()
    client.beta.responses.send = make_send_stub([StatusError(400, "nope")])

    data, elapsed, err = oc.send_response(client, model="m", input="hello")

    assert client.beta.responses.send.call_count == 1
    assert err == "HTTP 400"
    assert data == {"error": {"message": "nope", "code": 400}}


# ---------------------------------------------------------------------------
# fetch_generation
# ---------------------------------------------------------------------------


def test_fetch_generation_success():
    inner = {"provider_name": "X", "total_cost": 0.01}
    client = MagicMock()
    client.generations.get_generation = MagicMock(
        return_value=DummyResp({"data": inner})
    )

    result = oc.fetch_generation(client, "gen-123")

    assert result == inner
    client.generations.get_generation.assert_called_once_with(id="gen-123")


def test_fetch_generation_no_id_returns_empty_dict():
    client = MagicMock()
    result = oc.fetch_generation(client, None)
    assert result == {}
    client.generations.get_generation.assert_not_called()

    result_empty_str = oc.fetch_generation(client, "")
    assert result_empty_str == {}


def test_fetch_generation_exhausts_retries(monkeypatch):
    sleep_mock = MagicMock()
    monkeypatch.setattr(oc.time, "sleep", sleep_mock)

    client = MagicMock()
    client.generations.get_generation = MagicMock(
        side_effect=[StatusError(404), StatusError(404), StatusError(404)]
    )

    result = oc.fetch_generation(client, "gen-123", attempts=3)

    assert client.generations.get_generation.call_count == 3
    assert result == {"metadata_error": "HTTP 404"}
    assert sleep_mock.call_count == 3


def test_fetch_generation_success_without_data_key():
    dump = {"provider_name": "X", "generation_time": 12}
    client = MagicMock()
    client.generations.get_generation = MagicMock(return_value=DummyResp(dump))

    result = oc.fetch_generation(client, "gen-123")

    assert result == dump


# ---------------------------------------------------------------------------
# chat_text
# ---------------------------------------------------------------------------


def test_chat_text_normal_extraction():
    data = {"choices": [{"message": {"content": "hello world"}}]}
    assert oc.chat_text(data) == "hello world"


def test_chat_text_missing_content_returns_empty_string():
    data = {"choices": [{"message": {}}]}
    assert oc.chat_text(data) == ""


def test_chat_text_malformed_dict_returns_empty_string():
    assert oc.chat_text({}) == ""
    assert oc.chat_text({"choices": []}) == ""
    assert oc.chat_text({"choices": [{"message": None}]}) == ""


# ---------------------------------------------------------------------------
# make_client
# ---------------------------------------------------------------------------


def test_make_client_raises_systemexit_without_key(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    with pytest.raises(SystemExit):
        oc.make_client()


def test_make_client_returns_instance_with_key(monkeypatch):
    stub_instances = []

    class StubOpenRouter:
        def __init__(self, api_key: str, timeout_ms: int | None = None, retry_config=None) -> None:
            self.api_key = api_key
            self.timeout_ms = timeout_ms
            self.retry_config = retry_config
            stub_instances.append(self)

    monkeypatch.setattr(oc, "OpenRouter", StubOpenRouter)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    client = oc.make_client(api_key="test-key")

    assert isinstance(client, StubOpenRouter)
    assert client.api_key == "test-key"
    assert client.timeout_ms == 120_000
    # The SDK must never retry silently on its own -- send_chat's own
    # attempts/backoff_base is the only retry logic that should ever run.
    assert client.retry_config is oc._NO_RETRY
    assert client.retry_config.strategy == "none"
    assert stub_instances == [client]


# ---------------------------------------------------------------------------
# get_credit_balance
# ---------------------------------------------------------------------------


def _credits_client(dump):
    client = MagicMock()
    client.credits.get_credits.return_value.model_dump.return_value = dump
    return client


def test_get_credit_balance_subtracts_usage_from_credits():
    client = _credits_client({"data": {"total_credits": 40.0, "total_usage": 25.8}})
    assert oc.get_credit_balance(client) == pytest.approx(14.2)


def test_get_credit_balance_without_data_envelope():
    client = _credits_client({"total_credits": 10.0, "total_usage": 3.0})
    assert oc.get_credit_balance(client) == pytest.approx(7.0)


def test_get_credit_balance_missing_fields_returns_none():
    assert oc.get_credit_balance(_credits_client({"data": {"total_credits": 40.0}})) is None


def test_get_credit_balance_on_exception_returns_none():
    client = MagicMock()
    client.credits.get_credits.side_effect = RuntimeError("boom")
    assert oc.get_credit_balance(client) is None
