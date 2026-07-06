"""Endpoint capability data for the benchmark suite.

The single home for "what can this route actually do" -- starting with the
per-endpoint completion-token cap. An OpenRouter request pinned to one endpoint
(``allow_fallbacks=False``) that asks for more ``max_tokens`` than that endpoint
can produce is rejected outright with "No endpoints found" -- looks like a ZDR
block at a glance but is a different, avoidable problem. ``probe_zdr_providers``
records each endpoint's real ``max_completion_tokens`` into the ``zdr_probes``
table during discovery; the helpers here read it back so any harness can clamp
its request to the route's true ceiling.

Relocated from noncyber_security_top10_benchmark.py (which re-exports these for
back-compat) so every harness clamps the same way when migrated onto the shared
Runner, instead of only the one workhorse harness knowing about endpoint caps.
"""

from __future__ import annotations


def load_endpoint_caps(sqlite_db, routes):
    """Look up each route's actual max_completion_tokens (recorded during ZDR
    discovery) so we never request more than an endpoint can give.

    A request pinned to one endpoint (allow_fallbacks=False) with max_tokens
    above that endpoint's real completion cap gets rejected outright --
    "No endpoints found", indistinguishable at a glance from a ZDR block, but
    a completely different and avoidable problem. Observed live:
    qwen/qwen-2.5-7b-instruct via together/fp8 (cap 2048) rejected a
    max_tokens=6000 request every single time, not transiently.
    """
    if not sqlite_db:
        return {}
    from openrouter_testing import benchmark_db

    con = benchmark_db.connect(sqlite_db)
    caps = {}
    try:
        for _group, model, endpoint in routes:
            row = con.execute(
                "SELECT max_completion_tokens FROM zdr_probes WHERE model_id=? AND endpoint=?",
                (model, endpoint),
            ).fetchone()
            if row and row[0]:
                caps[(model, endpoint)] = row[0]
    finally:
        con.close()
    return caps


def effective_max_tokens(default_max_tokens, route_caps, model, endpoint):
    cap = route_caps.get((model, endpoint))
    if cap:
        return min(default_max_tokens, cap)
    return default_max_tokens
