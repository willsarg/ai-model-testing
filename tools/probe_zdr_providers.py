#!/usr/bin/env python3
"""Discover every provider endpoint for a set of models and live-probe each
one for ZDR + account access, recording results in the zdr_probes table so
later runs never have to re-guess "does this model/provider combo work."

Respectful-use design:
- Endpoint discovery (pure metadata, no inference cost) runs concurrently
  across models -- no reason to do 175 sequential round-trips for that.
- Per-provider-company concurrency (default 2), not per-exact-tag: a company
  like DeepInfra serving both `deepinfra/fp4` and `deepinfra/bf16` shares one
  limit, so we never accidentally hit one company harder just because two
  models route through different quantization tags on it.
- A 429 gets exactly one retry after a real delay. Critically, that delay
  does NOT block a worker thread: the job is deferred (not_before = now +
  delay) and the scheduler keeps other work moving in the meantime, resuming
  the deferred job once its cooldown has passed. A worker thread sleeping is
  capacity silently taken away from a concurrency budget that's supposed to
  keep many independent providers busy; a deferred job is not.
- Resumable: a (model, endpoint) pair already recorded is skipped unless
  --recheck-rate-limited is passed (only re-checks the ones that were
  inconclusive last time, not everything).
- Each probe call uses max_tokens=10 -- these are cheap discovery calls, not
  benchmark runs.
"""
import argparse
import collections
import concurrent.futures
import threading
import time
from datetime import datetime, timezone

from openrouter_testing.config import DEFAULT_DB_PATH, load_project_env
from openrouter_testing.openrouter_client import make_client, send_chat

PROBE_PROMPT = "Say OK."


def provider_company(endpoint):
    return endpoint.split("/")[0]


def classify(err):
    if err is None:
        return "ok"
    if err.startswith("HTTP "):
        try:
            code = int(err.split()[1])
        except (IndexError, ValueError):
            return "error"
        if code == 404:
            return "blocked"
        if code == 429:
            return "rate_limited"
        return "error"
    return "error"


def probe_once(client, model, endpoint):
    data, elapsed, err = send_chat(
        client, model=model,
        messages=[{"role": "user", "content": PROBE_PROMPT}],
        max_tokens=10, temperature=0,
        provider={"order": [endpoint], "allow_fallbacks": False, "zdr": True},
        attempts=1,
    )
    status = classify(err)
    cost = (data.get("usage") or {}).get("cost") or 0
    # The chat-completion response has no provider-name field (that only
    # comes from the /generation metadata endpoint) -- the endpoint tag
    # itself already identifies the provider precisely enough for this probe.
    return status, err, cost, provider_company(endpoint)


def status_code_of(err):
    if err and err.startswith("HTTP "):
        try:
            return int(err.split()[1])
        except (IndexError, ValueError):
            return None
    return None


def discover_endpoints(client, model_id):
    """Return [(tag, max_completion_tokens), ...] for every endpoint hosting
    this model. max_completion_tokens matters beyond ZDR/availability: a
    request pinned to one endpoint (allow_fallbacks=False) with max_tokens
    above that endpoint's actual completion cap gets rejected with "No
    endpoints found" -- indistinguishable at a glance from a ZDR block, but a
    completely different, avoidable problem. Observed live: qwen-2.5-7b-
    instruct via together/fp8 (cap 2048) rejected a max_tokens=6000 request.
    """
    author, slug = model_id.split("/", 1)
    try:
        r = client.endpoints.list(author=author, slug=slug).model_dump(by_alias=True)
    except Exception as exc:
        return [], repr(exc)
    endpoints = (r.get("data") or {}).get("endpoints") or []
    return [(e.get("tag"), e.get("max_completion_tokens")) for e in endpoints if e.get("tag")], None


def discover_all(client, models, concurrency):
    """Discover endpoints for every model concurrently -- these are free
    metadata calls, no reason to do them one at a time. Returns
    [(model_id, endpoint, max_completion_tokens), ...]."""
    jobs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = {executor.submit(discover_endpoints, client, model_id): model_id for model_id in models}
        for future in concurrent.futures.as_completed(futures):
            model_id = futures[future]
            endpoints, disc_err = future.result()
            if disc_err:
                print(f"  {model_id}: endpoint discovery failed: {disc_err}", flush=True)
                continue
            for endpoint, max_completion_tokens in endpoints:
                jobs.append((model_id, endpoint, max_completion_tokens))
    return jobs


def already_probed(con, recheck_rate_limited):
    cur = con.execute("SELECT model_id, endpoint, status FROM zdr_probes")
    done = {}
    for model_id, endpoint, status in cur.fetchall():
        done[(model_id, endpoint)] = status
    if recheck_rate_limited:
        done = {k: v for k, v in done.items() if v != "rate_limited"}
    return done


def record(con, lock, model_id, endpoint, result, max_completion_tokens=None):
    with lock:
        con.execute(
            """
            INSERT INTO zdr_probes (model_id, endpoint, provider_name, status, status_code, max_completion_tokens, cost, checked_at, notes)
            VALUES (:model_id, :endpoint, :provider_name, :status, :status_code, :max_completion_tokens, :cost, :checked_at, :notes)
            ON CONFLICT(model_id, endpoint) DO UPDATE SET
                provider_name=excluded.provider_name, status=excluded.status,
                status_code=excluded.status_code,
                max_completion_tokens=COALESCE(excluded.max_completion_tokens, zdr_probes.max_completion_tokens),
                cost=excluded.cost, checked_at=excluded.checked_at, notes=excluded.notes
            """,
            {
                "model_id": model_id,
                "endpoint": endpoint,
                "provider_name": result["provider_name"],
                "status": result["status"],
                "status_code": result["status_code"],
                "max_completion_tokens": max_completion_tokens,
                "cost": result["cost"],
                "checked_at": datetime.now(timezone.utc).isoformat(),
                "notes": result["notes"],
            },
        )
        con.commit()


def run_sweep(client, jobs, concurrency, per_company_concurrency, retry_delay, soft_stop_usd, on_result):
    """Drain `jobs` (a list of (model_id, endpoint)) through a bounded pool,
    deferring (not sleeping) on rate-limited endpoints. Returns total cost.
    `on_result(model_id, endpoint, result)` is called for every final result.
    """
    lock = threading.Lock()
    companies = sorted({provider_company(endpoint) for _, endpoint in jobs})
    semaphores = {company: threading.Semaphore(per_company_concurrency) for company in companies}
    total_cost = 0.0
    queue = collections.deque((m, e, False) for m, e in jobs)
    deferred = []  # (not_before_epoch_seconds, model_id, endpoint)
    futures = {}

    def run_job(model_id, endpoint, is_retry):
        with semaphores[provider_company(endpoint)]:
            status, err, cost, provider_name = probe_once(client, model_id, endpoint)
        return status, err, cost, provider_name, is_retry

    def promote_ready_deferrals():
        now = time.time()
        ready = [d for d in deferred if d[0] <= now]
        for d in ready:
            deferred.remove(d)
            queue.appendleft((d[1], d[2], True))

    def submit_more(executor):
        promote_ready_deferrals()
        while queue and len(futures) < concurrency and total_cost < soft_stop_usd:
            model_id, endpoint, is_retry = queue.popleft()
            future = executor.submit(run_job, model_id, endpoint, is_retry)
            futures[future] = (model_id, endpoint, is_retry)

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
        submit_more(executor)
        while futures or deferred:
            if not futures and deferred:
                time.sleep(max(0.0, min(d[0] for d in deferred) - time.time()))
                submit_more(executor)
                continue
            done_futures, _ = concurrent.futures.wait(futures, timeout=1.0, return_when=concurrent.futures.FIRST_COMPLETED)
            for future in done_futures:
                model_id, endpoint, is_retry = futures.pop(future)
                try:
                    status, err, cost, provider_name, _ = future.result()
                except Exception as exc:
                    status, err, cost, provider_name = "error", repr(exc), 0, None
                total_cost += cost or 0
                if status == "rate_limited" and not is_retry and retry_delay > 0:
                    deferred.append((time.time() + retry_delay, model_id, endpoint))
                    continue
                result = {
                    "status": status,
                    "status_code": status_code_of(err),
                    "cost": cost,
                    "provider_name": provider_name,
                    "notes": err,
                }
                on_result(model_id, endpoint, result, total_cost)
            submit_more(executor)
            if total_cost >= soft_stop_usd and not futures and not deferred:
                print(f"Soft stop reached: ${total_cost:.6f}", flush=True)
                break

    return total_cost


def main():
    load_project_env()
    parser = argparse.ArgumentParser()
    parser.add_argument("--sqlite-db", default=str(DEFAULT_DB_PATH))
    parser.add_argument("--model", action="append", help="Model id to probe. Repeat for multiple. Defaults to every model in model_catalog.")
    parser.add_argument("--publisher", action="append", help="Only probe models from these publishers.")
    parser.add_argument("--max-models", type=int)
    parser.add_argument("--concurrency", type=int, default=12, help="Max total concurrent probes across all providers.")
    parser.add_argument("--per-company-concurrency", type=int, default=2, help="Max concurrent probes against any single provider company.")
    parser.add_argument("--discovery-concurrency", type=int, default=12, help="Max concurrent endpoint-discovery (metadata) calls.")
    parser.add_argument("--retry-delay", type=float, default=20.0, help="Seconds to defer a 429 before one retry (does not block a worker thread).")
    parser.add_argument("--recheck-rate-limited", action="store_true", help="Re-probe (model,endpoint) pairs previously recorded as rate_limited.")
    parser.add_argument("--soft-stop-usd", type=float, default=0.50)
    parser.add_argument(
        "--backfill-caps-only", action="store_true",
        help="Only run (free) endpoint discovery and update max_completion_tokens for already-recorded "
             "(model,endpoint) pairs. No probe calls, no cost -- for filling in the column on rows "
             "recorded before it existed.",
    )
    args = parser.parse_args()

    from openrouter_testing import benchmark_db

    con = benchmark_db.connect(args.sqlite_db)
    benchmark_db.init_db(con)

    if args.model:
        models = args.model
    else:
        query = "SELECT model_id FROM model_catalog"
        params = []
        if args.publisher:
            placeholders = ",".join("?" for _ in args.publisher)
            query += f" WHERE publisher IN ({placeholders})"
            params = args.publisher
        query += " ORDER BY model_id"
        models = [row[0] for row in con.execute(query, params).fetchall()]
    if args.max_models:
        models = models[: args.max_models]

    done = already_probed(con, args.recheck_rate_limited)
    client = make_client()

    print(f"Discovering endpoints for {len(models)} models (concurrency={args.discovery_concurrency})...", flush=True)
    all_jobs = discover_all(client, models, args.discovery_concurrency)
    endpoint_caps = {(m, e): cap for m, e, cap in all_jobs}

    if args.backfill_caps_only:
        updated = 0
        for (model_id, endpoint), cap in endpoint_caps.items():
            if (model_id, endpoint) in done and cap is not None:
                con.execute(
                    "UPDATE zdr_probes SET max_completion_tokens=? WHERE model_id=? AND endpoint=?",
                    (cap, model_id, endpoint),
                )
                updated += 1
        con.commit()
        con.close()
        print(f"Backfilled max_completion_tokens for {updated} already-recorded (model,endpoint) pairs. No probe calls made.")
        return

    jobs = [(m, e) for m, e, _cap in all_jobs if (m, e) not in done]
    print(f"Prepared {len(jobs)} probe jobs (skipped {len(all_jobs) - len(jobs)} already recorded).", flush=True)

    lock = threading.Lock()

    def on_result(model_id, endpoint, result, running_cost):
        record(con, lock, model_id, endpoint, result, endpoint_caps.get((model_id, endpoint)))
        print(
            f"{model_id:50} {endpoint:20} status={result['status']:14} cost=${running_cost:.6f}",
            flush=True,
        )

    total_cost = run_sweep(
        client, jobs,
        concurrency=args.concurrency,
        per_company_concurrency=args.per_company_concurrency,
        retry_delay=args.retry_delay,
        soft_stop_usd=args.soft_stop_usd,
        on_result=on_result,
    )

    con.close()
    print(f"Done. Total probe cost: ${total_cost:.6f}")


if __name__ == "__main__":
    main()
