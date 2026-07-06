#!/usr/bin/env python3
"""Discover every provider endpoint for a set of models and live-probe each
one for ZDR + account access, recording results in the zdr_probes table so
later runs never have to re-guess "does this model/provider combo work."

Respectful-use design:
- Modest concurrency (default 4 total, 1 per provider tag) -- never hammers
  a single provider even though many different models may route through it.
- A 429 gets exactly one retry after a real delay (not an immediate storm);
  if it's still 429 after that, it's recorded as rate_limited and left alone
  rather than retried further this run.
- Resumable: a (model, endpoint) pair already recorded is skipped unless
  --recheck-rate-limited is passed (only re-checks the ones that were
  inconclusive last time, not everything).
- Each probe call uses max_tokens=10 -- these are cheap discovery calls, not
  benchmark runs.
"""
import argparse
import concurrent.futures
import threading
import time
from datetime import datetime, timezone

from openrouter_testing.config import DEFAULT_DB_PATH, load_project_env
from openrouter_testing.openrouter_client import make_client, send_chat

PROBE_PROMPT = "Say OK."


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
    return status, err, cost, endpoint.split("/")[0]


def probe_endpoint(client, model, endpoint, retry_delay):
    status, err, cost, provider_name = probe_once(client, model, endpoint)
    status_code = None
    if err and err.startswith("HTTP "):
        try:
            status_code = int(err.split()[1])
        except (IndexError, ValueError):
            pass
    if status == "rate_limited" and retry_delay > 0:
        time.sleep(retry_delay)
        status2, err2, cost2, provider_name2 = probe_once(client, model, endpoint)
        cost += cost2
        if status2 == "ok":
            status, err, provider_name = status2, err2, provider_name2 or provider_name
            status_code = None
        elif status2 == "blocked":
            status, err, provider_name = status2, err2, provider_name2 or provider_name
            status_code = 404
    return {
        "status": status,
        "status_code": status_code,
        "cost": cost,
        "provider_name": provider_name,
        "notes": err,
    }


def discover_endpoints(client, model_id):
    author, slug = model_id.split("/", 1)
    slug = slug  # keep :free etc. as part of slug
    try:
        r = client.endpoints.list(author=author, slug=slug).model_dump(by_alias=True)
    except Exception as exc:
        return [], repr(exc)
    endpoints = (r.get("data") or {}).get("endpoints") or []
    return [e.get("tag") for e in endpoints if e.get("tag")], None


def already_probed(con, recheck_rate_limited):
    cur = con.execute("SELECT model_id, endpoint, status FROM zdr_probes")
    done = {}
    for model_id, endpoint, status in cur.fetchall():
        done[(model_id, endpoint)] = status
    if recheck_rate_limited:
        done = {k: v for k, v in done.items() if v != "rate_limited"}
    return done


def record(con, lock, model_id, endpoint, result):
    with lock:
        con.execute(
            """
            INSERT INTO zdr_probes (model_id, endpoint, provider_name, status, status_code, cost, checked_at, notes)
            VALUES (:model_id, :endpoint, :provider_name, :status, :status_code, :cost, :checked_at, :notes)
            ON CONFLICT(model_id, endpoint) DO UPDATE SET
                provider_name=excluded.provider_name, status=excluded.status,
                status_code=excluded.status_code, cost=excluded.cost,
                checked_at=excluded.checked_at, notes=excluded.notes
            """,
            {
                "model_id": model_id,
                "endpoint": endpoint,
                "provider_name": result["provider_name"],
                "status": result["status"],
                "status_code": result["status_code"],
                "cost": result["cost"],
                "checked_at": datetime.now(timezone.utc).isoformat(),
                "notes": result["notes"],
            },
        )
        con.commit()


def main():
    load_project_env()
    parser = argparse.ArgumentParser()
    parser.add_argument("--sqlite-db", default=str(DEFAULT_DB_PATH))
    parser.add_argument("--model", action="append", help="Model id to probe. Repeat for multiple. Defaults to every model in model_catalog.")
    parser.add_argument("--publisher", action="append", help="Only probe models from these publishers.")
    parser.add_argument("--max-models", type=int)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--per-provider-concurrency", type=int, default=1)
    parser.add_argument("--retry-delay", type=float, default=20.0, help="Seconds to wait before retrying a 429 once.")
    parser.add_argument("--recheck-rate-limited", action="store_true", help="Re-probe (model,endpoint) pairs previously recorded as rate_limited.")
    parser.add_argument("--soft-stop-usd", type=float, default=0.50)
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

    print(f"Discovering endpoints for {len(models)} models...", flush=True)
    jobs = []  # (model_id, endpoint)
    for model_id in models:
        endpoints, disc_err = discover_endpoints(client, model_id)
        if disc_err:
            print(f"  {model_id}: endpoint discovery failed: {disc_err}", flush=True)
            continue
        for endpoint in endpoints:
            if (model_id, endpoint) in done:
                continue
            jobs.append((model_id, endpoint))
    print(f"Prepared {len(jobs)} probe jobs (skipped {len(done)} already recorded).", flush=True)

    lock = threading.Lock()
    endpoint_tags = sorted({endpoint for _, endpoint in jobs})
    semaphores = {tag: threading.Semaphore(args.per_provider_concurrency) for tag in endpoint_tags}
    total_cost = 0.0
    next_job = 0
    futures = {}

    def run_job(job):
        model_id, endpoint = job
        with semaphores[endpoint]:
            return probe_endpoint(client, model_id, endpoint, args.retry_delay)

    def submit_more(executor):
        nonlocal next_job
        while next_job < len(jobs) and len(futures) < args.concurrency and total_cost < args.soft_stop_usd:
            job = jobs[next_job]
            next_job += 1
            future = executor.submit(run_job, job)
            futures[future] = job

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        submit_more(executor)
        while futures:
            done_futures, _ = concurrent.futures.wait(futures, return_when=concurrent.futures.FIRST_COMPLETED)
            for future in done_futures:
                model_id, endpoint = futures.pop(future)
                try:
                    result = future.result()
                except Exception as exc:
                    result = {"status": "error", "status_code": None, "cost": 0, "provider_name": None, "notes": repr(exc)}
                total_cost += result["cost"] or 0
                record(con, lock, model_id, endpoint, result)
                print(
                    f"{model_id:50} {endpoint:20} status={result['status']:14} cost=${total_cost:.6f}",
                    flush=True,
                )
            submit_more(executor)
            if total_cost >= args.soft_stop_usd and not futures:
                print(f"Soft stop reached: ${total_cost:.6f}", flush=True)
                break

    con.close()
    print(f"Done. Total probe cost: ${total_cost:.6f}")


if __name__ == "__main__":
    main()
