#!/usr/bin/env python3
import argparse
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

from openrouter_testing import benchmark_db
from openrouter_testing.config import load_project_env


OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"


def request_json(url, api_key):  # pragma: no cover - thin urllib wrapper (network)
    headers = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def models_from_db(con):
    rows = con.execute(
        """
        SELECT DISTINCT requested_model
        FROM results
        WHERE requested_model IS NOT NULL AND requested_model != ''
        ORDER BY requested_model
        """
    ).fetchall()
    return [row[0] for row in rows]


def snapshot_models(con, models, api_key):
    captured_at = benchmark_db.utc_now()
    catalog = request_json(OPENROUTER_MODELS_URL, api_key).get("data", [])
    catalog_by_id = {model.get("id"): model for model in catalog}
    inserted = 0
    for model_id in models:
        model_meta = catalog_by_id.get(model_id)
        if model_meta:
            benchmark_db.insert_endpoint_snapshot(
                con,
                captured_at=captured_at,
                model=model_id,
                endpoint=None,
                raw=model_meta,
            )
            inserted += 1
        endpoint_url = f"{OPENROUTER_MODELS_URL}/{model_id}/endpoints"
        try:
            endpoint_data = request_json(endpoint_url, api_key)
        except urllib.error.HTTPError as exc:
            print(f"ENDPOINTS {model_id}: HTTP {exc.code}")
            continue
        endpoints = (endpoint_data.get("data") or {}).get("endpoints") or []
        for endpoint in endpoints:
            endpoint_tag = endpoint.get("tag")
            benchmark_db.insert_endpoint_snapshot(
                con,
                captured_at=captured_at,
                model=model_id,
                endpoint=endpoint_tag,
                raw=endpoint,
            )
            inserted += 1
        print(f"SNAPSHOT {model_id}: endpoints={len(endpoints)}")
    con.commit()
    return inserted


def main():  # pragma: no cover - CLI entry: fetches from OpenRouter
    load_project_env()
    parser = argparse.ArgumentParser(description="Snapshot OpenRouter model/endpoint metadata into benchmark SQLite.")
    parser.add_argument(
        "--db",
        default=str(benchmark_db.DEFAULT_DB_PATH),
        help=f"SQLite database path. Default: {benchmark_db.DEFAULT_DB_PATH}",
    )
    parser.add_argument("--model", action="append", help="Model id to snapshot. Defaults to distinct models in DB.")
    args = parser.parse_args()

    api_key = os.environ.get("OPENROUTER_API_KEY")
    con = benchmark_db.connect(args.db)
    benchmark_db.init_db(con)
    models = args.model or models_from_db(con)
    if not models:
        raise SystemExit("No models provided and no requested_model rows found in the database.")
    inserted = snapshot_models(con, models, api_key)
    print(f"Inserted endpoint/model snapshots: {inserted}")
    print(f"Database: {Path(args.db).expanduser().resolve()}")


if __name__ == "__main__":
    main()
