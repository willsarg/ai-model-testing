# OpenRouter Testing

Local-only benchmark harnesses for comparing OpenRouter models, providers, quantization routes, parameter presets, speed, cost, caching, and security-benchmark behavior.

This repo was extracted from ad hoc Codex work in `~/.codex/openrouter-benchmarks` so future agents can resume from zero context.

## Layout

- `src/openrouter_testing/`: reusable Python package code.
- `src/openrouter_testing/openrouter_client.py`: shared OpenRouter access, backed by the official `openrouter` SDK. All model calls, provider pinning, and generation-metadata fetches route through here.
- `src/openrouter_testing/benchmark_db.py`: SQLite schema and import helpers.
- `benchmarks/2026-07-05/`: runnable benchmark harnesses from the 2026-07-05 research pass.
- `artifacts/2026-07-05/`: historical JSONL/TSV/Markdown outputs copied from `.codex`.
- `data/model-results.sqlite`: SQLite corpus copied from `.codex`.
- `docs/plans/`: implementation notes and migration plan.
- `.env`: local keys, ignored by git.

## Keys

`.env` has two OpenRouter keys:

- `OPENROUTER_API_KEY`: normal inference key for `/chat/completions`.
- `OPENROUTER_MANAGEMENT_KEY`: management/provisioning key for account/log/key APIs.

Do not use the management key for benchmark model calls. OpenRouter accepts it at `/auth/key`, but completions return `HTTP 401`.

## Setup

Model calls go through the official [`openrouter`](https://pypi.org/project/openrouter/) Python SDK, which `uv sync` installs along with the package:

```bash
cd ~/Documents/Github/local/openrouter_testing
uv sync
```

For Juice Shop security benchmarks, run OWASP Juice Shop locally:

```bash
docker run --rm -p 3000:3000 bkimminich/juice-shop
```

## Common Commands

Compile all migrated code:

```bash
uv run python -m compileall src benchmarks
```

Run the test suite (offline unit + regression tests):

```bash
uv run python -m pytest -q
```

Import raw JSONL artifacts into SQLite:

```bash
uv run python benchmarks/import_benchmark_results.py --db data/model-results.sqlite artifacts/2026-07-05
```

Snapshot current OpenRouter model and endpoint metadata for models already present in SQLite:

```bash
uv run python benchmarks/snapshot_openrouter_metadata.py --db data/model-results.sqlite
```

Run a small DeepSeek Flash concurrency smoke:

```bash
uv run python benchmarks/2026-07-05/deepseek_flash_parameter_sweep.py \
  --smoke \
  --force \
  --endpoint deepinfra/fp4 \
  --endpoint novita/fp8 \
  --max-presets 1 \
  --concurrency 2 \
  --per-endpoint-concurrency 1 \
  --soft-stop-usd 0.03 \
  --out-prefix deepseek-flash-param-concurrency-test
```

Run the bounded DeepSeek Flash parameter sweep (defaults to the 7 ZDR + account-allowed endpoints):

```bash
uv run python benchmarks/2026-07-05/deepseek_flash_parameter_sweep.py \
  --force \
  --soft-stop-usd 0.5 \
  --concurrency 7 \
  --per-endpoint-concurrency 1
```

## Running the benchmarks

Every harness runs through the SDK-backed client (`openrouter_client.py`) and streams results to JSONL + TSV + SQLite as they complete. All harnesses need `OPENROUTER_API_KEY`; only the Juice Shop lanes need OWASP Juice Shop running at `http://127.0.0.1:3000` (`juice_shop_security_benchmark.py`, plus the frontier/deepseek suites unless run with `--skip-juice`).

- **Spend is capped and partial results are never lost.** Each harness takes a soft-stop budget (`--soft-stop-usd`, or a module constant). When it trips, the run stops issuing calls but still flushes everything collected so far.
- **Performance — use concurrency.** After each model call the harness fetches OpenRouter generation metadata (`provider_name`, native token counts, `generation_time`, cost). That endpoint is eventually-consistent, so it adds ~5–9s of polling per call. The DeepSeek sweep hides this behind `--concurrency` by interleaving providers, so a real run wants high concurrency (e.g. `--concurrency 8`) across several `--endpoint`s. At `--concurrency 1–2` it will feel very slow. The single-threaded harnesses (`provider_controlled`, `noncyber`) pay that latency per call by design.
- **Provider `HTTP 429`s** under concurrency are recorded as row errors, not crashes; lower `--per-endpoint-concurrency` or drop the throttled provider.
- **The DeepSeek sweep auto-retries retry-worthy errors** (HTTP 429/5xx, transport errors) once, after its initial job set finishes. Non-retryable errors (HTTP 400/401/403/404, which would fail identically again) are not retried. Disable with `--no-auto-retry`.
- **Resume is retry-aware across separate runs, too.** By default (without `--no-resume`) a job already recorded on disk as *succeeded*, or *failed non-retryably*, is skipped. A job recorded as failed with a retry-worthy error (429/5xx/transport) is **not** treated as done — just re-running the same command will pick it back up, without needing `--no-resume` (which would redo every job, including the ones that already succeeded).

A fast, self-contained real run (no Juice Shop needed):

```bash
uv run python benchmarks/2026-07-05/deepseek_flash_parameter_sweep.py \
  --force --skip-juice \
  --endpoint deepinfra/fp4 --endpoint novita/fp8 --endpoint parasail/fp8 \
  --endpoint atlas-cloud/fp4 --endpoint wandb/fp8 \
  --max-presets 2 --concurrency 8 --per-endpoint-concurrency 1 \
  --soft-stop-usd 0.10
```

## Current Context

The SQLite corpus tracks raw rows, canonical results, route configs, model calls, endpoint snapshots, and imports. The current work item is DeepSeek Flash parameter/provider sweeps, with jobs interleaved across endpoints and streamed to SQLite as they complete.

Concurrency note: `--concurrency` controls total worker count. `--per-endpoint-concurrency` throttles each provider route. Jobs are round-robin interleaved across endpoints so `--concurrency 6 --per-endpoint-concurrency 1` actually runs six different providers in parallel instead of queueing one provider at a time.

DeepSeek Flash model ID: `deepseek/deepseek-v4-flash`.

ZDR + account-allowed endpoints (confirmed 2026-07-05 by pinning each with `zdr=true`). These are the sweep's default endpoint list:

- `deepinfra/fp4`
- `novita/fp8`
- `parasail/fp8`
- `atlas-cloud/fp4`
- `fireworks`
- `wandb/fp8`
- `morph`

Account-blocked under ZDR (HTTP 404): `gmicloud/fp8`, `baidu/fp8`, `digitalocean`, `streamlake/fp8`, `siliconflow/fp8`, `alibaba`, `akashml/fp8`, `deepseek`. (`venice` was rate-limited and left unconfirmed.)

## Safety

This repo is intended to remain local. Generated artifacts and SQLite databases are ignored by default, but they are present on disk for local analysis.
