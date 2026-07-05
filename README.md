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

Run the bounded DeepSeek Flash parameter sweep:

```bash
uv run python benchmarks/2026-07-05/deepseek_flash_parameter_sweep.py \
  --force \
  --soft-stop-usd 0.5 \
  --concurrency 6 \
  --per-endpoint-concurrency 1 \
  --endpoint deepinfra/fp4 \
  --endpoint novita/fp8 \
  --endpoint parasail/fp8 \
  --endpoint atlas-cloud/fp4 \
  --endpoint fireworks \
  --endpoint wandb/fp8
```

## Current Context

The SQLite corpus tracks raw rows, canonical results, route configs, model calls, endpoint snapshots, and imports. The current work item is DeepSeek Flash parameter/provider sweeps, with jobs interleaved across endpoints and streamed to SQLite as they complete.

Concurrency note: `--concurrency` controls total worker count. `--per-endpoint-concurrency` throttles each provider route. Jobs are round-robin interleaved across endpoints so `--concurrency 6 --per-endpoint-concurrency 1` actually runs six different providers in parallel instead of queueing one provider at a time.

DeepSeek Flash model ID: `deepseek/deepseek-v4-flash`.

Known useful endpoints from smoke testing:

- `deepinfra/fp4`
- `novita/fp8`
- `parasail/fp8`
- `atlas-cloud/fp4`
- `fireworks`
- `wandb/fp8`

Known failing or account-blocked endpoints in prior tests:

- `deepseek`
- `gmicloud/fp8`

## Safety

This repo is intended to remain local. Generated artifacts and SQLite databases are ignored by default, but they are present on disk for local analysis.
