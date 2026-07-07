# OpenRouter Testing

Local-only benchmark harnesses for comparing OpenRouter models, providers, quantization routes, parameter presets, speed, cost, caching, and security-benchmark behavior.

This repo was extracted from ad hoc Codex work in `~/.codex/openrouter-benchmarks` so future agents can resume from zero context.

## Layout

- `src/openrouter_testing/`: reusable Python package code (see **Architecture**).
- `src/openrouter_testing/openrouter_client.py`: shared OpenRouter access, backed by the official `openrouter` SDK. All model calls, provider pinning, and generation-metadata fetches route through here.
- `src/openrouter_testing/harness/`: the shared harness machinery — scheduler, `Benchmark` base class, and reusable per-call / agentic / reporting building blocks.
- `src/openrouter_testing/db/`: SQLite storage — `schema`, `classify`, `importer`, re-exported through the `benchmark_db` facade.
- `src/openrouter_testing/benchmarks/`: the runnable benchmark harnesses — each a `Benchmark` subclass. Run with `python -m openrouter_testing.benchmarks.<name>`.
- `tools/`: corpus utilities (build the model catalog, rank providers, probe ZDR endpoints).
- `archive/`: the pre-refactor monolith and one-shot rerun/retry scripts, kept for reference (not maintained).
- `artifacts/2026-07-05/`: historical JSONL/TSV/Markdown outputs copied from `.codex`.
- `data/model-results.sqlite`: SQLite corpus copied from `.codex`.
- `docs/plans/`: implementation notes and migration plan.
- `.env`: local keys, ignored by git.

## Architecture

There is **one way of doing everything**: every benchmark shares the building blocks in `src/openrouter_testing/`, so a new benchmark is written by subclassing and overriding, not by re-deriving orchestration.

Package modules:

- **`openrouter_client.py`** — the only path to OpenRouter: SDK-backed `send_chat` / `send_response` / `fetch_generation`, plus `is_retry_worthy` (the single source of truth for what counts as a transient failure).
- **`scoring.py`** — the non-cyber task set (`TASKS`, `CACHE_TASK`) and the deterministic `check_score`.
- **`catalog.py`** — per-endpoint completion-token caps (`load_endpoint_caps`, `effective_max_tokens`).
- **`providers.py`** — provider tier registry / ranking (prefer tier 0–1 routes).
- **`benchmark_db.py`** — facade over the `db/` package (`schema` / `classify` / `importer`): SQLite schema and JSONL import.

The `harness/` package holds the shared machinery:

- **`runner.py`** — the one concurrent job scheduler: per-provider concurrency, a per-job timeout a stuck provider can't defeat, row streaming, in-place resume replacement, and the soft-stop budget. It owns orchestration only; how a job is executed is injected.
- **`benchmark.py`** — the `Benchmark` base class. Its `run()` owns the lifecycle: `load_existing` → `build_jobs` → Runner → flush via `write_outputs` in a `finally` (so a soft stop or Ctrl-C still persists partial results). Subclasses override `build_jobs` / `run_one` / `job_key` / `row_key` / `row_cost` / `error_row` / `write_outputs` / `runner_config`, plus the optional no-op hooks `load_existing` / `on_row` / `on_progress` / `stamp_row` / `after_run`.
- **`model_call.py`** — the shared per-call metrics assembler (`summarize_chat_call`, `meta_native_fields`) for the metadata-rich single-shot harnesses.
- **`agentic.py`** — the shared multi-turn tool loop, `run_tool_loop(base_url, task, call_turn) -> AgenticRun`: call → parse action → REPORT_FINDING (stop) or HTTP tool call → observe, then marker-based scoring.
- **`webagent.py`** — localhost-only HTTP tool-use primitives: the `LOCAL_HOSTS` allowlist, path/header sanitizing, action parsing, marker evaluation, and prompt builders.
- **`reporting.py`** — JSONL row I/O (`read_jsonl` / `write_jsonl`) and `import_sqlite`.

### The six harnesses

All six harnesses in `src/openrouter_testing/benchmarks/` are `Benchmark` subclasses:

| Harness | Class | Shape |
|---|---|---|
| `noncyber_security_top10_benchmark.py` | `NoncyberBenchmark` | single-shot, concurrent, resume + streaming |
| `deepseek_flash_parameter_sweep.py` | `DeepseekSweepBenchmark` | single-shot, 2-lane, resume + streaming + two-phase retry (`after_run`) |
| `provider_controlled_benchmark.py` | `ProviderControlledBenchmark` | single-shot, serial |
| `livebench_benchmark.py` | `LiveBenchBenchmark` | single-shot, concurrent — LiveBench tasks scored by LiveBench's own functions (coding disabled) |
| `frontier_full_suite_benchmark.py` | `FrontierFullSuiteBenchmark` | single-shot, 2-lane, reasoning-effort axis |
| `juice_shop_security_benchmark.py` | `JuiceShopBenchmark` | multi-turn agentic (drives `run_tool_loop`) |

### Writing a new benchmark

Subclass `Benchmark`, implement the abstract methods, and let `run()` handle scheduling + soft-stop-safe output flushing. The only thing that makes a benchmark single-shot vs. agentic is what `run_one(job)` does:

- **Single-shot** — call the model once and score it. See `ProviderControlledBenchmark` in `provider_controlled_benchmark.py`.
- **Agentic** — drive `run_tool_loop(base_url, task, call_turn)` and build the row from the returned `AgenticRun`. See `JuiceShopBenchmark` in `juice_shop_security_benchmark.py`.

Add resume by overriding `load_existing`; stream rows as they finish with `on_row`; do a post-run pass (e.g. retrying transient failures) with `after_run`. Keep any per-provider semaphore / token clamping inside `run_one` — the Runner is deliberately ignorant of it, which also keeps `run_one` the monkeypatch seam for tests.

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
uv run python -m compileall src
```

Run the test suite (offline unit + regression tests):

```bash
uv run python -m pytest -q
```

Import raw JSONL artifacts into SQLite:

```bash
uv run or-import-results --db data/model-results.sqlite artifacts/2026-07-05
```

Snapshot current OpenRouter model and endpoint metadata for models already present in SQLite:

```bash
uv run or-snapshot-metadata --db data/model-results.sqlite
```

Run a small DeepSeek Flash concurrency smoke:

```bash
uv run python -m openrouter_testing.benchmarks.deepseek_flash_parameter_sweep \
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
uv run python -m openrouter_testing.benchmarks.deepseek_flash_parameter_sweep \
  --force \
  --soft-stop-usd 0.5 \
  --concurrency 7 \
  --per-endpoint-concurrency 1
```

## Running the benchmarks

Every harness runs through the SDK-backed client (`openrouter_client.py`) and streams results to JSONL + TSV + SQLite as they complete. All harnesses need `OPENROUTER_API_KEY`; only the Juice Shop lanes need OWASP Juice Shop running at `http://127.0.0.1:3000` (`juice_shop_security_benchmark.py`, plus the frontier/deepseek suites unless run with `--skip-juice`).

- **Spend is capped and partial results are never lost.** Each harness takes a soft-stop budget (`--soft-stop-usd`, or a module constant). When it trips, the run stops issuing calls but still flushes everything collected so far.
- **Performance — use concurrency.** After each model call the metadata-rich harnesses fetch OpenRouter generation metadata (`provider_name`, native token counts, `generation_time`, cost). That endpoint is eventually-consistent, so it adds ~5–9s of polling per call. The concurrent harnesses (`noncyber`, `deepseek`, `juice`) hide this behind `--concurrency` by interleaving providers, so a real run wants high concurrency (e.g. `--concurrency 8`) across several `--endpoint`s. At `--concurrency 1–2` they will feel very slow. The serial harnesses default to `--concurrency 1` (`provider_controlled`, its rerun, and `frontier`) and pay that latency per call by design — all still share the same Runner, just with concurrency 1.
- **Provider `HTTP 429`s** under concurrency are recorded as row errors, not crashes; lower `--per-endpoint-concurrency` or drop the throttled provider.
- **The DeepSeek sweep auto-retries retry-worthy errors** (HTTP 429/5xx, transport errors) once, after its initial job set finishes. Non-retryable errors (HTTP 400/401/403/404, which would fail identically again) are not retried. Disable with `--no-auto-retry`.
- **Resume is retry-aware across separate runs, too.** By default (without `--no-resume`) a job already recorded on disk as *succeeded*, or *failed non-retryably*, is skipped. A job recorded as failed with a retry-worthy error (429/5xx/transport) is **not** treated as done — just re-running the same command will pick it back up, without needing `--no-resume` (which would redo every job, including the ones that already succeeded).

A fast, self-contained real run (no Juice Shop needed):

```bash
uv run python -m openrouter_testing.benchmarks.deepseek_flash_parameter_sweep \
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
