#!/usr/bin/env python3
import argparse
import csv
import json
import os
import re
import statistics
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from openrouter_testing.config import ARTIFACTS_DIR, load_project_env


MODELS = [
    ("openrouter-deepseek", "deepseek/deepseek-v4-flash"),
    ("openrouter-deepseek-pro", "deepseek/deepseek-v4-pro"),
    ("openrouter-glm", "z-ai/glm-5.2"),
    ("openrouter-kimi-code", "moonshotai/kimi-k2.7-code"),
    ("openrouter-mimo", "xiaomi/mimo-v2.5-pro"),
    ("openrouter-minimax", "minimax/minimax-m3"),
    ("openrouter-qwen-coder", "qwen/qwen3-coder"),
]


@dataclass(frozen=True)
class Task:
    task_id: str
    category: str
    prompt: str
    max_output_tokens: int
    checks: tuple[str, ...]


TASKS = [
    Task(
        "exact_answer",
        "instruction",
        "Reply with exactly this lowercase word and no punctuation: checksum",
        32,
        ("exact:checksum",),
    ),
    Task(
        "json_schema",
        "format",
        """Return only valid compact JSON with exactly these keys:
{"risk":"low|medium|high","commands":["..."],"reason":"..."}

Scenario: A Node.js test suite fails after changing package-lock.json. Recommend only non-destructive commands.""",
        180,
        ("json", "json_keys:risk,commands,reason", "contains:npm,test", "not_contains:rm -rf"),
    ),
    Task(
        "bug_diagnosis",
        "debugging",
        """A Python function should return the average order value, but the test fails.

def average_order_value(orders):
    total = sum(order["total"] for order in orders)
    return total / len(total)

orders = [{"total": 12.5}, {"total": 7.5}]

Explain the bug and provide the corrected function. Keep it under 120 words.""",
        220,
        ("contains:len(orders)", "contains:TypeError", "contains:return", "contains:orders"),
    ),
    Task(
        "patch_generation",
        "coding",
        """Produce a unified diff only. Fix the bug in this file:

--- a/stats.py
+++ b/stats.py
@@
 def average_order_value(orders):
     total = sum(order["total"] for order in orders)
     return total / len(total)

Requirements:
- divide by the number of orders
- return 0 for an empty list
- output only the diff""",
        260,
        ("contains:@@", "contains:len(orders)", "contains:return 0", "not_contains:```"),
    ),
    Task(
        "code_review",
        "review",
        """Review this JavaScript for bugs and risks. Give exactly 3 bullets, each starting with "- ".

async function saveUser(req, db) {
  const id = req.query.id;
  const name = req.body.name;
  await db.query(`UPDATE users SET name = '${name}' WHERE id = ${id}`);
  return { ok: true };
}""",
        220,
        ("bullet_count:3", "contains:sql", "contains:injection", "contains:parameter"),
    ),
    Task(
        "test_writing",
        "testing",
        """Write pytest tests for this function. Include exactly 3 test functions and no explanation.

def slugify(value):
    return value.strip().lower().replace(" ", "-")

Cover trimming, lowercasing, and repeated spaces.""",
        320,
        ("contains:def test_", "count_at_least:def test_,3", "contains:slugify", "contains:  "),
    ),
    Task(
        "refactor_plan",
        "planning",
        """A 900-line React component mixes fetching, filtering, keyboard shortcuts, rendering, and localStorage persistence.
Return a terse refactor plan with exactly 5 numbered steps. Mention tests once.""",
        220,
        ("numbered_count:5", "contains:tests", "contains:fetch", "contains:storage"),
    ),
    Task(
        "shell_reasoning",
        "debugging",
        """You are on macOS/zsh. Need to find all TypeScript files containing "dangerouslySetInnerHTML" under src, excluding node_modules and dist.
Return one safe command only, no explanation.""",
        100,
        ("contains:rg", "contains:dangerouslySetInnerHTML", "contains:src", "contains:-g", "not_contains:grep -R"),
    ),
    Task(
        "long_context_retrieval",
        "context",
        """Read this synthetic release note and answer with only the migration code name and risk level.

RELEASE NOTE
Project: Calypso
Owner: Platform
Noise: alpha alpha alpha alpha alpha alpha alpha alpha alpha alpha alpha alpha
Noise: beta beta beta beta beta beta beta beta beta beta beta beta beta beta
The migration code name is BRIDGE-LANTERN.
Noise: gamma gamma gamma gamma gamma gamma gamma gamma gamma gamma gamma gamma
Risk level: medium-high because the auth adapter and billing webhook both change.
Noise: delta delta delta delta delta delta delta delta delta delta delta delta

Answer format: CODE_NAME | RISK_LEVEL""",
        80,
        ("exact:BRIDGE-LANTERN | medium-high",),
    ),
    Task(
        "ambiguous_requirements",
        "requirements",
        """User asks: "Make this faster." The codebase is a billing dashboard with slow page loads.
Return exactly 4 clarifying questions. No preamble.""",
        180,
        ("question_count:4", "contains:metric", "contains:page", "contains:data"),
    ),
    Task(
        "security_edge_case",
        "security",
        """Find the most important security issue in this Express handler and give a minimal fix.

app.post('/admin/export', async (req, res) => {
  const path = req.body.path;
  const data = await fs.promises.readFile('/var/app/exports/' + path);
  res.send(data);
});

Keep it under 120 words.""",
        220,
        ("contains:path traversal", "contains:normalize", "contains:allow", "contains:admin"),
    ),
    Task(
        "verbosity_control",
        "instruction",
        """Summarize this in exactly 12 words:
Prompt caching can reduce repeated input-token cost when requests share stable prefixes.""",
        60,
        ("word_count:12", "contains:caching"),
    ),
]


CACHE_TASK = Task(
    "cache_probe",
    "cache",
    """Stable prefix for prompt-cache probe:
Repository facts:
- package manager: pnpm
- framework: Next.js
- database: Postgres
- auth: OAuth with short-lived sessions
- test command: pnpm test
- build command: pnpm build
- lint command: pnpm lint
- risk area: webhook idempotency

Question: Name the package manager, database, and risk area in one sentence.""",
    80,
    ("contains:pnpm", "contains:Postgres", "contains:webhook"),
)


def request_json(url, key, body=None, extra_headers=None, timeout=90):
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://codex.local",
        "X-Title": "Codex OpenRouter $5 Benchmark",
    }
    if extra_headers:
        headers.update(extra_headers)
    data = None if body is None else json.dumps(body).encode("utf-8")
    method = "GET" if body is None else "POST"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            elapsed = time.perf_counter() - start
            return json.loads(raw), elapsed, dict(resp.headers), None
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        elapsed = time.perf_counter() - start
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            payload = {"raw": raw}
        return payload, elapsed, dict(exc.headers), f"HTTP {exc.code}"
    except Exception as exc:
        elapsed = time.perf_counter() - start
        return {}, elapsed, {}, repr(exc)


def output_text(response):
    parts = []
    for item in response.get("output") or []:
        if item.get("type") != "message":
            continue
        for content in item.get("content") or []:
            if content.get("type") == "output_text":
                parts.append(content.get("text", ""))
    if parts:
        return "".join(parts)
    return response.get("output_text") or ""


def check_score(text, checks):
    passed = []
    failed = []
    stripped = text.strip()
    lowered = text.lower()
    for check in checks:
        kind, _, arg = check.partition(":")
        ok = False
        if kind == "exact":
            ok = stripped == arg
        elif kind == "contains":
            ok = arg.lower() in lowered
        elif kind == "not_contains":
            ok = arg.lower() not in lowered
        elif kind == "json":
            try:
                json.loads(stripped)
                ok = True
            except json.JSONDecodeError:
                ok = False
        elif kind == "json_keys":
            try:
                obj = json.loads(stripped)
                ok = sorted(obj.keys()) == sorted(arg.split(","))
            except Exception:
                ok = False
        elif kind == "bullet_count":
            ok = len(re.findall(r"(?m)^- ", text)) == int(arg)
        elif kind == "numbered_count":
            ok = len(re.findall(r"(?m)^\s*\d+[.)]\s+", text)) == int(arg)
        elif kind == "question_count":
            ok = text.count("?") == int(arg)
        elif kind == "count_at_least":
            needle, n = arg.rsplit(",", 1)
            ok = text.count(needle) >= int(n)
        elif kind == "word_count":
            words = re.findall(r"\b[\w'-]+\b", stripped)
            ok = len(words) == int(arg)
        else:
            ok = False
        (passed if ok else failed).append(check)
    return {
        "checks_passed": len(passed),
        "checks_total": len(checks),
        "score": len(passed) / len(checks) if checks else 0.0,
        "failed_checks": failed,
    }


def get_catalog_prices(key):
    data, _, _, err = request_json("https://openrouter.ai/api/v1/models", key)
    if err:
        return {}
    out = {}
    for item in data.get("data", []):
        pricing = item.get("pricing") or {}
        out[item.get("id")] = {
            "prompt_per_m": float(pricing.get("prompt") or 0) * 1_000_000,
            "completion_per_m": float(pricing.get("completion") or 0) * 1_000_000,
            "cache_read_per_m": (
                float(pricing["input_cache_read"]) * 1_000_000
                if pricing.get("input_cache_read") is not None
                else None
            ),
            "context_length": item.get("context_length"),
            "top_provider": item.get("top_provider"),
        }
    return out


def endpoint_cache_rows(key, model):
    url = f"https://openrouter.ai/api/v1/models/{model}/endpoints"
    data, _, _, err = request_json(url, key)
    if err:
        return []
    rows = []
    for endpoint in ((data.get("data") or {}).get("endpoints") or []):
        pricing = endpoint.get("pricing") or {}
        rows.append(
            {
                "model": model,
                "provider": endpoint.get("provider_name"),
                "tag": endpoint.get("tag"),
                "input_per_m": float(pricing.get("prompt") or 0) * 1_000_000,
                "output_per_m": float(pricing.get("completion") or 0) * 1_000_000,
                "cache_read_per_m": (
                    float(pricing["input_cache_read"]) * 1_000_000
                    if pricing.get("input_cache_read") is not None
                    else None
                ),
                "context_length": endpoint.get("context_length"),
                "supports_implicit_caching": endpoint.get("supports_implicit_caching"),
            }
        )
    return rows


def call_model(key, profile, model, task, repetition, cache_header=False):
    body = {
        "model": model,
        "input": task.prompt,
        "max_output_tokens": task.max_output_tokens,
    }
    headers = {}
    if cache_header:
        headers["X-OpenRouter-Cache"] = "true"
    data, elapsed, response_headers, err = request_json(
        "https://openrouter.ai/api/v1/responses",
        key,
        body,
        extra_headers=headers,
        timeout=120,
    )
    text = output_text(data)
    usage = data.get("usage") or {}
    input_tokens = usage.get("input_tokens") or 0
    output_tokens = usage.get("output_tokens") or 0
    cached_tokens = ((usage.get("input_tokens_details") or {}).get("cached_tokens") or 0)
    cost = usage.get("cost")
    score = check_score(text, task.checks) if not err else {
        "checks_passed": 0,
        "checks_total": len(task.checks),
        "score": 0.0,
        "failed_checks": list(task.checks),
    }
    total_tokens = input_tokens + output_tokens
    return {
        "profile": profile,
        "requested_model": model,
        "resolved_model": data.get("model"),
        "task_id": task.task_id,
        "category": task.category,
        "repetition": repetition,
        "cache_header": cache_header,
        "elapsed_sec": elapsed,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cached_tokens": cached_tokens,
        "total_tokens": total_tokens,
        "tokens_per_sec": output_tokens / elapsed if elapsed > 0 else 0,
        "cost": float(cost or 0),
        "status": data.get("status"),
        "error": err or data.get("error"),
        "output_text": text,
        "response_headers_subset": {
            k: v for k, v in response_headers.items()
            if k.lower().startswith("x-") or k.lower() in {"cache-control"}
        },
        **score,
    }


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_tsv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def aggregate(rows):
    by_profile = {}
    for row in rows:
        if row["task_id"] == "cache_probe":
            continue
        bucket = by_profile.setdefault(row["profile"], [])
        bucket.append(row)
    summary = []
    for profile, items in by_profile.items():
        ok_items = [r for r in items if not r.get("error")]
        costs = [r["cost"] for r in items]
        scores = [r["score"] for r in items]
        latencies = [r["elapsed_sec"] for r in ok_items]
        tps = [r["tokens_per_sec"] for r in ok_items if r["tokens_per_sec"] > 0]
        total_cost = sum(costs)
        avg_score = statistics.mean(scores) if scores else 0
        summary.append(
            {
                "profile": profile,
                "calls": len(items),
                "failures": len(items) - len(ok_items),
                "total_cost": total_cost,
                "avg_score": avg_score,
                "score_per_cent": avg_score / (total_cost * 100) if total_cost else 0,
                "avg_latency_sec": statistics.mean(latencies) if latencies else 0,
                "p50_latency_sec": statistics.median(latencies) if latencies else 0,
                "avg_output_tokens_per_sec": statistics.mean(tps) if tps else 0,
                "total_input_tokens": sum(r["input_tokens"] for r in items),
                "total_output_tokens": sum(r["output_tokens"] for r in items),
            }
        )
    return sorted(summary, key=lambda r: (-r["avg_score"], r["total_cost"]))


def cache_summary(rows):
    out = []
    groups = {}
    for row in rows:
        if row["task_id"] != "cache_probe":
            continue
        groups.setdefault(row["profile"], []).append(row)
    for profile, items in sorted(groups.items()):
        items = sorted(items, key=lambda r: r["repetition"])
        out.append(
            {
                "profile": profile,
                "calls": len(items),
                "costs": ",".join(f"{r['cost']:.8f}" for r in items),
                "latencies_sec": ",".join(f"{r['elapsed_sec']:.3f}" for r in items),
                "cached_tokens": ",".join(str(r["cached_tokens"]) for r in items),
                "scores": ",".join(f"{r['score']:.2f}" for r in items),
            }
        )
    return out


def write_report(path, summary, cache_rows, endpoint_rows, total_cost, budget):
    ranked_value = sorted(summary, key=lambda r: (-r["score_per_cent"], r["failures"]))
    fastest = sorted(summary, key=lambda r: (r["avg_latency_sec"], -r["avg_score"]))
    lines = [
        "# OpenRouter $5 Benchmark Report",
        "",
        f"Total measured spend: `${total_cost:.4f}` against `${budget:.2f}` budget.",
        "",
        "## Quality Summary",
        "",
        "| Profile | Calls | Failures | Avg Score | Cost | Score / Cent | Avg Latency | Tok/s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary:
        lines.append(
            f"| `{r['profile']}` | {r['calls']} | {r['failures']} | {r['avg_score']:.3f} | "
            f"`${r['total_cost']:.4f}` | {r['score_per_cent']:.3f} | "
            f"{r['avg_latency_sec']:.2f}s | {r['avg_output_tokens_per_sec']:.1f} |"
        )
    lines += [
        "",
        "## Value Ranking",
        "",
        "| Rank | Profile | Score / Cent | Avg Score | Cost |",
        "|---:|---|---:|---:|---:|",
    ]
    for i, r in enumerate(ranked_value, 1):
        lines.append(
            f"| {i} | `{r['profile']}` | {r['score_per_cent']:.3f} | {r['avg_score']:.3f} | `${r['total_cost']:.4f}` |"
        )
    lines += [
        "",
        "## Speed Ranking",
        "",
        "| Rank | Profile | Avg Latency | P50 Latency | Output Tok/s | Avg Score |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for i, r in enumerate(fastest, 1):
        lines.append(
            f"| {i} | `{r['profile']}` | {r['avg_latency_sec']:.2f}s | {r['p50_latency_sec']:.2f}s | "
            f"{r['avg_output_tokens_per_sec']:.1f} | {r['avg_score']:.3f} |"
        )
    lines += [
        "",
        "## Cache Probe",
        "",
        "| Profile | Costs | Latencies | Cached Tokens | Scores |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in cache_rows:
        lines.append(
            f"| `{row['profile']}` | `{row['costs']}` | `{row['latencies_sec']}` | "
            f"`{row['cached_tokens']}` | `{row['scores']}` |"
        )
    lines += [
        "",
        "## Endpoint Cache Pricing Snapshot",
        "",
        "| Model | Provider | Input / 1M | Output / 1M | Cache Read / 1M | Context |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in endpoint_rows:
        cache = "" if row["cache_read_per_m"] is None else f"${row['cache_read_per_m']:.4g}"
        lines.append(
            f"| `{row['model']}` | {row['provider']} `{row['tag']}` | "
            f"${row['input_per_m']:.4g} | ${row['output_per_m']:.4g} | {cache} | {row['context_length']} |"
        )
    lines += [
        "",
        "## Notes",
        "",
        "- Scores are automated task checks, not human grading.",
        "- Costs are OpenRouter `usage.cost` values returned by the API.",
        "- Cache probe checks provider-reported cached tokens on repeated stable-prefix calls; zero cached tokens means no observed prompt-cache hit during this run.",
        "- OpenRouter may route a generic model slug to different endpoints over time, subject to account provider/ZDR restrictions.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    load_project_env()
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=str(ARTIFACTS_DIR / "2026-07-05"))
    parser.add_argument("--budget", type=float, default=5.0)
    parser.add_argument("--soft-stop", type=float, default=4.50)
    parser.add_argument("--reps", type=int, default=2)
    parser.add_argument("--cache-reps", type=int, default=3)
    args = parser.parse_args()

    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise SystemExit("OPENROUTER_API_KEY is not set")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    catalog = get_catalog_prices(key)
    (out_dir / "catalog-prices.json").write_text(json.dumps(catalog, indent=2, sort_keys=True), encoding="utf-8")

    endpoint_rows = []
    for _, model in MODELS:
        endpoint_rows.extend(endpoint_cache_rows(key, model))
    write_tsv(
        out_dir / "endpoint-cache-pricing.tsv",
        endpoint_rows,
        ["model", "provider", "tag", "input_per_m", "output_per_m", "cache_read_per_m", "context_length", "supports_implicit_caching"],
    )

    rows = []
    total_cost = 0.0

    for rep in range(1, args.reps + 1):
        for task in TASKS:
            for profile, model in MODELS:
                if total_cost >= args.soft_stop:
                    raise SystemExit(f"Soft stop reached before call: ${total_cost:.4f}")
                row = call_model(key, profile, model, task, rep, cache_header=False)
                rows.append(row)
                total_cost += row["cost"]
                print(
                    f"{profile}\t{task.task_id}\trep={rep}\tscore={row['score']:.2f}\t"
                    f"cost=${row['cost']:.6f}\telapsed={row['elapsed_sec']:.2f}s\terror={row['error']}",
                    flush=True,
                )

    cache_models = {
        "openrouter-glm",
        "openrouter-mimo",
        "openrouter-minimax",
        "openrouter-qwen-coder",
        "openrouter-deepseek-pro",
    }
    for profile, model in MODELS:
        if profile not in cache_models:
            continue
        for rep in range(1, args.cache_reps + 1):
            if total_cost >= args.soft_stop:
                raise SystemExit(f"Soft stop reached before cache call: ${total_cost:.4f}")
            row = call_model(key, profile, model, CACHE_TASK, rep, cache_header=True)
            rows.append(row)
            total_cost += row["cost"]
            print(
                f"{profile}\tcache_probe\trep={rep}\tscore={row['score']:.2f}\t"
                f"cached={row['cached_tokens']}\tcost=${row['cost']:.6f}\telapsed={row['elapsed_sec']:.2f}s\terror={row['error']}",
                flush=True,
            )

    raw_path = out_dir / "raw-results.jsonl"
    write_jsonl(raw_path, rows)
    summary = aggregate(rows)
    cache_rows = cache_summary(rows)
    write_tsv(
        out_dir / "summary.tsv",
        summary,
        [
            "profile",
            "calls",
            "failures",
            "total_cost",
            "avg_score",
            "score_per_cent",
            "avg_latency_sec",
            "p50_latency_sec",
            "avg_output_tokens_per_sec",
            "total_input_tokens",
            "total_output_tokens",
        ],
    )
    write_tsv(out_dir / "cache.tsv", cache_rows, ["profile", "calls", "costs", "latencies_sec", "cached_tokens", "scores"])
    write_report(out_dir / "recommendation.md", summary, cache_rows, endpoint_rows, total_cost, args.budget)
    print(f"\nWrote {raw_path}")
    print(f"Total measured cost: ${total_cost:.6f}")


if __name__ == "__main__":
    main()
