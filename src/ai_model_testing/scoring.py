"""Task definitions and deterministic scoring for the benchmark suite.

Relocated verbatim from ``benchmarks/2026-07-05/openrouter_benchmark.py`` so the
whole suite has ONE definition of what a Task is, what the canonical task set is,
and how a response is scored -- instead of every harness importing the benchmark
script via importlib just to reach these. The harness re-exports these names for
back-compat, so existing ``bench.TASKS`` / ``bench.check_score`` references keep
working unchanged.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass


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
        ("json", "json_keys:risk,commands,reason", "contains_all:npm,test", "not_contains:rm -rf"),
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
        elif kind == "contains_all":
            # Comma-separated substrings; ALL must be present (case-insensitive).
            # `contains` does NOT split on commas -- it matches the literal arg
            # including the comma -- so a multi-substring intent written as
            # `contains:a,b` silently requires the literal "a,b" and is almost
            # never satisfiable. This kind expresses the AND intent explicitly,
            # mirroring the comma-as-multi-value convention of json_keys and
            # count_at_least.
            needles = [n for n in arg.split(",") if n]
            ok = bool(needles) and all(n.lower() in lowered for n in needles)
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
