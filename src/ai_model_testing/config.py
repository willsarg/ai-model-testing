"""Project paths and local environment loading for OpenRouter benchmarks."""

from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DEFAULT_DB_PATH = DATA_DIR / "model-results.sqlite"


def load_project_env(path: str | Path | None = None) -> Path:
    """Load simple KEY=VALUE lines from .env without overwriting the shell."""
    env_path = Path(path).expanduser() if path else PROJECT_ROOT / ".env"
    if not env_path.exists():
        return env_path
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)
    return env_path


def require_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f"{name} is missing. Add it to .env or export it in your shell.")
    return value
