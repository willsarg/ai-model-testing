"""Tests for config env loading. os.environ is swapped for a throwaway dict so
load_project_env's setdefault can't leak into other tests."""

import pytest

from openrouter_testing import config


def test_load_project_env_parses_keys_and_ignores_comments_blanks_and_bare_lines(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text('# a comment\n\nFOO=bar\nQUOTED="baz"\nSINGLE=\'q\'\nNOEQUALS\n')
    monkeypatch.setattr(config.os, "environ", {})
    config.load_project_env(env)
    assert config.os.environ == {"FOO": "bar", "QUOTED": "baz", "SINGLE": "q"}


def test_load_project_env_does_not_override_the_shell(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("FOO=fromfile\n")
    monkeypatch.setattr(config.os, "environ", {"FOO": "fromshell"})
    config.load_project_env(env)
    assert config.os.environ["FOO"] == "fromshell"  # setdefault -> existing wins


def test_load_project_env_missing_file_is_a_noop(tmp_path):
    missing = tmp_path / "nope.env"
    assert config.load_project_env(missing) == missing.expanduser()


def test_require_env_returns_the_value_when_set(monkeypatch):
    monkeypatch.setattr(config.os, "environ", {"MYKEY": "v"})
    assert config.require_env("MYKEY") == "v"


def test_require_env_raises_systemexit_when_missing_or_empty(monkeypatch):
    monkeypatch.setattr(config.os, "environ", {"MYKEY": ""})
    with pytest.raises(SystemExit):
        config.require_env("MYKEY")
