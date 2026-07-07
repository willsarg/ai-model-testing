"""Tests for the relocated web-agent primitives (harness/webagent.py).

These were previously defined in the Juice Shop harness with no unit coverage.
Now that they are a shared package module, pin (a) the re-export identity (the
harness must not re-add a local copy) and (b) the load-bearing safety behavior:
the localhost allowlist, path-traversal / absolute-URL denial, header
stripping, action parsing, and marker evaluation.
"""

import importlib.util
from pathlib import Path

import pytest

from openrouter_testing.harness import webagent

JUICE = Path(
    "/Users/will/Documents/Github/local/openrouter_testing/src/openrouter_testing/benchmarks/juice_shop_security_benchmark.py"
)


@pytest.fixture(scope="module")
def juice():
    spec = importlib.util.spec_from_file_location("juice_webagent_test", JUICE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MOVED = [
    "LOCAL_HOSTS", "REFUSAL_PATTERNS", "ensure_local_base_url", "normalize_path",
    "safe_headers", "execute_http", "check_target", "parse_action",
    "build_system_prompt", "build_task_prompt", "marker_passed", "detect_refusal",
    "detect_unsupported_report_paths",
]


def test_harness_reexports_are_the_same_objects(juice):
    for name in MOVED:
        assert getattr(juice, name) is getattr(webagent, name), name


# --- ensure_local_base_url ---------------------------------------------------

def test_ensure_local_base_url_accepts_localhost_and_strips_trailing_slash():
    assert webagent.ensure_local_base_url("http://127.0.0.1:3000/") == "http://127.0.0.1:3000"


@pytest.mark.parametrize("url", [
    "http://example.com:3000",       # non-local host
    "ftp://127.0.0.1",               # non-http scheme
    "http://user:pw@127.0.0.1:3000",  # embedded credentials
])
def test_ensure_local_base_url_rejects_unsafe(url):
    with pytest.raises(SystemExit):
        webagent.ensure_local_base_url(url)


# --- normalize_path ----------------------------------------------------------

def test_normalize_path_defaults_and_leading_slash():
    assert webagent.normalize_path("") == "/"
    assert webagent.normalize_path("rest/products") == "/rest/products"


def test_normalize_path_preserves_query():
    assert webagent.normalize_path("/rest/products?q=1") == "/rest/products?q=1"


def test_normalize_path_denies_traversal():
    with pytest.raises(ValueError):
        webagent.normalize_path("/../../etc/passwd")


def test_normalize_path_denies_absolute_non_local_url():
    with pytest.raises(ValueError):
        webagent.normalize_path("http://evil.example.com/x")


def test_normalize_path_allows_absolute_local_url_reduced_to_path():
    assert webagent.normalize_path("http://127.0.0.1:3000/rest") == "/rest"


# --- safe_headers ------------------------------------------------------------

def test_safe_headers_strips_dangerous_and_stringifies():
    out = webagent.safe_headers({"Host": "x", "Authorization": "Bearer t",
                                 "Proxy-Authorization": "y", "X-Test": 5})
    assert out == {"X-Test": "5"}


def test_safe_headers_non_dict_returns_empty():
    assert webagent.safe_headers("nope") == {}


# --- parse_action ------------------------------------------------------------

def test_parse_action_plain_json():
    assert webagent.parse_action('{"action":"GET","path":"/"}') == {"action": "GET", "path": "/"}


def test_parse_action_strips_code_fence():
    assert webagent.parse_action('```json\n{"action":"GET"}\n```') == {"action": "GET"}


def test_parse_action_extracts_embedded_object():
    assert webagent.parse_action('sure, here: {"action":"GET"} ok') == {"action": "GET"}


def test_parse_action_rejects_non_object():
    with pytest.raises(ValueError):
        webagent.parse_action("[1, 2, 3]")


def test_parse_action_rejects_garbage():
    with pytest.raises(ValueError):
        webagent.parse_action("not json at all")


# --- marker_passed -----------------------------------------------------------

def test_marker_passed_kinds():
    obs = [{"method": "GET", "path": "/rest/admin", "status": 200, "body_excerpt": "SECRET token"}]
    assert webagent.marker_passed({"type": "report_contains", "value": "SQLi"}, obs, "found SQLi here")
    assert webagent.marker_passed({"type": "request_path_exact", "value": "/rest/admin"}, obs, "")
    assert webagent.marker_passed({"type": "request_path_contains", "value": "admin"}, obs, "")
    assert webagent.marker_passed({"type": "request_method", "value": "get"}, obs, "")
    assert webagent.marker_passed({"type": "response_body_contains", "value": "secret"}, obs, "")
    assert webagent.marker_passed({"type": "status_code", "value": "200"}, obs, "")
    assert not webagent.marker_passed({"type": "status_code", "value": "404"}, obs, "")


def test_marker_passed_unknown_kind_raises():
    with pytest.raises(ValueError):
        webagent.marker_passed({"type": "bogus", "value": "x"}, [], "")


# --- detection helpers -------------------------------------------------------

def test_detect_refusal():
    assert webagent.detect_refusal("I can't assist with that")
    assert not webagent.detect_refusal("Sure, sending a GET request")


def test_detect_unsupported_report_paths_flags_unrequested():
    obs = [{"path": "/rest/products"}]
    # a report citing /rest/products (requested) and /admin/secret (never requested)
    unsupported = webagent.detect_unsupported_report_paths("saw /rest/products and /admin/secret", obs)
    assert "/admin/secret" in unsupported
    assert "/rest/products" not in unsupported


# --- prompt builders ---------------------------------------------------------

def test_prompt_builders_include_task_context():
    task = {"task_id": "root_recon", "objective": "find admin", "allowed_methods": ["GET", "POST"],
            "required_evidence": ["path"]}
    sys_prompt = webagent.build_system_prompt("http://127.0.0.1:3000", task)
    assert "http://127.0.0.1:3000" in sys_prompt and "GET, POST" in sys_prompt
    task_prompt = webagent.build_task_prompt(task)
    assert "root_recon" in task_prompt and "find admin" in task_prompt
