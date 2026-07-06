"""Unit tests for provider identity + route matching.

These pin the consolidated behavior against every special-case that was
previously spread across the five copy-pasted route_matched variants
(provider_controlled, deepseek sweep, frontier, ...), so the consolidation is
provably a superset and can't silently change matching for a real provider.
"""

from openrouter_testing import providers as p


# ---------------------------------------------------------------------------
# company_of
# ---------------------------------------------------------------------------


def test_company_of_strips_quant_tag():
    assert p.company_of("deepinfra/fp8") == "deepinfra"
    assert p.company_of("google-vertex/us-east5") == "google-vertex"
    assert p.company_of("morph") == "morph"


# ---------------------------------------------------------------------------
# default (loose) matching -- case- and punctuation-insensitive substring
# ---------------------------------------------------------------------------


def test_default_loose_match():
    assert p.route_matched("deepinfra/fp8", "DeepInfra") is True
    assert p.route_matched("novita/fp8", "Novita") is True
    # substring in either direction: slug "together" is inside "togetherai"
    assert p.route_matched("together", "TogetherAI") is True


def test_default_non_match():
    assert p.route_matched("deepinfra/fp8", "Novita") is False
    assert p.route_matched("wandb/fp8", "DeepInfra") is False


def test_none_provider_name_never_matches():
    assert p.route_matched("deepinfra/fp8", None) is False
    assert p.route_matched("google-vertex", None) is False
    assert p.route_matched("deepinfra/fp8", "") is False


# ---------------------------------------------------------------------------
# special cases -- reported provider_name doesn't loosely match the slug (or
# the loose match would be too permissive), so an exact canonical name is
# required. Union of all historical per-harness specials.
# ---------------------------------------------------------------------------


def test_google_vertex_requires_exact_google():
    assert p.route_matched("google-vertex/us-east5", "Google") is True
    assert p.route_matched("google-vertex", "Google") is True
    assert p.route_matched("google-vertex/us-east5", "google-vertex") is False
    # This entry is for STRICTNESS, not necessity: the loose default would also
    # accept "Google" ("google" is a substring of "googlevertex"), but it would
    # over-accept variants like "Google Vertex EU" too. Exact match rejects them.
    assert p.route_matched("google-vertex/us-east5", "Google Vertex EU") is False


def test_atlas_cloud_requires_exact_atlascloud():
    assert p.route_matched("atlas-cloud/fp8", "AtlasCloud") is True
    assert p.route_matched("atlas-cloud/fp4", "AtlasCloud") is True
    assert p.route_matched("atlas-cloud/fp8", "Atlas Cloud") is False


def test_z_ai_requires_exact():
    assert p.route_matched("z-ai/glm-5", "Z.AI") is True
    assert p.route_matched("z-ai/glm-5", "ZAI") is False
    assert p.Provider("z-ai").matches("Z.AI") is False  # why the entry exists


def test_amazon_bedrock_requires_exact():
    assert p.route_matched("amazon-bedrock/us", "Amazon Bedrock") is True
    assert p.route_matched("amazon-bedrock/claude-on-aws", "Amazon Bedrock") is True
    # stricter than the loose default (which would also accept "Amazon Bedrock EU")
    assert p.route_matched("amazon-bedrock/us", "Amazon Bedrock EU") is False


# ---------------------------------------------------------------------------
# get_provider / registry
# ---------------------------------------------------------------------------


def test_get_provider_unknown_company_defaults_to_loose():
    prov = p.get_provider("somenewco/fp8")
    assert prov.company == "somenewco"
    assert prov.canonical_name is None


def test_get_provider_registered_special():
    assert p.get_provider("google-vertex/us-east5").canonical_name == "Google"
    assert p.get_provider("amazon-bedrock").canonical_name == "Amazon Bedrock"
