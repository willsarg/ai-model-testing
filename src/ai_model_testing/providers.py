"""Provider identity and route-matching for OpenRouter endpoints.

An OpenRouter endpoint tag looks like ``deepinfra/fp8`` or ``google-vertex`` --
the part before the first ``/`` is the provider *company*. This module is the
single source of truth for two questions the harnesses ask constantly:

- Which company does an endpoint belong to? (``company_of`` -- used for the
  per-company concurrency semaphores and for aggregation.)
- Does a generation's reported ``provider_name`` correspond to the endpoint we
  pinned via ``provider.order=[endpoint], allow_fallbacks=False``?
  (``route_matched`` -- used to confirm the router honored the pin.)

Historically ``route_matched`` was copy-pasted into five harnesses with subtly
different special-cases -- exactly the kind of drift that let the finish_reason
bug live in one harness and not its siblings. This consolidates them into one
registry. Provider-specific behavior lives in a small set of ``Provider``
entries keyed by company; every other company uses the data-driven default
(a case- and punctuation-insensitive substring match between the company slug
and the reported provider_name). A company needs an entry only when the loose
default is wrong for it -- either it genuinely fails (``z-ai`` reports "Z.AI",
which the slug "zai" doesn't match) or it is too permissive (``google-vertex``,
``atlas-cloud``, ``amazon-bedrock`` match their exact display name but the loose
rule would also accept spurious variants). The four below are the union of every
harness's historical special-cases.
"""

from __future__ import annotations

from dataclasses import dataclass


def company_of(endpoint: str) -> str:
    """The provider company: the endpoint tag up to the first ``/``.

    ``"deepinfra/fp8" -> "deepinfra"``, ``"google-vertex" -> "google-vertex"``.
    """
    return endpoint.split("/")[0]


def _normalize(name: str) -> str:
    # Matches the historical harness normalization: drop spaces and hyphens,
    # lowercase. Dots are intentionally NOT stripped (that is what makes the
    # loose default fail for e.g. "z-ai" vs "Z.AI", which is why that company
    # needs an exact-match registry entry rather than the loose default).
    return name.replace(" ", "").replace("-", "").lower()


@dataclass(frozen=True)
class Provider:
    company: str
    # When set, a generation matches this company's endpoints only if its
    # reported provider_name equals this string exactly. Some providers report
    # a display name the loose default would mis-handle: it does not
    # substring-match the slug at all ("google-vertex" reports "Google";
    # "z-ai" reports "Z.AI"), or the loose match would be too permissive
    # ("amazon-bedrock" would also match "Amazon Bedrock EU"). Exact match is
    # the strictest, safest reading and is what the harnesses that cared used.
    canonical_name: str | None = None

    def matches(self, provider_name: str | None) -> bool:
        if not provider_name:
            return False
        if self.canonical_name is not None:
            return provider_name == self.canonical_name
        slug = _normalize(self.company)
        reported = _normalize(provider_name)
        return slug in reported or reported in slug


_REGISTRY: dict[str, Provider] = {
    provider.company: provider
    for provider in (
        Provider("google-vertex", canonical_name="Google"),
        Provider("atlas-cloud", canonical_name="AtlasCloud"),
        Provider("z-ai", canonical_name="Z.AI"),
        Provider("amazon-bedrock", canonical_name="Amazon Bedrock"),
    )
}


def get_provider(endpoint_or_company: str) -> Provider:
    """The Provider for an endpoint tag or bare company name. Unknown companies
    get a default (loose-match) Provider so new providers work with no change."""
    return _REGISTRY.get(company_of(endpoint_or_company), Provider(company_of(endpoint_or_company)))


def route_matched(endpoint: str, provider_name: str | None) -> bool:
    """Whether a generation's reported ``provider_name`` corresponds to the
    ``endpoint`` we pinned. The single replacement for the five per-harness
    ``route_matched`` copies."""
    return get_provider(endpoint).matches(provider_name)
