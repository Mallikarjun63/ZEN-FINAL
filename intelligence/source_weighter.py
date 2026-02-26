"""
intelligence/source_weighter.py
────────────────────────────────
Assigns authority weight and official-status flag to a result based on its URL.

Tiers
─────
  Tier 1 — Official government (weight 1.0, is_official=True)
  Tier 2 — Trusted civic/educational (weight 0.7, is_official=False)
  Tier 3 — Community/social (weight 0.4, is_official=False)
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List


# ─── Tier 1: Official Indian government domains ───────────────────────────────
_OFFICIAL_DOMAINS: List[str] = [
    # Generic gov patterns
    ".gov.in", ".nic.in",
    "india.gov.in", "mygov.in", "pmindia.gov.in",
    # Specific ministries / portals
    "cbse.gov.in", "cbseacademic.nic.in",
    "uidai.gov.in",
    "passportindia.gov.in",
    "incometax.gov.in", "tin.tin.nsdl.com",
    "epfindia.gov.in", "esic.gov.in",
    "rto.gov.in", "parivahan.gov.in",
    "digitalindia.gov.in",
    "meahelpline.gov.in",
    "digilocker.gov.in",
    "aicte-india.org",
    "ugc.ac.in",
    # YouTube official channels (identified by channel in URL)
    "youtube.com/user/cbseindia",
    "youtube.com/c/incometaxindia",
    "youtube.com/c/mygovindia",
]

# ─── Tier 2: Trusted civic/educational sources ────────────────────────────────
_TRUSTED_DOMAINS: List[str] = [
    "cleartax.in", "taxguru.in",
    "bankbazaar.com", "paisabazaar.com",
    "indiafilings.com", "vakilsearch.com",
    "caclubindia.com",
    "wikipedia.org",
    "ndtv.com", "thehindu.com", "timesofindia.com",
    "jagran.com", "amarujala.com",
    "legalserviceindia.com",
    "lawrato.com",
    "cbse.results.nic.in",
    "youtube.com",          # generic YouTube (lower than official channels)
]

# ─── Tier 3: Community social ────────────────────────────────────────────────
_COMMUNITY_DOMAINS: List[str] = [
    "reddit.com",
    "twitter.com", "x.com",
    "quora.com",
    "facebook.com",
]


@dataclass
class SourceWeight:
    weight: float          # 0.0 – 1.0
    is_official: bool
    tier: int              # 1, 2, or 3
    source_label: str      # Human-readable label


def _extract_domain(url: str) -> str:
    """Return lowercase domain from a URL string."""
    url = url.lower().strip()
    # Strip scheme
    url = re.sub(r"^https?://", "", url)
    # Take up to the first slash
    return url.split("/")[0]


def weigh_source(result: Dict[str, Any]) -> SourceWeight:
    """
    Compute authority weight for a single result dict.

    Parameters
    ----------
    result : Dict with at minimum a ``url`` key.

    Returns
    -------
    SourceWeight dataclass.
    """
    url = result.get("url", "")
    full_lower = url.lower()
    domain = _extract_domain(url)

    # ── Tier 1 check ─────────────────────────────────────────────────────────
    for official in _OFFICIAL_DOMAINS:
        if official in full_lower:
            return SourceWeight(
                weight=1.0,
                is_official=True,
                tier=1,
                source_label="Official Government Source",
            )

    # ── Tier 2 check ─────────────────────────────────────────────────────────
    for trusted in _TRUSTED_DOMAINS:
        if trusted in domain or trusted in full_lower:
            return SourceWeight(
                weight=0.7,
                is_official=False,
                tier=2,
                source_label="Trusted Civic/Educational Source",
            )

    # ── Tier 3 check ─────────────────────────────────────────────────────────
    for community in _COMMUNITY_DOMAINS:
        if community in domain:
            return SourceWeight(
                weight=0.4,
                is_official=False,
                tier=3,
                source_label="⚠️ Community Source — verify independently",
            )

    # ── Unknown ───────────────────────────────────────────────────────────────
    return SourceWeight(
        weight=0.5,
        is_official=False,
        tier=2,
        source_label="External Source",
    )


def annotate_results(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Add ``weight``, ``is_official``, ``source_tier``, and ``source_label``
    keys to each result dict in-place (returns new dicts, does not mutate).
    """
    annotated = []
    for r in results:
        sw = weigh_source(r)
        enriched = dict(r)
        enriched["weight"] = sw.weight
        enriched["is_official"] = sw.is_official
        enriched["source_tier"] = sw.tier
        enriched["source_label"] = sw.source_label
        annotated.append(enriched)
    return annotated
