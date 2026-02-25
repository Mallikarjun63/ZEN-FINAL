"""
intelligence/credibility_scorer.py
────────────────────────────────────
Computes a credibility score (0.0 – 1.0) for each result by combining:

  1. Source authority weight  (from source_weighter)
  2. TF-IDF relevance score   (from ranking pipeline, stored as _score)
  3. Recency bonus            (+0.05 if content references current/recent year)
  4. Clickbait penalty        (-0.1 if title is ALL CAPS or has excessive punctuation)
"""
from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Dict, List

_CURRENT_YEAR = datetime.now().year
_RECENT_YEARS = {str(_CURRENT_YEAR), str(_CURRENT_YEAR - 1)}

# Clickbait signals
_EXCESSIVE_PUNCT_RE = re.compile(r"[!?]{2,}")
_CAPS_WORD_RE = re.compile(r"\b[A-Z]{4,}\b")


def _recency_bonus(result: Dict[str, Any]) -> float:
    """Return +0.05 if any recent year found in title or URL."""
    haystack = (result.get("title", "") + " " + result.get("url", "")).lower()
    for yr in _RECENT_YEARS:
        if yr in haystack:
            return 0.05
    return 0.0


def _clickbait_penalty(result: Dict[str, Any]) -> float:
    """Return negative penalty value for clickbait indicators in title."""
    title = result.get("title", "")
    penalty = 0.0
    if _EXCESSIVE_PUNCT_RE.search(title):
        penalty -= 0.08
    caps_words = _CAPS_WORD_RE.findall(title)
    if len(caps_words) >= 3:
        penalty -= 0.10
    return penalty


def score_credibility(result: Dict[str, Any]) -> float:
    """
    Compute final credibility score for a single result dict.

    Expects keys: ``weight`` (from source_weighter), ``_score`` (TF-IDF).
    Returns a clamped float in [0.0, 1.0].
    """
    authority = float(result.get("weight", 0.5))
    relevance = float(result.get("_score", 0.0))

    # Normalise TF-IDF score to 0–1 range (cosine is already 0–1)
    relevance_norm = min(relevance * 2.0, 1.0)    # amplify small cosine values

    bonus = _recency_bonus(result)
    penalty = _clickbait_penalty(result)

    # Weighted combination: authority is primary signal
    raw = (authority * 0.55) + (relevance_norm * 0.35) + bonus + penalty
    return round(max(0.0, min(raw, 1.0)), 3)


def annotate_credibility(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Add ``credibility_score`` key to each result dict.
    Returns new dicts (does not mutate originals).
    """
    out = []
    for r in results:
        enriched = dict(r)
        enriched["credibility_score"] = score_credibility(r)
        out.append(enriched)
    # Re-sort by credibility score descending
    out.sort(key=lambda x: x["credibility_score"], reverse=True)
    return out
