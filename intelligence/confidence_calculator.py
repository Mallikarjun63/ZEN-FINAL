"""
intelligence/confidence_calculator.py
──────────────────────────────────────
Computes a single query-level confidence score (0–100) reflecting how reliably
the system can answer the user's question based on:

  - Proportion of official sources in the final result set
  - Average credibility score of top results
  - Domain classification confidence

Returns a ConfidenceResult dataclass.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List


@dataclass
class ConfidenceResult:
    score: int            # 0 – 100
    label: str            # "High" | "Medium" | "Low"
    reason: str


def calculate_confidence(
    results: List[Dict[str, Any]],
    domain_confidence: float,
    top_n: int = 5,
) -> ConfidenceResult:
    """
    Calculate query-level confidence from the final result set.

    Parameters
    ----------
    results           : Final deduplicated, credibility-scored result dicts.
    domain_confidence : Confidence returned by domain_classifier (0–1).
    top_n             : Only consider top N results in scoring.

    Returns
    -------
    ConfidenceResult with score (0-100), label, and human reason.
    """
    if not results:
        return ConfidenceResult(
            score=0,
            label="Low",
            reason="No results found for this query.",
        )

    top = results[:top_n]

    # ── Signal 1: Official source ratio ──────────────────────────────────────
    official_count = sum(1 for r in top if r.get("is_official", False))
    official_ratio = official_count / len(top)

    # ── Signal 2: Average credibility of top results ──────────────────────────
    avg_credibility = sum(r.get("credibility_score", 0.0) for r in top) / len(top)

    # ── Signal 3: Domain classification confidence ────────────────────────────
    domain_signal = float(domain_confidence)

    # ── Weighted combination ───────────────────────────────────────────────────
    raw = (official_ratio * 0.45) + (avg_credibility * 0.35) + (domain_signal * 0.20)
    score = int(round(raw * 100))
    score = max(0, min(score, 100))

    # ── Label & reason ────────────────────────────────────────────────────────
    if score >= 70:
        label = "High"
        reason = (
            f"{official_count} of {len(top)} sources are official government portals. "
            f"Average credibility: {avg_credibility:.0%}."
        )
    elif score >= 40:
        label = "Medium"
        reason = (
            f"Partial official coverage ({official_count}/{len(top)} sources). "
            f"Cross-verify with official portals for critical decisions."
        )
    else:
        label = "Low"
        reason = (
            "Results are primarily from community sources. "
            "Please verify information on the official government portal."
        )

    return ConfidenceResult(score=score, label=label, reason=reason)
