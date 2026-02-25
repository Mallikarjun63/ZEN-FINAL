"""
intelligence/deduplicator.py
─────────────────────────────
Removes near-duplicate results using cosine similarity on TF-IDF vectors.

When two results exceed the similarity threshold, the one with the lower
credibility score is dropped. This keeps the most authoritative version
of each unique piece of information.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)


def deduplicate(
    results: List[Dict[str, Any]],
    threshold: float = 0.85,
) -> List[Dict[str, Any]]:
    """
    Remove near-duplicate results from a list.

    Parameters
    ----------
    results   : List of result dicts. Each must have a ``text`` key.
                ``credibility_score`` is used to decide which copy to keep.
    threshold : Cosine similarity threshold above which two items are
                considered duplicates (default 0.85).

    Returns
    -------
    De-duplicated list, sorted by credibility_score descending.
    """
    if len(results) <= 1:
        return results

    texts = [r.get("text", "") for r in results]

    # ── Build TF-IDF matrix ───────────────────────────────────────────────────
    try:
        vectorizer = TfidfVectorizer(stop_words="english", min_df=1)
        matrix = vectorizer.fit_transform(texts)
        sim_matrix = cosine_similarity(matrix)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Deduplication skipped (vectorisation error): %s", exc)
        return results

    # ── Greedy deduplication ──────────────────────────────────────────────────
    n = len(results)
    keep = [True] * n

    for i in range(n):
        if not keep[i]:
            continue
        for j in range(i + 1, n):
            if not keep[j]:
                continue
            if sim_matrix[i, j] >= threshold:
                # Drop the one with lower credibility; ties → drop later index
                score_i = results[i].get("credibility_score", 0.0)
                score_j = results[j].get("credibility_score", 0.0)
                if score_i >= score_j:
                    keep[j] = False
                else:
                    keep[i] = False
                    break   # i is dropped; no need to compare further

    deduped = [r for r, k in zip(results, keep) if k]
    dropped = n - len(deduped)
    if dropped:
        logger.info("Deduplication removed %d near-duplicate result(s).", dropped)

    return sorted(deduped, key=lambda x: x.get("credibility_score", 0.0), reverse=True)
