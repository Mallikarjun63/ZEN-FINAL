"""
utils/ranking.py
────────────────
TF-IDF + cosine similarity ranking module.

Given the original query and a list of result dicts (each containing a "text"
field), returns the top-N most relevant results, filtering out those below a
minimum similarity threshold.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)


def rank_results(
    query: str,
    results: List[Dict[str, Any]],
    top_n: int = 3,
    min_score: float = 0.05,
) -> List[Dict[str, Any]]:
    """
    Rank a list of result dicts by relevance to ``query`` using TF-IDF cosine
    similarity.

    Parameters
    ----------
    query    : Original user question (used as the reference document).
    results  : List of dicts, each **must** contain a ``"text"`` key with the
               candidate content to compare.
    top_n    : Maximum number of results to return.
    min_score: Minimum cosine similarity to keep a result (noise filter).

    Returns
    -------
    Filtered, sorted list of result dicts (best first), each augmented with a
    ``"_score"`` key containing the cosine similarity value.
    """
    if not results:
        return []

    # Build corpus: query first, then each result's text
    texts = [query] + [r.get("text", "") for r in results]

    # ── TF-IDF vectorisation ────────────────────────────────────────────────
    try:
        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            min_df=1,
            sublinear_tf=True,
        )
        tfidf_matrix = vectorizer.fit_transform(texts)
    except Exception as exc:
        logger.warning("TF-IDF vectorisation failed (%s); returning unranked results.", exc)
        return results[:top_n]

    # ── Cosine similarity between query vector and each result vector ────────
    query_vec = tfidf_matrix[0]            # first row = query
    result_vecs = tfidf_matrix[1:]         # remaining rows = results

    try:
        scores = cosine_similarity(query_vec, result_vecs).flatten()
    except Exception as exc:
        logger.warning("Cosine similarity failed (%s); returning unranked results.", exc)
        return results[:top_n]

    # ── Attach scores, filter low-relevance, sort ────────────────────────────
    scored: List[Dict[str, Any]] = []
    for result, score in zip(results, scores):
        if score >= min_score:
            enriched = dict(result)          # shallow copy to avoid mutation
            enriched["_score"] = float(score)
            scored.append(enriched)

    scored.sort(key=lambda x: x["_score"], reverse=True)
    top = scored[:top_n]

    logger.debug(
        "Ranking: %d candidates → %d after filtering (min_score=%.2f, top_n=%d).",
        len(results), len(top), min_score, top_n,
    )
    return top
