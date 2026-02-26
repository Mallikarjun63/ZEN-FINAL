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

from intelligence.pagerank import compute_pagerank_scores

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

    # ── Calculate PageRank (Cross-Corroboration consensus) ───────────────────
    # PageRank scores are inherently very small since they sum to 1.0. We normalize them 
    # so the maximum score is 1.0 to make it comparable to Cosine Similarity [0,1].
    try:
        raw_pr_scores = compute_pagerank_scores([r.get("text", "") for r in results])
        max_pr = max(raw_pr_scores) if raw_pr_scores else 1.0
        if max_pr == 0:
            max_pr = 1.0 # prevent div zero
            
        pr_scores = [score / max_pr for score in raw_pr_scores]
    except Exception as exc:
        logger.warning("PageRank calculation failed (%s); defaulting to 0.0.", exc)
        pr_scores = [0.0] * len(results)

    # ── Attach scores, filter low-relevance, sort ────────────────────────────
    scored: List[Dict[str, Any]] = []
    
    # We mix the local query relevance and the global consensus score.
    # 0.4 weight on direct query match, 0.6 weight on cross-source corroboration consensus
    RELEVANCE_WEIGHT = 0.4
    CONSENSUS_WEIGHT = 0.6
    
    for i in range(len(results)):
        rel_score = float(scores[i])
        pr_score = float(pr_scores[i])
        
        # We only apply PageRank weighting if the result is nominally relevant to the query payload.
        if rel_score >= min_score:
            final_credibility = (rel_score * RELEVANCE_WEIGHT) + (pr_score * CONSENSUS_WEIGHT)
            
            enriched = dict(results[i])          # shallow copy to avoid mutation
            enriched["_score"] = final_credibility
            enriched["_query_relevance"] = round(rel_score, 4)
            enriched["_pagerank_consensus"] = round(pr_score, 4)
            scored.append(enriched)

    scored.sort(key=lambda x: x["_score"], reverse=True)
    top = scored[:top_n]

    logger.debug(
        "Ranking: %d candidates → %d after filtering (min_score=%.2f, top_n=%d).",
        len(results), len(top), min_score, top_n,
    )
    return top
