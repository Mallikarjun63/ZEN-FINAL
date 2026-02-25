"""
intelligence/ranking.py  [Video Intelligence — Comment Ranker]
───────────────────────────────────────────────────────────────
Ranks YouTube comments by their relevance to the video transcript using
TF-IDF cosine similarity.

Different from utils/ranking.py (which ranks search results):
this module is specifically tuned for comment-to-transcript matching.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from services.comment_service import Comment

logger = logging.getLogger(__name__)

_MIN_RELEVANCE = 0.05    # Comments below this score are dropped as off-topic


@dataclass
class RankedComment:
    comment: str
    author: str
    relevance_score: float


def rank_comments(
    transcript: str,
    comments: List[Comment],
    top_n: int = 5,
    min_score: float = _MIN_RELEVANCE,
) -> List[RankedComment]:
    """
    Rank comments by cosine similarity to transcript.

    Parameters
    ----------
    transcript : Full video transcript text.
    comments   : List of Comment objects from comment_service.
    top_n      : Number of top comments to return.
    min_score  : Comments below this relevance score are excluded.

    Returns
    -------
    List of RankedComment sorted by relevance_score descending.
    Returns empty list if no comments are relevant enough.
    """
    if not comments:
        return []

    if not transcript or len(transcript.strip()) < 20:
        logger.warning("Transcript too short for comment ranking.")
        # Return top_n by like count as fallback
        top_by_likes = sorted(comments, key=lambda c: c.like_count, reverse=True)[:top_n]
        return [
            RankedComment(comment=c.text, author=c.author, relevance_score=0.0)
            for c in top_by_likes
        ]

    comment_texts = [c.text for c in comments]

    try:
        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            min_df=1,
            max_features=5000,
            sublinear_tf=True,
        )
        # Combine transcript + all comments in one fit so vocabulary is shared
        all_docs = [transcript] + comment_texts
        tfidf_matrix = vectorizer.fit_transform(all_docs)

        transcript_vec = tfidf_matrix[0]
        comment_vecs = tfidf_matrix[1:]

        cos_scores = cosine_similarity(comment_vecs, transcript_vec).flatten()

    except Exception as exc:  # noqa: BLE001
        logger.warning("Comment TF-IDF ranking failed: %s", exc)
        # Fallback: return empty
        return []

    # ── Build scored list ─────────────────────────────────────────────────────
    scored: List[RankedComment] = []
    for comment, score in zip(comments, cos_scores):
        if score >= min_score:
            scored.append(RankedComment(
                comment=comment.text,
                author=comment.author,
                relevance_score=round(float(score), 4),
            ))

    # Sort by score descending, take top_n
    scored.sort(key=lambda x: x.relevance_score, reverse=True)
    result = scored[:top_n]

    logger.info(
        "Comment ranking: %d comments → %d relevant (top_n=%d, min_score=%.2f)",
        len(comments), len(scored), top_n, min_score,
    )
    return result
