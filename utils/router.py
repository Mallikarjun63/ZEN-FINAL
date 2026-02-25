"""
utils/router.py
───────────────
Decides which platform(s) to query based on the user's question and extracted
keywords.

Logic
─────
- Signal words in the question → strongly prefer a specific platform.
- If no strong signal → query ALL platforms (most general case).

Returns a list that is always a subset of: ["youtube", "reddit", "twitter"]
"""
from __future__ import annotations

import logging
from typing import List

logger = logging.getLogger(__name__)

# ─── Signal-word maps ────────────────────────────────────────────────────────
_YOUTUBE_SIGNALS = frozenset(
    {
        "video", "videos", "watch", "tutorial", "tutorials", "youtube",
        "how-to", "howto", "explain", "explained", "guide", "demonstration",
        "demo", "lecture", "clip", "channel", "subscribe",
    }
)

_REDDIT_SIGNALS = frozenset(
    {
        "reddit", "discussion", "community", "thread", "forum", "subreddit",
        "post", "people", "opinion", "opinions", "experience", "experiences",
        "ask", "advice", "suggest", "suggestion", "review", "reviews",
    }
)

_TWITTER_SIGNALS = frozenset(
    {
        "twitter", "tweet", "tweets", "trending", "news", "breaking",
        "latest", "update", "updates", "announcement", "announcements",
        "hashtag", "viral", "real-time", "realtime",
    }
)


# ─── Public API ───────────────────────────────────────────────────────────────

def decide_platforms(question: str, keywords: List[str]) -> List[str]:
    """
    Return a list of platform names to query for the given question / keywords.

    Parameters
    ----------
    question : Original user question.
    keywords : Keywords extracted by keyword_extractor.

    Returns
    -------
    Non-empty list from ["youtube", "reddit", "twitter"].
    """
    # Pool of tokens to check against signal sets
    all_tokens = set(question.lower().split()) | set(keywords)

    scores: dict[str, int] = {"youtube": 0, "reddit": 0, "twitter": 0}

    for token in all_tokens:
        if token in _YOUTUBE_SIGNALS:
            scores["youtube"] += 1
        if token in _REDDIT_SIGNALS:
            scores["reddit"] += 1
        if token in _TWITTER_SIGNALS:
            scores["twitter"] += 1

    # Platforms with at least one signal hit
    selected = [platform for platform, score in scores.items() if score > 0]

    if not selected:
        # No strong signal → query everything (best coverage)
        selected = ["youtube", "reddit", "twitter"]
        logger.debug("No platform signal detected; querying all platforms.")
    else:
        logger.debug("Selected platforms %s based on signal scores %s.", selected, scores)

    return selected
