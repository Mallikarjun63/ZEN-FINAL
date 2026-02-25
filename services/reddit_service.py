"""
services/reddit_service.py  [UPGRADED — Zen Citizen]
─────────────────────────────────────────────────────
Reddit search restricted to a civic whitelist of subreddits.
Community source_type is assigned to all Reddit results.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List

import praw
import praw.exceptions

import config

logger = logging.getLogger(__name__)

# ── Civic subreddit whitelist ─────────────────────────────────────────────────
CIVIC_SUBREDDITS: List[str] = [
    "india",
    "LegalAdviceIndia",
    "IndiaInvestments",
    "UPSC",
    "Indian_Academia",
    "IndiaTax",
    "IndianBureaucracy",
    "AskIndia",
    "indianews",
    "IndiaFinance",
]


def _build_reddit_client() -> praw.Reddit:
    return praw.Reddit(
        client_id=config.REDDIT_CLIENT_ID,
        client_secret=config.REDDIT_CLIENT_SECRET,
        user_agent=config.REDDIT_USER_AGENT,
    )


async def fetch_reddit_results(
    keywords: List[str],
    limit: int = config.FETCH_LIMIT,
) -> List[Dict[str, Any]]:
    """
    Search whitelisted civic subreddits for posts matching keywords.

    All Reddit results are labelled as community source_type.
    """
    if not keywords:
        return []

    query = " ".join(keywords)
    results: List[Dict[str, Any]] = []

    try:
        reddit = _build_reddit_client()

        # Search within whitelisted subreddit list only
        subreddit_str = "+".join(CIVIC_SUBREDDITS)
        subreddit = reddit.subreddit(subreddit_str)
        submissions = subreddit.search(query, limit=limit, sort="relevance")

        for post in submissions:
            title: str = post.title or ""
            body: str = post.selftext or ""
            text = f"{title}. {body}".strip(". ") if body else title

            if text:
                results.append({
                    "title": title,
                    "text": text,
                    "url": f"https://www.reddit.com{post.permalink}",
                    "source_type": "community",       # Reddit is never official
                    "subreddit": post.subreddit.display_name,
                })

    except praw.exceptions.PRAWException as exc:
        logger.error("Reddit PRAW error: %s", exc)
    except Exception as exc:  # noqa: BLE001
        logger.error("Unexpected Reddit error: %s", exc)

    logger.debug("Reddit: fetched %d results from civic subreddits.", len(results))
    return results
