"""
services/twitter_service.py  [UPGRADED — Zen Citizen]
──────────────────────────────────────────────────────
Twitter/X search with preference for verified official government accounts.
Results from official handles are labelled source_type="official";
general tweets are labelled "community".
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List

import tweepy

import config
from intelligence.content_classifier import classify_content_detailed

logger = logging.getLogger(__name__)

_MAX_RESULTS_LIMIT = 100

# ── Official Indian government / civic Twitter handles ────────────────────────
OFFICIAL_HANDLES: List[str] = [
    "cbseindia29",
    "IncomeTaxIndia",
    "UIDAI",
    "MEAIndia",
    "mygovindia",
    "FinMinIndia",
    "MoHFW_INDIA",
    "MIB_India",
    "PIB_India",
    "nsitharamanoffc",
    "KirenRijijuOffice",
    "PMOIndia",
    "DigiLockerIND",
    "npci_npci",
]

_OFFICIAL_HANDLE_SET = set(h.lower() for h in OFFICIAL_HANDLES)


def _is_official_handle(author_id: str, users_map: Dict[str, Any]) -> bool:
    """Check if the tweet's author is a known official handle."""
    user = users_map.get(str(author_id), {})
    username = user.get("username", "").lower()
    return username in _OFFICIAL_HANDLE_SET


async def fetch_twitter_results(
    keywords: List[str],
    limit: int = config.FETCH_LIMIT,
) -> List[Dict[str, Any]]:
    """
    Search recent tweets, biasing toward official government accounts.

    Constructs two sub-queries:
      1. Official handles only (from:handle1 OR from:handle2 ...)
      2. General keyword search (excluding retweets)

    Results are merged and annotated with source_type.
    """
    if not keywords:
        return []

    keyword_part = " ".join(keywords)
    max_results = max(10, min(limit, _MAX_RESULTS_LIMIT))
    results: List[Dict[str, Any]] = []

    try:
        client = tweepy.Client(
            bearer_token=config.TWITTER_BEARER_TOKEN,
            wait_on_rate_limit=True,
        )

        # ── Query 1: Official handles ─────────────────────────────────────────
        handles_filter = " OR ".join(
            f"from:{h}" for h in OFFICIAL_HANDLES[:8]   # cap to avoid query limit
        )
        official_query = f"({keyword_part}) ({handles_filter}) -is:retweet"

        try:
            official_resp = client.search_recent_tweets(
                query=official_query,
                max_results=10,
                tweet_fields=["text", "author_id", "id"],
                user_fields=["username"],
                expansions=["author_id"],
            )
            users_map = {}
            if official_resp.includes and official_resp.includes.get("users"):
                for u in official_resp.includes["users"]:
                    users_map[str(u.id)] = {"username": u.username}

            for tweet in (official_resp.data or []):
                tweet_text = tweet.text or ""
                detail = classify_content_detailed(tweet_text)
                results.append({
                    "title": "",
                    "text": tweet_text,
                    "url": f"https://twitter.com/i/web/status/{tweet.id}",
                    "source_type": "official",
                    "content_type": detail["content_type"],
                    **({"problem_category": detail["problem_category"]} if "problem_category" in detail else {}),
                })
        except tweepy.errors.TweepyException as exc:
            logger.warning("Official Twitter query failed: %s", exc)

        # ── Query 2: General keyword search ──────────────────────────────────
        general_query = f"{keyword_part} -is:retweet lang:en"
        general_limit = max(10, max_results - len(results))

        try:
            general_resp = client.search_recent_tweets(
                query=general_query,
                max_results=general_limit,
                tweet_fields=["text", "author_id", "id"],
            )
            seen_official_texts = {r["text"][:50] for r in results}
            for tweet in (general_resp.data or []):
                if tweet.text[:50] in seen_official_texts:
                    continue
                tweet_text = tweet.text or ""
                detail = classify_content_detailed(tweet_text)
                results.append({
                    "title": "",
                    "text": tweet_text,
                    "url": f"https://twitter.com/i/web/status/{tweet.id}",
                    "source_type": "community",
                    "content_type": detail["content_type"],
                    **({"problem_category": detail["problem_category"]} if "problem_category" in detail else {}),
                })
        except tweepy.errors.TweepyException as exc:
            logger.warning("General Twitter query failed: %s", exc)

        # ── Query 3: Complaint-specific search ────────────────────────────────
        complaint_terms = "(problem OR issue OR complaint OR \"not working\" OR frustrated OR scam OR delayed OR rejected)"
        complaint_query = f"{keyword_part} {complaint_terms} -is:retweet lang:en"
        try:
            complaint_resp = client.search_recent_tweets(
                query=complaint_query,
                max_results=10,
                tweet_fields=["text", "author_id", "id"],
            )
            seen_texts = {r["text"][:50] for r in results}
            for tweet in (complaint_resp.data or []):
                if tweet.text[:50] in seen_texts:
                    continue
                tweet_text = tweet.text or ""
                results.append({
                    "title": "",
                    "text": tweet_text,
                    "url": f"https://twitter.com/i/web/status/{tweet.id}",
                    "source_type": "community",
                    "content_type": "problem",
                    "problem_category": "complaint",
                })
        except tweepy.errors.TweepyException as exc:
            logger.warning("Complaint Twitter query failed: %s", exc)

    except Exception as exc:  # noqa: BLE001
        logger.error("Unexpected Twitter error: %s", exc)

    logger.debug("Twitter: fetched %d results (%d official).",
                 len(results), sum(1 for r in results if r.get("source_type") == "official"))
    return results
