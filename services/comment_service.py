"""
services/comment_service.py
────────────────────────────
Fetches and spam-filters YouTube video comments using YouTube Data API v3.

Endpoint used: commentThreads.list
Ordering     : relevance (YouTube's built-in relevance sort)
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, Dict, List

import httpx

import config
from intelligence.content_classifier import classify_content_detailed

logger = logging.getLogger(__name__)

_COMMENTS_URL = "https://www.googleapis.com/youtube/v3/commentThreads"
_TIMEOUT = 10.0

# ── Spam detection patterns ────────────────────────────────────────────────────
_REPEATED_CHARS_RE = re.compile(r"(.)\1{5,}")     # "aaaaaaa" / "!!!!!!"
_ALL_CAPS_RE = re.compile(r"^[A-Z\s\d!?.]{20,}$")  # ALL CAPS long strings
_URL_ONLY_RE = re.compile(r"^\s*https?://\S+\s*$")  # bare URL comment
_MIN_WORD_COUNT = 4                                   # fewer words = likely spam


@dataclass
class Comment:
    text: str
    author: str
    like_count: int
    published_at: str
    comment_id: str
    content_type: str = "information"  # "information" or "problem"
    problem_category: str = ""  # "complaint", "issue", "grievance", "help_needed", "general"


def _is_spam(text: str) -> bool:
    """Return True if the comment looks like spam."""
    stripped = text.strip()
    if len(stripped.split()) < _MIN_WORD_COUNT:
        return True
    if _REPEATED_CHARS_RE.search(stripped):
        return True
    if _ALL_CAPS_RE.match(stripped):
        return True
    if _URL_ONLY_RE.match(stripped):
        return True
    return False


async def fetch_comments(
    video_id: str,
    max_results: int = 100,
) -> List[Comment]:
    """
    Fetch top comments for a YouTube video, filtered for spam.

    Parameters
    ----------
    video_id   : YouTube video ID (not the full URL).
    max_results: Maximum comments to fetch (API max per page = 100).

    Returns
    -------
    List of non-spam Comment objects, ordered by YouTube relevance.
    Returns empty list on any API error.
    """
    if not config.YOUTUBE_API_KEY:
        logger.warning("YOUTUBE_API_KEY not set — skipping comment fetch.")
        return []

    comments: List[Comment] = []
    page_token: str | None = None
    fetched = 0

    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
            while fetched < max_results:
                batch = min(100, max_results - fetched)
                params: Dict[str, Any] = {
                    "part": "snippet",
                    "videoId": video_id,
                    "maxResults": batch,
                    "order": "relevance",
                    "textFormat": "plainText",
                    "key": config.YOUTUBE_API_KEY,
                }
                if page_token:
                    params["pageToken"] = page_token

                resp = await client.get(_COMMENTS_URL, params=params)
                resp.raise_for_status()
                data = resp.json()

                for item in data.get("items", []):
                    top = item.get("snippet", {}).get("topLevelComment", {})
                    snip = top.get("snippet", {})
                    text = snip.get("textDisplay", "").strip()

                    if not text or _is_spam(text):
                        continue

                    detail = classify_content_detailed(text)
                    comments.append(Comment(
                        text=text,
                        author=snip.get("authorDisplayName", "Anonymous"),
                        like_count=int(snip.get("likeCount", 0)),
                        published_at=snip.get("publishedAt", ""),
                        comment_id=top.get("id", ""),
                        content_type=detail["content_type"],
                        problem_category=detail.get("problem_category", ""),
                    ))

                fetched += batch
                page_token = data.get("nextPageToken")
                if not page_token:
                    break

    except httpx.HTTPStatusError as exc:
        logger.error(
            "Comments API HTTP %s: %s",
            exc.response.status_code,
            exc.response.text[:300],
        )
    except httpx.RequestError as exc:
        logger.error("Comments API request failed: %s", exc)
    except Exception as exc:  # noqa: BLE001
        logger.error("Unexpected error in comment_service: %s", exc)

    logger.info(
        "Fetched %d non-spam comments for video_id=%s", len(comments), video_id
    )
    return comments
