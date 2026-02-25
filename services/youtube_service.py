"""
services/youtube_service.py  [UPGRADED — Zen Citizen]
──────────────────────────────────────────────────────
Fetches search results from the YouTube Data API v3 with civic channel
whitelisting.

Official civic channels are searched first (via channelId filter).
Results are annotated with source_type for downstream credibility scoring.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import httpx

import config

logger = logging.getLogger(__name__)

_YOUTUBE_SEARCH_URL = "https://www.googleapis.com/youtube/v3/search"
_YOUTUBE_VIDEOS_URL = "https://www.googleapis.com/youtube/v3/videos"
_TIMEOUT_SECONDS = 10.0

# ── Official / trusted civic YouTube channel IDs ─────────────────────────────
# These are real channel IDs for Indian government/civic channels.
OFFICIAL_CHANNEL_IDS: List[str] = [
    "UCuDH8qDXJGjXhXKPlVKXsGg",  # MyGov India
    "UCVf_UNGfhCbq_Jk90_yxOyg",  # Income Tax India
    "UCJAwzaIgfGByHzfuFNHXs0g",  # UIDAI (Aadhaar)
    "UCm0JxIoOH3cPsaJxzfIr0Bg",  # CBSE
    "UC_RFGh7hBiILmGRlsrRN5pw",  # Ministry of External Affairs (Passport)
    "UCBbpLKJLhIbDd_wX4ubU_Cw",  # Doordarshan National
    "UCa-vrCLiLleLN-oiRhG4gMg",  # NPCI (UPI/Payments)
]

# Trusted civic/educational (not official govt but highly relevant)
TRUSTED_CHANNEL_IDS: List[str] = [
    "UCadiU3MJlBa4LYmDLa6HERA",  # CA Rachna Phadke Ranade
    "UCB-73meNWiGDITHYqQ8E5Tg",  # LLA (Labour Law Advisor)
]


async def _search_channel(
    client: httpx.AsyncClient,
    query: str,
    channel_id: Optional[str],
    max_results: int,
) -> List[Dict]:
    """Single search call, optionally restricted to a channel."""
    params: Dict[str, Any] = {
        "part": "snippet",
        "q": query,
        "type": "video",
        "maxResults": max_results,
        "relevanceLanguage": "en",
        "key": config.YOUTUBE_API_KEY,
    }
    if channel_id:
        params["channelId"] = channel_id

    resp = await client.get(_YOUTUBE_SEARCH_URL, params=params)
    resp.raise_for_status()
    return resp.json().get("items", [])


async def fetch_youtube_results(
    keywords: List[str],
    limit: int = config.FETCH_LIMIT,
    prefer_official: bool = True,
) -> List[Dict[str, Any]]:
    """
    Search YouTube for civic-relevant videos.

    When ``prefer_official=True``, first searches official government channels,
    then fills remaining slots with a broad search.
    """
    if not keywords:
        return []

    query = " ".join(keywords)
    results: List[Dict[str, Any]] = []
    seen_ids: set = set()

    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT_SECONDS) as client:

            # ── Step 1: Official channel searches ────────────────────────────
            if prefer_official:
                official_items: List[Dict] = []
                # Take a sample of official channels (too many = too slow)
                for ch_id in OFFICIAL_CHANNEL_IDS[:4]:
                    try:
                        items = await _search_channel(client, query, ch_id, max_results=3)
                        official_items.extend(items)
                    except httpx.HTTPStatusError:
                        continue

                for item in official_items:
                    vid_id = item.get("id", {}).get("videoId", "")
                    if vid_id and vid_id not in seen_ids:
                        seen_ids.add(vid_id)
                        snippet = item.get("snippet", {})
                        desc = snippet.get("description", "").strip()
                        results.append({
                            "title": snippet.get("title", ""),
                            "text": desc,          # description body only, not title
                            "url": f"https://www.youtube.com/watch?v={vid_id}",
                            "source_type": "official",
                        })

            # ── Step 2: Broad search to fill remaining quota ──────────────────
            remaining = max(limit - len(results), 5)
            broad_items = await _search_channel(client, query, None, max_results=remaining)

            broad_ids = [
                item.get("id", {}).get("videoId", "")
                for item in broad_items
                if item.get("id", {}).get("videoId", "") not in seen_ids
            ]

            if broad_ids:
                # Enrich with full descriptions
                videos_resp = await client.get(
                    _YOUTUBE_VIDEOS_URL,
                    params={
                        "part": "snippet",
                        "id": ",".join(broad_ids[:10]),
                        "key": config.YOUTUBE_API_KEY,
                    },
                )
                videos_resp.raise_for_status()
                for video in videos_resp.json().get("items", []):
                    vid_id = video.get("id", "")
                    if vid_id in seen_ids:
                        continue
                    seen_ids.add(vid_id)
                    snippet = video.get("snippet", {})
                    title = snippet.get("title", "")
                    desc = snippet.get("description", "").strip()
                    results.append({
                        "title": title,
                        "text": desc,              # description body only, not title
                        "url": f"https://www.youtube.com/watch?v={vid_id}",
                        "source_type": "community",
                    })


    except httpx.HTTPStatusError as exc:
        logger.error("YouTube API HTTP %s: %s", exc.response.status_code, exc.response.text[:200])
    except httpx.RequestError as exc:
        logger.error("YouTube request error: %s", exc)
    except Exception as exc:  # noqa: BLE001
        logger.error("Unexpected YouTube error: %s", exc)

    logger.debug("YouTube: fetched %d results.", len(results))
    return results
