"""
services/youtube_service.py  [UPGRADED — Zen Citizen]
──────────────────────────────────────────────────────
Fetches search results from the YouTube Data API v3 with civic channel
whitelisting.

Official civic channels are searched first (via channelId filter).
Results are annotated with source_type for downstream credibility scoring.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, List, Optional

import httpx

import config
from config.civic_channels import OFFICIAL_CHANNEL_IDS, TRUSTED_CHANNEL_IDS
from intelligence.content_classifier import classify_content_detailed

logger = logging.getLogger(__name__)

_YOUTUBE_SEARCH_URL = "https://www.googleapis.com/youtube/v3/search"
_YOUTUBE_VIDEOS_URL = "https://www.googleapis.com/youtube/v3/videos"
_TIMEOUT_SECONDS = 10.0


async def _search_channel(
    client: httpx.AsyncClient,
    query: str,
    channel_id: Optional[str],
    max_results: int,
) -> List[Dict]:
    """Run a single YouTube search call, optionally restricted to one channel.

    Args:
        client: Shared async HTTP client to use for the request.
        query: Search query string built from extracted keywords.
        channel_id: If provided, restricts the search to this channel ID.
            Pass None for a broad unrestricted search.
        max_results: Maximum number of video results to return.

    Returns:
        List of raw YouTube search result item dicts as returned by the API.

    Raises:
        httpx.HTTPStatusError: If the YouTube API returns a non-2xx response.
        httpx.RequestError: If a network-level error occurs.
    """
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
    """Search YouTube for civic-relevant videos across official and broad sources.

    Args:
        keywords: List of extracted keywords to build the search query from.
        limit: Maximum total number of results to return. Defaults to
            config.FETCH_LIMIT.
        prefer_official: If True, searches official government channels
            first before filling remaining slots with a broad search.

    Returns:
        List of result dicts each containing title, text, url,
        and source_type ('official' or 'community').

    Raises:
        Nothing — all HTTP and unexpected errors are caught and logged,
        returning whatever results were collected up to that point.
    """
    if not keywords:
        return []

    query = " ".join(keywords)
    results: List[Dict[str, Any]] = []
    seen_ids: set = set()

    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT_SECONDS) as client:

            # ── Step 1: Official channel searches (parallel) ──────────────────
            if prefer_official:
                tasks = [
                    _search_channel(client, query, ch_id, max_results=3)
                    for ch_id in list(OFFICIAL_CHANNEL_IDS.keys())[:4]
                ]
                channel_results = await asyncio.gather(*tasks, return_exceptions=True)

                official_items: List[Dict] = [
                    item
                    for result in channel_results
                    if not isinstance(result, Exception)
                    for item in result
                ]

                for item in official_items:
                    try:
                        vid_id = item["id"]["videoId"]
                        snippet = item["snippet"]
                        if vid_id and vid_id not in seen_ids:
                            seen_ids.add(vid_id)
                            title = snippet["title"]
                            desc = snippet.get("description", "").strip()
                            detail = classify_content_detailed(f"{title} {desc}")
                            results.append({
                                "title": title,
                                "text": desc,
                                "url": f"https://www.youtube.com/watch?v={vid_id}",
                                "source_type": "official",
                                "content_type": detail["content_type"],
                                **({"problem_category": detail["problem_category"]} if "problem_category" in detail else {}),
                            })
                    except KeyError:
                        continue

            # ── Step 2: Broad search to fill remaining quota ──────────────────
            remaining = max(limit - len(results), 10)
            broad_items = await _search_channel(client, query, None, max_results=remaining)

            broad_ids = [
                item["id"]["videoId"]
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
                    try:
                        vid_id = video["id"]
                        snippet = video["snippet"]
                        if vid_id in seen_ids:
                            continue
                        seen_ids.add(vid_id)
                        title = snippet["title"]
                        desc = snippet.get("description", "").strip()
                        detail = classify_content_detailed(f"{title} {desc}")
                        results.append({
                            "title": title,
                            "text": desc,
                            "url": f"https://www.youtube.com/watch?v={vid_id}",
                            "source_type": "community",
                            "content_type": detail["content_type"],
                            **({"problem_category": detail["problem_category"]} if "problem_category" in detail else {}),
                        })
                    except KeyError:
                        continue

            # ── Step 3: Complaint-specific search ─────────────────────────────────
            complaint_query = f"{query} problem complaint issue not working"
            try:
                complaint_resp = await client.get(
                    _YOUTUBE_SEARCH_URL,
                    params={
                        "part": "snippet",
                        "q": complaint_query,
                        "type": "video",
                        "maxResults": 5,
                        "relevanceLanguage": "en",
                        "key": config.YOUTUBE_API_KEY,
                    },
                )
                complaint_resp.raise_for_status()
                for item in complaint_resp.json().get("items", []):
                    try:
                        vid_id = item["id"]["videoId"]
                        snippet = item["snippet"]
                        if vid_id in seen_ids:
                            continue
                        seen_ids.add(vid_id)
                        title = snippet.get("title", "")
                        desc = snippet.get("description", "").strip()
                        results.append({
                            "title": title,
                            "text": desc,
                            "url": f"https://www.youtube.com/watch?v={vid_id}",
                            "source_type": "community",
                            "content_type": "problem",
                            "problem_category": "complaint",
                        })
                    except KeyError:
                        continue
            except Exception as exc:
                logger.warning("YouTube complaint search failed: %s", exc)

    except httpx.HTTPStatusError as exc:
        logger.error("YouTube API HTTP %s: %s", exc.response.status_code, exc.response.text[:200])
    except httpx.RequestError as exc:
        logger.error("YouTube request error: %s", exc)
    except Exception as exc:  # noqa: BLE001
        logger.error("Unexpected YouTube error: %s", exc)

    logger.debug("YouTube: fetched %d results.", len(results))
    return results