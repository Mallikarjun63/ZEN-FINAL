"""
db/cache.py
───────────
MongoDB TTL-based cache for query responses.

Cache key : SHA-256 of the normalised question string.
TTL       : Configurable via CACHE_TTL_HOURS env var (default 24h).
Collection: zen_citizen.query_cache

If MongoDB is unavailable, get/set operations are no-ops (returns None / False).
A MongoDB TTL index on the ``expires_at`` field automatically evicts stale docs.
"""
from __future__ import annotations

import hashlib
import logging
import os
from datetime import datetime, timedelta
from typing import Any, Dict, Optional

from db.mongo_client import get_db

logger = logging.getLogger(__name__)

_COLLECTION = "query_cache"
_TTL_HOURS = int(os.getenv("CACHE_TTL_HOURS", "24"))

# Ensure TTL index is created once per process
_index_ensured = False


async def _ensure_ttl_index(collection) -> None:
    """Create TTL index on expires_at if not already present."""
    global _index_ensured
    if _index_ensured:
        return
    try:
        await collection.create_index(
            "expires_at",
            expireAfterSeconds=0,
            name="ttl_expires_at",
            background=True,
        )
        _index_ensured = True
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not create TTL index: %s", exc)


def _make_key(question: str) -> str:
    """Return SHA-256 hex digest of the normalised question."""
    normalised = question.lower().strip()
    return hashlib.sha256(normalised.encode()).hexdigest()


async def get_cached(question: str) -> Optional[Dict[str, Any]]:
    """
    Retrieve a cached response for the question.

    Returns
    -------
    Cached response dict (without MongoDB internals) or None if cache miss.
    """
    db = await get_db()
    if db is None:
        return None

    try:
        key = _make_key(question)
        col = db[_COLLECTION]
        doc = await col.find_one({"key": key})
        if doc:
            logger.info("Cache HIT for question hash %s…", key[:12])
            payload = doc.get("payload")
            return payload
        logger.debug("Cache MISS for question hash %s…", key[:12])
        return None
    except Exception as exc:  # noqa: BLE001
        logger.warning("Cache read error: %s", exc)
        return None


async def set_cache(question: str, response: Dict[str, Any]) -> bool:
    """
    Store a query response in the cache.

    Parameters
    ----------
    question : Original user question.
    response : Full response dict to cache (must be JSON-serialisable).

    Returns
    -------
    True on success, False on any error.
    """
    db = await get_db()
    if db is None:
        return False

    try:
        col = db[_COLLECTION]
        await _ensure_ttl_index(col)

        key = _make_key(question)
        expires_at = datetime.utcnow() + timedelta(hours=_TTL_HOURS)

        await col.update_one(
            {"key": key},
            {
                "$set": {
                    "key": key,
                    "question": question,
                    "payload": response,
                    "cached_at": datetime.utcnow(),
                    "expires_at": expires_at,
                }
            },
            upsert=True,
        )
        logger.info("Cached response for question hash %s…", key[:12])
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning("Cache write error: %s", exc)
        return False
