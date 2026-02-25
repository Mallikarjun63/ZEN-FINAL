"""
db/mongo_client.py
──────────────────
Singleton async MongoDB client using Motor.

The client is initialised lazily on first use. If MongoDB is unavailable,
all operations silently fail (cache disabled, service continues normally).

Database : zen_citizen
"""
from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger(__name__)

_client = None
_db = None


def _get_mongo_uri() -> str:
    """Read MONGODB_URI from env without importing config at module level."""
    import os
    return os.getenv("MONGODB_URI", "mongodb://localhost:27017")


async def get_db():
    """
    Return the Motor async database handle.
    Returns None if MongoDB is unavailable (cache disabled path).
    """
    global _client, _db

    if _db is not None:
        return _db

    try:
        import motor.motor_asyncio as motor_async  # lazy import

        uri = _get_mongo_uri()
        _client = motor_async.AsyncIOMotorClient(
            uri,
            serverSelectionTimeoutMS=2000,   # fast timeout so app stays responsive
        )
        # Ping to verify connection
        await _client.admin.command("ping")
        _db = _client["zen_citizen"]
        logger.info("MongoDB connected: %s / zen_citizen", uri)
        return _db

    except Exception as exc:  # noqa: BLE001
        logger.warning("MongoDB unavailable (%s). Cache disabled.", exc)
        _client = None
        _db = None
        return None


async def close_db() -> None:
    """Close the Motor client (call on app shutdown)."""
    global _client, _db
    if _client:
        _client.close()
        _client = None
        _db = None
        logger.info("MongoDB connection closed.")
