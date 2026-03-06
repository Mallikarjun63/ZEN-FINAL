"""
config/__init__.py
──────────────────
Import all config variables and submodules.
"""
import logging
import os

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


def _get(key: str, default: str = "") -> str:
    value = os.getenv(key, default).strip()
    if not value:
        logger.warning(
            "Env var '%s' is not set. Set it in .env before calling /query.", key
        )
    return value


# ── API Keys ──────────────────────────────────────────────────────────────────
YOUTUBE_API_KEY: str         = _get("YOUTUBE_API_KEY")
REDDIT_CLIENT_ID: str        = _get("REDDIT_CLIENT_ID")
REDDIT_CLIENT_SECRET: str    = _get("REDDIT_CLIENT_SECRET")
REDDIT_USER_AGENT: str       = _get("REDDIT_USER_AGENT")
TWITTER_BEARER_TOKEN: str    = _get("TWITTER_BEARER_TOKEN")
GEMINI_API_KEY: str          = os.getenv("GEMINI_API_KEY", "").strip()

# ── MongoDB ───────────────────────────────────────────────────────────────────
MONGODB_URI: str = os.getenv("MONGODB_URI", "mongodb://localhost:27017")

# ── Ranking / Dedup / Cache ───────────────────────────────────────────────────
RANKING_TOP_N: int       = int(os.getenv("RANKING_TOP_N", "15"))
RANKING_MIN_SCORE: float = float(os.getenv("RANKING_MIN_SCORE", "0.01"))
FETCH_LIMIT: int         = int(os.getenv("FETCH_LIMIT", "25"))
DEDUP_THRESHOLD: float   = float(os.getenv("DEDUP_THRESHOLD", "0.85"))
CACHE_TTL_HOURS: int     = int(os.getenv("CACHE_TTL_HOURS", "24"))

# ── Video Intelligence (Whisper + yt-dlp) ────────────────────────────────────
WHISPER_MODEL_SIZE: str  = os.getenv("WHISPER_MODEL_SIZE", "base")
VIDEO_AUDIO_TMP_DIR: str = os.getenv("VIDEO_AUDIO_TMP_DIR", "/tmp/zen_video")
MAX_COMMENTS_FETCH: int  = int(os.getenv("MAX_COMMENTS_FETCH", "100"))
COMMENT_TOP_N: int       = int(os.getenv("COMMENT_TOP_N", "5"))

# ── Civic Channels (imported from submodule) ─────────────────────────────────
from .civic_channels import OFFICIAL_CHANNEL_IDS, TRUSTED_CHANNEL_IDS, COMMUNITY_CHANNEL_IDS

__all__ = [
    "YOUTUBE_API_KEY",
    "REDDIT_CLIENT_ID",
    "REDDIT_CLIENT_SECRET",
    "REDDIT_USER_AGENT",
    "TWITTER_BEARER_TOKEN",
    "GEMINI_API_KEY",
    "MONGODB_URI",
    "RANKING_TOP_N",
    "RANKING_MIN_SCORE",
    "FETCH_LIMIT",
    "DEDUP_THRESHOLD",
    "CACHE_TTL_HOURS",
    "WHISPER_MODEL_SIZE",
    "VIDEO_AUDIO_TMP_DIR",
    "MAX_COMMENTS_FETCH",
    "COMMENT_TOP_N",
    "OFFICIAL_CHANNEL_IDS",
    "TRUSTED_CHANNEL_IDS",
    "COMMUNITY_CHANNEL_IDS",
]
