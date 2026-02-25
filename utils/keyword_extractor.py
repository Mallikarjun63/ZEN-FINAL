"""
utils/keyword_extractor.py
──────────────────────────
Extracts the most meaningful keywords from a natural-language query.

Strategy
────────
1. Primary  → RAKE-NLTK (Rapid Automatic Keyword Extraction)
2. Fallback → Simple stopword-filtered tokenisation using NLTK

Returns a de-duplicated list of keyword strings (lower-cased).
"""
from __future__ import annotations

import logging
import re
import string
from typing import List

import nltk
from rake_nltk import Rake

logger = logging.getLogger(__name__)

# ─── NLTK assets (downloaded lazily once per process) ────────────────────────
_NLTK_READY = False


def _ensure_nltk_assets() -> None:
    global _NLTK_READY
    if _NLTK_READY:
        return
    for resource in ("stopwords", "punkt", "punkt_tab"):
        try:
            nltk.download(resource, quiet=True)
        except Exception:  # noqa: BLE001
            pass
    _NLTK_READY = True


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _tokenize_fallback(text: str) -> List[str]:
    """Stopword-filtered word tokenisation (no external NLP model needed)."""
    _ensure_nltk_assets()
    from nltk.corpus import stopwords  # imported here so assets are ready

    stop_words = set(stopwords.words("english"))
    # Strip punctuation and lowercase
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = text.lower().split()
    return [t for t in tokens if t not in stop_words and len(t) > 2]


# ─── Public API ───────────────────────────────────────────────────────────────

def extract_keywords(question: str, max_keywords: int = 10) -> List[str]:
    """
    Extract intent keywords from a natural-language question.

    Parameters
    ----------
    question     : Raw user question string.
    max_keywords : Maximum number of keywords to return.

    Returns
    -------
    List of keyword strings, sorted by relevance (best first).
    """
    if not question or not question.strip():
        return []

    _ensure_nltk_assets()

    keywords: List[str] = []

    # ── Primary: RAKE-NLTK ──────────────────────────────────────────────────
    try:
        rake = Rake(min_length=1, max_length=3)
        rake.extract_keywords_from_text(question)
        ranked_phrases = rake.get_ranked_phrases()  # best phrases first
        for phrase in ranked_phrases:
            # Split multi-word phrases into individual tokens too
            keywords.extend(phrase.lower().split())
        keywords = list(dict.fromkeys(keywords))  # preserve order, deduplicate
    except Exception as exc:
        logger.warning("RAKE extraction failed (%s); using fallback.", exc)
        keywords = []

    # ── Fallback: simple tokenisation ───────────────────────────────────────
    if not keywords:
        keywords = _tokenize_fallback(question)

    # ── Post-process ─────────────────────────────────────────────────────────
    # Remove very short tokens and punctuation artefacts
    keywords = [
        k for k in keywords
        if len(k) > 2 and re.match(r"^[a-z0-9\-]+$", k)
    ]

    return keywords[:max_keywords]
