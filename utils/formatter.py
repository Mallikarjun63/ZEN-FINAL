"""
utils/formatter.py  [UPGRADED — Zen Citizen]
──────────────────────────────────────────────
Converts credibility-scored, deduplicated result dicts into the official
Zen Citizen government-style step-by-step output format.

Each step includes:
  - step number
  - title (derived from content)
  - details (cleaned, truncated paragraph)
  - source URL
  - source_label (Official / Community)
  - is_official flag
  - credibility_score
"""
from __future__ import annotations

import re
from typing import Any, Dict, List

_MAX_DETAILS_CHARS = 500
_MAX_TITLE_CHARS = 120

# Lines that are predominantly hashtags / emojis (junk lines)
_HASHTAG_HEAVY_RE = re.compile(r"^([\s#\w]*#[\w]+[\s#\w]*){2,}$")
# URLs
_URL_RE = re.compile(r"https?://\S+")
# Emoji strip (basic Unicode ranges)
_EMOJI_RE = re.compile(
    "[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF"
    "\U0001F680-\U0001F9FF\u2600-\u26FF\u2700-\u27BF]+",
    flags=re.UNICODE,
)
# Line is mostly hashtags
_MOSTLY_HASHTAGS_RE = re.compile(r"^(\s*#\w+\s*){1,}$")


def _clean_text(text: str) -> str:
    """Collapse whitespace, strip edges."""
    return re.sub(r"\s+", " ", text).strip()


def _truncate(text: str, max_chars: int, ellipsis: str = "\u2026") -> str:
    """Truncate at a word boundary."""
    if len(text) <= max_chars:
        return text
    truncated = text[:max_chars].rsplit(" ", 1)[0]
    return truncated.rstrip(",.;:") + ellipsis


def clean_description(raw: str) -> str:
    """
    Extract a meaningful, human-readable description from raw scraped text.

    Steps:
    1. Split into lines.
    2. Remove lines that are mostly hashtags, URLs only, or very short.
    3. Remove inline URLs and emoji characters from remaining lines.
    4. Join into sentences and return first ~500 chars.
    """
    if not raw:
        return ""

    lines = raw.split("\n")
    clean_lines = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        # Skip lines dominated by hashtags
        hashtag_count = stripped.count("#")
        word_count = len(stripped.split())
        if word_count > 0 and hashtag_count / word_count > 0.5:
            continue
        # Skip lines that are just a URL
        if _URL_RE.fullmatch(stripped):
            continue
        # Skip very short lines (subscribe!, etc.)
        if len(stripped) < 15 and stripped.endswith(("!", "?", ":")):
            continue
        # Clean inline URLs and emojis from the line
        cleaned = _URL_RE.sub("", stripped)
        cleaned = _EMOJI_RE.sub("", cleaned)
        # Remove stray hashtag words
        cleaned = re.sub(r"\s*#\w+", "", cleaned)
        cleaned = _clean_text(cleaned)
        if len(cleaned) > 10:  # must have meaningful content
            clean_lines.append(cleaned)

    if not clean_lines:
        # Fallback: just strip hashtags and URLs from the raw text
        fallback = _URL_RE.sub("", raw)
        fallback = _EMOJI_RE.sub("", fallback)
        fallback = re.sub(r"\s*#\w+", "", fallback)
        return _truncate(_clean_text(fallback), _MAX_DETAILS_CHARS)

    # Join the first few clean lines into a readable paragraph
    combined = " ".join(clean_lines)
    return _truncate(combined, _MAX_DETAILS_CHARS)


def _derive_title(result: Dict[str, Any]) -> str:
    """
    Return a clean short title.
    Priority: explicit title field (cleaned) → first sentence of body.
    """
    title = result.get("title", "").strip()
    if title:
        # Remove hashtags and emojis from title for display
        clean = _EMOJI_RE.sub("", title)
        clean = re.sub(r"\s*#\w+", "", clean)
        clean = _clean_text(clean)
        if len(clean) > 4:
            return _truncate(clean, _MAX_TITLE_CHARS)

    text = result.get("text", "")
    first_sentence = re.split(r"[.\n!?]", text)[0].strip()
    if first_sentence:
        return _truncate(_clean_text(first_sentence), _MAX_TITLE_CHARS)

    return "Relevant Information"


def _derive_details(result: Dict[str, Any]) -> str:
    """
    Build a clean, readable description from the result body.
    Uses clean_description() to strip hashtag/emoji/URL junk.
    For Twitter (no title), returns cleaned tweet text with context.
    """
    title = result.get("title", "").strip()
    raw_text = result.get("text", "").strip()

    # Strip the title prefix from text if it was auto-prepended
    if title and raw_text.startswith(title[:30]):
        body = raw_text[len(title):].lstrip(". ")
    else:
        body = raw_text

    cleaned_body = clean_description(body)
    cleaned_title = _EMOJI_RE.sub("", title)
    cleaned_title = re.sub(r"\s*#\w+", "", cleaned_title).strip()

    if cleaned_title and cleaned_body and cleaned_body != cleaned_title:
        combined = f"{cleaned_title}. {cleaned_body}"
    elif cleaned_body:
        combined = cleaned_body
    else:
        combined = cleaned_title

    return _truncate(_clean_text(combined), _MAX_DETAILS_CHARS)


def format_output(
    ranked_results: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Convert ranked + credibility-scored results into Zen Citizen step format.

    Parameters
    ----------
    ranked_results : Results with keys: text, url, title (opt), source_label,
                     is_official, credibility_score, weight, source_tier.

    Returns
    -------
    List of step dicts ordered by credibility (highest first → step 1).
    """
    steps: List[Dict[str, Any]] = []

    for idx, item in enumerate(ranked_results, start=1):
        details = _derive_details(item)
        source = item.get("url", "")

        # Skip totally empty entries
        if not details and not source:
            continue

        is_official = item.get("is_official", False)
        source_label = item.get("source_label", "External Source")
        credibility = round(float(item.get("credibility_score", 0.0)), 3)

        step_dict = {
            "step": idx,
            "title": _derive_title(item),
            "details": details,
            "source": source,
            "source_label": source_label,
            "is_official": is_official,
            "credibility_score": credibility,
        }
        
        if "transcription_summary" in item:
            step_dict["transcription_summary"] = item["transcription_summary"]
            step_dict["transcription_key_points"] = item.get("transcription_key_points", [])
            
        if "_query_relevance" in item:
            step_dict["query_relevance"] = item["_query_relevance"]
            
        if "_pagerank_consensus" in item:
            step_dict["pagerank_consensus"] = item["_pagerank_consensus"]
            
        if "top_comments" in item:
            step_dict["top_comments"] = item["top_comments"]

        if "transcript_language" in item:
            step_dict["transcript_language"] = item["transcript_language"]
            
        if "language_label" in item:
            step_dict["language_label"] = item["language_label"]

        steps.append(step_dict)

    return steps
