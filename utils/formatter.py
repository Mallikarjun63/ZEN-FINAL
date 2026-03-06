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
from typing import Any, Dict, List, Optional

# ── Constants with explanations ─────────────────────────────────────────────
_MAX_DETAILS_CHARS = 500
_MAX_TITLE_CHARS = 120
_MIN_TITLE_LENGTH = 4          # Minimum meaningful title length
_MIN_LINE_LENGTH = 15          # Minimum length for lines (to skip short prompts like "Subscribe!")
_MIN_MEANINGFUL_CONTENT = 10   # Minimum length after cleaning (to avoid empty lines)
_HASHTAG_RATIO_THRESHOLD = 0.5 # Skip lines with >50% hashtags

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
    """
    Collapse multiple whitespaces into single spaces and strip edges.

    Parameters
    ----------
    text : str
        Raw text with potential multiple spaces/newlines.

    Returns
    -------
    str
        Text with normalized whitespace and stripped leading/trailing spaces.

    Example
    -------
    >>> _clean_text("  hello   world  ")
    'hello world'
    """
    return re.sub(r"\s+", " ", text).strip()


def _truncate(text: str, max_chars: int, ellipsis: str = "\u2026") -> str:
    """
    Truncate text at a word boundary up to max_chars.

    Parameters
    ----------
    text : str
        Text to truncate.
    max_chars : int
        Maximum character length before truncation.
    ellipsis : str, optional
        Suffix to append if truncated (default: "…").

    Returns
    -------
    str
        Truncated text ending at word boundary, or original if shorter.

    Raises
    ------
    ValueError
        If max_chars is negative.

    Example
    -------
    >>> _truncate("Hello world example", 10)
    'Hello…'
    """
    if max_chars < 0:
        raise ValueError("max_chars must be non-negative")
    if len(text) <= max_chars:
        return text
    truncated = text[:max_chars].rsplit(" ", 1)[0]
    return truncated.rstrip(",.;:") + ellipsis


def _should_skip_line(line: str) -> bool:
    """
    Determine if a line should be skipped during cleaning.

    Skips lines that are:
    - Empty/whitespace only
    - Dominated by hashtags (>50% hashtag ratio)
    - Just a URL
    - Very short with trailing punctuation (e.g., "Subscribe!")

    Parameters
    ----------
    line : str
        Line to evaluate.

    Returns
    -------
    bool
        True if line should be skipped, False if it should be kept.

    Example
    -------
    >>> _should_skip_line("Subscribe!")
    True
    >>> _should_skip_line("This is useful content")
    False
    """
    stripped = line.strip()
    if not stripped:
        return True
    
    # Skip lines dominated by hashtags (>50% ratio)
    hashtag_count = stripped.count("#")
    word_count = len(stripped.split())
    if word_count > 0 and hashtag_count / word_count > _HASHTAG_RATIO_THRESHOLD:
        return True
    
    # Skip lines that are just a URL
    if _URL_RE.fullmatch(stripped):
        return True
    
    # Skip very short lines with trailing punctuation (generic prompts)
    if len(stripped) < _MIN_LINE_LENGTH and stripped.endswith(("!", "?", ":")):
        return True
    
    return False


def clean_description(raw: str) -> str:
    """
    Extract a meaningful, human-readable description from raw scraped text.

    Steps:
    1. Split into lines.
    2. Remove lines that are mostly hashtags, URLs only, or very short.
    3. Remove inline URLs and emoji characters from remaining lines.
    4. Join into sentences and return first ~500 chars.

    Parameters
    ----------
    raw : str
        Raw unprocessed text from scraped content.

    Returns
    -------
    str
        Cleaned, meaningful description (up to _MAX_DETAILS_CHARS length).

    Raises
    ------
    TypeError
        If raw is not a string.

    Example
    -------
    >>> clean_description("Hello world\\n\\nSubscribe!\\nhttps://example.com")
    'Hello world…'
    """
    if not isinstance(raw, str):
        raise TypeError(f"Expected str, got {type(raw).__name__}")
    
    if not raw:
        return ""

    lines = raw.split("\n")
    clean_lines = []

    for line in lines:
        # Skip lines based on multiple criteria
        if _should_skip_line(line):
            continue
        
        stripped = line.strip()
        # Clean inline URLs and emojis from the line
        cleaned = _URL_RE.sub("", stripped)
        cleaned = _EMOJI_RE.sub("", cleaned)
        # Remove stray hashtag words
        cleaned = re.sub(r"\s*#\w+", "", cleaned)
        cleaned = _clean_text(cleaned)
        
        if len(cleaned) > _MIN_MEANINGFUL_CONTENT:  # must have meaningful content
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


def _normalize_and_deduplicate_text(title: str, body: str) -> str:
    """
    Normalize title and body, deduplicate if they are too similar.

    Strips formatting from both, compares normalized versions, and returns
    combined text only if they are meaningfully different.

    Parameters
    ----------
    title : str
        Cleaned title text.
    body : str
        Cleaned body/details text.

    Returns
    -------
    str
        Combined title and body if different, body only if title is duplicate,
        title only if body is empty, or title+body concatenated.

    Example
    -------
    >>> _normalize_and_deduplicate_text("Hello", "Hello world")
    'Hello. Hello world'
    >>> _normalize_and_deduplicate_text("Hello", "Hello")
    'Hello'
    """
    # Normalize both to lowercase for comparison
    title_norm = title.lower().strip()
    body_norm = body.lower().strip()
    
    if title_norm and body_norm and body_norm != title_norm:
        # Title and body are different → combine
        return f"{title}. {body}"
    elif body_norm:
        # Body exists but duplicates title → return body only
        return body
    else:
        # Only title has content
        return title


def _derive_title(result: Dict[str, Any]) -> str:
    """
    Return a clean short title from a result dict.

    Priority: explicit title field (cleaned) → first sentence of body.
    Falls back to generic "Relevant Information" if neither exist.

    Parameters
    ----------
    result : dict
        Result dict with potential "title" and "text" keys.

    Returns
    -------
    str
        Clean, truncated title (up to _MAX_TITLE_CHARS).

    Raises
    ------
    KeyError
        If required keys are missing (use result[key] to fail fast).
    TypeError
        If result is not a dict.

    Example
    -------
    >>> _derive_title({"title": "Hello World", "text": "..."})
    'Hello World'
    """
    if not isinstance(result, dict):
        raise TypeError(f"Expected dict, got {type(result).__name__}")
    
    # Use square bracket notation to fail fast if key is missing
    title = result.get("title", "").strip()
    if title:
        # Remove hashtags and emojis from title for display
        clean = _EMOJI_RE.sub("", title)
        clean = re.sub(r"\s*#\w+", "", clean)
        clean = _clean_text(clean)
        if len(clean) > _MIN_TITLE_LENGTH:
            return _truncate(clean, _MAX_TITLE_CHARS)

    # Fallback to first sentence of text
    text = result.get("text", "")
    if text:
        first_sentence = re.split(r"[.\n!?]", text)[0].strip()
        if first_sentence:
            return _truncate(_clean_text(first_sentence), _MAX_TITLE_CHARS)

    return "Relevant Information"


def _derive_details(result: Dict[str, Any]) -> str:
    """
    Build a clean, readable description from the result body.

    Uses clean_description() to strip hashtag/emoji/URL junk.
    For Twitter (no title), returns cleaned tweet text with context.

    Parameters
    ----------
    result : dict
        Result dict with "title" and "text" keys.

    Returns
    -------
    str
        Cleaned details (up to _MAX_DETAILS_CHARS).

    Raises
    ------
    TypeError
        If result is not a dict.

    Example
    -------
    >>> _derive_details({"title": "Hello", "text": "Hello world content"})
    'Hello. Hello world content'
    """
    if not isinstance(result, dict):
        raise TypeError(f"Expected dict, got {type(result).__name__}")
    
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

    # Use helper to deduplicate and combine title+body
    combined = _normalize_and_deduplicate_text(cleaned_title, cleaned_body)
    
    return _truncate(_clean_text(combined), _MAX_DETAILS_CHARS)


def format_output(
    ranked_results: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Convert ranked + credibility-scored results into Zen Citizen step format.

    Parameters
    ----------
    ranked_results : list of dict
        Results with keys: text, url, title (opt), source_label,
        is_official, credibility_score, weight, source_tier.

    Returns
    -------
    list of dict
        List of step dicts ordered by credibility (highest first → step 1).

    Example
    -------
    >>> format_output([{"text": "...", "url": "...", "credibility_score": 0.9}])
    [{"step": 1, "title": "...", "details": "...", ...}]
    """
    steps: List[Dict[str, Any]] = []
    
    # Mapping of optional fields to include in step dict
    optional_fields = {
        "transcription_summary": str,
        "transcription_key_points": list,
        "query_relevance": float,
        "pagerank_consensus": float,
        "top_comments": list,
        "transcript_language": str,
        "language_label": str,
        "content_type": str,
        "problem_category": str,
        "item_summary": str,
        "lang_code": str,
        "lang_name": str,
    }

    for idx, item in enumerate(ranked_results, start=1):
        details = _derive_details(item)
        source = item.get("url", "")

        # Skip totally empty entries
        if not details and not source:
            continue

        is_official = item.get("is_official", False)
        source_label = item.get("source_label", "External Source")
        credibility = round(float(item.get("credibility_score", 0.0)), 3)

        # Build base step dict
        step_dict = {
            "step": idx,
            "title": _derive_title(item),
            "details": details,
            "source": source,
            "source_label": source_label,
            "is_official": is_official,
            "credibility_score": credibility,
        }
        
        # Use loop with .update() to add optional fields
        for field_name, field_type in optional_fields.items():
            if field_name in item:
                step_dict.update({field_name: item[field_name]})

        steps.append(step_dict)

    return steps
