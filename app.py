"""
app.py  [UPGRADED — Zen Citizen Civic Intelligence Engine]
───────────────────────────────────────────────────────────
FastAPI entry point.

POST /query
    Body   : {"question": "<natural language question>"}
    Returns: Full Zen Citizen civic intelligence response

Full Pipeline
─────────────
  question
    → [MongoDB cache check]
    → keyword_extractor
    → domain_classifier        (passport / education / tax / aadhaar / ...)
    → platform router
    → concurrent API fetch     (YouTube whitelisted + Reddit civic + Twitter official)
    → source_weighter          (gov.in→1.0 / trusted→0.7 / community→0.4)
    → TF-IDF ranking           (top-N per source)
    → credibility_scorer       (authority + relevance + recency − clickbait)
    → deduplicator             (cosine similarity threshold)
    → formatter                (government step-by-step format)
    → confidence_calculator    (0–100 score, High/Medium/Low)
    → [MongoDB cache store]
    → response
"""
from __future__ import annotations

import asyncio
import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# ── Config (logs warnings for missing keys, does not exit) ────────────────────
import config

# ── Services ──────────────────────────────────────────────────────────────────
from services.youtube_service import fetch_youtube_results
from services.reddit_service import fetch_reddit_results
from services.twitter_service import fetch_twitter_results
from services.transcription_service import transcribe
from services.comment_service import fetch_comments

try:
    from services.llm_service import generate_video_summary, generate_video_narrative
except (ImportError, ModuleNotFoundError):
    logger.warning("LLM service unavailable; video summarization disabled")
    generate_video_summary = None
    generate_video_narrative = None

# ── Utils ─────────────────────────────────────────────────────────────────────
from utils.keyword_extractor import extract_keywords
from utils.router import decide_platforms
from utils.ranking import rank_results
from utils.formatter import format_output
from utils.downloader import download_audio, cleanup_audio, DownloadError

# ── Intelligence ──────────────────────────────────────────────────────────────
from intelligence.domain_classifier import classify_domain
from intelligence.source_weighter import annotate_results
from intelligence.credibility_scorer import annotate_credibility
from intelligence.deduplicator import deduplicate
from intelligence.confidence_calculator import calculate_confidence
from intelligence.summarizer import summarize, summarize_global
from intelligence.ranking import rank_comments

# ── DB / Cache ────────────────────────────────────────────────────────────────
from db.cache import get_cached, set_cache
from db.mongo_client import close_db

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="Zen Citizen — Civic Intelligence Engine",
    description=(
        "A production-grade civic intelligence API for India. "
        "Accepts a natural language civic question, fetches authoritative "
        "government and community data, scores credibility, deduplicates, "
        "and returns a structured government-format step-by-step response."
    ),
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Static files (frontend UI) ────────────────────────────────────────────────
_STATIC_DIR = Path(__file__).parent / "static"
if _STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")


# ── Pydantic models ───────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        max_length=512,
        example="How do I recover my 10th board certificate if lost?",
        description="Natural language civic question.",
    )
    use_cache: bool = Field(
        default=True,
        description="Set false to bypass cache and force fresh fetch.",
    )


class RankedCommentOut(BaseModel):
    comment: str
    author: str
    relevance_score: float


class StepItem(BaseModel):
    step: int
    title: str
    details: str
    source: str
    source_label: str
    is_official: bool
    credibility_score: float
    query_relevance: Optional[float] = None
    pagerank_consensus: Optional[float] = None
    transcription_summary: Optional[str] = None
    transcription_key_points: Optional[List[str]] = None
    transcript_language: Optional[str] = None
    language_label: Optional[str] = None
    top_comments: Optional[List[RankedCommentOut]] = None
    content_type: Optional[str] = "information"
    problem_category: Optional[str] = None
    item_summary: Optional[str] = None
    lang_code: Optional[str] = "en"
    lang_name: Optional[str] = "English"


class CommentOut(BaseModel):
    """A single YouTube comment for the separate comments section."""
    text: str
    author: str
    like_count: int = 0
    video_title: str = ""
    video_url: str = ""
    content_type: str = "information"
    problem_category: Optional[str] = None
    lang_code: str = "en"
    lang_name: str = "English"


class ConfidenceInfo(BaseModel):
    score: int        # 0–100
    label: str        # High / Medium / Low
    reason: str


class QueryResponse(BaseModel):
    domain: str
    domain_confidence: float
    confidence: ConfidenceInfo
    keywords: List[str]
    platforms_queried: List[str]
    total_results: int
    steps: List[StepItem]
    information_steps: List[StepItem] = []
    opinion_steps: List[StepItem] = []
    problem_steps: List[StepItem] = []
    cached: bool
    all_comments: List[CommentOut] = []


# ── Language code → human name map (Whisper ISO codes) ───────────────────────
_LANG_CODES: Dict[str, str] = {
    # Indian languages
    "en": "English", "hi": "Hindi", "ta": "Tamil", "te": "Telugu",
    "kn": "Kannada", "ml": "Malayalam", "mr": "Marathi", "gu": "Gujarati",
    "bn": "Bengali", "pa": "Punjabi", "ur": "Urdu", "or": "Odia",
    "as": "Assamese", "sa": "Sanskrit",
}

# ── Service dispatcher ────────────────────────────────────────────────────────

_SERVICE_MAP = {
    "youtube": fetch_youtube_results,
    "reddit":  fetch_reddit_results,
    "twitter": fetch_twitter_results,
}


async def _fetch_platform(
    platform: str,
    keywords: List[str],
) -> tuple[str, List[Dict[str, Any]]]:
    """Fetch results from a single platform service.

    Args:
        platform: Name of the platform to fetch from
            (e.g. 'youtube', 'reddit', 'twitter').
        keywords: List of extracted keywords to search for.

    Returns:
        Tuple of (platform_name, results_list). Returns an empty
        list if the platform is unknown or if fetching fails.

    Raises:
        Never raises — all exceptions are caught and logged internally.
    """
    fn = _SERVICE_MAP.get(platform)
    if not fn:
        return platform, []
    try:
        results = await fn(keywords, limit=config.FETCH_LIMIT)
        return platform, results
    except Exception as exc:  # noqa: BLE001
        logger.error("Fetch error [%s]: %s", platform, exc)
        return platform, []


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/", include_in_schema=False)
async def serve_ui() -> FileResponse:
    """Serve the Zen Citizen frontend web UI.

    Args:
        None

    Returns:
        FileResponse serving index.html if it exists, otherwise
        a JSONResponse with an API reference message.

    Raises:
        Nothing — falls back to JSON response if index.html is missing.
    """
    index_path = Path(__file__).parent / "static" / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path), media_type="text/html")
    return JSONResponse({"message": "Zen Citizen API running. See /docs for API reference."})


@app.get("/health", summary="Health check")
async def health_check() -> Dict[str, str]:
    """Return a simple health status for the service.

    Args:
        None

    Returns:
        Dict with 'status' set to 'ok' and 'service' with the
        service name string.

    Raises:
        Nothing — always returns a successful response.
    """
    return {"status": "ok", "service": "Zen Citizen Civic Intelligence Engine"}


@app.post(
    "/query",
    response_model=QueryResponse,
    summary="Submit a civic question for intelligent multi-source research",
)
async def query_endpoint(request: QueryRequest) -> QueryResponse:
    """Run the full Zen Citizen civic intelligence pipeline for a question.

    Args:
        request: QueryRequest containing the natural language civic
            question and an optional use_cache flag.

    Returns:
        QueryResponse with domain classification, confidence score,
        keywords, platforms queried, formatted step-by-step results,
        global summary, and cache status.

    Raises:
        HTTPException 422: If no meaningful keywords can be extracted
            from the question.
        HTTPException 500: If an unexpected error occurs during
            pipeline execution.
    """
    question = request.question.strip()
    logger.info("Zen Citizen query: %s", question)

    try:
        # ── 1. Cache check ────────────────────────────────────────────────────────
        if request.use_cache:
            cached_payload = await get_cached(question)
            if cached_payload:
                cached_payload["cached"] = True
                return QueryResponse(**cached_payload)

        # ── 2. Keyword extraction ─────────────────────────────────────────────────
        keywords = extract_keywords(question)
        if not keywords:
            raise HTTPException(
                status_code=422,
                detail="Could not extract meaningful keywords. Please rephrase.",
            )
        logger.info("Keywords: %s", keywords)

        # ── 3. Domain classification ──────────────────────────────────────────────
        domain_result = classify_domain(question, keywords)
        logger.info("Domain: %s (conf=%.2f)", domain_result.domain, domain_result.confidence)

        # ── 4. Platform routing ───────────────────────────────────────────────────
        platforms = decide_platforms(question, keywords)
        logger.info("Platforms: %s", platforms)

        # ── 5. Concurrent fetch ───────────────────────────────────────────────────
        fetch_tasks = [_fetch_platform(p, keywords) for p in platforms]
        fetched: List[tuple[str, List[Dict[str, Any]]]] = await asyncio.gather(*fetch_tasks)

        # ── 6. Source weighting & 7. TF-IDF ranking ──────────────────────────────
        all_results: List[Dict[str, Any]] = []

        for platform_name, raw in fetched:
            if not raw:
                continue
            try:
                weighted = annotate_results(raw)
                ranked = rank_results(
                    query=question,
                    results=weighted,
                    top_n=config.RANKING_TOP_N,
                    min_score=config.RANKING_MIN_SCORE,
                )
                all_results.extend(ranked)
                logger.info("%s: %d → ranked %d", platform_name, len(raw), len(ranked))
            except Exception as e:
                logger.error("Error processing and ranking results for platform %s: %s", platform_name, e)

        if not all_results:
            logger.warning("No results from any platform for: %s", question)

        # ── 8. Credibility scoring ────────────────────────────────────────────────
        scored = annotate_credibility(all_results)

        # ── 9. Deduplication ──────────────────────────────────────────────────────
        deduped = deduplicate(scored, threshold=config.DEDUP_THRESHOLD)
        logger.info("After dedup: %d results", len(deduped))

        # ── 9.5 Enrich Top YouTube Results with Transcription + Comments ──────────
        # DISABLED FOR SPEED: Transcription is slow and causes timeouts
        # TODO: Implement async model loading or use a queue-based approach
        
        # ── 10. Format (government step-by-step) ──────────────────────────────────
        steps_raw = format_output(deduped)

        # ── 10.1 Split by content type (information / opinion / problems) ────────
        MIN_PROBLEMS = 4
        MIN_INFO = 4
        MIN_OPINIONS = 4

        info_steps = []
        opinion_steps = []
        problem_steps = []
        for s in steps_raw:
            ct = s.get("content_type", "information")
            if ct == "problem":
                problem_steps.append(s)
            elif ct == "opinion":
                opinion_steps.append(s)
            else:
                info_steps.append(s)

        # ── Smart redistribution to guarantee minimums ────────────────────────
        # Buckets: (list_ref, min_count, label, assign_fn)
        def _assign_info(s):
            s["content_type"] = "information"
            s.pop("problem_category", None)

        def _assign_opinion(s):
            s["content_type"] = "opinion"
            s.pop("problem_category", None)

        def _assign_problem(s):
            s["content_type"] = "problem"
            s["problem_category"] = s.get("problem_category") or "general"

        buckets = [
            (info_steps, MIN_INFO, _assign_info),
            (opinion_steps, MIN_OPINIONS, _assign_opinion),
            (problem_steps, MIN_PROBLEMS, _assign_problem),
        ]

        # Run up to 10 rounds to fill under-minimum buckets from over-surplus ones
        for _round in range(10):
            all_ok = True
            for target_list, target_min, assign_fn in buckets:
                if len(target_list) >= target_min:
                    continue
                all_ok = False
                needed = target_min - len(target_list)

                # Find the donor bucket with the biggest surplus over ITS minimum
                best_donor = None
                best_surplus = 0
                for donor_list, donor_min, _ in buckets:
                    if donor_list is target_list:
                        continue
                    surplus = len(donor_list) - donor_min
                    if surplus > best_surplus:
                        best_surplus = surplus
                        best_donor = donor_list

                if best_donor is None or best_surplus <= 0:
                    # No donor has surplus — take from largest bucket anyway
                    for donor_list, donor_min, _ in buckets:
                        if donor_list is target_list:
                            continue
                        if len(donor_list) > 1 and len(donor_list) > len(best_donor or []):
                            best_donor = donor_list
                    if not best_donor:
                        break

                # Move items (prefer non-official)
                candidates = [s for s in best_donor if not s.get("is_official", False)]
                if not candidates:
                    candidates = list(best_donor)
                to_move = candidates[:needed]
                for s in to_move:
                    best_donor.remove(s)
                    assign_fn(s)
                    target_list.append(s)

            if all_ok:
                break

        # Re-number steps within each category
        for i, s in enumerate(info_steps, start=1):
            s["step"] = i
        for i, s in enumerate(opinion_steps, start=1):
            s["step"] = i
        for i, s in enumerate(problem_steps, start=1):
            s["step"] = i

        # ── 11. Confidence calculation ─────────────────────────────────────────
        conf = calculate_confidence(
            results=deduped,
            domain_confidence=domain_result.confidence,
        )

        # ── 11.5 Fetch YouTube comments for the separate Comments section ─────────
        all_comments_out: List[Dict[str, Any]] = []
        try:
            import re as _re
            yt_pattern = _re.compile(r'youtube\.com/watch\?v=([\w-]+)')
            yt_videos = []
            for s in steps_raw:
                m = yt_pattern.search(s.get("source", ""))
                if m:
                    yt_videos.append((m.group(1), s.get("title", ""), s.get("source", "")))

            if yt_videos:
                comment_tasks = [
                    fetch_comments(vid_id, max_results=10)
                    for vid_id, _, _ in yt_videos[:8]
                ]
                comment_results = await asyncio.gather(*comment_tasks, return_exceptions=True)

                for (vid_id, vid_title, vid_url), cresult in zip(yt_videos[:8], comment_results):
                    if isinstance(cresult, Exception):
                        continue
                    for c in cresult:
                        from intelligence.content_classifier import detect_language
                        lang = detect_language(c.text)
                        all_comments_out.append({
                            "text": c.text,
                            "author": c.author,
                            "like_count": c.like_count,
                            "video_title": vid_title,
                            "video_url": vid_url,
                            "content_type": c.content_type,
                            "problem_category": c.problem_category if c.problem_category else None,
                            "lang_code": lang["lang_code"],
                            "lang_name": lang["lang_name"],
                        })

            # Sort comments by content length (quality proxy) and cap at 15
            all_comments_out.sort(key=lambda c: len(c.get("text", "")), reverse=True)
            all_comments_out = all_comments_out[:15]
            logger.info("Fetched %d comments for Comments section.", len(all_comments_out))
        except Exception as e:
            logger.warning("Comment fetching for Comments section failed: %s", e)

        # ── 10.5 Per-item simple-language summaries ────────────────────────────────
        try:
            from services.llm_service import summarize_item
            for s in steps_raw:
                text_for_summary = s.get("details", "") or s.get("title", "")
                if text_for_summary and len(text_for_summary.strip()) >= 15:
                    item_sum = summarize_item(text_for_summary)
                    if item_sum:
                        s["item_summary"] = item_sum
        except Exception as e:
            logger.warning("Per-item summarization failed: %s", e)

        # ── Build response dict ───────────────────────────────────────────────────
        response_dict: Dict[str, Any] = {
            "domain": domain_result.domain,
            "domain_confidence": round(domain_result.confidence, 3),
            "confidence": {
                "score": conf.score,
                "label": conf.label,
                "reason": conf.reason,
            },
            "keywords": keywords,
            "platforms_queried": platforms,
            "total_results": len(steps_raw),
            "steps": steps_raw,
            "information_steps": info_steps,
            "opinion_steps": opinion_steps,
            "problem_steps": problem_steps,
            "all_comments": all_comments_out,
            "cached": False,
        }

        # ── 12. Cache store (non-blocking) ─────────────────────────────────────────
        if request.use_cache:
            asyncio.create_task(set_cache(question, response_dict))

        return QueryResponse(**response_dict)

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Unexpected error in /query endpoint: %s", e, exc_info=True)
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred while processing your query.",
        )


# ════════════════════════════════════════════════════════════════════════════════
# VIDEO INTELLIGENCE PIPELINE  —  POST /analyze-video
# ════════════════════════════════════════════════════════════════════════════════

# ── Pydantic models ───────────────────────────────────────────────────────────

class VideoRequest(BaseModel):
    url: Optional[str] = Field(
        default=None,
        example="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        description="Direct YouTube video URL (provide url OR query, not both).",
    )
    query: Optional[str] = Field(
        default=None,
        max_length=256,
        example="how to apply PAN card India",
        description="Search query — system picks the most relevant video.",
    )
    use_cache: bool = Field(default=True)


class VideoAnalysisResponse(BaseModel):
    video_id: str
    video_title: str
    video_url: str
    video_summary: str
    key_points: List[str]
    topic_category: str
    top_relevant_comments: List[RankedCommentOut]
    ai_narrative: Optional[str] = None
    confidence_score: float
    transcript_language: str
    cached: bool


# ── Video resolver helper ─────────────────────────────────────────────────────

def _extract_video_id(url: str) -> Optional[str]:
    """Extract an 11-character YouTube video ID from a URL.

    Args:
        url: A YouTube URL in any common format including
            watch (v=), youtu.be, embed, or /v/ style URLs.

    Returns:
        The 11-character video ID string if found, or None
        if no valid video ID pattern is matched.

    Raises:
        Nothing — returns None if the pattern does not match.
    """
    patterns = [
        r"(?:v=|youtu\.be/|embed/|v/)([a-zA-Z0-9_-]{11})",
    ]
    for pattern in patterns:
        m = re.search(pattern, url)
        if m:
            return m.group(1)
    return None


async def _resolve_video(url: Optional[str], query: Optional[str]) -> tuple[str, str, str]:
    """Resolve a YouTube video to its ID, title, and watch URL.

    Args:
        url: Direct YouTube video URL. Takes priority over query
            if both are provided.
        query: Natural language search string used to find the
            most relevant video via YouTube search API.

    Returns:
        Tuple of (video_id, video_title, watch_url).

    Raises:
        HTTPException 422: If url is provided but the video ID
            cannot be parsed from it.
        HTTPException 404: If query is provided but no matching
            videos are found.
        HTTPException 503: If the YouTube search API call fails.
        HTTPException 422: If neither url nor query is provided.
    """
    if url:
        vid_id = _extract_video_id(url)
        if not vid_id:
            raise HTTPException(status_code=422, detail="Could not parse a valid YouTube video ID from the URL.")
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                resp = await client.get(
                    "https://www.googleapis.com/youtube/v3/videos",
                    params={"part": "snippet", "id": vid_id, "key": config.YOUTUBE_API_KEY},
                )
                items = resp.json().get("items", [])
                title = items[0]["snippet"]["title"] if items else "Unknown Title"
        except Exception:
            title = "Unknown Title"
        return vid_id, title, url

    if query:
        kw = extract_keywords(query) or [query]
        query_str = " ".join(kw)
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                resp = await client.get(
                    "https://www.googleapis.com/youtube/v3/search",
                    params={
                        "part": "snippet", "q": query_str, "type": "video",
                        "maxResults": 1, "relevanceLanguage": "en",
                        "key": config.YOUTUBE_API_KEY,
                    },
                )
                items = resp.json().get("items", [])
                if not items:
                    raise HTTPException(status_code=404, detail="No videos found for the given query.")
                vid_id = items[0]["id"]["videoId"]
                title = items[0]["snippet"]["title"]
                return vid_id, title, f"https://www.youtube.com/watch?v={vid_id}"
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"YouTube search failed: {exc}") from exc

    raise HTTPException(
        status_code=422,
        detail="Provide either 'url' (YouTube video URL) or 'query' (search string).",
    )


# ── /analyze-video endpoint ───────────────────────────────────────────────────

@app.post(
    "/analyze-video",
    response_model=VideoAnalysisResponse,
    summary="Transcribe and analyze a YouTube video with comments",
)
async def analyze_video(request: VideoRequest) -> VideoAnalysisResponse:
    """Run the full video intelligence pipeline on a YouTube video.

    Args:
        request: VideoRequest containing either a direct YouTube video
            URL or a search query string, and an optional use_cache flag.

    Returns:
        VideoAnalysisResponse with video metadata, transcription summary,
        key points, topic category, ranked comments, AI narrative,
        confidence score, detected language, and cache status.

    Raises:
        HTTPException 422: If neither url nor query is provided.
        HTTPException 500: If an unexpected error occurs during processing.
    """
    if not request.url and not request.query:
        raise HTTPException(
            status_code=422,
            detail="Provide either 'url' or 'query'.",
        )

    try:
        # ── 1. Resolve video ──────────────────────────────────────────────────────
        video_id, video_title, video_url = await _resolve_video(request.url, request.query)
        logger.info("Analyzing video: id=%s title=%s", video_id, video_title)

        # ── 2. Cache check ────────────────────────────────────────────────────────
        cache_key = f"video:{video_id}"
        if request.use_cache:
            cached = await get_cached(cache_key)
            if cached:
                cached["cached"] = True
                return VideoAnalysisResponse(**cached)

        # ── 3. Fetch comments (parallel with download) ────────────────────────────
        comments_task = asyncio.create_task(
            fetch_comments(video_id, max_results=config.MAX_COMMENTS_FETCH)
        )

        # ── 4. Download audio ─────────────────────────────────────────────────────
        audio_path: Optional[str] = None
        transcript_text = ""
        transcript_language = "unknown"

        try:
            logger.info("Downloading audio for video_id=%s", video_id)
            audio_path = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: download_audio(video_url, out_dir=config.VIDEO_AUDIO_TMP_DIR),
            )

            # ── 5. Transcribe ─────────────────────────────────────────────────────
            logger.info("Transcribing audio: %s", audio_path)
            transcript_result = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: transcribe(audio_path, model_size=config.WHISPER_MODEL_SIZE),
            )
            transcript_text = transcript_result.text
            transcript_language = transcript_result.language
            logger.info("Transcript: %d chars, lang=%s", len(transcript_text), transcript_language)

        except DownloadError as exc:
            logger.warning("Audio download failed: %s — proceeding without transcript", exc)
        except Exception as exc:  # noqa: BLE001
            logger.error("Transcription error: %s", exc)
        finally:
            if audio_path:
                cleanup_audio(audio_path)

        # ── 6. Summarize transcript ───────────────────────────────────────────────
        keywords = extract_keywords(video_title + " " + transcript_text[:200])
        summary_result = summarize(transcript_text or video_title, keywords)

        # ── 7. Rank comments ──────────────────────────────────────────────────────
        comments = await comments_task
        ranked_comments = rank_comments(
            transcript=transcript_text or video_title,
            comments=comments,
            top_n=config.COMMENT_TOP_N,
        )

        # ── 8. Confidence score ───────────────────────────────────────────────────
        has_transcript = bool(transcript_text)
        has_comments = bool(ranked_comments)
        raw_conf = (
            (0.5 if has_transcript else 0.1)
            + (0.3 if has_comments else 0.0)
            + (summary_result.domain_confidence * 0.2)
        )
        confidence_score = round(min(raw_conf, 1.0), 3)

        # ── 7.5 Generate AI Narrative (Gemini) ────────────────────────────────────
        ai_narrative = None
        if has_transcript:
            try:
                llm_comments = [
                    {"author": rc.author, "comment": rc.comment}
                    for rc in ranked_comments[:10]
                ]
                ai_narrative = generate_video_narrative(
                    transcript_text=transcript_text,
                    top_comments=llm_comments,
                )
            except Exception as exc:
                logger.warning("Generative AI Narrative failed: %s", exc)

        # ── Build response ────────────────────────────────────────────────────────
        response_dict: Dict[str, Any] = {
            "video_id": video_id,
            "video_title": video_title,
            "video_url": video_url,
            "video_summary": summary_result.video_summary,
            "key_points": summary_result.key_points,
            "topic_category": summary_result.topic_category,
            "top_relevant_comments": [
                {
                    "comment": rc.comment,
                    "author": rc.author,
                    "relevance_score": rc.relevance_score,
                }
                for rc in ranked_comments
            ],
            "ai_narrative": ai_narrative,
            "confidence_score": confidence_score,
            "transcript_language": transcript_language,
            "cached": False,
        }

        # ── 9. Cache store (non-blocking) ─────────────────────────────────────────
        if request.use_cache:
            asyncio.create_task(set_cache(cache_key, response_dict))

        return VideoAnalysisResponse(**response_dict)

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Unexpected error in /analyze-video endpoint: %s", e, exc_info=True)
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred while processing the video.",
        )


# ── Translation endpoint ──────────────────────────────────────────────────────

class TranslateRequest(BaseModel):
    text: str
    lang_code: str = "auto"


@app.post("/translate", summary="Translate text to English")
async def translate_endpoint(request: TranslateRequest) -> Dict[str, Any]:
    """Translate text to English using Google Translate free API."""
    text = request.text.strip()
    lang = request.lang_code.strip()
    if not text:
        return {"translated_text": "", "source_lang": lang}

    try:
        import httpx
        from intelligence.romanized_detector import detect_romanized_language
        from intelligence.romanized_translator import translate_romanized_auto

        # Step 1: Try local dictionary translation for romanized text
        local_result = translate_romanized_auto(text)
        if local_result:
            translated_text, detected_lang = local_result
            # Only use local translation if it actually changed the text
            if translated_text.lower().strip() != text.lower().strip():
                return {
                    "translated_text": translated_text,
                    "source_lang": detected_lang,
                }

        # Step 2: Fallback to Google Translate
        detected_romanized = detect_romanized_language(text)

        langs_to_try = []
        if detected_romanized:
            langs_to_try.append(detected_romanized)
            if detected_romanized != "hi":
                langs_to_try.append("hi")
        if lang not in ("en", "auto", ""):
            langs_to_try.append(lang)
        langs_to_try.append("auto")
        # Deduplicate while preserving order
        seen = set()
        langs_to_try = [x for x in langs_to_try if not (x in seen or seen.add(x))]

        url = "https://translate.googleapis.com/translate_a/single"

        async with httpx.AsyncClient(timeout=10.0) as client:
            for src_lang in langs_to_try:
                params = {
                    "client": "gtx",
                    "sl": src_lang,
                    "tl": "en",
                    "dt": "t",
                    "q": text[:500],
                }
                resp = await client.get(url, params=params)
                resp.raise_for_status()
                data = resp.json()

                translated_parts = []
                if data and data[0]:
                    for part in data[0]:
                        if part and part[0]:
                            translated_parts.append(part[0])
                translated = " ".join(translated_parts).strip() if translated_parts else ""

                google_detected = data[2] if len(data) > 2 else src_lang

                if translated and translated.lower().strip() != text.lower().strip():
                    return {
                        "translated_text": translated,
                        "source_lang": google_detected or src_lang,
                    }

            # None of the attempts produced a different translation
            return {
                "translated_text": text,
                "source_lang": "en",
                "note": "Already in English",
            }
    except Exception as e:
        logger.warning("Translation failed: %s", e)
        return {"translated_text": text, "source_lang": lang, "error": str(e)}


# ── Lifecycle events ──────────────────────────────────────────────────────────

@app.on_event("shutdown")
async def on_shutdown() -> None:
    """Close the MongoDB database connection on server shutdown.

    Args:
        None

    Returns:
        None

    Raises:
        Nothing — close_db handles its own cleanup silently.
    """
    await close_db()

# ── Global exception handler ──────────────────────────────────────────────────

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Handle any unhandled exceptions and return a structured JSON error.

    Args:
        request: The incoming FastAPI Request object that triggered
            the exception.
        exc: The unhandled Exception that was raised.

    Returns:
        JSONResponse with status 500 containing 'error' and
        'detail' fields describing the failure.

    Raises:
        Nothing — this is the last line of exception handling.
    """
    logger.exception("Unhandled exception on %s %s", request.method, request.url)
    return JSONResponse(
        status_code=500,
        content={
            "error": "An internal server error occurred.",
            "detail": str(exc),
        },
    )