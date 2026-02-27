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
from pathlib import Path
from typing import Any, Dict, List, Optional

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

# ── Utils ─────────────────────────────────────────────────────────────────────
from utils.keyword_extractor import extract_keywords
from utils.router import decide_platforms
from utils.ranking import rank_results
from utils.formatter import format_output

# ── Intelligence ──────────────────────────────────────────────────────────────
from intelligence.domain_classifier import classify_domain
from intelligence.source_weighter import annotate_results
from intelligence.credibility_scorer import annotate_credibility
from intelligence.deduplicator import deduplicate
from intelligence.confidence_calculator import calculate_confidence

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
    transcript_language: Optional[str] = None   # Whisper-detected language code e.g. 'en', 'hi'
    language_label: Optional[str] = None        # Human-readable: 'English', 'Hindi', etc.
    top_comments: Optional[List[RankedCommentOut]] = None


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
    cached: bool
    global_summary: Optional[str] = None
    global_key_points: Optional[List[str]] = None


# ── Language code → human name map (Whisper ISO codes) ───────────────────────
_LANG_CODES: Dict[str, str] = {
    "en": "English", "hi": "Hindi", "ta": "Tamil", "te": "Telugu",
    "kn": "Kannada", "ml": "Malayalam", "mr": "Marathi", "gu": "Gujarati",
    "bn": "Bengali", "pa": "Punjabi", "ur": "Urdu", "or": "Odia",
    "as": "Assamese", "sa": "Sanskrit", "ne": "Nepali", "si": "Sinhala",
    "zh": "Chinese", "ar": "Arabic", "fr": "French", "de": "German",
    "es": "Spanish", "ja": "Japanese", "ko": "Korean", "pt": "Portuguese",
    "ru": "Russian", "it": "Italian", "tr": "Turkish", "id": "Indonesian",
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
    """Fetch one platform, return (name, results). Never raises."""
    fn = _SERVICE_MAP.get(platform)
    if not fn:
        return platform, []
    try:
        results = await fn(keywords, limit=config.FETCH_LIMIT)
        return platform, results
    except Exception as exc:  # noqa: BLE001
        logger.error("Fetch error [%s]: %s", platform, exc)
        return platform, []
# ── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/", include_in_schema=False)
async def serve_ui() -> FileResponse:
    """Serve the Zen Citizen web UI."""
    index_path = Path(__file__).parent / "static" / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path), media_type="text/html")
    return JSONResponse({"message": "Zen Citizen API running. See /docs for API reference."})


@app.get("/health", summary="Health check")
async def health_check() -> Dict[str, str]:
    return {"status": "ok", "service": "Zen Citizen Civic Intelligence Engine"}


@app.post(
    "/query",
    response_model=QueryResponse,
    summary="Submit a civic question for intelligent multi-source research",
)
async def query_endpoint(request: QueryRequest) -> QueryResponse:
    """
    Full Zen Citizen pipeline. Steps:

    1. Cache check (MongoDB TTL cache)
    2. Keyword extraction (RAKE-NLTK)
    3. Domain classification (10 civic domains)
    4. Platform routing
    5. Concurrent API fetch (YouTube + Reddit + Twitter, whitelisted)
    6. Source authority weighting
    7. TF-IDF cosine similarity ranking (per source)
    8. Credibility scoring (authority + relevance + recency − clickbait)
    9. Deduplication (cosine similarity threshold)
    10. Government step-by-step formatting
    11. Query-level confidence calculation
    12. Cache store
    """
    question = request.question.strip()
    logger.info("Zen Citizen query: %s", question)

    try:
        # ── 1. Cache check ───────────────────────────────────────────────────────
        if request.use_cache:
            cached_payload = await get_cached(question)
            if cached_payload:
                cached_payload["cached"] = True
                return QueryResponse(**cached_payload)

        # ── 2. Keyword extraction ────────────────────────────────────────────────
        keywords = extract_keywords(question)
        if not keywords:
            raise HTTPException(
                status_code=422,
                detail="Could not extract meaningful keywords. Please rephrase.",
            )
        logger.info("Keywords: %s", keywords)

        # ── 3. Domain classification ─────────────────────────────────────────────
        domain_result = classify_domain(question, keywords)
        logger.info("Domain: %s (conf=%.2f)", domain_result.domain, domain_result.confidence)

        # ── 4. Platform routing ──────────────────────────────────────────────────
        platforms = decide_platforms(question, keywords)
        logger.info("Platforms: %s", platforms)

        # ── 5. Concurrent fetch ──────────────────────────────────────────────────
        fetch_tasks = [_fetch_platform(p, keywords) for p in platforms]
        fetched: List[tuple[str, List[Dict[str, Any]]]] = await asyncio.gather(*fetch_tasks)

        # ── 6. Source weighting & 7. TF-IDF ranking ─────────────────────────────
        all_results: List[Dict[str, Any]] = []

        for platform_name, raw in fetched:
            if not raw:
                continue
            try:
                # Annotate source authority before ranking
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

        # ── 9. Deduplication ─────────────────────────────────────────────────────
        deduped = deduplicate(scored, threshold=config.DEDUP_THRESHOLD)
        logger.info("After dedup: %d results", len(deduped))

        # ── 9.5 Enrich Top YouTube Results with Transcription + Comments ──────────
        # Transcribe up to the top 3 YouTube videos and always fetch their comments
        top_yt = [r for r in deduped if "youtube.com" in str(r.get("url", ""))][:3]
        
        # Whisper PyTorch model is globally cached and crashes if evaluated concurrently.
        # We use a lock so downloads and API comment fetches run parallel, but transcription is serialized.
        transcription_lock = asyncio.Lock()

        async def enrich_yt_video(yt_target):
            vid_url = yt_target.get("url", "")
            raw_vid_id = vid_url.split("v=")[-1].split("&")[0] if "v=" in vid_url else ""

            # ── A. Transcription (optional — skipped if Whisper not installed) ──
            logger.info("Enriching YouTube Result: %s", vid_url)
            try:
                from utils.downloader import download_audio, cleanup_audio
                from services.transcription_service import transcribe
                from intelligence.summarizer import summarize

                audio_path = None
                try:
                    audio_path = await asyncio.get_event_loop().run_in_executor(
                        None, lambda: download_audio(vid_url, out_dir=config.VIDEO_AUDIO_TMP_DIR)
                    )
                    
                    async with transcription_lock:
                        t_res = await asyncio.get_event_loop().run_in_executor(
                            None, lambda: transcribe(audio_path, model_size="tiny")  # Forced 'tiny' for maximum speed
                        )
                        
                    if t_res and t_res.text:
                        # Try Gemini-powered summary first, fall back to TF-IDF
                        lang_code = t_res.language or "unknown"
                        lang_name = _LANG_CODES.get(lang_code, lang_code)
                        gemini_summary = None
                        try:
                            from services.llm_service import generate_video_summary
                            gemini_summary = generate_video_summary(
                                text=t_res.text,
                                question=question,
                                language=lang_name,
                            )
                        except Exception as ge:
                            logger.warning("Gemini summarizer failed, falling back to TF-IDF: %s", ge)

                        if gemini_summary:
                            yt_target["text"] = "[Audio Transcribed]"
                            yt_target["transcription_summary"] = gemini_summary
                            yt_target["transcription_key_points"] = []  # Gemini gives prose, not bullets
                        else:
                            sum_res = summarize(t_res.text, keywords, question=question)
                            if (sum_res.video_summary and
                                len(sum_res.video_summary) > 20 and
                                "too short to summarize" not in sum_res.video_summary):
                                yt_target["text"] = "[Audio Transcribed]"
                                yt_target["transcription_summary"] = sum_res.video_summary
                                yt_target["transcription_key_points"] = sum_res.key_points

                        yt_target["transcript_language"] = lang_code
                        yt_target["language_label"] = lang_name
                        logger.info("Transcription done: lang=%s", lang_code)
                except Exception as e:
                    logger.warning("Transcription enrichment failed (skipping): %s", e)
                finally:
                    if audio_path:
                        cleanup_audio(audio_path)
            except ImportError:
                logger.info("Whisper/yt-dlp not available for transcription enrichment")

            # ── B. Comments — always fetch, independent of transcription ─────────
            if raw_vid_id:
                try:
                    from services.comment_service import fetch_comments
                    from intelligence.ranking import rank_comments

                    comments = await fetch_comments(raw_vid_id, max_results=config.COMMENT_TOP_N * 4)
                    # Use transcription summary as ranking reference if available, else title
                    reference_text = yt_target.get("transcription_summary") or yt_target.get("title", "")
                    rcs = rank_comments(reference_text, comments, top_n=config.COMMENT_TOP_N)
                    if rcs:
                        yt_target["top_comments"] = [
                            {"comment": rc.comment, "author": rc.author, "relevance_score": rc.relevance_score}
                            for rc in rcs
                        ]
                        logger.info("Fetched %d ranked comments for video %s", len(rcs), raw_vid_id)
                    else:
                        logger.info("No relevant comments found for video %s", raw_vid_id)
                except Exception as e:
                    logger.warning("Comment fetch failed for %s (skipping): %s", raw_vid_id, e)

        if top_yt:
            # Run all top YouTube enrichments concurrently, cutting time by 3x
            await asyncio.gather(*(enrich_yt_video(yt_t) for yt_t in top_yt))

        # ── 10. Format (government step-by-step) ─────────────────────────────────
        steps_raw = format_output(deduped)

        # ── 11. Confidence calculation ────────────────────────────────────────────
        conf = calculate_confidence(
            results=deduped,
            domain_confidence=domain_result.confidence,
        )

        # ── 10.5 Global Aggregation Summary ───────────────────────────────────────
        global_summary_text = None
        global_key_points = None
        try:
            from intelligence.summarizer import summarize_global
            all_texts = []
            for r in deduped:
                if "transcription_summary" in r:
                    all_texts.append(r["transcription_summary"])
                elif r.get("text"):
                    all_texts.append(r["text"])
                
            if all_texts:
                global_sum_res = summarize_global(all_texts, keywords, question=question)
                if global_sum_res and "too short" not in global_sum_res.video_summary.lower() and "not enough detailed" not in global_sum_res.video_summary.lower():
                    global_summary_text = global_sum_res.video_summary
                    global_key_points = global_sum_res.key_points
        except Exception as e:
            logger.warning("Global summarization failed: %s", e)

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
            "global_summary": global_summary_text,
            "global_key_points": global_key_points,
            "cached": False,
        }

        # ── 12. Cache store (non-blocking) ────────────────────────────────────────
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

# ── Lazy imports for video pipeline (only load when endpoint is called) ────────
def _import_video_deps():
    """Lazy import so server starts even if Whisper/yt-dlp are not installed."""
    from utils.downloader import download_audio, cleanup_audio, DownloadError
    from services.transcription_service import transcribe
    from services.comment_service import fetch_comments
    from intelligence.summarizer import summarize
    from intelligence.ranking import rank_comments
    return download_audio, cleanup_audio, DownloadError, transcribe, fetch_comments, summarize, rank_comments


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
    """Extract YouTube video ID from a URL."""
    import re as _re
    patterns = [
        r"(?:v=|youtu\.be/|embed/|v/)([a-zA-Z0-9_-]{11})",
    ]
    for pattern in patterns:
        m = _re.search(pattern, url)
        if m:
            return m.group(1)
    return None


async def _resolve_video(url: Optional[str], query: Optional[str]) -> tuple[str, str, str]:
    """
    Return (video_id, title, watch_url) from either a direct URL or a search query.
    Raises HTTPException if neither is provided or no video is found.
    """
    if url:
        vid_id = _extract_video_id(url)
        if not vid_id:
            raise HTTPException(status_code=422, detail="Could not parse a valid YouTube video ID from the URL.")
        # Fetch title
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
    """
    Full Video Intelligence Pipeline:

    1. Resolve video (URL → ID) or (query → search → top video)
    2. MongoDB cache check
    3. Fetch + spam-filter comments (YouTube commentThreads API)
    4. Download audio (yt-dlp)
    5. Transcribe audio (Whisper local model)
    6. Extractive summarization (TF-IDF sentence ranking)
    7. Rank comments by relevance to transcript (cosine similarity)
    8. Confidence score calculation
    9. MongoDB cache store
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

        # ── Load video pipeline lazily ─────────────────────────────────────────────
        try:
            (download_audio, cleanup_audio, DownloadError,
             transcribe, fetch_comments, summarize, rank_comments) = _import_video_deps()
        except ImportError as exc:
            raise HTTPException(
                status_code=503,
                detail=f"Video pipeline dependencies not installed: {exc}. Run: pip3 install yt-dlp openai-whisper",
            ) from exc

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
                from services.llm_service import generate_video_narrative
                
                # Format comments for LLM (max 10)
                llm_comments = [
                    {"author": rc.author, "comment": rc.comment} 
                    for rc in ranked_comments[:10]
                ]
                
                ai_narrative = generate_video_narrative(
                    transcript_text=transcript_text,
                    top_comments=llm_comments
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


# ── Lifecycle events ──────────────────────────────────────────────────────────

@app.on_event("shutdown")
async def on_shutdown() -> None:
    await close_db()



# ── Global exception handler ──────────────────────────────────────────────────

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled exception on %s %s", request.method, request.url)
    return JSONResponse(
        status_code=500,
        content={
            "error": "An internal server error occurred.",
            "detail": str(exc),
        },
    )
