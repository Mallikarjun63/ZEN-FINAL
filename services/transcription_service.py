"""
services/transcription_service.py
───────────────────────────────────
Transcribes audio to text using OpenAI Whisper (local model, no API key needed).

The Whisper model is loaded lazily and cached in memory after the first call
so repeated transcriptions in the same process avoid reload overhead.

Supported model sizes: tiny, base, small, medium, large
Recommended for local dev: "base" (~140 MB), "small" (~460 MB) for better accuracy.
"""
from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)

# ── Lazy model cache ──────────────────────────────────────────────────────────
_whisper_model = None
_whisper_model_size: Optional[str] = None


@dataclass
class TranscriptResult:
    text: str
    language: str
    duration_seconds: float
    model_size: str


def _load_model(model_size: str):
    """Load (or return cached) Whisper model."""
    global _whisper_model, _whisper_model_size

    if _whisper_model is not None and _whisper_model_size == model_size:
        return _whisper_model

    try:
        import whisper  # type: ignore
    except ImportError:
        raise RuntimeError(
            "openai-whisper is not installed. Run: pip3 install openai-whisper"
        )

    logger.info("Loading Whisper model '%s'…", model_size)
    t0 = time.time()
    _whisper_model = whisper.load_model(model_size)
    _whisper_model_size = model_size
    logger.info("Whisper model loaded in %.1fs", time.time() - t0)
    return _whisper_model


def transcribe(
    audio_path: str,
    model_size: str = "base",
    language: Optional[str] = None,
) -> TranscriptResult:
    """
    Transcribe an audio file using Whisper.

    Parameters
    ----------
    audio_path  : Path to local audio file (mp3, m4a, wav, etc.)
    model_size  : Whisper model variant (tiny/base/small/medium/large)
    language    : Optional ISO language hint (e.g. "en"). Auto-detected if None.

    Returns
    -------
    TranscriptResult with text, detected language, duration, and model size used.

    Raises
    ------
    FileNotFoundError : If audio_path does not exist.
    RuntimeError      : If Whisper fails.
    """
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    model = _load_model(model_size)

    logger.info("Transcribing %s with Whisper (%s)…", audio_path, model_size)
    t0 = time.time()

    try:
        options: dict = {"fp16": False, "task": "translate"}   # fp16=False avoids warnings on CPU
        if language:
            options["language"] = language

        result = model.transcribe(audio_path, **options)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Whisper transcription failed: {exc}") from exc

    elapsed = time.time() - t0
    transcript_text = result.get("text", "").strip()
    detected_lang = result.get("language", "unknown")

    # Estimate duration from segments if available
    segments = result.get("segments", [])
    if segments:
        duration = segments[-1].get("end", 0.0)
    else:
        duration = elapsed  # rough fallback

    logger.info(
        "Transcription complete: %.1fs, language=%s, chars=%d",
        elapsed, detected_lang, len(transcript_text),
    )

    return TranscriptResult(
        text=transcript_text,
        language=detected_lang,
        duration_seconds=round(duration, 1),
        model_size=model_size,
    )
