"""
utils/downloader.py
────────────────────
Downloads YouTube audio using yt-dlp.
The audio is extracted as an mp3/m4a file using ffmpeg under the hood.
Raises DownloadError on any failure so the caller can handle gracefully.
"""
from __future__ import annotations

import logging
import os
import re
import tempfile
from pathlib import Path
from typing import Optional

import yt_dlp  # type: ignore

logger = logging.getLogger(__name__)


class DownloadError(Exception):
    """Raised when audio download fails.

    Args:
        None

    Returns:
        None

    Raises:
        Nothing — this is the exception itself, not a function.
    """


def _sanitize_filename(name: str) -> str:
    """Remove characters that are invalid in filenames.

    Args:
        name: Raw string to sanitize, typically a video title
            or filename prefix.

    Returns:
        Sanitized string with invalid characters replaced by
        underscores, stripped of leading/trailing dots and
        whitespace, truncated to 80 characters.

    Raises:
        Nothing — always returns a safe string.
    """
    sanitized = re.sub(r"[^\w\-_.]", "_", name)[:80]
    return sanitized.strip(".").strip()


def download_audio(
    video_url: str,
    out_dir: Optional[str] = None,
    filename_prefix: str = "zen_video",
) -> str:
    """Download audio-only stream from a YouTube URL and save as mp3.

    Args:
        video_url: Full YouTube video URL to download audio from.
        out_dir: Directory to save the output file. Defaults to a
            system temp directory if not provided.
        filename_prefix: Prefix string for the output filename.
            Defaults to 'zen_video'.

    Returns:
        Absolute path string to the downloaded audio file (.mp3).

    Raises:
        DownloadError: If the download fails, or if the output audio
            file cannot be found after download.
    """
    safe_prefix = _sanitize_filename(filename_prefix)
    out_directory = Path(out_dir or tempfile.mkdtemp(prefix="zen_video_"))
    out_directory.mkdir(parents=True, exist_ok=True)

    output_template = str(out_directory / f"{safe_prefix}_%(id)s.%(ext)s")

    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": output_template,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "128",
            }
        ],
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "extractor_args": {
            "youtube": {
                "player_client": ["android", "ios"],
            }
        },
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(video_url, download=True)
            video_id = info.get("id", "unknown")
            audio_path = str(out_directory / f"{safe_prefix}_{video_id}.mp3")

            if not os.path.exists(audio_path):
                # yt-dlp may use a slightly different extension; find the file
                candidates = list(out_directory.glob(f"{safe_prefix}_{video_id}.*"))
                if not candidates:
                    raise DownloadError(
                        f"Audio file not found after download for video_id={video_id}"
                    )
                audio_path = str(candidates[0])

            logger.info("Audio downloaded: %s", audio_path)
            return audio_path

    except DownloadError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise DownloadError(f"yt-dlp failed: {exc}") from exc


def cleanup_audio(path: str) -> None:
    """Delete a downloaded audio file after transcription.

    Args:
        path: Absolute path string to the audio file to delete.

    Returns:
        None

    Raises:
        Nothing — OSError is caught and logged as a warning.
    """
    try:
        if path and os.path.exists(path):
            os.remove(path)
            logger.debug("Cleaned up audio file: %s", path)
    except OSError as exc:
        logger.warning("Could not remove audio file %s: %s", path, exc)