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

logger = logging.getLogger(__name__)


class DownloadError(Exception):
    """Raised when audio download fails."""


def _sanitize_filename(name: str) -> str:
    """Remove characters that are invalid in filenames."""
    return re.sub(r"[^\w\-_.]", "_", name)[:80]


def download_audio(
    video_url: str,
    out_dir: Optional[str] = None,
    filename_prefix: str = "zen_video",
) -> str:
    """
    Download audio-only stream from a YouTube URL.

    Parameters
    ----------
    video_url      : Full YouTube video URL.
    out_dir        : Directory to save the file. Defaults to system tmp.
    filename_prefix: Filename prefix for the output file.

    Returns
    -------
    Absolute path to the downloaded audio file (.mp3).

    Raises
    ------
    DownloadError : On any download or conversion failure.
    """
    try:
        import yt_dlp  # type: ignore
    except ImportError:
        raise DownloadError(
            "yt-dlp is not installed. Run: pip3 install yt-dlp"
        )

    out_directory = Path(out_dir or tempfile.mkdtemp(prefix="zen_video_"))
    out_directory.mkdir(parents=True, exist_ok=True)

    output_template = str(out_directory / f"{filename_prefix}_%(id)s.%(ext)s")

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
            audio_path = str(out_directory / f"{filename_prefix}_{video_id}.mp3")

            if not os.path.exists(audio_path):
                # yt-dlp may use a slightly different extension; find the file
                candidates = list(out_directory.glob(f"{filename_prefix}_{video_id}.*"))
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
    """Delete the audio file after transcription (optional cleanup)."""
    try:
        if path and os.path.exists(path):
            os.remove(path)
            logger.debug("Cleaned up audio file: %s", path)
    except OSError as exc:
        logger.warning("Could not remove audio file %s: %s", path, exc)
