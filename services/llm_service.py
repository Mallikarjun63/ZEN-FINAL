"""
services/llm_service.py
───────────────────────
Interacts with generative AI models (Gemini 2.5 Flash) to synthesize
long video transcripts and community comments into cohesive, user-friendly
civic narratives.
"""
import logging
from typing import List, Dict, Any, Optional

import config

logger = logging.getLogger(__name__)


def _get_gemini_client():
    """Initialise and return a Gemini client, or None if unavailable."""
    if not config.GEMINI_API_KEY:
        logger.warning("GEMINI_API_KEY not set — skipping Gemini call.")
        return None
    try:
        from google import genai
        return genai.Client(api_key=config.GEMINI_API_KEY)
    except ImportError:
        logger.error("google-genai SDK not installed. Run: pip install google-genai")
        return None
    except Exception as e:
        logger.error("Failed to initialise Gemini client: %s", e)
        return None


def generate_video_summary(
    text: str,
    question: Optional[str] = None,
    language: Optional[str] = None,
) -> Optional[str]:
    """
    Ask Gemini to produce a crisp, plain-language summary of a YouTube
    video so the user understands what is in it without watching.

    Parameters
    ----------
    text     : Full transcript or description of the video.
    question : The original user question (used to focus the summary).
    language : Detected language of the video (e.g. 'hi', 'en', 'ta').

    Returns
    -------
    A short, human-readable summary string, or None on failure.
    """
    client = _get_gemini_client()
    if not client or not text or len(text.strip()) < 30:
        return None

    lang_note = (
        f"Note: the video is in **{language}** language."
        if language and language not in ("unknown", "en", "")
        else ""
    )
    q_context = (
        f"\nThe user's question is: **{question}**\n"
        "Focus your summary on what the video says that is relevant to this question."
        if question else ""
    )

    prompt = (
        "You are an expert civic explainer for a public information platform. Your job is to make complex government information extremely easy to understand.\n\n"
        f"{lang_note}\n\n"
        "Here is the raw video content (transcript or description):\n"
        "<content>\n"
        f"{text[:20000]}\n"
        "</content>\n"
        f"{q_context}\n\n"
        "Write a highly clear, concise, and beginner-friendly summary (3-4 sentences maximum). "
        "Explain exactly what facts this video provides and what the viewer will learn, as if explaining it to a friend. "
        "Do NOT use academic or robotic language. Do NOT say 'The speaker says...' or 'This video'. "
        "Get straight to the point with actionable, plain-English advice. Do NOT use bullet points; write flowing prose."
    )

    try:
        logger.info("Calling Gemini to summarize video content (%d chars)...", len(text))
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )
        if response and response.text:
            summary = response.text.strip()
            logger.info("Gemini video summary generated: %d chars.", len(summary))
            return summary
        logger.warning("Gemini returned empty response for video summary.")
        return None
    except Exception as e:
        logger.error("Gemini generate_video_summary failed: %s", e)
        return None


def generate_video_narrative(
    transcript_text: str,
    top_comments: List[Dict[str, Any]],
) -> Optional[str]:
    """
    Sends the transcript and top comments to Gemini to generate
    a highly readable 3-part narrative synthesis.
    """
    client = _get_gemini_client()
    if not client:
        return None

    comments_str = "\n".join(
        [f"- {c['author']}: {c['comment']}" for c in top_comments]
    )
    if not comments_str:
        comments_str = "No relevant comments found."

    prompt = (
        "You are an expert civic researcher analyzing a YouTube video.\n"
        "Below is the raw audio transcript of the video, followed by the top relevant public comments.\n\n"
        f"<transcript>\n{transcript_text[:25000]}\n</transcript>\n\n"
        f"<top_comments>\n{comments_str}\n</top_comments>\n\n"
        "Your task is to write a highly cohesive, beautifully formatted, and EXTREMELY CRISP summary.\n"
        "The user wants this summary to be punchy, densely informative, and zero-fluff.\n"
        "Do NOT use bullet points (our UI expects paragraphs). Write 3 very short, dense paragraphs.\n\n"
        "STRUCTURE:\n"
        "Paragraph 1: Core Facts. What the video explains. Max 2-3 crisp sentences.\n"
        "Paragraph 2: Warnings & Nuances. Any gotchas or conditions mentioned. Max 1-2 crisp sentences.\n"
        "Paragraph 3: Public Sentiment. What the community thinks. Max 1-2 crisp sentences.\n\n"
        "Formatting rules:\n"
        "- Use Markdown **bolding** for key terms, but no other markdown styling.\n"
        "- Be extremely brief. Every word must count. Get straight to the point.\n"
        "- Do not use phrases like 'The transcript says...'\n"
    )

    try:
        logger.info("Calling Gemini 2.5 Flash to generate video narrative...")
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )
        if response and response.text:
            logger.info("Successfully generated AI Narrative (%d chars).", len(response.text))
            return response.text.strip()
        logger.warning("Gemini returned an empty response.")
        return None
    except Exception as e:
        logger.error("Gemini API call failed: %s", e)
        return None
