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

def generate_video_narrative(
    transcript_text: str,
    top_comments: List[Dict[str, Any]]
) -> Optional[str]:
    """
    Sends the transcript and top comments to Gemini to generate
    a highly readable 3-part narrative synthesis.
    """
    if not config.GEMINI_API_KEY:
        logger.warning("GEMINI_API_KEY is not set. Skipping AI Narrative generation.")
        return None

    try:
        from google import genai
        client = genai.Client(api_key=config.GEMINI_API_KEY)
    except ImportError:
        logger.error("google-genai SDK is not installed. Run: pip3 install google-genai")
        return None
    except Exception as e:
        logger.error("Failed to initialize Gemini Client: %s", e)
        return None

    # Format comments for the prompt
    comments_str = "\n".join([f"- {c['author']}: {c['comment']}" for c in top_comments])
    if not comments_str:
        comments_str = "No relevant comments found."

    prompt = f"""
    You are an expert civic researcher analyzing a YouTube video.
    Below is the raw audio transcript of the video, followed by the top relevant public comments.

    <transcript>
    {transcript_text[:25000]}
    </transcript>

    <top_comments>
    {comments_str}
    </top_comments>

    Your task is to write a highly cohesive, beautifully formatted, and EXTREMELY CRISP summary.
    The user wants this summary to be punchy, densely informative, and zero-fluff. 
    Do NOT use bullet points (our UI expects paragraphs). Write 3 very short, dense paragraphs.

    STRUCTURE:
    Paragraph 1: 🎙️ Core Facts. What the video explains. Max 2-3 crisp sentences.
    Paragraph 2: ⚠️ Warnings & Nuances. Any gotchas or conditions mentioned. Max 1-2 crisp sentences.
    Paragraph 3: 💬 Public Sentiment. What the community thinks. Max 1-2 crisp sentences.

    Formatting rules:
    - Use Markdown **bolding** for key terms, but no other markdown styling.
    - Be extremely brief. Every word must count. Get straight to the point.
    - Do not use phrases like "The transcript says..."
    """

    try:
        logger.info("Calling Gemini 2.5 Flash to generate video narrative...")
        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=prompt,
        )
        if response and response.text:
            logger.info("Successfully generated AI Narrative (%d chars).", len(response.text))
            return response.text.strip()
        else:
            logger.warning("Gemini returned an empty response.")
            return None
    except Exception as e:
        logger.error("Gemini API call failed: %s", e)
        return None
