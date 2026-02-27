"""
intelligence/summarizer.py
───────────────────────────
Extractive text summarization — no external LLM or API required.

Given a transcript string, this module:
1. Splits into sentences
2. Scores each sentence by TF-IDF importance within the transcript
3. Returns top sentences as a summary + key_points list
4. Classifies the topic domain using the existing domain_classifier

This approach runs 100% locally and is fast.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import List, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from intelligence.domain_classifier import classify_domain

logger = logging.getLogger(__name__)

_MIN_SENTENCE_WORDS = 6      # sentences shorter than this are skipped
_SUMMARY_SENTENCES = 5       # sentences merged into the summary paragraph (heavier)
_KEY_POINT_SENTENCES = 6     # sentences returned as individual bullet points
_SUMMARY_SENTENCES_GLOBAL = 8   # heavier global summary paragraph
_KEY_POINT_SENTENCES_GLOBAL = 10 # more key points for crisp details


@dataclass
class SummaryResult:
    video_summary: str
    key_points: List[str] = field(default_factory=list)
    topic_category: str = "general"
    domain_confidence: float = 0.0


def _split_sentences(text: str) -> List[str]:
    """
    Split transcript into sentences.
    Handles abbreviations and decimal numbers gracefully.
    """
    # Replace known abbreviations to avoid false splits
    text = re.sub(r"\b(Mr|Mrs|Dr|Prof|Sr|Jr|vs|etc|i\.e|e\.g)\.", r"\1<DOT>", text)
    # Split on . ! ? followed by whitespace and capital letter
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text)
    # Restore abbreviations
    sentences = [s.replace("<DOT>", ".").strip() for s in sentences]
    # Filter short/empty sentences
    return [
        s for s in sentences
        if s and len(s.split()) >= _MIN_SENTENCE_WORDS
    ]


def _score_sentences(
    sentences: List[str],
    question: str | None = None,
) -> List[Tuple[float, str]]:
    """
    Score each sentence by TF-IDF cosine similarity to the full transcript.
    When a question is provided, blends transcript-similarity (60%) with
    query-relevance (40%) so the summary answers what the user asked.
    Returns list of (score, sentence) sorted descending.
    """
    if not sentences:
        return []

    try:
        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            min_df=1,
            sublinear_tf=True,
        )
        # Full transcript = concatenation of all sentences (the "document")
        full_text = " ".join(sentences)
        all_docs = sentences + [full_text]
        tfidf_matrix = vectorizer.fit_transform(all_docs)

        # Cosine similarity of each sentence to the full transcript vector
        sentence_vecs = tfidf_matrix[:-1]
        full_vec = tfidf_matrix[-1]
        transcript_scores = cosine_similarity(sentence_vecs, full_vec).flatten()

        if question and len(question.strip()) > 3:
            # Score each sentence against the question vector
            q_vec = vectorizer.transform([question])
            query_scores = cosine_similarity(sentence_vecs, q_vec).flatten()
            # Blend: 60% transcript-centrality + 40% query relevance
            blended = 0.6 * transcript_scores + 0.4 * query_scores
        else:
            blended = transcript_scores

        return sorted(
            zip(blended.tolist(), sentences),
            key=lambda x: x[0],
            reverse=True,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Sentence scoring failed: %s", exc)
        return [(0.5, s) for s in sentences]  # fallback: equal scores


def _clean_sentence(s: str) -> str:
    """Basic cleanup: fix whitespace, remove leading/trailing punctuation."""
    s = re.sub(r"\s+", " ", s).strip()
    s = s.lstrip(".,;:-–— \t")
    if s and s[-1] not in ".!?":
        s += "."
    return s


def summarize(transcript: str, keywords: List[str] | None = None, question: str | None = None) -> SummaryResult:
    """
    Produce a summary of the transcript using extractive TF-IDF ranking.

    Parameters
    ----------
    transcript : Full Whisper transcript text.
    keywords   : Optional list of user-supplied keywords for domain lookup.
    question   : Original user question — when provided, blends query-relevance
                 into sentence scoring so the summary directly answers what was asked.

    Returns
    -------
    SummaryResult with video_summary, key_points, topic_category, domain_confidence.
    """
    if not transcript or len(transcript.strip()) < 50:
        return SummaryResult(
            video_summary="The transcript was too short to summarize.",
            key_points=["Could not extract key points."],
            topic_category="general",
            domain_confidence=0.1,
        )

    # ── Domain classification ────────────────────────────────────────────────
    domain = classify_domain(transcript, keywords)

    # ── Sentence extraction & scoring ────────────────────────────────────────
    sentences = _split_sentences(transcript)
    if len(sentences) < 2:
        # Very short transcript — return as-is
        summary = _clean_sentence(transcript[:600])
        return SummaryResult(
            video_summary=summary,
            key_points=[summary],
            topic_category=domain.domain,
            domain_confidence=domain.confidence,
        )

    scored = _score_sentences(sentences, question=question)

    # ── Summary: top N sentences merged in original order ────────────────────
    # We find the top N most important sentences but must print them in the exact
    # chronological order they appeared in the video so that it reads naturally.
    top_scored_sentences = sorted(scored[:_SUMMARY_SENTENCES], key=lambda x: x[0], reverse=True)
    top_strings = {s for _, s in top_scored_sentences}
    
    summary_sentences = [s for s in sentences if s in top_strings]
    if not summary_sentences:
        summary_sentences = [scored[0][1]] if scored else []
        
    video_summary = " ".join(_clean_sentence(s) for s in summary_sentences)

    # ── Key points: top N unique sentences (cleaned) ─────────────────────────
    seen: set = set()
    key_points: List[str] = []
    for _, sent in scored:
        cleaned = _clean_sentence(sent)
        # Deduplicate by first 40 chars
        sig = cleaned[:40]
        if sig not in seen:
            seen.add(sig)
            key_points.append(cleaned)
        if len(key_points) >= _KEY_POINT_SENTENCES:
            break

    logger.info(
        "Summary generated: %d chars | %d key points | domain=%s",
        len(video_summary), len(key_points), domain.domain,
    )

    return SummaryResult(
        video_summary=video_summary,
        key_points=key_points,
        topic_category=domain.domain,
        domain_confidence=round(domain.confidence, 3),
    )


def summarize_global(texts: List[str], keywords: List[str] | None = None, question: str | None = None) -> SummaryResult:
    """
    Produce a large global summary combining text from all sources.
    When question is provided, blends query-relevance into sentence scoring.
    """
    # Create the global corpus
    full_transcript = " ".join([t for t in texts if t and len(t.strip()) > 20])
    
    if len(full_transcript) < 150:
         return SummaryResult(
            video_summary="Not enough detailed information was found to generate a global research summary.",
            key_points=[],
            topic_category="general",
            domain_confidence=0.1,
        )

    # ── Domain classification ────────────────────────────────────────────────
    domain = classify_domain(full_transcript, keywords)

    # ── Sentence extraction & scoring ────────────────────────────────────────
    sentences = _split_sentences(full_transcript)
    if len(sentences) < 3:
        summary = _clean_sentence(full_transcript[:800])
        return SummaryResult(
            video_summary=summary,
            key_points=[summary],
            topic_category=domain.domain,
            domain_confidence=domain.confidence,
        )

    scored = _score_sentences(sentences, question=question)

    # ── Summary: top N sentences merged in original order ────────────────────
    top_scored_sentences = sorted(scored[:_SUMMARY_SENTENCES_GLOBAL], key=lambda x: x[0], reverse=True)
    top_strings = {s for _, s in top_scored_sentences}
    
    summary_sentences = [s for s in sentences if s in top_strings]
    if not summary_sentences:
        summary_sentences = [scored[0][1]] if scored else []
        
    global_summary = " ".join(_clean_sentence(s) for s in summary_sentences)

    # ── Key points: top N unique sentences ─────────────────────────
    seen: set = set()
    key_points: List[str] = []
    for _, sent in scored:
        cleaned = _clean_sentence(sent)
        sig = cleaned[:40]
        if sig not in seen:
            seen.add(sig)
            key_points.append(cleaned)
        if len(key_points) >= _KEY_POINT_SENTENCES_GLOBAL:
            break

    logger.info("Global Summary generated: %d chars | %d bullets", len(global_summary), len(key_points))

    return SummaryResult(
        video_summary=global_summary,
        key_points=key_points,
        topic_category=domain.domain,
        domain_confidence=round(domain.confidence, 3),
    )
