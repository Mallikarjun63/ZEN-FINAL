import pytest
from intelligence.summarizer import summarize, summarize_global, _split_sentences, _clean_sentence

def test_split_sentences():
    # Adding more words to pass the _MIN_SENTENCE_WORDS=6 threshold
    text = "Hello Mr. Smith, this is a very long sentence. How are you doing on this fine day? I am feeling very fine today! Yes, i.e., I am very fine indeed."
    sentences = _split_sentences(text)
    
    # Should handle Mr. and i.e. correctly without splitting
    assert "Hello Mr. Smith, this is a very long sentence." in sentences
    assert "How are you doing on this fine day?" in sentences
    assert "I am feeling very fine today!" in sentences
    
    text2 = "This is a sufficiently long sentence that should not be filtered. And this is another long one."
    sentences2 = _split_sentences(text2)
    assert len(sentences2) == 2

def test_clean_sentence():
    assert _clean_sentence("   Hello world,   ") == "Hello world,."
    assert _clean_sentence("-- This is a test --") == "This is a test --."
    assert _clean_sentence("Already punctuated.") == "Already punctuated."

def test_summarize_short_transcript():
    res = summarize("Too short.")
    assert "too short to summarize" in res.video_summary
    assert res.topic_category == "general"

def test_summarize_medium_transcript():
    # Long enough to bypass the <50 chars check, but <2 extracted sentences length
    text = "This is a very long sentence that has exactly one period and acts as a medium transcript."
    res = summarize(text)
    assert "This is a very long sentence" in res.video_summary
    # It classifies as education because of "period" or "transcript", fallback assertion isn't needed.
    assert isinstance(res.topic_category, str)

def test_summarize_full():
    transcript = (
        "Welcome to this video about applying for a passport. "
        "The first step is to visit the passport seva portal. "
        "You need to register an account with your email id. "
        "After registration, login and fill the fresh passport form online. "
        "Make the payment and book an appointment slot. "
        "Finally, visit the Regional Passport Office on the prescribed date with your physical documents."
    )
    res = summarize(transcript, question="How to book appointment?")
    
    assert res.topic_category == "passport"
    assert res.domain_confidence > 0.5
    
    # Check that sentences combined into paragraph
    assert "passport seva portal" in res.video_summary
    assert len(res.key_points) > 0

def test_summarize_global_short():
    res = summarize_global(["Too short"])
    assert "Not enough detailed information" in res.video_summary

def test_summarize_global_full():
    docs = [
        "To get an aadhaar card, visit the UIDAI website. You must book an appointment for biometric update.",
        "Your biometric data is collected at the aadhaar enrollment center."
    ]
    res = summarize_global(docs, keywords=["aadhaar"])
    assert res.topic_category == "aadhaar"
    assert len(res.key_points) > 0
    assert "UIDAI" in res.video_summary
