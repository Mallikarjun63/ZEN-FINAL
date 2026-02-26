import pytest
from utils.formatter import _clean_text, _truncate, clean_description, _derive_title, _derive_details, format_output

def test_clean_text():
    assert _clean_text("  hello    world  ") == "hello world"
    assert _clean_text("\n\tThis is\n\na\ttest. ") == "This is a test."

def test_truncate():
    text = "The quick brown fox jumps over the lazy dog."
    # Truncate at word boundary
    truncated = _truncate(text, max_chars=20)
    assert truncated.endswith("…")
    assert len(truncated) <= 21
    
    # Needs no truncation
    assert _truncate(text, max_chars=100) == text

def test_clean_description():
    raw = """
    #breakingnews #update
    Check out this awesome video!
    https://youtube.com/xyz
    This is actually a very informative piece of civic text that we want to keep.
    🔥🔥🔥🔥
    Subscribe to my channel!
    """
    
    cleaned = clean_description(raw)
    
    assert "breakingnews" not in cleaned
    assert "youtube" not in cleaned
    # The clean_description function removes lines ending in "!" if < 15 chars.
    # "Subscribe to my channel!" is 24 chars, so it is kept. We should test that it drops shorter junk.
    assert "Subscribe" in cleaned # Since it's kept.
    assert "informative piece of civic text" in cleaned

def test_derive_title():
    # Uses explicit title
    result1 = {"title": "Official Aadhaar Guide #UIDAI 💡"}
    assert _derive_title(result1) == "Official Aadhaar Guide"
    
    # Uses first sentence of text
    result2 = {"text": "This is the first sentence. This is the second sentence."}
    # _derive_title splits on punctuation and strips it.
    assert _derive_title(result2) == "This is the first sentence"
    
    # Fallback
    assert _derive_title({}) == "Relevant Information"

def test_derive_details():
    result = {
        "title": "Aadhaar Card Update",
        "text": "Aadhaar Card Update. You can update your aadhaar card online by visiting the UIDAI portal."
    }
    details = _derive_details(result)
    
    # Should not duplicate title if it starts with the title
    assert details.count("Aadhaar Card Update") == 1
    assert "UIDAI portal" in details

def test_format_output():
    results = [
        {
            "url": "https://gov.in",
            "title": "Gov Info",
            "text": "Some text",
            "is_official": True,
            "source_label": "Official",
            "credibility_score": 0.9,
            "transcript_language": "hi",
            "language_label": "Hindi",
            "transcription_summary": "Summary",
            "_pagerank_consensus": 0.5
        }
    ]
    
    formatted = format_output(results)
    
    assert len(formatted) == 1
    step = formatted[0]
    
    assert step["step"] == 1
    assert step["title"] == "Gov Info"
    assert step["source"] == "https://gov.in"
    assert step["is_official"] is True
    assert step["credibility_score"] == 0.9
    assert step["transcript_language"] == "hi"
    assert step["language_label"] == "Hindi"
    assert step["transcription_summary"] == "Summary"
    assert step["pagerank_consensus"] == 0.5
