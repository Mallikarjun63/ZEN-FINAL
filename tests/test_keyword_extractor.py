import pytest
from utils.keyword_extractor import extract_keywords, _tokenize_fallback

def test_tokenize_fallback():
    # Strip stopwords and punctuation
    text = "How to, apply for an aadhaar card?"
    tokens = _tokenize_fallback(text)
    
    assert "apply" in tokens
    assert "aadhaar" in tokens
    assert "card" in tokens
    
    # Stopwords should be removed
    assert "how" not in tokens
    assert "to" not in tokens
    assert "for" not in tokens
    assert "an" not in tokens

def test_extract_keywords():
    question = "What is the procedure to link pan card with aadhaar?"
    
    keywords = extract_keywords(question, max_keywords=5)
    
    assert len(keywords) > 0
    # Both rake and fallback would find these meaningful words
    assert "pan" in keywords or "aadhaar" in keywords

def test_extract_keywords_empty():
    assert extract_keywords("") == []
    assert extract_keywords("   ") == []

def test_extract_keywords_fallback_trigger(monkeypatch):
    # Simulate RAKE failure
    def mock_extract(*args, **kwargs):
        raise ValueError("Simulated Exception")
        
    import rake_nltk
    monkeypatch.setattr(rake_nltk.Rake, "extract_keywords_from_text", mock_extract)
    
    question = "How to apply for passport?"
    keywords = extract_keywords(question)
    
    assert "apply" in keywords
    assert "passport" in keywords
