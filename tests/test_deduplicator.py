import pytest
from intelligence.deduplicator import deduplicate

def test_deduplicate_empty():
    assert deduplicate([]) == []

def test_deduplicate_single():
    res = [{"text": "Hello world", "credibility_score": 0.9}]
    assert deduplicate(res) == res

def test_deduplicate_exact_match():
    # Two identical texts, the one with the higher credibility score should be kept
    results = [
        {"id": 1, "text": "This is exactly the same civic information text.", "credibility_score": 0.5},
        {"id": 2, "text": "This is exactly the same civic information text.", "credibility_score": 0.9},
    ]
    
    deduped = deduplicate(results, threshold=0.85)
    
    assert len(deduped) == 1
    assert deduped[0]["id"] == 2  # Kept the higher score
    
def test_deduplicate_exact_match_tie():
    # Tie in credibility score -> keeps the earlier index (id 1)
    results = [
        {"id": 1, "text": "This is exactly the same civic information text.", "credibility_score": 0.9},
        {"id": 2, "text": "This is exactly the same civic information text.", "credibility_score": 0.9},
    ]
    
    deduped = deduplicate(results, threshold=0.85)
    
    assert len(deduped) == 1
    assert deduped[0]["id"] == 1

def test_deduplicate_near_match():
    # Very similar texts (should be >0.85 cosine sim)
    results = [
        {"id": 1, "text": "To apply for a passport you need to visit the passport seva kendra.", "credibility_score": 0.8},
        {"id": 2, "text": "To apply for a passport you must visit the passport seva kendra.", "credibility_score": 0.4},
        {"id": 3, "text": "The moon orbits the earth every 27 days.", "credibility_score": 0.2}
    ]
    
    deduped = deduplicate(results, threshold=0.85)
    
    # Needs to keep the distinct text (id 3) and the best version of the duplicate (id 1)
    assert len(deduped) == 2
    ids = [r["id"] for r in deduped]
    assert 1 in ids
    assert 3 in ids
    assert 2 not in ids

def test_deduplicate_fallback(monkeypatch):
    # Test error handling block (e.g. TF-IDF fails)
    def mock_fit_transform(*args, **kwargs):
        raise ValueError("Simulated error")
    
    import sklearn.feature_extraction.text as tfidf
    monkeypatch.setattr(tfidf.TfidfVectorizer, "fit_transform", mock_fit_transform)
    
    results = [
        {"id": 1, "text": "A"},
        {"id": 2, "text": "A"}
    ]
    deduped = deduplicate(results)
    
    # Should safely return all original results without crashing
    assert len(deduped) == 2
