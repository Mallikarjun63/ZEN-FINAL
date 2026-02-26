import pytest
from intelligence.ranking import rank_comments, RankedComment
from services.comment_service import Comment

def test_rank_comments_empty():
    assert rank_comments("Transcript text", []) == []

def test_rank_comments_short_transcript():
    # Transcript under 20 chars should fallback to sorting by likes
    comments = [
        Comment(comment_id="1", text="C1", author="A1", like_count=10, published_at="2026-01-01T00:00:00Z"),
        Comment(comment_id="2", text="C2", author="A2", like_count=50, published_at="2026-01-01T00:00:00Z"),
        Comment(comment_id="3", text="C3", author="A3", like_count=5, published_at="2026-01-01T00:00:00Z")
    ]
    
    ranked = rank_comments("Too short", comments, top_n=2)
    
    assert len(ranked) == 2
    assert ranked[0].author == "A2" # Most likes
    assert ranked[1].author == "A1" # 2nd most likes
    assert ranked[0].relevance_score == 0.0

def test_rank_comments_relevance():
    transcript = "The process to apply for a passport involves registering online on the passport seva portal, paying the fee, and visiting the passport seva kendra for biometric verification."
    
    comments = [
        Comment(comment_id="1", text="I applied on the passport seva portal and got my appointment very fast!", author="User1", like_count=0, published_at="2026-01-01T00:00:00Z"), # Highly relevant
        Comment(comment_id="2", text="Does anyone like pizza?", author="User2", like_count=100, published_at="2026-01-01T00:00:00Z"), # Not relevant (should be dropped)
        Comment(comment_id="3", text="Biometric verification at the kendra was smooth.", author="User3", like_count=5, published_at="2026-01-01T00:00:00Z") # Also relevant
    ]
    
    # Make min_score quite low to test the basic TF-IDF ordering
    ranked = rank_comments(transcript, comments, top_n=5, min_score=0.01)
    
    # Should drop the pizza comment
    assert len(ranked) == 2
    authors = [r.author for r in ranked]
    assert "User1" in authors
    assert "User3" in authors
    assert "User2" not in authors
    
    # Correct type
    assert isinstance(ranked[0], RankedComment)

def test_rank_comments_fallback(monkeypatch):
    transcript = "A reasonably long transcript to pass the length check and trigger tfidf."
    comments = [Comment(comment_id="1", text="Some comment", author="A", like_count=0, published_at="2026-01-01T00:00:00Z")]
    
    def mock_fit_transform(*args, **kwargs):
        raise ValueError("Simulated Exception")
        
    import sklearn.feature_extraction.text as tfidf
    monkeypatch.setattr(tfidf.TfidfVectorizer, "fit_transform", mock_fit_transform)
    
    ranked = rank_comments(transcript, comments)
    assert ranked == []
