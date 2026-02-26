import pytest
import numpy as np
from intelligence.pagerank import compute_pagerank_scores

def test_compute_pagerank_empty():
    assert compute_pagerank_scores([]) == []

def test_compute_pagerank_small():
    # 1 or 2 documents should just return uniform distribution
    docs1 = ["Just one document here."]
    assert compute_pagerank_scores(docs1) == [1.0]
    
    docs2 = ["Document 1", "Document 2"]
    assert compute_pagerank_scores(docs2) == [0.5, 0.5]

def test_compute_pagerank_consensus():
    # Create 4 documents. Docs 0, 1, 2 are highly similar. Doc 3 is an outlier.
    # The consensus (0, 1, 2) should get higher scores than the outlier (3).
    docs = [
        "To apply for a passport, you must visit the passport seva kendra.",
        "Visiting the passport seva kendra is mandatory to apply for a passport.",
        "You have to apply for a passport by going to the passport seva kendra.",
        "The moon is made of green cheese and orbits the earth."
    ]
    
    scores = compute_pagerank_scores(docs)
    
    assert len(scores) == 4
    # The sum of PageRank scores should be close to 1.0
    assert pytest.approx(sum(scores), 0.01) == 1.0
    
    # Consensus docs should score higher than the outlier
    assert scores[0] > scores[3]
    assert scores[1] > scores[3]
    assert scores[2] > scores[3]

def test_compute_pagerank_identical():
    # Identical documents should get identical scores
    docs = [
        "A perfectly identical string.",
        "A perfectly identical string.",
        "A perfectly identical string."
    ]
    scores = compute_pagerank_scores(docs)
    
    assert len(scores) == 3
    assert pytest.approx(scores[0], 0.01) == 0.333
    assert pytest.approx(scores[1], 0.01) == 0.333
    assert pytest.approx(scores[2], 0.01) == 0.333

def test_compute_pagerank_failure_fallback(monkeypatch):
    # If networkx fails, it should fallback to uniform
    def mock_pagerank(*args, **kwargs):
        raise Exception("Graph error")
    
    import networkx as nx
    monkeypatch.setattr(nx, "pagerank", mock_pagerank)
    
    docs = ["Doc A", "Doc B", "Doc C"]
    scores = compute_pagerank_scores(docs)
    
    assert len(scores) == 3
    assert scores == [1.0/3, 1.0/3, 1.0/3]
