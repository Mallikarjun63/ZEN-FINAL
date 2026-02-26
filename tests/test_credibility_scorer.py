import pytest
from unittest.mock import patch
from datetime import datetime
from intelligence.credibility_scorer import score_credibility, annotate_credibility, _recency_bonus, _clickbait_penalty

def test_recency_bonus():
    current_year = str(datetime.now().year)
    result_recent = {"title": f"Passport rules in {current_year}"}
    assert _recency_bonus(result_recent) == 0.05
    
    result_old = {"title": "Passport rules in 2010"}
    assert _recency_bonus(result_old) == 0.0

def test_clickbait_penalty_excessive_punct():
    result = {"title": "OMG!!! You won't believe this!!!"}
    # Penalty is applied per regex match rules in module
    # '!!!' triggers _EXCESSIVE_PUNCT_RE
    assert _clickbait_penalty(result) == -0.08

def test_clickbait_penalty_caps():
    result = {"title": "THIS IS A VERY IMPORTANT UPDATE"}
    # 4 or more uppercase words triggers caps penalty: THIS, VERY, IMPORTANT, UPDATE
    assert _clickbait_penalty(result) == -0.10

def test_clickbait_penalty_both():
    result = {"title": "SUPER IMPORTANT UPDATE!!! READ NOW!!"}
    # Triggers both punct and caps penalty
    assert _clickbait_penalty(result) == -0.18

def test_clickbait_penalty_none():
    result = {"title": "How to apply for a passport"}
    assert _clickbait_penalty(result) == 0.0

def test_score_credibility_perfect():
    # Max authority (1.0), Max relevance (0.5 which normalizes to 1.0), recent year bonus (+0.05)
    current_year = str(datetime.now().year)
    result = {
        "weight": 1.0, 
        "_score": 0.5, 
        "title": f"Official Guide {current_year}"
    }
    # (1.0 * 0.55) + (1.0 * 0.35) + 0.05 = 0.55 + 0.35 + 0.05 = 0.95
    assert score_credibility(result) == 0.95

def test_score_credibility_low():
    # Low authority, low relevance, clickbait
    result = {
        "weight": 0.1, 
        "_score": 0.05, 
        "title": "MUST READ NOW!!!! SHOCKING"
    }
    # authority: 0.1 * 0.55 = 0.055
    # relevance: 0.05 * 2.0 = 0.1 * 0.35 = 0.035
    # penalty: -0.18
    # 0.055 + 0.035 - 0.18 = -0.09 -> clamped to 0.0
    assert score_credibility(result) == 0.0

def test_annotate_credibility():
    results = [
        {"id": 1, "weight": 0.1, "_score": 0.1, "title": "BAD!!!"},
        {"id": 2, "weight": 1.0, "_score": 0.9, "title": "Good"},
        {"id": 3, "weight": 0.5, "_score": 0.5, "title": "Medium"}
    ]
    annotated = annotate_credibility(results)
    
    assert len(annotated) == 3
    # Check if sorted correctly (highest credibility first)
    assert annotated[0]["id"] == 2
    assert annotated[1]["id"] == 3
    assert annotated[2]["id"] == 1
    
    # Check if new key was added
    assert "credibility_score" in annotated[0]
    
    # Assert original was not mutated regarding sort order or new keys (shallow copy was used)
    assert "credibility_score" not in results[0]
