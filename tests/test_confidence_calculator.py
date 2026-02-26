import pytest
from intelligence.confidence_calculator import calculate_confidence, ConfidenceResult

def test_calculate_confidence_empty():
    result = calculate_confidence([], domain_confidence=0.8)
    assert result.score == 0
    assert result.label == "Low"
    assert "No results found" in result.reason

def test_calculate_confidence_high():
    results = [
        {"is_official": True, "credibility_score": 0.9},
        {"is_official": True, "credibility_score": 0.8},
        {"is_official": False, "credibility_score": 0.7}
    ]
    # top_n = 5 by default, len is 3.
    # official_ratio = 2/3 = 0.666
    # avg_cred = (0.9 + 0.8 + 0.7) / 3 = 0.8
    # domain_conf = 0.9
    # raw = (0.666 * 0.45) + (0.8 * 0.35) + (0.9 * 0.20) = 0.3 + 0.28 + 0.18 = 0.76 * 100 = 76
    conf = calculate_confidence(results, domain_confidence=0.9)
    assert conf.score == 76
    assert conf.label == "High"
    assert "2 of 3" in conf.reason

def test_calculate_confidence_medium():
    results = [
        {"is_official": True, "credibility_score": 0.5},
        {"is_official": False, "credibility_score": 0.4},
        {"is_official": False, "credibility_score": 0.3}
    ]
    # official_ratio = 1/3 = 0.333
    # avg_cred = 0.4
    # domain_conf = 0.5
    # raw = (0.333 * 0.45) + (0.4 * 0.35) + (0.5 * 0.20) = 0.15 + 0.14 + 0.1 = 0.39 * 100 = 39 
    # Let's adjust slightly to ensure it hits Medium (>40)
    conf = calculate_confidence(results, domain_confidence=0.8) # raw ~ 15+14+16 = 45
    assert conf.score >= 40 and conf.score < 70
    assert conf.label == "Medium"
    assert "Partial official coverage" in conf.reason

def test_calculate_confidence_low():
    results = [
        {"is_official": False, "credibility_score": 0.2},
        {"is_official": False, "credibility_score": 0.1}
    ]
    # official_ratio = 0
    # avg_cred = 0.15
    # domain_conf = 0.2
    conf = calculate_confidence(results, domain_confidence=0.2)
    assert conf.score < 40
    assert conf.label == "Low"
    assert "primarily from community sources" in conf.reason

def test_calculate_confidence_truncation():
    # Ensure it only uses top_n (default 5)
    results = [
        {"is_official": True, "credibility_score": 1.0},
        {"is_official": True, "credibility_score": 1.0},
        {"is_official": True, "credibility_score": 1.0},
        {"is_official": True, "credibility_score": 1.0},
        {"is_official": True, "credibility_score": 1.0},
        # These low scores should be ignored if top_n=5
        {"is_official": False, "credibility_score": 0.0},
        {"is_official": False, "credibility_score": 0.0},
    ]
    conf = calculate_confidence(results, domain_confidence=1.0)
    # 1.0 * 0.45 + 1.0 * 0.35 + 1.0 * 0.20 = 1.0 -> 100
    assert conf.score == 100
    assert conf.label == "High"
