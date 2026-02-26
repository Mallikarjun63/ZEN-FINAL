import pytest
from intelligence.domain_classifier import classify_domain, DomainResult

def test_classify_domain_passport():
    question = "How to apply for a new passport in tatkal?"
    result = classify_domain(question)
    assert result.domain == "passport"
    assert "passport" in result.keywords_matched
    assert "tatkal" in result.keywords_matched
    assert result.confidence > 0.3

def test_classify_domain_education():
    question = "I lost my 10th marksheet from CBSE board. What should I do?"
    result = classify_domain(question)
    assert result.domain == "education"
    assert "10th" in result.keywords_matched
    assert "marksheet" in result.keywords_matched
    assert "cbse" in result.keywords_matched
    assert "board" in result.keywords_matched

def test_classify_domain_tax():
    question = "What is the process to file ITR and get my income tax refund?"
    result = classify_domain(question)
    assert result.domain == "tax"
    assert "itr" in result.keywords_matched
    assert "income tax" in result.keywords_matched
    assert "refund" in result.keywords_matched
    
def test_classify_domain_aadhaar():
    question = "How can I update the mobile number linked to my aadhar card?"
    result = classify_domain(question)
    assert result.domain == "aadhaar"
    assert "aadhar" in result.keywords_matched
    assert "mobile number" in result.keywords_matched

def test_classify_domain_health():
    question = "Where to download ayushman card and abha health id?"
    result = classify_domain(question)
    assert result.domain == "health"
    assert "ayushman" in result.keywords_matched
    assert "abha" in result.keywords_matched

def test_classify_domain_vehicle():
    question = "I need to renew my driving licence and pay rto challan."
    result = classify_domain(question)
    assert result.domain == "vehicle"
    assert "driving licence" in result.keywords_matched
    assert "rto" in result.keywords_matched
    assert "challan" in result.keywords_matched

def test_classify_domain_land():
    question = "How to check land record and patta online?"
    result = classify_domain(question)
    assert result.domain == "land"
    assert "land" in result.keywords_matched
    assert "patta" in result.keywords_matched
    assert "land record" in result.keywords_matched
    
def test_classify_domain_general_fallback():
    # A query with no keywords matching any specific civic domain
    question = "What is the capital of India and how big is the moon?"
    result = classify_domain(question)
    assert result.domain == "general"
    assert result.keywords_matched == []
    assert result.confidence == 0.3

def test_classify_domain_with_pre_extracted_keywords():
    # Given keywords are also considered
    question = "I need to fix my doc"
    # Even if question doesn't have the exact word, keywords might
    keywords = ["passport", "tatkal"]
    result = classify_domain(question, keywords=keywords)
    assert result.domain == "passport"
    assert "passport" in result.keywords_matched

def test_classify_domain_mixed_signals():
    # If it contains signals from multiple domains, the one with the highest count wins
    # Passport (passport, visa) vs Tax (pan)
    question = "I need to apply for a visa and passport, but my pan card has an issue."
    result = classify_domain(question)
    # 2 signals for passport ("visa", "passport"), 2 for tax ("pan", "pan card").
    # The max logic picks the first one in iteration order or based on max logic if tied
    # But let's add one more passport keyword to be sure
    question2 = "I need to apply for a visa and passport, but my pan card has an issue. Need tatkal."
    result2 = classify_domain(question2)
    assert result2.domain == "passport"
    assert len(result2.keywords_matched) >= 3 # visa, passport, tatkal

def test_classify_domain_case_insensitive():
    question = "UPDATING AADHAAR CARD"
    result = classify_domain(question)
    assert result.domain == "aadhaar"
    assert "aadhaar" in result.keywords_matched
    
def test_confidence_calculation_bounds():
    # Ensure confidence doesn't exceed 1.0 even with many keywords
    question = "passport visa tatkal pcc emigration foreign ecr mea"
    result = classify_domain(question)
    assert result.domain == "passport"
    assert result.confidence <= 1.0
