import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock

# Import the FastAPI app instance
from app import app

client = TestClient(app)

def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "Zen Citizen Civic Intelligence Engine"}

@patch("app.get_cached")
@patch("app.set_cache")
@patch("app.extract_keywords")
@patch("app.classify_domain")
@patch("app.decide_platforms")
@patch("app._fetch_platform")
def test_query_endpoint(mock_fetch, mock_decide, mock_classify, mock_keywords, mock_set_cache, mock_get_cached):
    # Mock cache empty
    mock_get_cached.return_value = None
    
    # Mock keywords and domain
    mock_keywords.return_value = ["passport", "apply"]
    
    domain_mock = MagicMock()
    domain_mock.domain = "civic"
    domain_mock.confidence = 0.95
    mock_classify.return_value = domain_mock
    
    # Mock platforms
    mock_decide.return_value = ["reddit"]
    
    # Mock _fetch_platform which returns an awaitable tuple
    async def fetch_mock(platform, keywords):
        # Return dummy results resembling what platform services give.
        # Include words from the query so it passes the minimum TF-IDF ranking threshold (>0)
        return ("reddit", [{"title": "Passport 101", "text": "Dummy result about how to apply for a passport.", "url": "https://passport.gov.in"}])
        
    mock_fetch.side_effect = fetch_mock

    # Need to skip async tasks like set_cache inside request flow to avoid TestClient loop issues
    # No patching set_cache behavior needed since we just mock it out.
    
    payload = {"question": "How to apply for a passport?"}
    response = client.post("/query", json=payload)
    
    assert response.status_code == 200
    data = response.json()
    
    assert data["domain"] == "civic"
    assert "reddit" in data["platforms_queried"]
    assert "steps" in data
    assert "information_steps" in data
    assert "problem_steps" in data
    # Source type 'official' should result in Gov.in URL becoming Official and keeping result
    assert len(data["steps"]) >= 1
    assert data["steps"][0]["is_official"] is True

def test_query_endpoint_missing_keywords():
    with patch("app.extract_keywords", return_value=[]):
        payload = {"question": "How?"}
        response = client.post("/query", json=payload)
        assert response.status_code == 422
        assert "Could not extract meaningful keywords" in response.text
