import pytest
from unittest.mock import patch, MagicMock, AsyncMock
from services.youtube_service import fetch_youtube_results
import httpx

@pytest.mark.asyncio
@patch("services.youtube_service.classify_content_detailed", return_value={"content_type": "information"})
@patch("services.youtube_service.httpx.AsyncClient")
async def test_fetch_youtube_results_success(mock_client_class, mock_classify):
    mock_client = AsyncMock()
    mock_client.__aenter__.return_value = mock_client
    mock_client_class.return_value = mock_client
    
    # ── MOCK OFFICIAL CHANNEL SEARCH ──
    # Return 1 official video
    mock_off_resp = MagicMock()
    mock_off_resp.raise_for_status = MagicMock()
    mock_off_resp.json.return_value = {
        "items": [
            {"id": {"videoId": "vid_official"}, "snippet": {"title": "Official Vid", "description": "Desc 1"}}
        ]
    }
    
    # ── MOCK BROAD SEARCH ──
    # Return 1 community video
    mock_broad_resp = MagicMock()
    mock_broad_resp.raise_for_status = MagicMock()
    mock_broad_resp.json.return_value = {
        "items": [
            {"id": {"videoId": "vid_community"}, "snippet": {"title": "Community Search", "description": ""}}
        ]
    }
    
    # ── MOCK VIDEO DETAILS ENRICHMENT ──
    mock_details_resp = MagicMock()
    mock_details_resp.raise_for_status = MagicMock()
    mock_details_resp.json.return_value = {
        "items": [
            {"id": "vid_community", "snippet": {"title": "Community Vid", "description": "Desc 2"}}
        ]
    }
    
    # Client get side effect (Search 4 official channels + 1 broad search + 1 details search)
    def side_effect_get(url, **kwargs):
        params = kwargs.get("params", {})
        if "channelId" in params:
            return mock_off_resp
        if "/search" in str(url):
            return mock_broad_resp
        if "/videos" in str(url):
            return mock_details_resp
        return mock_broad_resp
            
    mock_client.get.side_effect = side_effect_get
    
    results = await fetch_youtube_results(["passport"])
    
    assert len(results) > 0 # We mocked multiple official calls returning the same video
    
    # Let's check the distinct deduplicated videos output
    urls = [r["url"] for r in results]
    assert "https://www.youtube.com/watch?v=vid_official" in urls
    assert "https://www.youtube.com/watch?v=vid_community" in urls
    
    # Check typing annotation
    off_vids = [r for r in results if r["source_type"] == "official"]
    assert len(off_vids) == 1
    assert off_vids[0]["title"] == "Official Vid"
    
    # Verify content_type field is present
    for r in results:
        assert "content_type" in r
    
@pytest.mark.asyncio
async def test_fetch_youtube_empty_keywords():
    assert await fetch_youtube_results([]) == []

@pytest.mark.asyncio
@patch("services.youtube_service.httpx.AsyncClient")
async def test_fetch_youtube_http_exception(mock_client_class):
    mock_client = MagicMock()
    mock_client.__aenter__.return_value = mock_client
    
    # Simulate an HTTP error for all endpoints
    response = httpx.Response(status_code=403, request=httpx.Request("GET", "url"), text="Forbidden")
    mock_client.get.side_effect = httpx.HTTPStatusError("Auth Error", request=response.request, response=response)
    
    # Process should catch exception without crashing
    results = await fetch_youtube_results(["passport"])
    assert results == []
