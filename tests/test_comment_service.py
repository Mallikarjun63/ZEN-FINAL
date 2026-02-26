import pytest
from unittest.mock import patch, MagicMock, AsyncMock
from services.comment_service import fetch_comments, _is_spam
import httpx

def test_is_spam():
    # Less than 4 words
    assert _is_spam("good video") is True
    # Repeated chars
    assert _is_spam("this is awesssssssome") is True
    # Bare URL
    assert _is_spam("http://example.com/scam") is True
    # All caps
    assert _is_spam("THIS IS A VERY GOOD VIDEO PLEASE WATCH MINE") is True
    
    # Valid
    assert _is_spam("Wow, this explanation really helped me understand the process to apply.") is False

@pytest.mark.asyncio
@patch("services.comment_service.config")
@patch("services.comment_service.httpx.AsyncClient")
async def test_fetch_comments_success(mock_client_class, mock_config):
    mock_config.YOUTUBE_API_KEY = "dummy"
    
    mock_client = AsyncMock()
    mock_client.__aenter__.return_value = mock_client
    mock_client_class.return_value = mock_client
    
    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "items": [
            {
                "snippet": {
                    "topLevelComment": {
                        "id": "c1",
                        "snippet": {
                            "textDisplay": "This video was very helpful to me.",
                            "authorDisplayName": "Jane Doe",
                            "likeCount": 100,
                            "publishedAt": "2026-01-01"
                        }
                    }
                }
            },
            { # Spam comment (too short)
                "snippet": {
                    "topLevelComment": {
                        "id": "c2",
                        "snippet": {
                            "textDisplay": "nice",
                            "authorDisplayName": "Spammer",
                            "likeCount": 0
                        }
                    }
                }
            }
        ]
    }
    
    mock_client.get.return_value = mock_resp
    
    comments = await fetch_comments("vid123", max_results=10)
    
    assert len(comments) == 1
    assert comments[0].author == "Jane Doe"
    assert comments[0].text == "This video was very helpful to me."
    assert comments[0].like_count == 100
    assert comments[0].comment_id == "c1"

@pytest.mark.asyncio
@patch("services.comment_service.config")
async def test_fetch_comments_no_key(mock_config):
    mock_config.YOUTUBE_API_KEY = None
    assert await fetch_comments("vid123") == []
    
@pytest.mark.asyncio
@patch("services.comment_service.config")
@patch("services.comment_service.httpx.AsyncClient")
async def test_fetch_comments_exception(mock_client_class, mock_config):
    mock_config.YOUTUBE_API_KEY = "dummy"
    mock_client = MagicMock()
    mock_client.__aenter__.return_value = mock_client
    
    mock_client.get.side_effect = httpx.RequestError("Network drop", request=httpx.Request("GET", "url"))
    
    # Should safely fail
    comments = await fetch_comments("vid123")
    assert comments == []
