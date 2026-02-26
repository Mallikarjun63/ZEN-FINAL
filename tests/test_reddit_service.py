import pytest
from unittest.mock import patch, MagicMock
from services.reddit_service import fetch_reddit_results

@pytest.mark.asyncio
@patch("services.reddit_service._build_reddit_client")
async def test_fetch_reddit_results_success(mock_build):
    # Mock submission object
    mock_post1 = MagicMock()
    mock_post1.title = "Aadhaar update question"
    mock_post1.selftext = "How do I update my mobile number?"
    mock_post1.permalink = "/r/india/comments/xyz"
    mock_post1.subreddit.display_name = "india"
    
    mock_post2 = MagicMock()
    mock_post2.title = "Tax filing"
    mock_post2.selftext = ""
    mock_post2.permalink = "/r/IndiaTax/comments/abc"
    mock_post2.subreddit.display_name = "IndiaTax"
    
    # Setup mock praw structure
    mock_reddit = MagicMock()
    mock_subreddit = MagicMock()
    mock_subreddit.search.return_value = [mock_post1, mock_post2]
    mock_reddit.subreddit.return_value = mock_subreddit
    
    mock_build.return_value = mock_reddit
    
    results = await fetch_reddit_results(["aadhaar", "tax"])
    
    assert len(results) == 2
    assert results[0]["title"] == "Aadhaar update question"
    assert "update my mobile number" in results[0]["text"]
    assert results[0]["url"] == "https://www.reddit.com/r/india/comments/xyz"
    assert results[0]["source_type"] == "community"
    assert results[0]["subreddit"] == "india"
    
    assert results[1]["text"] == "Tax filing" # Fallback to title when body empty

@pytest.mark.asyncio
async def test_fetch_reddit_results_empty_keywords():
    results = await fetch_reddit_results([])
    assert results == []

@pytest.mark.asyncio
@patch("services.reddit_service._build_reddit_client")
async def test_fetch_reddit_results_exception(mock_build):
    import praw
    # Simulate PRAW exception
    mock_build.side_effect = praw.exceptions.PRAWException("Simulated error")
    
    # Should safely catch and return empty list
    results = await fetch_reddit_results(["passport"])
    assert results == []
    
@pytest.mark.asyncio
@patch("services.reddit_service._build_reddit_client")
async def test_fetch_reddit_results_generic_exception(mock_build):
    mock_build.side_effect = Exception("General error")
    results = await fetch_reddit_results(["passport"])
    assert results == []
