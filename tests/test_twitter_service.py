import pytest
from unittest.mock import patch, MagicMock
from services.twitter_service import fetch_twitter_results, _is_official_handle

def test_is_official_handle():
    users_map = {
        "123": {"username": "IncomeTaxIndia"},
        "456": {"username": "random_user"}
    }
    assert _is_official_handle("123", users_map) is True
    assert _is_official_handle("456", users_map) is False
    assert _is_official_handle("999", users_map) is False

@pytest.mark.asyncio
@patch("services.twitter_service.tweepy.Client")
async def test_fetch_twitter_results_success(mock_client_class):
    mock_client = MagicMock()
    
    # ── MOCK OFFICIAL TWEETS ──
    mock_off_resp = MagicMock()
    off_tweet = MagicMock()
    off_tweet.text = "Official tax update"
    off_tweet.id = 111
    mock_off_resp.data = [off_tweet]
    
    mock_user = MagicMock()
    mock_user.id = 222
    mock_user.username = "IncomeTaxIndia"
    mock_off_resp.includes = {"users": [mock_user]}
    
    # ── MOCK GENERAL TWEETS ──
    mock_gen_resp = MagicMock()
    gen_tweet = MagicMock()
    gen_tweet.text = "I have a question about tax"
    gen_tweet.id = 333
    mock_gen_resp.data = [gen_tweet]
    
    # Return official response first, then general response
    mock_client.search_recent_tweets.side_effect = [mock_off_resp, mock_gen_resp]
    mock_client_class.return_value = mock_client
    
    results = await fetch_twitter_results(["tax"])
    
    assert len(results) == 2
    assert results[0]["source_type"] == "official"
    assert results[0]["text"] == "Official tax update"
    assert results[0]["url"] == "https://twitter.com/i/web/status/111"
    
    assert results[1]["source_type"] == "community"
    assert results[1]["text"] == "I have a question about tax"

@pytest.mark.asyncio
async def test_fetch_twitter_empty_keywords():
    assert await fetch_twitter_results([]) == []

@pytest.mark.asyncio
@patch("services.twitter_service.tweepy.Client")
async def test_fetch_twitter_exceptions(mock_client_class):
    import tweepy
    mock_client = MagicMock()
    
    # Simulate Tweepy exception on first call (official) and Exception on second
    mock_client.search_recent_tweets.side_effect = [
        tweepy.errors.TweepyException("API error"),
        Exception("Generic error")
    ]
    mock_client_class.return_value = mock_client
    
    results = await fetch_twitter_results(["tax"])
    # Should safely catch both exceptions and return empty list
    assert results == []
