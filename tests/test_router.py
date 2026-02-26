import pytest
from utils.router import decide_platforms

def test_router_youtube():
    platforms = decide_platforms("Search for a video on aadhaar update", ["video", "aadhaar"])
    assert "youtube" in platforms
    assert "reddit" not in platforms
    assert "twitter" not in platforms

def test_router_reddit():
    platforms = decide_platforms("What does reddit think about the new tax regime?", ["reddit", "tax"])
    assert "reddit" in platforms
    assert "youtube" not in platforms
    assert "twitter" not in platforms

def test_router_twitter():
    platforms = decide_platforms("Show me recent tweets about the passport rules", ["tweets", "passport"])
    assert "twitter" in platforms
    assert "reddit" not in platforms
    assert "youtube" not in platforms

def test_router_combined():
    platforms = decide_platforms("Any videos or tweets on gst?", ["video", "tweet", "gst"])
    assert "youtube" in platforms
    assert "twitter" in platforms
    assert "reddit" not in platforms

def test_router_fallback():
    # No platform signal -> should return all platforms
    platforms = decide_platforms("How to apply for driving licence?", ["driving", "licence"])
    assert len(platforms) == 3
    assert "youtube" in platforms
    assert "reddit" in platforms
    assert "twitter" in platforms
