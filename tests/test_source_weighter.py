import pytest
from intelligence.source_weighter import weigh_source, annotate_results, SourceWeight

def test_weigh_source_tier1_official():
    # Regular gov sites
    assert weigh_source({"url": "https://passportindia.gov.in/AppOnlineProject/welcomeLink"}).tier == 1
    assert weigh_source({"url": "http://uidai.gov.in"}).is_official is True
    assert weigh_source({"url": "https://www.incometax.gov.in"}).weight == 1.0
    
    # Official YouTube channels
    ytu = weigh_source({"url": "https://www.youtube.com/c/IncometaxIndia/"})
    assert ytu.tier == 1
    assert ytu.is_official is True

def test_weigh_source_tier2_trusted():
    # Trusted civic/edu
    assert weigh_source({"url": "https://cleartax.in/s/income-tax"}).tier == 2
    assert weigh_source({"url": "https://en.wikipedia.org/wiki/Aadhaar"}).weight == 0.7
    assert weigh_source({"url": "http://ndtv.com/news"}).is_official is False
    
    # Generic YouTube
    yt = weigh_source({"url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ"})
    assert yt.tier == 2
    assert yt.weight == 0.7

def test_weigh_source_tier3_community():
    assert weigh_source({"url": "https://www.reddit.com/r/india/comments/xyz/"}).tier == 3
    assert weigh_source({"url": "https://twitter.com/someuser/status/123"}).weight == 0.4
    assert weigh_source({"url": "https://quora.com/q/123"}).is_official is False

def test_weigh_source_unknown():
    # Unknown blog
    unknown = weigh_source({"url": "https://random-civic-blog.xyz/post/1"})
    assert unknown.tier == 2
    assert unknown.weight == 0.5
    assert unknown.is_official is False

def test_annotate_results():
    results = [
        {"url": "https://mygov.in", "title": "Official"},
        {"url": "https://reddit.com/r/india", "title": "Community"},
        {"url": "https://cleartax.in", "title": "Trusted"}
    ]
    annotated = annotate_results(results)
    
    assert len(annotated) == 3
    
    # Check if annotations were added correctly
    assert annotated[0]["tier"] == 1 if "tier" in annotated[0] else annotated[0].get("source_tier") == 1
    assert annotated[0]["is_official"] is True
    assert annotated[0]["weight"] == 1.0
    
    assert annotated[1]["source_tier"] == 3
    assert annotated[1]["is_official"] is False
    assert annotated[1]["weight"] == 0.4
    
    assert annotated[2]["source_tier"] == 2
    assert annotated[2]["weight"] == 0.7
    
    # Assert original dict unmodified
    assert "weight" not in results[0]
