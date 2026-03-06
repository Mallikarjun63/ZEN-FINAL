# MCP Backend — Zen Citizen Civic Intelligence Engine

A FastAPI server that accepts a natural language question, autonomously fetches relevant content from **YouTube**, **Reddit**, and **Twitter/X**, applies advanced intelligence processing, and returns structured JSON summaries with credibility scoring and confidence levels.

---

## Project Structure

```
MCP SERVER/
├── app.py                        # FastAPI entry point (/query endpoint)
├── config.py                     # Environment variable loader
├── requirements.txt              # Python dependencies
├── .env.example                  # API key template (copy to .env)
│
├── db/
│   ├── mongo_client.py           # Async MongoDB client (Motor)
│   └── cache.py                  # Result caching logic
│
├── services/
│   ├── youtube_service.py        # YouTube Data API v3
│   ├── reddit_service.py         # Reddit via PRAW
│   ├── twitter_service.py        # Twitter/X API v2 via Tweepy
│   ├── comment_service.py        # YouTube comment extraction
│   ├── transcription_service.py  # Video transcription processing
│   └── llm_service.py            # LLM-based processing
│
├── intelligence/
│   ├── ranking.py                # Comment-to-transcript TF-IDF ranking
│   ├── confidence_calculator.py  # Confidence scoring (0-100)
│   ├── credibility_scorer.py     # Authority + relevance + recency scoring
│   ├── deduplicator.py           # Cosine similarity deduplication
│   ├── domain_classifier.py      # Document domain classification
│   ├── pagerank.py               # PageRank algorithm for result ranking
│   ├── source_weighter.py        # Source reliability weighting
│   └── summarizer.py             # Result summarization
│
├── utils/
│   ├── keyword_extractor.py      # RAKE-NLTK keyword extraction
│   ├── router.py                 # Platform selection logic
│   ├── ranking.py                # TF-IDF + cosine similarity ranking
│   ├── formatter.py              # JSON output shaping
│   └── downloader.py             # Content downloading utilities
│
├── static/
│   ├── index.html                # Main frontend
│   └── demo.html                 # Demo interface
│
└── tests/
    ├── test_app.py               # API endpoint tests
    ├── test_*_service.py         # Service tests
    └── test_*_intelligence.py    # Intelligence module tests
```

---

## Setup

### 1. Install Dependencies

```bash
cd "MCP SERVER"
pip install -r requirements.txt
python -m nltk.downloader stopwords punkt punkt_tab
```

### 2. Configure API Keys

```bash
cp .env.example .env
```

Then edit `.env` and fill in your keys.

## Environment Configuration

### Required API Keys

| Variable | Where to get it |
|---|---|
| `YOUTUBE_API_KEY` | [Google Cloud Console](https://console.cloud.google.com/) → Credentials → API Key |
| `REDDIT_CLIENT_ID` | [Reddit Apps](https://www.reddit.com/prefs/apps) → Create app (script type) |
| `REDDIT_CLIENT_SECRET` | Same Reddit app page |
| `REDDIT_USER_AGENT` | Any string, e.g. `mcp-backend/1.0 (by /u/your_username)` |
| `TWITTER_BEARER_TOKEN` | [Twitter Developer Portal](https://developer.twitter.com/en/portal/dashboard) |

### Optional Configuration

| Variable | Default | Description |
|---|---|---|
| `MONGODB_URI` | `mongodb://localhost:27017` | MongoDB connection string for result caching |
| `RANKING_TOP_N` | `3` | Top results to keep per source |
| `RANKING_MIN_SCORE` | `0.05` | Minimum TF-IDF similarity to keep a result |
| `FETCH_LIMIT` | `15` | Raw results to fetch per source before ranking |
| `DEDUP_THRESHOLD` | `0.85` | Cosine similarity threshold for deduplication |
| `MIN_CREDIBILITY_SCORE` | `0.3` | Minimum credibility score to include a result |

### Caching

Results are cached in MongoDB when available. If MongoDB is unavailable, the service continues without caching (no crashes). Cache keys are based on the query's domain and keywords.

### 3. Start the Server

```bash
uvicorn app:app --reload --port 8000
```

---

## Usage

### POST /query

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "How do I recover my 10th board certificate if lost?"}'
```

**Response:**

```json
{
  "domain": "education",
  "domain_confidence": 0.95,
  "confidence": {
    "score": 82,
    "label": "High",
    "reason": "Multiple official and trusted sources align on the process"
  },
  "keywords": ["recover", "10th", "board", "certificate", "lost"],
  "platforms_queried": ["youtube", "reddit", "twitter"],
  "total_results": 9,
  "cached": false,
  "steps": [
    {
      "step": 1,
      "title": "Contact Your School",
      "details": "Visit your school's principal office with proof of identity...",
      "source": "https://www.youtube.com/watch?v=...",
      "source_label": "Education YouTube Channel",
      "is_official": true,
      "credibility_score": 0.92,
      "query_relevance": 0.89,
      "pagerank_consensus": 0.87,
      "transcription_summary": "Key steps for obtaining duplicate board certificates...",
      "transcription_key_points": ["School principal", "Identity proof", "Application form"],
      "transcript_language": "en",
      "language_label": "English",
      "top_comments": [
        {
          "comment": "This process worked for me in CBSE schools",
          "author": "verified_educator",
          "relevance_score": 0.85
        }
      ]
    }
  ],
  "global_summary": "Your 10th board certificate can be recovered through 3 main steps...",
  "global_key_points": ["School contact", "CBSE regional office", "Form submission"]
}
```

### GET /health

```bash
curl http://localhost:8000/health
# {"status": "ok"}
```

### Swagger UI

Open `http://localhost:8000/docs` in your browser for the interactive API documentation.

---

## Pipeline

```
Question → [MongoDB cache check]
         → Keywords (RAKE-NLTK)
         → Domain Classifier (passport / education / tax / aadhaar / ...)
         → Platform Router (signal words)
         → Concurrent API Fetch (YouTube + Reddit + Twitter)
         → Comment & Transcription Processing
         → Source Weighter (gov.in→1.0 / trusted→0.7 / community→0.4)
         → TF-IDF Ranking (top-N per source)
         → Credibility Scorer (authority + relevance + recency − clickbait)
         → Deduplicator (cosine similarity threshold)
         → PageRank Ranking
         → Formatter (structured format)
         → Confidence Calculator (0–100 score, High/Medium/Low)
         → [MongoDB cache store]
         → Response
```

---

## Intelligence Features

### Domain Classification
Automatically classifies questions into civic domains (education, tax, aadhaar, passport, etc.) to improve source relevance and result ranking.

### Credibility Scoring
Each result is scored on:
- **Authority**: Official government sources score higher (gov.in → 1.0, trusted → 0.7, community → 0.4)
- **Relevance**: TF-IDF similarity to the original query
- **Recency**: Preference for recent content (transcription dates, video upload dates)
- **Clickbait Detection**: Penalizes sensational titles and misleading claims

### Deduplication
Uses cosine similarity to remove redundant results and consolidate similar information from different sources.

### Confidence Scoring
Combines multiple signals to produce an overall confidence score (0–100) with a label (High/Medium/Low) and reasoning.

### Comment & Transcription Processing
Extracts YouTube comments, video transcriptions, and analyzes them to provide:
- Top relevant comments from the community
- Key points from video transcripts
- Language detection using Whisper

### PageRank Consensus
Uses PageRank algorithm to weight results based on how many other results link to or reference them.

---

## Error Handling

- **Missing API keys**: Server logs warnings at startup but continues to function (individual services may be unavailable)
- **Individual API failures**: Network errors or rate limits in one source don't block others; that source returns empty results
- **No results found**: Returns an empty `steps` array with default confidence/domain values (no crash)
- **MongoDB unavailable**: Caching is silently disabled; service continues normally
- **Malformed request**: 422 Unprocessable Entity with validation details
- **Unexpected server error**: 500 with detail message and logging

---

## Testing

Run the test suite to validate all components:

```bash
pytest tests/ -v
```

Key test files:
- `tests/test_app.py` - API endpoint validation
- `tests/test_confidence_calculator.py` - Confidence scoring logic
- `tests/test_credibility_scorer.py` - Credibility scoring logic
- `tests/test_*.py` - Individual service and intelligence module tests

---

## Architecture Notes

- **Async/Concurrent**: All API fetches happen concurrently using `asyncio` for performance
- **Fault-tolerant**: Individual component failures don't crash the pipeline; empty results are gracefully handled
- **Composable Intelligence**: Intelligence modules can be enabled/disabled independently
- **MongoDB Integration**: Automated caching reduces redundant API calls and improves response times
- **Whisper Integration**: Automatic speech-to-text transcription for YouTube videos with multi-language support
