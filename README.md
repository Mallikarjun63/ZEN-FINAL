# MCP Backend — Multi-Source Research API

A FastAPI server that accepts a natural language question, autonomously fetches relevant content from **YouTube**, **Reddit**, and **Twitter/X**, ranks results using **TF-IDF cosine similarity**, and returns structured JSON summaries.

---

## Project Structure

```
MCP SERVER/
├── app.py                        # FastAPI entry point (/query endpoint)
├── config.py                     # Environment variable loader
├── requirements.txt              # Python dependencies
├── .env.example                  # API key template (copy to .env)
│
├── services/
│   ├── youtube_service.py        # YouTube Data API v3
│   ├── reddit_service.py         # Reddit via PRAW
│   └── twitter_service.py        # Twitter/X API v2 via Tweepy
│
└── utils/
    ├── keyword_extractor.py      # RAKE-NLTK keyword extraction
    ├── router.py                 # Platform selection logic
    ├── ranking.py                # TF-IDF + cosine similarity ranking
    └── formatter.py              # JSON output shaping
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

Then edit `.env` and fill in your keys:

| Variable | Where to get it |
|---|---|
| `YOUTUBE_API_KEY` | [Google Cloud Console](https://console.cloud.google.com/) → Credentials → API Key |
| `REDDIT_CLIENT_ID` | [Reddit Apps](https://www.reddit.com/prefs/apps) → Create app (script type) |
| `REDDIT_CLIENT_SECRET` | Same Reddit app page |
| `REDDIT_USER_AGENT` | Any string, e.g. `mcp-backend/1.0 (by /u/your_username)` |
| `TWITTER_BEARER_TOKEN` | [Twitter Developer Portal](https://developer.twitter.com/en/portal/dashboard) |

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
  "results": [
    {
      "paragraph": "Lost your 10th marksheet? Here is the step-by-step process to apply...",
      "source": "https://www.youtube.com/watch?v=..."
    },
    {
      "paragraph": "You need to visit your school or the CBSE regional office and submit Form 3...",
      "source": "https://www.reddit.com/r/india/comments/..."
    }
  ],
  "keywords": ["recover", "10th", "board", "certificate", "lost"],
  "platforms_queried": ["youtube", "reddit", "twitter"],
  "total_results": 9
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
Question → Keywords (RAKE-NLTK)
         → Platform Router (signal words)
         → Concurrent API Fetch (YouTube + Reddit + Twitter)
         → TF-IDF Cosine Similarity Ranking (top 3 / source)
         → Noise Filter (min score 0.05)
         → Structured JSON Response
```

---

## Environment Tuning (Optional)

| Variable | Default | Description |
|---|---|---|
| `RANKING_TOP_N` | `3` | Top results to keep per source |
| `RANKING_MIN_SCORE` | `0.05` | Minimum TF-IDF similarity to keep a result |
| `FETCH_LIMIT` | `15` | Raw results to fetch per source before ranking |

---

## Error Handling

- Missing API keys → server exits at startup with a clear message.
- Individual API failures (network error, rate limit) → that source returns an empty list; others continue.
- No results found → returns an empty `results` array (no crash).
- Malformed request → 422 Unprocessable Entity with validation details.
- Unexpected server error → 500 with detail message.
