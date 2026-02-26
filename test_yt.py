import asyncio
import logging
import os
from services.youtube_service import fetch_youtube_results

logging.basicConfig(level=logging.DEBUG)

async def test():
    try:
        results = await fetch_youtube_results(["passport", "apply"], limit=5)
        print("YOUTUBE RESULTS:", len(results))
        for r in results:
            print("- ", r.get("title"))
    except Exception as e:
        print("EXCEPTION:", e)

asyncio.run(test())
