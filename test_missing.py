import asyncio
from utils.downloader import download_audio, cleanup_audio
from services.transcription_service import transcribe
from services.comment_service import fetch_comments
import os

async def main():
    u1 = "https://www.youtube.com/watch?v=k7ocAhTAI2U"
    u2 = "https://www.youtube.com/watch?v=-rULO_4Kbec"
    
    # Test U1 trans
    print("Test U1 transcription")
    try:
        p1 = download_audio(u1, out_dir="/tmp/zen_video")
        t1 = transcribe(p1, model_size="tiny")
        print(f"U1 TRANS OK: {len(t1.text)} chars")
        cleanup_audio(p1)
    except Exception as e:
        print(f"U1 TRANS FAIL: {e}")
        
    print("Test U2 comments")
    try:
        vid_id = u2.split("v=")[-1]
        c2 = await fetch_comments(vid_id, max_results=10)
        print(f"U2 COMMENTS OK: {len(c2)} comments")
    except Exception as e:
        print(f"U2 COMMENTS FAIL: {e}")

asyncio.run(main())
