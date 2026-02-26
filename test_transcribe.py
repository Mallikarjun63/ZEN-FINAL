import asyncio
import logging
from config import VIDEO_AUDIO_TMP_DIR, WHISPER_MODEL_SIZE
from utils.downloader import download_audio, cleanup_audio
from services.transcription_service import transcribe
from intelligence.summarizer import summarize

logging.basicConfig(level=logging.INFO)

async def main():
    vid_url = "https://www.youtube.com/watch?v=_l55cEYEP6c"
    audio_path = None
    try:
        print("Downloading...")
        audio_path = await asyncio.get_event_loop().run_in_executor(
            None, lambda: download_audio(vid_url, out_dir=VIDEO_AUDIO_TMP_DIR)
        )
        print("Audio saved to:", audio_path)
        print("Transcribing with Whisper:", WHISPER_MODEL_SIZE)
        t_res = await asyncio.get_event_loop().run_in_executor(
            None, lambda: transcribe(audio_path, model_size=WHISPER_MODEL_SIZE)
        )
        print("Transcript length:", len(t_res.text))
        sum_res = summarize(t_res.text, [])
        print("Summary:", sum_res.video_summary)
    except Exception as e:
        print("ERROR:", e)
    finally:
        if audio_path:
            cleanup_audio(audio_path)

if __name__ == "__main__":
    asyncio.run(main())
