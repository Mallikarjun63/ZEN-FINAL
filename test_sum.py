from utils.downloader import download_audio, cleanup_audio
from services.transcription_service import transcribe
from intelligence.summarizer import summarize

p = download_audio("https://www.youtube.com/watch?v=k7ocAhTAI2U", out_dir="/tmp/zen_video")
t = transcribe(p, model_size="tiny")
print(f"TRANS: {len(t.text)}")
s = summarize(t.text)
print(f"SUM: {s.video_summary}")
cleanup_audio(p)
