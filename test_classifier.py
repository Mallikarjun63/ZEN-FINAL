import sys, time
from intelligence.content_classifier import _classify_content_scored, detect_language, _detect_emotion

text = 'My Aadhaar address update has been pending since 3 months. Money was deducted but no update!!!'

print("Starting _classify", flush=True)
t1 = time.time()
scored = _classify_content_scored(text)
print(f"Finished _classify in {time.time()-t1:.4f}", flush=True)

print("Starting language", flush=True)
t2 = time.time()
lang = detect_language(text)
print(f"Finished language in {time.time()-t2:.4f}", flush=True)

print("Starting emotion", flush=True)
t3 = time.time()
emotion = _detect_emotion(text)
print(f"Finished emotion in {time.time()-t3:.4f}", flush=True)
