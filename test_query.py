from fastapi.testclient import TestClient
from app import app
import json
import logging

logging.basicConfig(level=logging.INFO)

client = TestClient(app)

def run_test():
    print("Sending POST request to /query...")
    response = client.post(
        "/query",
        json={"question": "How to apply for passport in India?", "use_cache": False},
        timeout=60.0 # Increase timeout since downloading audio/transcribing might take time
    )
    print(f"Status Code: {response.status_code}")
    if response.status_code != 200:
        print("Error details:", response.text)
        return

    data = response.json()
    print("\n--- RESULTS ---")
    
    found_comments = False
    for step in data.get("steps", []):
        print(f"\nStep {step['step']}: {step['title']}")
        print(f"Source: {step['source']}")
        
        if "top_comments" in step and step["top_comments"]:
            print(f"*** Found {len(step['top_comments'])} comments! ***")
            found_comments = True
            for c in step["top_comments"]:
                print(f"   - {c['author']} (score: {c['relevance_score']}): {c['comment'][:100]}")
        else:
            print("   (No comments found or not a YouTube source)")

    if found_comments:
        print("\nSUCCESS: Verified that comments are successfully returned from the /query endpoint!")
    else:
        print("\nWARNING: No comments were found in the results. Check if YouTube API returned videos and if the transcription logic passed.")

if __name__ == "__main__":
    run_test()
