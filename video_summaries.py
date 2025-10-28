import os
import json
import requests
import pandas as pd
import joblib

# Load metadata
df = joblib.load("metadata.joblib")  # or joblib.load

# Group chunks by video
videos = df.groupby("number")

video_summaries = {}

for video_num, group in videos:
    title = group["title"].iloc[0]
    all_text = "\n".join(group["text"].tolist())

    prompt = f"""
    Summarize the following video transcript in 3-5 sentences:
    Video Title: {title}
    
    Transcript:
    {all_text}
    """

    # Call your LLM API
    r = requests.post("http://localhost:11434/api/generate", json={
        "model": "llama3.2",
        "prompt": prompt,
        "stream": False
    })
    summary = r.json()["response"]
    print(summary)

    video_summaries[video_num] = {
        "title": title,
        "summary": summary
    }
    print(f"Summary created for Video {video_num} - {title}")

# Save summaries
with open("video_summaries.json", "w", encoding="utf-8") as f:
    json.dump(video_summaries, f, ensure_ascii=False, indent=2)

print("✅ All video summaries saved to video_summaries.json")
