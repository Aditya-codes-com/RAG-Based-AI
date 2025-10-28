# build_index.py
import os
import json
import requests
import pandas as pd
import faiss
import numpy as np
import joblib

# Embedding Function 
def create_embedding(text_list):
    r = requests.post("http://localhost:11434/api/embed", json={
        "model": "bge-m3",
        "input": text_list
    })
    return r.json()["embeddings"]

# Build FAISS Index 
def build_index():
    jsons = os.listdir("newjsons")
    all_chunks, embeddings = [], []

    for json_file in jsons:
        with open(f"jsons/{json_file}") as f:
            content = json.load(f)

        print(f"Processing {json_file} ...")
        texts = [c["text"] for c in content["chunks"]]
        embs = create_embedding(texts)

        for i, chunk in enumerate(content["chunks"]):
            chunk["embedding"] = embs[i]
            all_chunks.append(chunk)
            embeddings.append(embs[i])

    # Convert to DataFrame
    df = pd.DataFrame(all_chunks)

    # Save metadata
    joblib.dump(df, "metadata.joblib")

    # Build FAISS index
    embeddings = np.array(embeddings).astype("float32")
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)

    faiss.write_index(index, "embeddings.faiss")
    print("✅ FAISS index + metadata saved!")

if __name__ == "__main__":
    build_index()
