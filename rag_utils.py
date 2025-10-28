import faiss
import joblib
import requests
import numpy as np
import pandas as pd

# Load Data 
df = joblib.load("metadata.joblib")
index = faiss.read_index("embeddings.faiss")

#  Helpers 
def create_embedding(text_list):
    r = requests.post("http://localhost:11434/api/embed", json={
        "model": "bge-m3",
        "input": text_list
    })
    return r.json()["embeddings"]

def inference(prompt):
    r = requests.post("http://localhost:11434/api/generate", json={
        "model": "llama3.2",
        "prompt": prompt,
        "stream": False
    })
    return r.json()["response"]

def retrieve(query, k=5):
    q_emb = np.array(create_embedding([query])[0]).astype("float32").reshape(1, -1)
    D, I = index.search(q_emb, k)
    return df.iloc[I[0]]
