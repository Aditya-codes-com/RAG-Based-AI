# process_incoming.py
import requests
import pandas as pd
import joblib
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


def create_embedding(text_list):
    r = requests.post("http://localhost:11434/api/embed", json = {
        "model" : "bge-m3",
        "input" : text_list
    })

    embedding = r.json()["embeddings"]
    return embedding 

def inference(prompt):
    r = requests.post("http://localhost:11434/api/generate", json = {
    "model" : "llama3.2",
    "prompt" : prompt ,
    "stream" : False
    })
    response = r.json()
    print(response)
    return response

df = joblib.load("embeddings.joblib")


query = input("Ask your question : ")
query_embedding = create_embedding([query])[0]

similarities = cosine_similarity(np.vstack(df["embedding"]) , [query_embedding]).flatten()
#print(similarities)

top_result = 3 
max_indx = similarities.argsort()[::-1][:top_result]
#print(max_indx)
new_df = df.loc[max_indx]
#print(new_df[["number" , "title" , "text"]])

prompt = f''' I am teaching Machine Learning in this course . Here are video subtitle chunks with video title , video number ,
start time in seconds , end time in seconds and the text at that time. 

{new_df[["title" , "number" , "start" ,"end" , "text"]].to_json(orient = "records")}

"{query}"
User asked this question related to the video chunks , you have to answer in human way (don't mention the above format it 
is just for you where and how much content is taught and in which video ,and guide the user to go that particular video .
If user asks any unrelated question , tell him that you can only answer questions related to this course .
'''
with open("prompt.txt" , "w") as f:
    f.write(prompt)

response = inference(prompt)["response"]
print(response)

with open("response.txt" , "w") as f:
    f.write(response)
    
# for index , item in df.iterrows():
#     print(index, item["number"] , item["title"] , item["text"] , item["start"], item['end'])   