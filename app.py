import streamlit as st
from rag_utils import retrieve, inference
import json

# Load summaries
with open("video_summaries.json") as f:
    video_summaries = json.load(f)

st.set_page_config(page_title="ML Course Assistant", page_icon="🎓")

st.title("🎓 ML Course Assistant (Krish Naik's Playlist)")
st.write("Ask any question about the ML course. Answers are grounded in the video transcripts.")

# User query input
query = st.text_input("💡 Ask a question:")

if query:
    # Retrieve top chunks
    results = retrieve(query, k=5)

    # Build context
    context = results[["title", "number", "start", "end", "text"]].to_dict(orient="records")

    # Build prompt
    prompt = f"""
    You are an assistant for answering questions about Krish Naik's ML course.
    Use only the provided transcript chunks to answer.
    If not found, say: "I don't have enough info from the course."

    Transcript Chunks:
    {context}

    Question: "{query}"
    """

    # Generate the response
    response = inference(prompt)

    # Display Answer
    st.subheader("✅ Answer")
    st.write(response)

    # Show Sources
    st.subheader("📖 Sources")
    for _, row in results.iterrows():
        video_num = str(row['number'])
        video_index = int(video_num)
        playlist_id = "PLTDARY42LDV7WGmlzZtY-w9pemyPrKNUZ"
        video_link = f"https://www.youtube.com/playlist?list={playlist_id}&index={video_index}"

        with st.expander(f"🎥 {row['title']} (Video {video_num})"):
            st.markdown(f"⏱️ {row['start']:.0f}s – {row['end']:.0f}s → [Watch here]({video_link})")

            # Show summary if available
            if video_num in video_summaries:
                st.markdown("**📄 Summary:**")
                st.write(video_summaries[video_num]["summary"])
            else:
                st.markdown("_No summary available for this video._")
