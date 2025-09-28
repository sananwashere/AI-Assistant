import streamlit as st
import faiss
import numpy as np
import os
import pickle
import re
from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer
from transformers import pipeline


# Load models

embedder = SentenceTransformer("all-MiniLM-L6-v2")
summarizer = pipeline("summarization", model="t5-small", tokenizer="t5-small")


# Helpers

def chunk_text(text, chunk_size=250):
    words = text.split()
    return [" ".join(words[i:i+chunk_size]) for i in range(0, len(words), chunk_size)]

def get_embeddings(pdf_name, chunks):
    cache_file = pdf_name + ".pkl"
    if os.path.exists(cache_file):
        with open(cache_file, "rb") as f:
            vectors = pickle.load(f)
    else:
        vectors = []
        batch_size = 64
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i+batch_size]
            vectors.append(embedder.encode(batch, convert_to_numpy=True))
        vectors = np.vstack(vectors)
        with open(cache_file, "wb") as f:
            pickle.dump(vectors, f)
    return vectors

def build_index(vectors):
    dim = vectors.shape[1]
    faiss_index = faiss.IndexFlatL2(dim)
    faiss_index.add(vectors)
    return faiss_index

def highlight_terms(text, query):
    words = query.lower().split()
    for w in words:
        text = re.sub(rf"({re.escape(w)})", r"**\1**", text, flags=re.IGNORECASE)
    return text


# Streamlit UI

st.title("📘 Ultimate AI Study Assistant")
st.write("Upload PDFs, ask questions, and get summarized answers with flashcards!")

# Chat memory
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

uploaded_files = st.file_uploader("Upload PDFs", type=["pdf"], accept_multiple_files=True)

pdf_data = []  # store text, chunks, vectors, index, page mapping
if uploaded_files:
    for uploaded_file in uploaded_files:
        pdf_name = uploaded_file.name
        pdf = PdfReader(uploaded_file)
        text_pages = []
        page_map = []
        for i, page in enumerate(pdf.pages):
            page_text = page.extract_text() or ""
            text_pages.append(page_text)
            page_map.extend([i+1]*len(page_text.split()))
        full_text = " ".join(text_pages)
        full_text = " ".join(full_text.split())
        chunks = chunk_text(full_text, chunk_size=250)
        vectors = get_embeddings(pdf_name, chunks)
        index = build_index(vectors)
        pdf_data.append({
            "name": pdf_name,
            "text": full_text,
            "chunks": chunks,
            "vectors": vectors,
            "index": index,
            "page_map": page_map
        })
    st.success(f"Processed {len(uploaded_files)} PDFs!")


# Question input

query = st.text_input("Ask a question across your PDFs")

if query and pdf_data:
    all_results = []
    for pdf in pdf_data:
        query_vec = embedder.encode([query], convert_to_numpy=True)
        distances, idx = pdf["index"].search(query_vec, k=3)
        for i in idx[0]:
            all_results.append({
                "chunk": pdf["chunks"][i],
                "pdf_name": pdf["name"],
                "page": pdf["page_map"][i] if i < len(pdf["page_map"]) else "?"
            })

    # Combine top-3 chunks
    combined_text = " ".join([r["chunk"] for r in all_results[:3]])
    answer = summarizer(combined_text, max_length=150, min_length=50, do_sample=False)[0]["summary_text"]
    highlighted_answer = highlight_terms(answer, query)

    st.write("### Answer:")
    st.markdown(highlighted_answer)

    # Add to chat history
    st.session_state.chat_history.append({"query": query, "answer": answer})

    # Show flashcards for top chunk
    flashcard_answer = summarizer(all_results[0]["chunk"], max_length=100, min_length=30, do_sample=False)[0]["summary_text"]
    st.write("### Flashcard:")
    st.write(f"**Q:** {query}")
    st.write(f"**A:** {flashcard_answer}")
    st.write(f"*Source: {all_results[0]['pdf_name']}, page {all_results[0]['page']}*")


# Full PDF summary

if st.button("Summarize All PDFs"):
    combined_text = " ".join([pdf["text"] for pdf in pdf_data])
    summary_text = combined_text[:1500] if len(combined_text) > 1500 else combined_text
    summary = summarizer(summary_text, max_length=150, min_length=50, do_sample=False)[0]["summary_text"]
    st.write("### Summary of PDFs:")
    st.write(summary)


# Show chat history

if st.session_state.chat_history:
    st.write("### Chat History:")
    for i, entry in enumerate(st.session_state.chat_history, 1):
        st.write(f"{i}. **Q:** {entry['query']}  \n**A:** {entry['answer']}")
