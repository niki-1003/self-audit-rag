import os
import json
import faiss
import numpy as np

from groq import Groq
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv()
INDEX_PATH = "faiss_index.bin"
CHUNKS_PATH = "chunks.json"
TOP_K = 10
def load_index():
    index = faiss.read_index(INDEX_PATH)

    with open(CHUNKS_PATH, "r") as f:
        chunks = json.load(f)

    return index, chunks
def retrieve(query, index, chunks, model, top_k=TOP_K):

    query_embedding = model.encode(
        ["Represent this sentence for searching relevant passages: " + query]
    ).astype("float32")

    distances, indices = index.search(query_embedding, top_k)

    results = []

    for dist, idx in zip(distances[0], indices[0]):
        results.append({
            "text": chunks[idx]["text"],
            "source": chunks[idx]["source"],
            "score": float(dist)
        })

    return results
def build_prompt(query, retrieved_chunks):
    context = "\n\n---\n\n".join(
        [
            f"[Source: {c['source']}]\n{c['text']}"
            for c in retrieved_chunks
        ]
    )

    prompt = f"""You are a helpful assistant.

Answer ONLY using the context below. Use only the chunks most relevant to the question.
If the context doesn't contain enough information, say "I don't have enough information."

Context:
{context}

Question:
{query}

Answer:"""

    return prompt
def generate_answer(prompt):

    client = Groq(
        api_key=os.getenv("GROQ_API_KEY")
    )

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        max_tokens=500,
        temperature=0.2
    )

    return response.choices[0].message.content
def query_rag(query, index, chunks, model, top_k=TOP_K):
    retrieved = retrieve(query, index, chunks, model, top_k=top_k)
    prompt = build_prompt(query, retrieved)
    answer = generate_answer(prompt)
    return {"answer": answer, "retrieved_chunks": retrieved}