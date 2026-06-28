from sentence_transformers import SentenceTransformer
import faiss, json, numpy as np

model = SentenceTransformer("BAAI/bge-base-en-v1.5")
index = faiss.read_index("faiss_index.bin")
chunks = json.load(open("chunks.json"))

query = "Represent this sentence for searching relevant passages: What are the limitations of Large Language Models?"
q_emb = model.encode([query]).astype("float32")

distances, indices = index.search(q_emb, 10)

for dist, idx in zip(distances[0], indices[0]):
    print(f"Score: {dist:.3f} | {chunks[idx]['source']} | {chunks[idx]['text'][:80]}")