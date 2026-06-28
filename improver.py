import json
import faiss
import numpy as np
import sqlite3
from sentence_transformers import SentenceTransformer
from classifier import classify_chunk

DB_PATH = "audit_log.db"
INDEX_PATH = "faiss_index.bin"
CHUNKS_PATH = "chunks.json"
BLACKLIST_PATH = "blacklist.json"

def load_blacklist():
    try:
        with open(BLACKLIST_PATH, "r") as f:
            return set(json.load(f))
    except FileNotFoundError:
        return set()

def save_blacklist(blacklist):
    with open(BLACKLIST_PATH, "w") as f:
        json.dump(list(blacklist), f)

def get_flagged_chunks():
    """Pull weakest chunks from queries that scored <= 2."""
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute("""
        SELECT weakest_chunk, chunks_json
        FROM query_log
        WHERE audit_score <= 3
        AND weakest_chunk IS NOT NULL
    """).fetchall()
    conn.close()
    return rows

def find_chunk_index(chunks, text_prefix):
    """Find a chunk by matching the start of its text."""
    prefix = text_prefix[:50].strip()
    for i, chunk in enumerate(chunks):
        if chunk["text"][:50].strip() == prefix:
            return i
    # Fallback: partial match
    for i, chunk in enumerate(chunks):
        if prefix[:30] in chunk["text"][:100]:
            return i
    return None

def resplit_chunk(chunk, max_size=400):
    """Split an oversized chunk into smaller pieces."""
    text = chunk["text"]
    source = chunk["source"]
    sentences = text.replace('. ', '.|').split('|')

    new_chunks = []
    current = ""
    for sentence in sentences:
        if len(current) + len(sentence) <= max_size:
            current += sentence + " "
        else:
            if current.strip():
                new_chunks.append({
                    "text": current.strip(),
                    "source": source,
                    "start": 0,
                    "is_resplit": True
                })
            current = sentence + " "
    if current.strip():
        new_chunks.append({
            "text": current.strip(),
            "source": source,
            "start": 0,
            "is_resplit": True
        })
    return new_chunks

def run_improvement_cycle(model=None):
    """
    Main improvement function. Call this after every session
    or after every N queries automatically.
    """
    print("\n── IMPROVEMENT CYCLE ───────────────────")

    # Load current state
    with open(CHUNKS_PATH, "r") as f:
        chunks = json.load(f)
    index = faiss.read_index(INDEX_PATH)
    blacklist = load_blacklist()

    flagged = get_flagged_chunks()
    if not flagged:
        print("No flagged chunks found. Index is clean.")
        return

    print(f"Found {len(flagged)} flagged queries to process.")

    # Load model only if not passed in (avoid reloading)
    if model is None:
        print("Loading embedding model...")
        model = SentenceTransformer("all-MiniLM-L6-v2")

    chunks_to_remove = []
    chunks_to_add = []
    seen_indices = set()

    for weakest_text, chunks_json_str in flagged:
        # Check all retrieved chunks from this query, not just the weakest
        try:
            retrieved = json.loads(chunks_json_str)
        except:
            continue

        for retrieved_chunk in retrieved:
            chunk_text = retrieved_chunk.get("text", "")
            if not chunk_text:
                continue

            chunk_idx = find_chunk_index(chunks, chunk_text)
            if chunk_idx is None or chunk_idx in seen_indices:
                continue

            seen_indices.add(chunk_idx)
            chunk = chunks[chunk_idx]
            classification = classify_chunk(chunk["text"])

            print(f"\nChunk {chunk_idx} from {chunk['source']}: '{classification}'")
            print(f"Preview: {chunk['text'][:80]}...")

            if classification == 'citation':
                print("  → Blacklisting")
                blacklist.add(chunk["text"][:100])
                chunks_to_remove.append(chunk_idx)

            elif classification == 'too_large':
                print("  → Re-splitting")
                new_chunks = resplit_chunk(chunk, max_size=400)
                chunks_to_remove.append(chunk_idx)
                chunks_to_add.extend(new_chunks)
                print(f"  → Split into {len(new_chunks)} chunks")

            else:
                print("  → OK, skipping")

    if not chunks_to_remove and not chunks_to_add:
        print("Nothing to update.")
        return

    # Remove bad chunks (work backwards so indices don't shift)
    for idx in sorted(set(chunks_to_remove), reverse=True):
        chunks.pop(idx)

    # Add new re-split chunks
    chunks.extend(chunks_to_add)

    # Rebuild index from scratch (simplest correct approach)
    print(f"\nRebuilding index: {len(chunks)} chunks total")
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts, show_progress_bar=True)
    embeddings = np.array(embeddings).astype("float32")

    dim = embeddings.shape[1]
    new_index = faiss.IndexFlatL2(dim)
    new_index.add(embeddings)

    # Save everything
    faiss.write_index(new_index, INDEX_PATH)
    with open(CHUNKS_PATH, "w") as f:
        json.dump(chunks, f)
    save_blacklist(blacklist)

    print(f"Index rebuilt: {new_index.ntotal} vectors")
    print(f"Removed: {len(chunks_to_remove)} chunks")
    print(f"Added: {len(chunks_to_add)} re-split chunks")
    print("── CYCLE COMPLETE ──────────────────────\n")

if __name__ == "__main__":
    run_improvement_cycle()