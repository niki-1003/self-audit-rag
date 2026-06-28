import os
import json
import re
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from cleaner import clean_text

load_dotenv()

DOCS_DIR = "docs"
CHUNK_SIZE = 800        # increased — paragraph chunks need more room
CHUNK_OVERLAP = 100
INDEX_PATH = "faiss_index.bin"
CHUNKS_PATH = "chunks.json"

# ── EXTRACTOR ────────────────────────────────────────────────────────────────

def extract_text(filepath):
    ext = os.path.splitext(filepath)[1].lower()
    if ext == ".txt":
        return _extract_txt(filepath)
    elif ext == ".pdf":
        return _extract_pdf(filepath)
    elif ext in (".html", ".htm"):
        return _extract_html(filepath)
    elif ext in (".png", ".jpg", ".jpeg"):
        return _extract_image(filepath)
    else:
        try:
            return _extract_txt(filepath)
        except:
            print(f"  ✗ Unsupported format: {filepath}")
            return ""

def _extract_txt(filepath):
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()

def _extract_pdf(filepath):
    try:
        from pypdf import PdfReader
        reader = PdfReader(filepath)
        pages = [page.extract_text() for page in reader.pages if page.extract_text()]
        return "\n\n".join(pages)
    except ImportError:
        print("  pypdf not installed. Run: pip install pypdf")
        return ""

def _extract_html(filepath):
    try:
        from bs4 import BeautifulSoup
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            soup = BeautifulSoup(f.read(), "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()
        return soup.get_text(separator="\n")
    except ImportError:
        print("  beautifulsoup4 not installed. Run: pip install beautifulsoup4")
        return ""

def _extract_image(filepath):
    try:
        import pytesseract
        from PIL import Image
        return pytesseract.image_to_string(Image.open(filepath))
    except ImportError:
        print("  pytesseract/Pillow not installed. Run: pip install pytesseract Pillow")
        return ""


# ── LOADER ───────────────────────────────────────────────────────────────────

def load_documents(docs_dir):
    docs = []
    supported = (".txt", ".pdf", ".html", ".htm", ".png", ".jpg", ".jpeg")
    for fname in os.listdir(docs_dir):
        if any(fname.endswith(ext) for ext in supported):
            filepath = os.path.join(docs_dir, fname)
            raw_text = extract_text(filepath)
            if raw_text.strip():
                cleaned = clean_text(raw_text)
                docs.append({"filename": fname, "text": cleaned})
                print(f"  ✓ {fname} — {len(cleaned)} chars after cleaning")
            else:
                print(f"  ✗ {fname} — extraction failed or empty")
    print(f"Loaded {len(docs)} documents")
    return docs

# ── CHUNKER ──────────────────────────────────────────────────────────────────

def chunk_text(text, filename, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    # Split on paragraph breaks first — respects natural content boundaries
    if '\n\n' in text:
        paragraphs = [p.strip() for p in text.split('\n\n') if len(p.strip()) > 40]
    else:
        paragraphs = [p.strip() for p in text.split('\n') if len(p.strip()) > 40]

    chunks = []
    current_chunk = ""

    for para in paragraphs:
        if len(current_chunk) + len(para) <= chunk_size:
            current_chunk += " " + para
        else:
            if current_chunk.strip():
                chunks.append({
                    "text": current_chunk.strip(),
                    "source": filename,
                    "start": 0
                })
            # carry overlap from end of previous chunk into the next
            current_chunk = current_chunk[-overlap:] + " " + para

    # Don't forget the last chunk
    if current_chunk.strip():
        chunks.append({
            "text": current_chunk.strip(),
            "source": filename,
            "start": 0
        })

    return chunks

# ── EMBEDDER + INDEX ──────────────────────────────────────────────────────────

def embed_chunks(chunks, model):
    texts = [c["text"] for c in chunks]
    print(f"Embedding {len(texts)} chunks...")
    embeddings = model.encode(texts, show_progress_bar=True)
    return np.array(embeddings).astype("float32")

def build_index(embeddings):
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    print(f"FAISS index built: {index.ntotal} vectors, dim={dim}")
    return index

# ── MAIN ──────────────────────────────────────────────────────────────────────

def main():
    print("Loading embedding model...")
    model = SentenceTransformer("BAAI/bge-base-en-v1.5")

    docs = load_documents(DOCS_DIR)
    all_chunks = []
    for doc in docs:
        chunks = chunk_text(doc["text"], doc["filename"])
        all_chunks.extend(chunks)
        print(f"  → {doc['filename']}: {len(chunks)} chunks")

    print(f"Total chunks: {len(all_chunks)}")

    embeddings = embed_chunks(all_chunks, model)
    index = build_index(embeddings)

    faiss.write_index(index, INDEX_PATH)
    with open(CHUNKS_PATH, "w") as f:
        json.dump(all_chunks, f)
    print(f"Saved index → {INDEX_PATH} and chunks → {CHUNKS_PATH}")

if __name__ == "__main__":
    main()