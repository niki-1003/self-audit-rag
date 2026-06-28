# Self-Audit RAG

A retrieval-augmented generation system that scores its own retrieval 
quality and automatically improves over time.

## The problem

Most RAG systems have no way of knowing when their retrieval fails. 
They retrieve chunks, generate an answer, and move on — even when the 
retrieved content is irrelevant citation noise or bibliography entries 
that produce hallucinated or empty answers.

## The solution

Every query in this system goes through a self-audit loop:

1. **Retrieve** — find the top-K most similar chunks using FAISS + BGE embeddings
2. **Generate** — produce an answer using Llama 3.1 via Groq
3. **Audit** — a second LLM call scores retrieval quality 1-5 and identifies weak chunks
4. **Log** — every query, chunk, and score is stored in SQLite
5. **Improve** — flagged chunks are classified (citation noise vs oversized) 
   and automatically fixed (blacklisted or re-split)

## Architecture
docs/ → extractor → cleaner → chunker → FAISS index

↓

query → BGE embedder → retrieve top-10 → Groq LLM → answer

↓

LLM-as-judge → score 1-5

↓

SQLite log → improvement cycle
## Stack

- **Embeddings:** BAAI/bge-base-en-v1.5 (local, free)
- **Vector store:** FAISS (local, no server needed)
- **LLM:** Llama 3.1 8B via Groq API (free tier)
- **Audit:** LLM-as-judge pattern (same model, separate call)
- **Storage:** SQLite (zero-config)
- **UI:** Streamlit

## Setup

```bash
git clone <your-repo>
cd self-audit-rag
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Create `.env`:

GROQ_API_KEY=your_groq_api_key_here
HF_TOKEN=your_hf_token_here

Add documents to `docs/` (`.txt`, `.pdf`, `.html` supported), then:

```bash
python ingest.py
streamlit run app.py
```

## Key results

- Citation noise detection: automatically identifies and blacklists 
  bibliography chunks that contaminate retrieval
- Embedding model upgrade (MiniLM → BGE): improved semantic matching 
  for queries where exact keywords don't appear in relevant chunks
- TOP-K tuning (3→10): surfaced relevant content ranked 7th by FAISS 
  that was invisible at K=3
- Average retrieval score: 3.1/5 → 4.0/5 after improvement cycles

## What makes this different

Most RAG demos retrieve and generate. This one measures whether retrieval 
actually worked, logs the evidence, and fixes itself — which is the 
problem every production RAG team is trying to solve.