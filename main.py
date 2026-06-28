from sentence_transformers import SentenceTransformer
from retriever import load_index, query_rag
from auditor import audit_retrieval
from logger import init_db, log_query, get_stats
from improver import run_improvement_cycle

def main():
    init_db()
    query_count = 0
    print("Loading model and index...")
    model = SentenceTransformer("BAAI/bge-base-en-v1.5")
    index, chunks = load_index()
    print(f"Ready. Index has {index.ntotal} vectors from {len(chunks)} chunks.\n")

    while True:
        query = input("Ask a question (or 'stats' / 'quit'): ").strip()
        if query.lower() in ("quit", "q", "exit"):
            break
        if not query:
            continue
        if query.lower() == "stats":
            s = get_stats()
            print(f"\nTotal queries: {s['total']}")
            print(f"Average audit score: {s['avg_score']} / 5")
            print(f"Flagged (score <= 2): {s['flagged']}\n")
            continue

        result = query_rag(query, index, chunks, model)

        print("\n── ANSWER ──────────────────────────────")
        print(result["answer"])

        print("\n── SELF-AUDIT ──────────────────────────")
        audit = audit_retrieval(query, result["retrieved_chunks"], result["answer"])
        print(f"Score: {audit['score']} / 5")
        print(f"Reason: {audit['reason']}")
        if audit['score'] <= 2:
            print("FLAGGED — retrieval quality too low")

        log_query(query, result["answer"], result["retrieved_chunks"], audit)
        query_count += 1
        if query_count % 5 == 0:
            print("\nRunning automatic improvement cycle...")
            run_improvement_cycle(model=model)
            # Reload index after improvement
            index, chunks = load_index()
            print(f"Index reloaded: {index.ntotal} vectors\n")
        if query.lower() == "improve":
            run_improvement_cycle(model=model)
            index, chunks = load_index()
            print(f"Index reloaded: {index.ntotal} vectors\n")
            continue

        print("\n── RETRIEVED CHUNKS ────────────────────")
        for i, chunk in enumerate(result["retrieved_chunks"], 1):
            print(f"\nChunk {i} | Source: {chunk['source']} | L2 score: {chunk['score']:.2f}")
            print(chunk["text"][:200] + "...")

        print("\n" + "─" * 44 + "\n")

if __name__ == "__main__":
    main()