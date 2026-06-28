import os

import streamlit as st
import sqlite3
import json
import pandas as pd
from sentence_transformers import SentenceTransformer
from retriever import load_index, query_rag
from auditor import audit_retrieval
from logger import init_db, log_query, get_stats
from improver import run_improvement_cycle

st.set_page_config(
    page_title="Self-Audit RAG",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
[data-testid="stSidebar"] { background: #0f0f0f; border-right: 1px solid #222; }
[data-testid="stSidebar"] * { color: #ccc !important; }
.metric-card { background: #111; border: 1px solid #222; border-radius: 10px; padding: 1rem; }
.score-high { color: #4ade80; font-weight: 600; }
.score-mid  { color: #facc15; font-weight: 600; }
.score-low  { color: #f87171; font-weight: 600; }
.chunk-box { background: #111; border-left: 3px solid #333; padding: 0.75rem 1rem;
             border-radius: 0 8px 8px 0; margin: 0.5rem 0; font-size: 0.85rem; }
.chunk-box.relevant { border-left-color: #4ade80; }
.chunk-box.irrelevant { border-left-color: #f87171; }
div[data-testid="stExpander"] { background: #111; border: 1px solid #222; border-radius: 8px; }
</style>
""", unsafe_allow_html=True)

# ── Load model and index (cached so it only loads once) ───────────────────────
@st.cache_resource
def load_resources():
    # Build index if it doesn't exist (first run on cloud)
    if not os.path.exists("faiss_index.bin") or not os.path.exists("chunks.json"):
        st.info("Building index for the first time... this takes 2-3 minutes.")
        import subprocess
        subprocess.run(["python", "ingest.py"], check=True)
    
    model = SentenceTransformer("BAAI/bge-base-en-v1.5")
    index, chunks = load_index()
    init_db()
    return model, index, chunks

model, index, chunks = load_resources()


# ── Sidebar navigation ────────────────────────────────────────────────────────
st.sidebar.title("Self-Audit RAG")
st.sidebar.caption("Retrieval intelligence system")
st.sidebar.divider()

page = st.sidebar.radio(
    "Navigate",
    ["Query", "Analytics", "Flagged queries", "Improve index", "Live demo"],
    label_visibility="collapsed"
)
# ── QUERY PAGE ────────────────────────────────────────────────────────────────
if page == "Query":
    st.title("Ask your documents")
    st.caption("Every query is automatically scored for retrieval quality.")

    query = st.text_input(
        "Your question",
        placeholder="e.g. What are the limitations of large language models?",
        label_visibility="collapsed"
    )

    col1, col2 = st.columns([1, 5])
    ask = col1.button("Ask →", use_container_width=True)
    top_k = col2.slider("Chunks to retrieve", 3, 15, 10, label_visibility="collapsed")

    if ask and query:
        with st.spinner("Retrieving and generating..."):
            result = query_rag(query, index, chunks, model, top_k=top_k)

        with st.spinner("Auditing retrieval quality..."):
            audit = audit_retrieval(query, result["retrieved_chunks"], result["answer"])

        log_query(query, result["answer"], result["retrieved_chunks"], audit)

        score = audit.get("score", 0)
        score_color = "score-high" if score >= 4 else "score-mid" if score == 3 else "score-low"
        score_label = "Excellent" if score >= 4 else "Partial" if score == 3 else "Poor — flagged"

        st.divider()
        col_ans, col_score = st.columns([3, 1])

        with col_ans:
            st.subheader("Answer")
            st.write(result["answer"])

        with col_score:
            st.subheader("Audit score")
            st.markdown(f'<p class="{score_color}" style="font-size:2.5rem">{score}/5</p>', unsafe_allow_html=True)
            st.caption(score_label)
            st.caption(audit.get("reason", ""))
            if score <= 2:
                st.error("⚠ Retrieval flagged")

        st.divider()
        st.subheader("Retrieved chunks")
        for i, chunk in enumerate(result["retrieved_chunks"], 1):
            relevance = "relevant" if i <= audit.get("used_chunks", 1) else "irrelevant"
            with st.expander(f"Chunk {i} — {chunk['source']} — L2: {chunk['score']:.3f}"):
                st.markdown(f'<div class="chunk-box {relevance}">{chunk["text"][:500]}</div>',
                            unsafe_allow_html=True)
    # ── ANALYTICS PAGE ────────────────────────────────────────────────────────────
elif page == "Analytics":
    st.title("Retrieval analytics")

    stats = get_stats()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total queries", stats["total"])
    c2.metric("Avg audit score", f"{stats['avg_score']} / 5" if stats['avg_score'] else "—")
    c3.metric("Flagged queries", stats["flagged"])
    c4.metric("Index size", len(chunks))

    st.divider()

    conn = sqlite3.connect("audit_log.db")
    df = pd.read_sql("SELECT * FROM query_log ORDER BY id DESC", conn)
    conn.close()

    if df.empty:
        st.info("No queries logged yet. Ask some questions first.")
    else:
        col_chart, col_dist = st.columns(2)

        with col_chart:
            st.subheader("Score over time")
            chart_df = df[["id", "audit_score"]].dropna()
            chart_df["audit_score"] = chart_df["audit_score"].astype(int)
            st.line_chart(chart_df.set_index("id")["audit_score"], height=200)

        with col_dist:
            st.subheader("Score distribution")
            dist = df["audit_score"].value_counts().reindex([1,2,3,4,5], fill_value=0).sort_index()
            st.bar_chart(dist, height=200)

        st.divider()
        st.subheader("All queries")
        display_df = df[["timestamp", "question", "audit_score", "audit_reason"]].copy()
        display_df.columns = ["Time", "Question", "Score", "Reason"]
        display_df["Time"] = pd.to_datetime(display_df["Time"]).dt.strftime("%H:%M:%S")
        st.dataframe(display_df, use_container_width=True, hide_index=True)

# ── FLAGGED PAGE ──────────────────────────────────────────────────────────────
elif page == "Flagged queries":
    st.title("Flagged queries")
    st.caption("Queries where retrieval quality scored 3 or below.")

    conn = sqlite3.connect("audit_log.db")
    df = pd.read_sql(
        "SELECT * FROM query_log WHERE audit_score <= 3 ORDER BY audit_score ASC",
        conn
    )
    conn.close()
    df = df.drop_duplicates(subset=["question"], keep="first")

    if df.empty:
        st.success("No flagged queries. Retrieval quality looks good.")
    else:
        for _, row in df.iterrows():
            score = int(row["audit_score"]) if row["audit_score"] else 0
            color = "#f87171" if score <= 2 else "#facc15"
            with st.expander(f"[{score}/5] {row['question'][:80]}"):
                st.markdown(f"**Score:** <span style='color:{color}'>{score}/5</span>",
                            unsafe_allow_html=True)
                st.write(f"**Reason:** {row['audit_reason']}")
                st.write(f"**Answer:** {row['answer']}")
                if row["weakest_chunk"]:
                    st.caption(f"Weakest chunk: {row['weakest_chunk']}")
    # ── IMPROVE PAGE ──────────────────────────────────────────────────────────────
elif page == "Improve index":
    st.title("Improve index")
    st.caption("Automatically remove citation noise and re-split oversized chunks.")

    stats = get_stats()
    st.info(f"{stats['flagged']} flagged queries in the log. Run the improvement cycle to fix them.")

    conn = sqlite3.connect("audit_log.db")
    flagged_count = pd.read_sql(
        "SELECT COUNT(*) as n FROM query_log WHERE audit_score <= 3", conn
    ).iloc[0]["n"]
    conn.close()

    if st.button("Run improvement cycle →", use_container_width=False):
        with st.spinner("Analyzing flagged chunks..."):
            import io, sys
            # Capture printed output from improver
            captured = io.StringIO()
            sys.stdout = captured
            run_improvement_cycle(model=model)
            sys.stdout = sys.__stdout__
            output = captured.getvalue()

        st.success("Improvement cycle complete.")
        st.code(output, language="text")

        # Reload index after improvement
        new_index, new_chunks = load_index()
        st.metric("New index size", new_index.ntotal,
                  delta=new_index.ntotal - len(chunks))
        st.info("Reload the page to use the updated index.")
    # ── LIVE DEMO PAGE ────────────────────────────────────────────────────────────
elif page == "Live demo":
    st.title("Live demo")
    st.caption("Watch the self-audit system detect and fix poor retrieval in real time.")

    st.divider()

    # ── Step 1: Pick a hard question ─────────────────────────────────────────
    st.subheader("Step 1 — Pick a challenging question")
    st.write("These questions are hard because the answer lives in the documents "
             "but isn't labeled with an obvious keyword match.")

    demo_questions = [
    "What are the limitations of Large Language Models?",
    "How does backpropagation work?",
    "What is the difference between GPT and BERT?",
    "How do attention mechanisms work in transformers?",
    "What is gradient descent?",
    "Explain the vanishing gradient problem",
]

    demo_q = st.selectbox("Choose a question", demo_questions)
    st.divider()

    # ── Step 2: Run BEFORE query ──────────────────────────────────────────────
    st.subheader("Step 2 — Retrieve with current index")

    if st.button("Run query →", use_container_width=False):
        st.session_state["demo_q"] = demo_q

        with st.spinner("Retrieving and generating..."):
            result_before = query_rag(demo_q, index, chunks, model, top_k=10)

        with st.spinner("Auditing..."):
            audit_before = audit_retrieval(
                demo_q, result_before["retrieved_chunks"], result_before["answer"]
            )

        log_query(demo_q, result_before["answer"],
                  result_before["retrieved_chunks"], audit_before)

        st.session_state["result_before"] = result_before
        st.session_state["audit_before"] = audit_before

    if "result_before" in st.session_state:
        result_before = st.session_state["result_before"]
        audit_before = st.session_state["audit_before"]
        score_before = audit_before.get("score", 0)
        color_before = "score-high" if score_before >= 4 else \
                       "score-mid" if score_before == 3 else "score-low"

        col1, col2 = st.columns([3, 1])
        with col1:
            st.write("**Answer:**", result_before["answer"])
            with st.expander("See retrieved chunks"):
                for i, c in enumerate(result_before["retrieved_chunks"][:5], 1):
                    st.caption(f"Chunk {i} | {c['source']} | L2: {c['score']:.3f}")
                    st.text(c["text"][:200] + "...")
        with col2:
            st.markdown(
                f'<p class="{color_before}" style="font-size:3rem;margin:0">'
                f'{score_before}/5</p>',
                unsafe_allow_html=True
            )
            st.caption("Before improvement")
            st.caption(audit_before.get("reason", ""))

        st.divider()

        # ── Step 3: Run improvement cycle ────────────────────────────────────
        st.subheader("Step 3 — Run the improvement cycle")
        st.write("The system analyzes flagged chunks, classifies them as citation "
                 "noise or oversized, and automatically fixes them.")

        if st.button("Improve index →", use_container_width=False):
            with st.spinner("Running improvement cycle..."):
                import io, sys
                captured = io.StringIO()
                sys.stdout = captured
                run_improvement_cycle(model=model)
                sys.stdout = sys.__stdout__
                output = captured.getvalue()

            new_index, new_chunks = load_index()
            st.session_state["new_index"] = new_index
            st.session_state["new_chunks"] = new_chunks
            st.session_state["cycle_output"] = output
            st.success("Improvement cycle complete.")

        if "cycle_output" in st.session_state:
            with st.expander("See what changed"):
                st.code(st.session_state["cycle_output"], language="text")

            st.divider()

            # ── Step 4: Run AFTER query ───────────────────────────────────────
            st.subheader("Step 4 — Retrieve with improved index")

            if st.button("Run query again →", use_container_width=False):
                new_index = st.session_state["new_index"]
                new_chunks = st.session_state["new_chunks"]
                q = st.session_state.get("demo_q", demo_q)

                with st.spinner("Retrieving with improved index..."):
                    result_after = query_rag(
                        q, new_index, new_chunks, model, top_k=10
                    )

                with st.spinner("Auditing..."):
                    audit_after = audit_retrieval(
                        q, result_after["retrieved_chunks"], result_after["answer"]
                    )

                st.session_state["result_after"] = result_after
                st.session_state["audit_after"] = audit_after

            if "result_after" in st.session_state:
                result_after = st.session_state["result_after"]
                audit_after = st.session_state["audit_after"]
                score_after = audit_after.get("score", 0)
                score_before = st.session_state["audit_before"].get("score", 0)
                delta = score_after - score_before
                color_after = "score-high" if score_after >= 4 else \
                              "score-mid" if score_after == 3 else "score-low"

                col1, col2 = st.columns([3, 1])
                with col1:
                    st.write("**Answer:**", result_after["answer"])
                    with st.expander("See retrieved chunks"):
                        for i, c in enumerate(result_after["retrieved_chunks"][:5], 1):
                            st.caption(f"Chunk {i} | {c['source']} | L2: {c['score']:.3f}")
                            st.text(c["text"][:200] + "...")
                with col2:
                    st.markdown(
                        f'<p class="{color_after}" style="font-size:3rem;margin:0">'
                        f'{score_after}/5</p>',
                        unsafe_allow_html=True
                    )
                    st.caption("After improvement")
                    st.caption(audit_after.get("reason", ""))

                st.divider()

                # ── Step 5: The money shot ────────────────────────────────────
                st.subheader("Step 5 — Before vs after")

                m1, m2, m3 = st.columns(3)
                m1.metric("Score before", f"{score_before}/5")
                m2.metric("Score after", f"{score_after}/5",
                          delta=f"+{delta}" if delta > 0 else str(delta))
                m3.metric("Improvement",
                          f"{delta} point{'s' if abs(delta) != 1 else ''}",
                          delta="Better" if delta > 0 else "Same")

                if delta > 0:
                    st.success(f"Retrieval quality improved by {delta} point(s) "
                               f"on the same question after the improvement cycle.")
                elif delta == 0:
                    st.info("Score unchanged — the index was already clean for this query.")
                else:
                    st.warning("Score dropped — try running the cycle again or "
                               "ask a different question.")