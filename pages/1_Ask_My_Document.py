"""
Full RAG pipeline page:
  Upload PDF or TXT → chunk → embed → FAISS index → query → cited answer
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st

from utils.rag_utils import (
    load_pdf,
    load_txt,
    chunk_text,
    embed_texts,
    build_faiss_index,
    retrieve_chunks,
    generate_answer,
)

# Page config
st.set_page_config(
    page_title="Ask My Document",
    page_icon="📄",
    layout="wide",
)

st.title("Ask My Document")
st.caption("Upload a PDF or TXT file — the app embeds it and answers your questions with cited sources.")

# Sidebar: Configuration
with st.sidebar:
    st.header("⚙️ RAG Configuration")

    chunk_size = st.slider(
        "Chunk Size (chars)",
        min_value=300,
        max_value=2000,
        value=1000,
        step=100,
        help="Larger chunks = more context per retrieval; smaller = more precise targeting.",
    )
    chunk_overlap = st.slider(
        "Chunk Overlap (chars)",
        min_value=0,
        max_value=500,
        value=200,
        step=50,
        help="Overlap prevents losing context at chunk boundaries.",
    )
    top_k = st.slider(
        "Top-K Chunks to Retrieve",
        min_value=1,
        max_value=10,
        value=5,
        help="How many chunks are injected into the LLM prompt.",
    )

    st.divider()
    st.markdown("""
**Pipeline at a glance:**
1. Parse document
2. Split into chunks
3. Embed with Gemini
4. Store in FAISS
5. Embed your query
6. Retrieve top-K chunks
7. Generate cited answer
    """)
    st.divider()
    st.caption("Models used:")
    st.caption("• Embedding: `gemini-embedding-001`")
    st.caption("• LLM: `gemini-3.1-flash-lite-preview`")


# File Upload
uploaded_file = st.file_uploader(
    "Upload your document",
    type=["pdf", "txt"],
    help="Supported formats: PDF, plain text (.txt)",
)

if not uploaded_file:
    # Show instructions when nothing is uploaded
    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.info("**Step 1**\nUpload a PDF or TXT document above")
    with col2:
        st.info("**Step 2**\nWait for the document to be processed (shows progress)")
    with col3:
        st.info("**Step 3**\nType your question and get an answer with citations [1][2]")
    st.stop()


# Document Processing
# Using a compound key so changing config triggers re-processing
file_key = f"{uploaded_file.name}::{uploaded_file.size}::{chunk_size}::{chunk_overlap}"

if st.session_state.get("processed_key") != file_key:
    st.markdown("---")

    # Progress placeholders
    status_box   = st.empty()
    progress_bar = st.progress(0)
    log          = st.empty()

    try:
        # 1. Load
        status_box.info("📖 Reading document...")
        log.caption(f"File: **{uploaded_file.name}**  |  Size: {uploaded_file.size / 1024:.1f} KB")
        raw_bytes = uploaded_file.read()

        if uploaded_file.type == "application/pdf" or uploaded_file.name.endswith(".pdf"):
            text = load_pdf(raw_bytes)
        else:
            text = load_txt(raw_bytes)

        if not text.strip():
            status_box.error("Could not extract text from the document. Try a different file.")
            st.stop()

        progress_bar.progress(20)

        # 2. Chunk
        status_box.info("Splitting into chunks...")
        chunks = chunk_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

        if not chunks:
            status_box.error("Document produced no chunks after splitting.")
            st.stop()

        log.caption(
            f"File: **{uploaded_file.name}**  |  "
            f"Chars: {len(text):,}  |  "
            f"Chunks: {len(chunks)}"
        )
        progress_bar.progress(35)

        # 3. Embed (batched, with progress)
        status_box.info(f"Generating embeddings for {len(chunks)} chunks...")
        batch_size = 20
        all_embeddings = []

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            embs  = embed_texts(batch, task_type="RETRIEVAL_DOCUMENT")
            all_embeddings.extend(embs)
            frac = 35 + int(50 * min((i + batch_size) / len(chunks), 1.0))
            progress_bar.progress(frac)

        # 4. Build FAISS index
        status_box.info("Building FAISS vector index...")
        index = build_faiss_index(all_embeddings)
        progress_bar.progress(100)

        # Store in session state
        st.session_state.processed_key = file_key
        st.session_state.doc_chunks    = chunks
        st.session_state.faiss_index   = index
        st.session_state.doc_name      = uploaded_file.name

        status_box.success(
            f"**{uploaded_file.name}** processed — "
            f"**{len(chunks)} chunks** indexed and ready."
        )
        log.empty()
        progress_bar.empty()

    except Exception as e:
        status_box.error(f"Processing failed: {e}")
        st.stop()

else:
    # Already processed
    n_chunks = len(st.session_state.doc_chunks)
    st.success(
        f"**{st.session_state.doc_name}** is ready — "
        f"**{n_chunks} chunks** in FAISS index."
    )


if "query_input" not in st.session_state:
    st.session_state.query_input = ""

def set_query(q):
    st.session_state.query_input = q

st.markdown("---")
st.subheader("💬 Ask a Question")

examples = [
    "What is the main topic of this document?",
    "Summarise the key points in 3 sentences.",
    "What conclusions or recommendations are made?",
    "What data or statistics are mentioned?",
    "Who are the key people or organisations mentioned?",
]

st.markdown("**Try one of these:**")

cols = st.columns(len(examples))

for i, ex in enumerate(examples):
    with cols[i]:
        st.button(
            ex,
            on_click=set_query,
            args=(ex,),
            key=f"chip_{i}",
            use_container_width=True,
        )

query = st.text_input(
    "Your question:",
    placeholder="Ask anything about your document...",
    key="query_input",
)

if not query:
    st.stop()

st.write(f"🔍 You asked: {query}")

# Retrieval & Generation
with st.spinner("🔍 Retrieving relevant chunks..."):
    retrieved = retrieve_chunks(
        query=query,
        index=st.session_state.faiss_index,
        chunks=st.session_state.doc_chunks,
        k=top_k,
    )

with st.spinner("🤖 Generating answer..."):
    answer = generate_answer(query, retrieved)


# Display Answer
st.markdown("---")

# Answer box
st.markdown("### 💡 Answer")
answer_container = st.container()
with answer_container:
    st.markdown(answer)

# Display Sources
st.markdown("---")
st.markdown("### Retrieved Source Chunks")
st.caption(
    f"Showing top {len(retrieved)} chunks by cosine similarity. "
    "Citation numbers [1], [2], ... match the answer above."
)

for i, (chunk_text_val, score, orig_chunk_num) in enumerate(retrieved, start=1):
    # Score bar: map [-1,1] cosine range to a friendlier display
    score_pct = int(score * 100)
    score_color = (
        "🟢" if score >= 0.75 else
        "🟡" if score >= 0.55 else
        "🔴"
    )

    with st.expander(
        f"{score_color} [{i}]  Similarity: {score:.4f} ({score_pct}%)  "
        f"— Original Chunk #{orig_chunk_num}",
        expanded=(i == 1),   # auto-expand the top result
    ):
        # Similarity progress bar
        st.progress(
            min(max(score, 0.0), 1.0),
            text=f"Cosine similarity: {score:.4f}",
        )
        st.markdown("**Chunk text:**")
        st.markdown(
            f"""<div style="
                background:#1a1a2e;
                border-left: 3px solid #667eea;
                padding: 0.8rem 1rem;
                border-radius: 4px;
                font-size: 0.92rem;
                line-height: 1.6;
                color: #ddd;
            ">{chunk_text_val}</div>""",
            unsafe_allow_html=True,
        )
        st.caption(f"Original document position: chunk #{orig_chunk_num} of {len(st.session_state.doc_chunks)}")