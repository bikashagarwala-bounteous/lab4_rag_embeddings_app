import streamlit as st

st.set_page_config(
    page_title="RAG & Embeddings Lab",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Styles
st.markdown("""
<style>
    .hero-title {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 0.2rem;
    }
    .hero-sub {
        font-size: 1.1rem;
        color: #888;
        margin-bottom: 2rem;
    }
    .card {
        background: #1a1a2e;
        border: 1px solid #2d2d4e;
        border-radius: 16px;
        padding: 1.8rem;
        margin-bottom: 1rem;
        transition: border-color 0.2s;
    }
    .card:hover { border-color: #667eea; }
    .card-title {
        font-size: 1.3rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }
    .card-desc { color: #aaa; font-size: 0.95rem; line-height: 1.6; }
    .badge {
        display: inline-block;
        background: #667eea22;
        color: #667eea;
        border: 1px solid #667eea44;
        border-radius: 20px;
        padding: 2px 12px;
        font-size: 0.78rem;
        margin: 3px 2px;
    }
    .step {
        display: flex;
        gap: 1rem;
        margin-bottom: 0.8rem;
        align-items: flex-start;
    }
    .step-num {
        background: #667eea;
        color: white;
        border-radius: 50%;
        width: 28px;
        height: 28px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 0.8rem;
        font-weight: bold;
        flex-shrink: 0;
    }
    .step-text { color: #ccc; font-size: 0.92rem; padding-top: 4px; }
    hr.divider { border: none; border-top: 1px solid #2d2d4e; margin: 2rem 0; }
</style>
""", unsafe_allow_html=True)

# Hero
st.markdown('<div class="hero-title">RAG & Embeddings Lab</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-sub">Powered by Google Gemini — Ask your documents anything, '
    'then see how AI understands language in 3D.</div>',
    unsafe_allow_html=True,
)

# Page Cards
col1, col2 = st.columns(2, gap="large")

with col1:
    st.markdown("""
<div class="card">
    <div class="card-title">Ask My Document</div>
    <div class="card-desc">
        Upload a <b>PDF or TXT</b> file and ask questions about it. The app chunks 
        your document, embeds every chunk with Gemini, stores them in a FAISS vector 
        database, and retrieves the most relevant context to answer your question — 
        with <b>inline citations [1][2]</b> in the answer.
    </div>
    <br>
    <span class="badge">RAG Pipeline</span>
    <span class="badge">FAISS Search</span>
    <span class="badge">Cited Answers</span>
    <span class="badge">Gemini Flash</span>
</div>
""", unsafe_allow_html=True)

    st.markdown("""
    **How it works:**
    1. Upload PDF or TXT
    2. Document → chunks (configurable size & overlap)
    3. Chunks → Gemini embeddings → stored in FAISS
    4. Your question → embedded → top-K similar chunks retrieved
    5. Retrieved chunks + question → Gemini → answer with `[1]`, `[2]` citations
    """)

with col2:
    st.markdown("""
<div class="card">
    <div class="card-title">Embeddings Visualization</div>
    <div class="card-desc">
        Watch how Gemini places <b>64 real-world items</b> (animals, food, places) 
        in semantic space. Similar items naturally cluster together. Choose between 
        <b>PCA</b> and <b>t-SNE</b>, toggle 2D/3D, filter categories, and 
        see variance-explained charts to understand what the model learned.
    </div>
    <br>
    <span class="badge">PCA</span>
    <span class="badge">t-SNE</span>
    <span class="badge">3D Plotly</span>
    <span class="badge">7 Categories</span>
</div>
""", unsafe_allow_html=True)

    st.markdown("""
    **What you'll see:**
    1. Lions and Tigers cluster together (Mammals)
    2. Sharks and Jellyfish cluster together (Aquatic)
    3. Eiffel Tower and Taj Mahal cluster together (Landmarks)
    4. Food far away from Animals — semantically different
    5. PCA shows global structure; t-SNE reveals tight local clusters
    """)

# Divider
st.markdown('<hr class="divider">', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.caption("Built with Google Gemini + Streamlit")
    st.caption("Model: gemini-3.1-flash-lite-preview + gemini-embedding-001")