"""
Core RAG pipeline utilities:
  - PDF/TXT document loading
  - Text chunking via LangChain RecursiveCharacterTextSplitter
  - Embedding generation via gemini-embedding-001
  - FAISS cosine-similarity index (build + search)
  - Answer generation with inline citations via Gemini
"""

import os
import io
import time
import numpy as np
import faiss
from typing import List, Tuple

from google import genai
from google.genai import types
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv

load_dotenv()

# Model constants
EMBED_MODEL = "gemini-embedding-001"
LLM_MODEL   = "gemini-3.1-flash-lite-preview"

# Lazy singleton client
_client: genai.Client | None = None

def get_client() -> genai.Client:
    global _client
    if _client is None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GEMINI_API_KEY not found. "
                "Create a .env file with GEMINI_API_KEY=your_key_here"
            )
        _client = genai.Client(api_key=api_key)
    return _client


# Document Loading
def load_pdf(file_bytes: bytes) -> str:
    """Extract plain text from a PDF byte stream."""
    import pypdf
    reader = pypdf.PdfReader(io.BytesIO(file_bytes))
    pages = []
    for page in reader.pages:
        text = page.extract_text()
        if text and text.strip():
            pages.append(text.strip())
    return "\n\n".join(pages)


def load_txt(file_bytes: bytes) -> str:
    """Decode text file bytes to string."""
    return file_bytes.decode("utf-8", errors="ignore")


# Text Chunking
def chunk_text(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> List[str]:
    """
    Split document text into overlapping chunks using LangChain's
    RecursiveCharacterTextSplitter.

    The splitter tries to keep natural boundaries (paragraphs → sentences → words)
    before hard-cutting at character level, which preserves readability.
    """
    if not text or not text.strip():
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""],
    )
    chunks = splitter.split_text(text)
    # Remove any empty or whitespace-only chunks
    return [c.strip() for c in chunks if c.strip()]


# Embedding Generation
def embed_texts(
    texts: List[str],
    task_type: str = "RETRIEVAL_DOCUMENT",
    batch_size: int = 20,
) -> List[List[float]]:
    """
    Embed a list of texts using gemini-embedding-001.

    task_type options:
      - "RETRIEVAL_DOCUMENT" : for indexing document chunks
      - "RETRIEVAL_QUERY"    : for embedding user queries
      - "SEMANTIC_SIMILARITY": for general similarity tasks
    
    Batches requests to stay within API rate limits.
    """
    client = get_client()
    all_embeddings: List[List[float]] = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        result = client.models.embed_content(
            model=EMBED_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(task_type=task_type),
        )
        all_embeddings.extend([e.values for e in result.embeddings])

        # Light throttle between batches for free-tier rate limits
        if i + batch_size < len(texts):
            time.sleep(0.3)

    return all_embeddings


# FAISS Vector Index
def build_faiss_index(embeddings: List[List[float]]) -> faiss.Index:
    """
    Build a cosine-similarity FAISS index.

    Strategy: normalize all vectors to unit length, then use IndexFlatIP
    (inner product). Dot product of two unit vectors equals cosine similarity.
    Score range: [-1, 1] — higher is more similar.
    """
    arr = np.array(embeddings, dtype="float32")
    faiss.normalize_L2(arr)                         # in-place normalization
    index = faiss.IndexFlatIP(arr.shape[1])         # inner-product index
    index.add(arr)
    return index


def retrieve_chunks(
    query: str,
    index: faiss.Index,
    chunks: List[str],
    k: int = 5,
) -> List[Tuple[str, float, int]]:
    """
    Embed the query and retrieve the top-k most similar chunks.

    Returns:
        List of (chunk_text, similarity_score, 1-based_chunk_number)
        sorted by similarity (highest first).
    """
    client = get_client()

    # Embed query with RETRIEVAL_QUERY task type
    result = client.models.embed_content(
        model=EMBED_MODEL,
        contents=[query],
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
    )
    q_vec = np.array([result.embeddings[0].values], dtype="float32")
    faiss.normalize_L2(q_vec)

    # Search FAISS
    k_actual = min(k, len(chunks))
    scores, indices = index.search(q_vec, k_actual)

    retrieved = []
    for score, idx in zip(scores[0], indices[0]):
        if idx != -1:
            retrieved.append((chunks[int(idx)], float(score), int(idx) + 1))

    return retrieved  # already sorted by score descending


# Answer Generation
def generate_answer(
    query: str,
    retrieved_chunks: List[Tuple[str, float, int]],
) -> str:
    """
    Generate a cited answer using Gemini.

    The LLM is instructed to:
    - Use ONLY the provided context (no hallucination)
    - Add inline citations [1], [2] after every claim
    - Admit when information is absent from the document
    """
    client = get_client()

    # Format context with numbered references
    context_parts = []
    for i, (chunk_text, _score, _orig_num) in enumerate(retrieved_chunks, start=1):
        context_parts.append(f"[{i}]\n{chunk_text}")
    context_str = "\n\n---\n\n".join(context_parts)

    prompt = f"""You are a precise document-answering assistant.

RULES:
1. Answer ONLY using the context chunks below — never add outside knowledge.
2. After EVERY factual claim, add an inline citation like [1] or [2][3] matching the chunk number.
3. If the same point is supported by multiple chunks, cite all of them: [1][2].
4. If the answer is NOT found in the context, respond exactly:
   "I cannot find this information in the provided document."

CONTEXT:
{context_str}

QUESTION: {query}

ANSWER (with inline citations):"""

    response = client.models.generate_content(
        model=LLM_MODEL,
        contents=[prompt],
        config=types.GenerateContentConfig(
            temperature=0.1,
            max_output_tokens=1024
        ),
    )
    return response.text