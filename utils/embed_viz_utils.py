"""
Utilities for the Embeddings Visualization page:
  - Canonical 64-item dataset across 7 subcategories
  - Batch embedding generation via gemini-embedding-001
  - PCA dimensionality reduction (returns variance explained)
  - t-SNE dimensionality reduction
  - Coordinates DataFrame builder
  - Shared color palette (spec-defined)
"""

import os
import time
import numpy as np
import pandas as pd
from typing import List, Tuple

from google import genai
from google.genai import types
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from dotenv import load_dotenv

load_dotenv()

# Model constant
EMBED_MODEL = "gemini-embedding-001"

# Color palette
COLOR_MAP: dict[str, str] = {
    "Mammals":    "#FF6B6B",   # warm red
    "Reptiles":   "#4ECDC4",   # teal
    "Aquatic":    "#45B7D1",   # sky blue
    "Fruits":     "#FFB347",   # orange
    "Vegetables": "#95E77D",   # lime green
    "Landmarks":  "#B19CD9",   # soft purple
    "Geographic": "#D2691E",   # earth brown
}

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


# Dataset
def get_dataset() -> pd.DataFrame:
    """
    Returns the canonical 64-item dataset as a DataFrame with columns:
        Item | Category | Subcategory
    """
    rows = [
        # Animals: Mammals
        ("Lion",      "Animals", "Mammals"),
        ("Tiger",     "Animals", "Mammals"),
        ("Elephant",  "Animals", "Mammals"),
        ("Dog",       "Animals", "Mammals"),
        ("Cat",       "Animals", "Mammals"),
        ("Bear",      "Animals", "Mammals"),
        ("Whale",     "Animals", "Mammals"),
        ("Horse",     "Animals", "Mammals"),
        ("Zebra",     "Animals", "Mammals"),
        ("Giraffe",   "Animals", "Mammals"),

        # Animals: Reptiles
        ("Snake",     "Animals", "Reptiles"),
        ("Crocodile", "Animals", "Reptiles"),
        ("Lizard",    "Animals", "Reptiles"),
        ("Turtle",    "Animals", "Reptiles"),
        ("Iguana",    "Animals", "Reptiles"),
        ("Python",    "Animals", "Reptiles"),
        ("Cobra",     "Animals", "Reptiles"),
        ("Alligator", "Animals", "Reptiles"),

        # Animals: Aquatic
        ("Shark",     "Animals", "Aquatic"),
        ("Dolphin",   "Animals", "Aquatic"),
        ("Fish",      "Animals", "Aquatic"),
        ("Octopus",   "Animals", "Aquatic"),
        ("Starfish",  "Animals", "Aquatic"),
        ("Jellyfish", "Animals", "Aquatic"),
        ("Crab",      "Animals", "Aquatic"),
        ("Squid",     "Animals", "Aquatic"),

        # Food: Fruits
        ("Apple",       "Food", "Fruits"),
        ("Banana",      "Food", "Fruits"),
        ("Orange",      "Food", "Fruits"),
        ("Strawberry",  "Food", "Fruits"),
        ("Mango",       "Food", "Fruits"),
        ("Pineapple",   "Food", "Fruits"),
        ("Grape",       "Food", "Fruits"),
        ("Watermelon",  "Food", "Fruits"),

        # Food: Vegetables
        ("Carrot",       "Food", "Vegetables"),
        ("Broccoli",     "Food", "Vegetables"),
        ("Spinach",      "Food", "Vegetables"),
        ("Tomato",       "Food", "Vegetables"),
        ("Cucumber",     "Food", "Vegetables"),
        ("Bell Pepper",  "Food", "Vegetables"),
        ("Lettuce",      "Food", "Vegetables"),
        ("Onion",        "Food", "Vegetables"),

        # Places: Landmarks
        ("Eiffel Tower",          "Places", "Landmarks"),
        ("Big Ben",               "Places", "Landmarks"),
        ("Statue of Liberty",     "Places", "Landmarks"),
        ("Christ the Redeemer",   "Places", "Landmarks"),
        ("Great Wall of China",   "Places", "Landmarks"),
        ("Taj Mahal",             "Places", "Landmarks"),
        ("Colosseum",             "Places", "Landmarks"),
        ("Pyramid",               "Places", "Landmarks"),

        # Places: Geographic
        ("Mountains",  "Places", "Geographic"),
        ("Ocean",      "Places", "Geographic"),
        ("Desert",     "Places", "Geographic"),
        ("Forest",     "Places", "Geographic"),
        ("River",      "Places", "Geographic"),
        ("Valley",     "Places", "Geographic"),
        ("Canyon",     "Places", "Geographic"),
        ("Beach",      "Places", "Geographic"),
    ]
    return pd.DataFrame(rows, columns=["Item", "Category", "Subcategory"])


# Embedding Generation
def generate_embeddings_for_dataset(
    items: List[str],
    batch_size: int = 20,
) -> np.ndarray:
    """
    Embed all items in batches using SEMANTIC_SIMILARITY task type.
    Returns shape (N, embedding_dim) float32 numpy array.

    Adds a small delay between batches for API rate limits.
    """
    client = get_client()
    all_embeddings: List[List[float]] = []

    for i in range(0, len(items), batch_size):
        batch = items[i : i + batch_size]
        result = client.models.embed_content(
            model=EMBED_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(task_type="SEMANTIC_SIMILARITY"),
        )
        all_embeddings.extend([e.values for e in result.embeddings])

        if i + batch_size < len(items):
            time.sleep(0.5)

    return np.array(all_embeddings, dtype="float32")


# Dimensionality Reduction
def apply_pca(
    embeddings: np.ndarray,
    n_components: int = 3,
) -> Tuple[np.ndarray, List[float]]:
    """
    Reduce embeddings to n_components via PCA.

    Returns:
        reduced      : shape (N, n_components)
        variance_pct : explained variance per component as percentages
    """
    pca = PCA(n_components=n_components, random_state=42)
    reduced = pca.fit_transform(embeddings)
    variance_pct = (pca.explained_variance_ratio_ * 100).tolist()
    return reduced, variance_pct


def apply_tsne(
    embeddings: np.ndarray,
    n_components: int = 3,
    perplexity: int = 15,
) -> np.ndarray:
    """
    Reduce embeddings to n_components via t-SNE.

    Uses PCA initialization for stable, reproducible results.
    Perplexity is automatically capped to (n_samples - 1).

    Returns:
        reduced : shape (N, n_components)
    """
    n_samples = embeddings.shape[0]
    safe_perplexity = min(perplexity, n_samples - 1)

    tsne = TSNE(
        n_components=n_components,
        random_state=42,
        perplexity=safe_perplexity,
        max_iter=1000,
        learning_rate="auto",
        init="pca",         # deterministic warm-start from PCA
    )
    return tsne.fit_transform(embeddings)


# Coordinate DataFrame Builder
def build_coords_df(
    df: pd.DataFrame,
    reduced: np.ndarray,
    n_components: int,
) -> pd.DataFrame:
    """
    Attach x/y[/z] coordinates and color column to the dataset DataFrame.

    Returns a new DataFrame with all original columns plus:
        x, y, [z], color
    """
    coords = df.copy().reset_index(drop=True)
    coords["x"] = reduced[:, 0]
    coords["y"] = reduced[:, 1]
    if n_components == 3:
        coords["z"] = reduced[:, 2]
    coords["color"] = coords["Subcategory"].map(COLOR_MAP)
    return coords