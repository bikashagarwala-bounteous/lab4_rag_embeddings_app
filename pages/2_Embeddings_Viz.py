"""
Interactive semantic embedding visualization:
  - 64 items across 7 subcategories embedded via gemini-embedding-001
  - PCA or t-SNE dimensionality reduction to 2D or 3D
  - Interactive Plotly scatter with category filters
  - Variance-explained bar chart (PCA only)
  - Dataset distribution chart
  - Downloadable coordinates table + HTML export
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.embed_viz_utils import (
    get_dataset,
    generate_embeddings_for_dataset,
    apply_pca,
    apply_tsne,
    build_coords_df,
    COLOR_MAP,
)

# Page config
st.set_page_config(
    page_title="Embeddings Visualization",
    page_icon="🔮",
    layout="wide",
)

st.title("Semantic Embeddings Visualization")
st.caption(
    "How does AI understand language? "
    "Each dot = one word. Similar words cluster together in semantic space. "
    "Drag to rotate • Scroll to zoom • Hover for details."
)


# Cached computation helpers
# These run once and are cached for the rest of the session.
@st.cache_data(show_spinner=False)
def cached_embeddings() -> tuple[list, list]:
    """Generate Gemini embeddings for all 64 items. Returns (items_list, emb_list)."""
    df = get_dataset()
    emb_arr = generate_embeddings_for_dataset(df["Item"].tolist())
    return df.to_dict("records"), emb_arr.tolist()


@st.cache_data(show_spinner=False)
def cached_pca_3d(emb_list: list) -> tuple[list, list]:
    """PCA → 3D. Returns (coords_list, variance_pct_list)."""
    arr = np.array(emb_list, dtype="float32")
    reduced, variance = apply_pca(arr, n_components=3)
    return reduced.tolist(), variance


@st.cache_data(show_spinner=False)
def cached_tsne_3d(emb_list: list) -> list:
    """t-SNE → 3D. Slow on first run, cached thereafter."""
    arr = np.array(emb_list, dtype="float32")
    reduced = apply_tsne(arr, n_components=3)
    return reduced.tolist()


# Gate: require the user to explicitly trigger API call
if "viz_ready" not in st.session_state:
    st.markdown("---")
    col_l, col_m, col_r = st.columns([1, 2, 1])
    with col_m:
        st.markdown("""
        ### What will happen when you click ↓
        
        - **64 items** (animals, food, places) will be sent to the **Gemini Embedding API**
        - Each item becomes a high-dimensional vector (~3072 numbers)
        - The app then reduces those vectors to **3D** using PCA & t-SNE
        - You get an interactive 3D chart where **similar items cluster together**
        
        ⏱️ This takes ~10–20 seconds. Results are **cached** for the rest of the session.
        """)
        if st.button("🚀 Generate Embeddings & Visualize", type="primary", width='stretch'):
            with st.spinner("Calling Gemini Embedding API for 64 items... (this only happens once)"):
                rows, emb_list = cached_embeddings()
            st.session_state.viz_ready  = True
            st.session_state.emb_list   = emb_list
            st.session_state.df_records = rows
            st.rerun()
    st.stop()


# Load cached data
rows: list      = st.session_state.df_records
emb_list: list  = st.session_state.emb_list
full_df = pd.DataFrame(rows)


# Sidebar: controls
with st.sidebar:
    st.header("⚙️ Controls")

    method = st.selectbox(
        "Dimensionality Reduction",
        ["PCA", "t-SNE"],
        help=(
            "PCA: fast, linear, global structure. "
            "t-SNE: slower, non-linear, better local clusters."
        ),
    )

    view_dims = st.radio("View", ["3D", "2D"], horizontal=True)
    n_components = 3 if view_dims == "3D" else 2

    if method == "t-SNE":
        st.info("t-SNE takes ~15–30 s on first run — cached after that.")

    st.divider()
    st.subheader("🎨 Filter Categories")
    all_subcats = list(COLOR_MAP.keys())
    selected = []
    for sub in all_subcats:
        dot = f'<span style="color:{COLOR_MAP[sub]}">●</span>'
        checked = st.checkbox(
            sub,
            value=True,
            key=f"cb_{sub}",
        )
        if checked:
            selected.append(sub)

    if not selected:
        st.warning("Select at least one category.")
        st.stop()

# Apply dimensionality reduction
# Always compute on ALL data (so PCA axes are stable), then filter for display.
if method == "PCA":
    with st.spinner("Computing PCA..."):
        reduced_3d_list, variance_pct = cached_pca_3d(emb_list)
    reduced_3d = np.array(reduced_3d_list)
    variance = variance_pct
else:
    with st.spinner("Computing t-SNE (first run may take ~20s)..."):
        reduced_3d_list = cached_tsne_3d(emb_list)
    reduced_3d = np.array(reduced_3d_list)
    variance = None

# Build 3D coords DataFrame for ALL items
all_coords_df = build_coords_df(full_df, reduced_3d, n_components=3)

# For 2D: just use first 2 columns (works perfectly for PCA; reasonable approx for t-SNE)
if n_components == 2:
    all_coords_df["z_hidden"] = all_coords_df.get("z", 0)  # keep z hidden for reference

# Filter based on sidebar checkboxes
coords_df = all_coords_df[all_coords_df["Subcategory"].isin(selected)].copy()


# Metrics row
m1, m2, m3, m4 = st.columns(4)
m1.metric("Items Shown", len(coords_df), f"of {len(full_df)} total")
m2.metric("Categories", len(selected), f"of {len(all_subcats)} total")
m3.metric("Method", method)
m4.metric("View", view_dims)

if method == "PCA" and variance:
    total_var = sum(variance[:n_components])
    st.caption(
        " · ".join([f"PC{i+1}: {v:.1f}%" for i, v in enumerate(variance[:n_components])])
        + f"  →  **Total variance explained: {total_var:.1f}%**"
    )

st.markdown("---")


# Main Scatter Plot
axis_prefix = "PC" if method == "PCA" else "Dim"

if n_components == 3:
    fig = px.scatter_3d(
        coords_df,
        x="x", y="y", z="z",
        color="Subcategory",
        hover_name="Item",
        hover_data={
            "Category":    True,
            "Subcategory": True,
            "x": ":.3f",
            "y": ":.3f",
            "z": ":.3f",
        },
        color_discrete_map=COLOR_MAP,
        title=f"Semantic Space — {method} 3D  ({len(coords_df)} items)",
        labels={
            "x": f"{axis_prefix}1",
            "y": f"{axis_prefix}2",
            "z": f"{axis_prefix}3",
        },
    )
    fig.update_traces(
        marker=dict(size=7, opacity=0.88, line=dict(width=0.5, color="white")),
    )
    fig.update_layout(
        height=680,
        legend_title_text="Subcategory",
        legend=dict(itemsizing="constant"),
        scene=dict(
            xaxis_title=f"{axis_prefix} 1",
            yaxis_title=f"{axis_prefix} 2",
            zaxis_title=f"{axis_prefix} 3",
            xaxis=dict(showgrid=True, gridcolor="#2d2d4e"),
            yaxis=dict(showgrid=True, gridcolor="#2d2d4e"),
            zaxis=dict(showgrid=True, gridcolor="#2d2d4e"),
            bgcolor="rgba(0,0,0,0)",
        ),
        margin=dict(l=0, r=0, t=50, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
    )

else:  # 2D
    # Show item labels when few points are visible
    show_labels = len(coords_df) <= 35
    fig = px.scatter(
        coords_df,
        x="x", y="y",
        color="Subcategory",
        hover_name="Item",
        hover_data={"Category": True, "Subcategory": True},
        color_discrete_map=COLOR_MAP,
        title=f"Semantic Space — {method} 2D  ({len(coords_df)} items)",
        labels={"x": f"{axis_prefix}1", "y": f"{axis_prefix}2"},
        text="Item" if show_labels else None,
    )
    fig.update_traces(
        marker=dict(size=13, opacity=0.88, line=dict(width=1, color="white")),
        textposition="top center",
        textfont_size=9,
    )
    fig.update_layout(
        height=620,
        legend_title_text="Subcategory",
        legend=dict(itemsizing="constant"),
        xaxis_title=f"{axis_prefix} 1",
        yaxis_title=f"{axis_prefix} 2",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    # Add subtle gridlines
    fig.update_xaxes(showgrid=True, gridcolor="#2d2d4e", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#2d2d4e", zeroline=False)

st.plotly_chart(fig, width='stretch')


# PCA: Variance Explained Chart
if method == "PCA" and variance:
    st.markdown("### PCA — Variance Explained")
    st.caption(
        "Shows how much information each principal component captures. "
        "A steeper drop means the first few components carry most of the structure."
    )

    var_df = pd.DataFrame({
        "Component":      [f"PC{i+1}" for i in range(len(variance))],
        "Variance (%)":   variance,
        "Cumulative (%)": list(np.cumsum(variance)),
    })

    fig_var = go.Figure()

    # Bar chart: individual variance
    fig_var.add_bar(
        x=var_df["Component"],
        y=var_df["Variance (%)"],
        name="Per component",
        marker_color="#667eea",
        text=[f"{v:.1f}%" for v in var_df["Variance (%)"]],
        textposition="outside",
    )

    # Line: cumulative
    fig_var.add_scatter(
        x=var_df["Component"],
        y=var_df["Cumulative (%)"],
        name="Cumulative",
        mode="lines+markers",
        marker=dict(color="#FF6B6B", size=8),
        line=dict(color="#FF6B6B", width=2),
        yaxis="y2",
    )

    fig_var.update_layout(
        height=320,
        yaxis=dict(title="Variance (%)", range=[0, max(variance) * 1.3]),
        yaxis2=dict(
            title="Cumulative (%)",
            overlaying="y",
            side="right",
            range=[0, 108],
            showgrid=False,
        ),
        legend=dict(orientation="h", y=1.1, x=0),
        margin=dict(t=40, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    fig_var.update_xaxes(showgrid=False)
    fig_var.update_yaxes(showgrid=True, gridcolor="#2d2d4e")
    st.plotly_chart(fig_var, width='stretch')


# Category Distribution Bar Chart
st.markdown("### Dataset Distribution")
st.caption("Item count per subcategory in the current filtered view.")

cat_counts = (
    coords_df.groupby(["Category", "Subcategory"])
    .size()
    .reset_index(name="Count")
    .sort_values(["Category", "Subcategory"])
)

fig_bar = px.bar(
    cat_counts,
    x="Subcategory",
    y="Count",
    color="Subcategory",
    color_discrete_map=COLOR_MAP,
    text="Count",
    title="Items per Subcategory",
    facet_col="Category",
    facet_col_spacing=0.08,
)
fig_bar.update_traces(textposition="outside", marker_line_width=0)
fig_bar.update_layout(
    height=340,
    showlegend=False,
    xaxis_title="",
    yaxis_title="Count",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    margin=dict(t=60, b=40),
)
fig_bar.update_xaxes(showgrid=False, tickangle=25)
fig_bar.update_yaxes(showgrid=True, gridcolor="#2d2d4e")
st.plotly_chart(fig_bar, width='stretch')


# Coordinates Table
with st.expander("Embedding Coordinates Table", expanded=False):
    st.caption(
        "The X/Y/Z columns are the reduced coordinates for each item after "
        f"{method}. Original embeddings have {len(emb_list[0])} dimensions."
    )
    display_cols = ["Item", "Category", "Subcategory", "x", "y"] + (
        ["z"] if n_components == 3 and "z" in coords_df.columns else []
    )
    st.dataframe(
        coords_df[display_cols].round(5),
        width='stretch',
        hide_index=True,
    )

    csv_data = coords_df[display_cols].to_csv(index=False)
    st.download_button(
        label="⬇️ Download as CSV",
        data=csv_data,
        file_name=f"embeddings_{method.lower()}_{view_dims}.csv",
        mime="text/csv",
    )

# Export visualization
st.divider()
col_exp1, col_exp2 = st.columns(2)
with col_exp1:
    st.download_button(
        label="Export Chart as HTML (interactive)",
        data=fig.to_html(include_plotlyjs="cdn"),
        file_name=f"embeddings_{method.lower()}_{view_dims}.html",
        mime="text/html",
        width='stretch',
    )
with col_exp2:
    # Allow user to reset and regenerate
    if st.button("Reset & Regenerate Embeddings", width='stretch'):
        for key in ["viz_ready", "emb_list", "df_records"]:
            st.session_state.pop(key, None)
        # Also clear the st.cache_data caches
        cached_embeddings.clear()
        cached_pca_3d.clear()
        cached_tsne_3d.clear()
        st.rerun()