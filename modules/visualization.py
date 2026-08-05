"""
modules/visualization.py
=========================
Semua fungsi visualisasi untuk Dashboard Streamlit:
1. Elbow Curve
2. 3D Scatter Plot (Plotly)
3. 2D PCA Plot (Plotly)
4. Box Plot per metrik per cluster
5. Centroid Comparison (Bar Chart)
6. Distribusi Anggota Cluster (Pie/Bar)
7. Silhouette Score per k (kandidat Elbow)
8. EDA — Histogram, Boxplot tunggal, Correlation Heatmap
9. Perbandingan Boxplot sebelum/sesudah penghapusan outlier
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# Palet warna konsisten untuk cluster
CLUSTER_PALETTE = [
    "#2e86de",  # biru
    "#1a7a4a",  # hijau
    "#e74c3c",  # merah
    "#f39c12",  # kuning
    "#8e44ad",  # ungu
    "#16a085",  # teal
    "#d35400",  # oranye tua
    "#2c3e50",  # abu gelap
    "#e91e63",  # pink
    "#00bcd4",  # cyan
]


def _get_colors(labels: list) -> dict:
    """Map label unik ke warna."""
    unique = sorted(set(labels))
    return {label: CLUSTER_PALETTE[i % len(CLUSTER_PALETTE)] for i, label in enumerate(unique)}


# ─────────────────────────────────────────────
#  1. Elbow Curve
# ─────────────────────────────────────────────
def plot_elbow(wcss_values: dict, optimal_k: int = None) -> go.Figure:
    ks = list(wcss_values.keys())
    wcss = list(wcss_values.values())

    fig = go.Figure()

    # Garis utama
    fig.add_trace(go.Scatter(
        x=ks, y=wcss,
        mode="lines+markers",
        name="WCSS",
        line=dict(color="#2e86de", width=3),
        marker=dict(size=9, color="#2e86de"),
    ))

    # Titik elbow
    if optimal_k and optimal_k in wcss_values:
        fig.add_trace(go.Scatter(
            x=[optimal_k], y=[wcss_values[optimal_k]],
            mode="markers",
            name=f"Elbow (k={optimal_k})",
            marker=dict(size=15, color="#e74c3c", symbol="star"),
        ))
        fig.add_vline(
            x=optimal_k,
            line_dash="dash",
            line_color="#e74c3c",
            annotation_text=f"  k = {optimal_k} (Elbow)",
            annotation_position="top right",
            annotation_font_color="#e74c3c",
        )

    fig.update_layout(
        title=dict(text="<b>Elbow Method — WCSS vs Jumlah Cluster (k)</b>", font=dict(size=16)),
        xaxis=dict(title="Jumlah Cluster (k)", tickmode="linear", dtick=1),
        yaxis=dict(title="WCSS (Within-Cluster Sum of Squares)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        plot_bgcolor="white",
        hovermode="x unified",
        height=420,
    )
    fig.update_xaxes(showgrid=True, gridcolor="#f0f0f0")
    fig.update_yaxes(showgrid=True, gridcolor="#f0f0f0")
    return fig


# ─────────────────────────────────────────────
#  2. 3D Scatter Plot
# ─────────────────────────────────────────────
def plot_3d_scatter(df: pd.DataFrame, label_col: str = "label_kinerja") -> go.Figure:
    color_map = _get_colors(df[label_col].tolist())
    fig = go.Figure()

    for label, color in color_map.items():
        subset = df[df[label_col] == label]
        fig.add_trace(go.Scatter3d(
            x=subset["omzet"],
            y=subset["konsistensi"],
            z=subset["jml_faktur"],
            mode="markers",
            name=label,
            marker=dict(size=7, color=color, opacity=0.85),
            text=subset["nama_karyawan"],
            hovertemplate=(
                "<b>%{text}</b><br>"
                "Omzet: Rp %{x:,.0f}<br>"
                "Konsistensi: %{y:.0f} hari<br>"
                "Jml Faktur: %{z:.0f}<br>"
                f"<i>{label}</i><extra></extra>"
            ),
        ))

    fig.update_layout(
        title=dict(text="<b>3D Scatter Plot — Segmentasi Kinerja Tenaga Penjualan</b>", font=dict(size=15)),
        scene=dict(
            xaxis_title="Omzet (Rp)",
            yaxis_title="Konsistensi (Hari Aktif)",
            zaxis_title="Jumlah Faktur",
            bgcolor="white",
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=550,
    )
    return fig


# ─────────────────────────────────────────────
#  3. 2D PCA Plot
# ─────────────────────────────────────────────
def plot_pca_2d(
    df: pd.DataFrame,
    X_pca: np.ndarray,
    explained: np.ndarray,
    label_col: str = "label_kinerja",
) -> go.Figure:
    df_plot = df.copy().reset_index(drop=True)
    df_plot["pca1"] = X_pca[:, 0]
    df_plot["pca2"] = X_pca[:, 1]

    color_map = _get_colors(df_plot[label_col].tolist())
    fig = go.Figure()

    for label, color in color_map.items():
        subset = df_plot[df_plot[label_col] == label]
        fig.add_trace(go.Scatter(
            x=subset["pca1"],
            y=subset["pca2"],
            mode="markers",
            name=label,
            marker=dict(size=11, color=color, opacity=0.85, line=dict(width=1, color="white")),
            text=subset["nama_karyawan"],
            hovertemplate=(
                "<b>%{text}</b><br>"
                "PC1: %{x:.3f}<br>"
                "PC2: %{y:.3f}<br>"
                f"<i>{label}</i><extra></extra>"
            ),
        ))

    pct1 = explained[0] * 100
    pct2 = explained[1] * 100
    fig.update_layout(
        title=dict(
            text=f"<b>2D PCA Plot — Sebaran Cluster</b><br>"
                 f"<sup>PC1 menjelaskan {pct1:.1f}% variasi | PC2: {pct2:.1f}% | "
                 f"Total: {pct1 + pct2:.1f}%</sup>",
            font=dict(size=15),
        ),
        xaxis_title=f"Principal Component 1 ({pct1:.1f}%)",
        yaxis_title=f"Principal Component 2 ({pct2:.1f}%)",
        legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="right", x=1),
        plot_bgcolor="white",
        height=470,
    )
    fig.update_xaxes(showgrid=True, gridcolor="#f0f0f0", zeroline=True, zerolinecolor="#cccccc")
    fig.update_yaxes(showgrid=True, gridcolor="#f0f0f0", zeroline=True, zerolinecolor="#cccccc")
    return fig


# ─────────────────────────────────────────────
#  4. Box Plot per Metrik per Cluster
# ─────────────────────────────────────────────
def plot_boxplots(df: pd.DataFrame, label_col: str = "label_kinerja") -> go.Figure:
    metrics = {
        "omzet": "Omzet (Rp)",
        "konsistensi": "Konsistensi (Hari Aktif)",
        "jml_faktur": "Jumlah Faktur",
    }
    color_map = _get_colors(df[label_col].tolist())
    labels_ordered = sorted(df[label_col].unique())

    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=list(metrics.values()),
        horizontal_spacing=0.08,
    )

    for col_idx, (metric, metric_label) in enumerate(metrics.items(), start=1):
        for label in labels_ordered:
            subset = df[df[label_col] == label]
            fig.add_trace(
                go.Box(
                    y=subset[metric],
                    name=label,
                    marker_color=color_map[label],
                    showlegend=(col_idx == 1),
                    boxmean=True,
                ),
                row=1, col=col_idx,
            )

    fig.update_layout(
        title=dict(text="<b>Distribusi Metrik per Kategori Kinerja (Box Plot)</b>", font=dict(size=15)),
        height=450,
        boxmode="group",
        plot_bgcolor="white",
        legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="right", x=1),
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=True, gridcolor="#f0f0f0")
    return fig


# ─────────────────────────────────────────────
#  5. Centroid Comparison (Bar Chart)
# ─────────────────────────────────────────────
def plot_centroid_comparison(df: pd.DataFrame, label_col: str = "label_kinerja") -> go.Figure:
    metrics = ["omzet", "konsistensi", "jml_faktur"]
    metric_labels = ["Omzet (Rp)", "Konsistensi (Hari)", "Jumlah Faktur"]

    means = df.groupby(label_col)[metrics].mean().reset_index()
    color_map = _get_colors(means[label_col].tolist())

    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=metric_labels,
        horizontal_spacing=0.09,
    )

    for col_idx, metric in enumerate(metrics, start=1):
        for _, row in means.iterrows():
            fig.add_trace(
                go.Bar(
                    x=[row[label_col]],
                    y=[row[metric]],
                    name=row[label_col],
                    marker_color=color_map[row[label_col]],
                    showlegend=(col_idx == 1),
                    text=[f"{row[metric]:,.1f}"],
                    textposition="outside",
                ),
                row=1, col=col_idx,
            )

    fig.update_layout(
        title=dict(text="<b>Perbandingan Rata-rata Metrik Antar Cluster (Centroid)</b>", font=dict(size=15)),
        height=450,
        barmode="group",
        plot_bgcolor="white",
        legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="right", x=1),
    )
    fig.update_xaxes(showgrid=False, tickangle=-20)
    fig.update_yaxes(showgrid=True, gridcolor="#f0f0f0")
    return fig


# ─────────────────────────────────────────────
#  6. Distribusi Anggota Cluster (Pie)
# ─────────────────────────────────────────────
def plot_cluster_distribution(df: pd.DataFrame, label_col: str = "label_kinerja") -> go.Figure:
    counts = df[label_col].value_counts().reset_index()
    counts.columns = [label_col, "count"]
    color_map = _get_colors(counts[label_col].tolist())

    fig = go.Figure(go.Pie(
        labels=counts[label_col],
        values=counts["count"],
        marker=dict(colors=[color_map[l] for l in counts[label_col]]),
        textinfo="label+percent+value",
        hole=0.35,
    ))
    fig.update_layout(
        title=dict(text="<b>Distribusi Anggota per Cluster</b>", font=dict(size=15)),
        height=380,
        showlegend=True,
    )
    return fig


# ─────────────────────────────────────────────
#  7. Silhouette Score per k (kandidat hasil Elbow)
# ─────────────────────────────────────────────
def plot_silhouette_per_k(
    sil_scores: dict,
    best_k: int,
    elbow_k: int = None,
) -> go.Figure:
    """
    Grafik Silhouette Score untuk setiap kandidat k (hasil Elbow Method).
    Tandai k terbaik (Silhouette tertinggi di antara kandidat) dan
    titik Elbow sebagai referensi.
    """
    ks     = list(sil_scores.keys())
    scores = list(sil_scores.values())

    fig = go.Figure()

    # Bar batang semua kandidat k
    bar_colors = [
        "#1a7a4a" if k == best_k else "#aed6f1"
        for k in ks
    ]
    fig.add_trace(go.Bar(
        x=ks, y=scores,
        marker_color=bar_colors,
        name="Silhouette Score",
        text=[f"{s:.4f}" for s in scores],
        textposition="outside",
        hovertemplate="k = %{x}<br>Silhouette Score: %{y:.4f}<extra></extra>",
    ))

    # Garis horizontal threshold 0.50
    fig.add_hline(
        y=0.50, line_dash="dash", line_color="#f39c12",
        annotation_text="Target ≥ 0.50", annotation_position="right",
        annotation_font_color="#f39c12",
    )
    # Garis horizontal threshold 0.70
    fig.add_hline(
        y=0.70, line_dash="dot", line_color="#1a7a4a",
        annotation_text="Sangat Baik ≥ 0.70", annotation_position="right",
        annotation_font_color="#1a7a4a",
    )

    # Anotasi k terbaik
    if best_k in sil_scores:
        fig.add_annotation(
            x=best_k, y=sil_scores[best_k],
            text=f"  ⭐ k={best_k} Terpilih<br>  Score={sil_scores[best_k]:.4f}",
            showarrow=True, arrowhead=2, arrowcolor="#1a7a4a",
            font=dict(color="#1a7a4a", size=12, family="Arial Bold"),
            bgcolor="white", bordercolor="#1a7a4a", borderwidth=1,
        )

    # Anotasi titik Elbow sebagai referensi (jika bukan kandidat terbaik)
    if elbow_k and elbow_k in sil_scores and elbow_k != best_k:
        fig.add_annotation(
            x=elbow_k, y=sil_scores[elbow_k],
            text=f"  Elbow k={elbow_k}<br>  Score={sil_scores[elbow_k]:.4f}",
            showarrow=True, arrowhead=2, arrowcolor="#e74c3c",
            font=dict(color="#e74c3c", size=11),
            bgcolor="white", bordercolor="#e74c3c", borderwidth=1,
            ay=-50,
        )

    max_score = max(scores) if scores else 1.0
    fig.update_layout(
        title=dict(
            text="<b>Silhouette Score — Kandidat Hasil Elbow Method</b><br>"
                 "<sup>Batang hijau = k optimal (Silhouette tertinggi di antara kandidat Elbow)</sup>",
            font=dict(size=15),
        ),
        xaxis=dict(title="Jumlah Cluster (k) — Kandidat Elbow", tickmode="linear", dtick=1),
        yaxis=dict(title="Silhouette Score", range=[0, max_score * 1.3 if max_score > 0 else 1]),
        plot_bgcolor="white",
        showlegend=False,
        height=420,
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=True, gridcolor="#f0f0f0")
    return fig


# ─────────────────────────────────────────────
#  8. EDA — Histogram per fitur
# ─────────────────────────────────────────────
def plot_histogram(series: pd.Series, title: str, color: str = "#2e86de") -> go.Figure:
    fig = go.Figure(go.Histogram(
        x=series,
        marker_color=color,
        opacity=0.85,
        nbinsx=min(20, max(5, int(len(series) ** 0.5) + 1)),
    ))
    fig.update_layout(
        title=dict(text=f"<b>Histogram — {title}</b>", font=dict(size=14)),
        xaxis_title=title,
        yaxis_title="Frekuensi",
        plot_bgcolor="white",
        height=340,
        bargap=0.05,
    )
    fig.update_xaxes(showgrid=True, gridcolor="#f0f0f0")
    fig.update_yaxes(showgrid=True, gridcolor="#f0f0f0")
    return fig


# ─────────────────────────────────────────────
#  8b. EDA — Boxplot tunggal per fitur
# ─────────────────────────────────────────────
def plot_boxplot_single(series: pd.Series, title: str, color: str = "#2e86de") -> go.Figure:
    fig = go.Figure(go.Box(
        y=series,
        name=title,
        marker_color=color,
        boxmean=True,
    ))
    fig.update_layout(
        title=dict(text=f"<b>Boxplot — {title}</b>", font=dict(size=14)),
        yaxis_title=title,
        plot_bgcolor="white",
        height=340,
        showlegend=False,
    )
    fig.update_yaxes(showgrid=True, gridcolor="#f0f0f0")
    return fig


# ─────────────────────────────────────────────
#  8c. EDA — Correlation Matrix / Heatmap
# ─────────────────────────────────────────────
def plot_correlation_heatmap(df: pd.DataFrame, cols: list, labels: dict = None) -> go.Figure:
    corr = df[cols].corr()
    display_labels = [labels.get(c, c) if labels else c for c in cols]

    fig = go.Figure(go.Heatmap(
        z=corr.values,
        x=display_labels,
        y=display_labels,
        colorscale="RdBu",
        zmid=0,
        zmin=-1, zmax=1,
        text=corr.round(2).values,
        texttemplate="%{text}",
        textfont=dict(size=13),
        colorbar=dict(title="Korelasi"),
    ))
    fig.update_layout(
        title=dict(text="<b>Correlation Matrix — Antar Fitur</b>", font=dict(size=15)),
        height=420,
        plot_bgcolor="white",
    )
    return fig


# ─────────────────────────────────────────────
#  9. Perbandingan Boxplot Sebelum vs Sesudah Penghapusan Outlier
# ─────────────────────────────────────────────
def plot_outlier_comparison(before: pd.Series, after: pd.Series, title: str) -> go.Figure:
    """
    Boxplot perbandingan sebelum vs sesudah IQR Capping (Winsorization).
    'before' = nilai asli, 'after' = nilai setelah nilai ekstrem dibatasi
    ke Lower/Upper Bound. Jumlah observasi pada kedua sisi selalu sama —
    yang berubah hanya NILAI pada titik-titik ekstrem, bukan jumlah data.
    """
    fig = make_subplots(rows=1, cols=2, subplot_titles=["Sebelum Capping", "Sesudah Capping"])

    fig.add_trace(
        go.Box(y=before, name=title, marker_color="#e74c3c", boxmean=True, showlegend=False),
        row=1, col=1,
    )
    fig.add_trace(
        go.Box(y=after, name=title, marker_color="#1a7a4a", boxmean=True, showlegend=False),
        row=1, col=2,
    )

    fig.update_layout(
        title=dict(text=f"<b>Boxplot {title} — Sebelum vs Sesudah IQR Capping</b>", font=dict(size=14)),
        height=380,
        plot_bgcolor="white",
    )
    fig.update_yaxes(showgrid=True, gridcolor="#f0f0f0")
    return fig