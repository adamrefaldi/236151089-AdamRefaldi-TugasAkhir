import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

# Fitur utama yang digunakan untuk clustering (sesuai BAB III)
FEATURES = ["omzet", "konsistensi", "jml_faktur"]


def find_elbow_k(wcss_values: dict) -> int:
    """
    Deteksi titik elbow secara otomatis menggunakan metode
    'maximum perpendicular distance' (kneedle-like).
    Titik yang paling jauh dari garis lurus antara k_min dan k_max
    adalah titik siku (elbow) yang optimal.
    """
    ks   = list(wcss_values.keys())
    wcss = list(wcss_values.values())

    if len(ks) < 3:
        return ks[0]

    # Normalisasi ke [0, 1] agar skala tidak bias
    k_min, k_max    = min(ks), max(ks)
    w_min, w_max    = min(wcss), max(wcss)
    k_norm = [(k - k_min) / (k_max - k_min) if k_max != k_min else 0 for k in ks]
    w_norm = [(w - w_min) / (w_max - w_min) if w_max != w_min else 0 for w in wcss]

    # Garis dari titik pertama ke titik terakhir
    x1, y1 = k_norm[0],  w_norm[0]
    x2, y2 = k_norm[-1], w_norm[-1]
    dx, dy = x2 - x1, y2 - y1
    line_len = (dx**2 + dy**2) ** 0.5

    distances = []
    for i in range(len(ks)):
        x0, y0 = k_norm[i], w_norm[i]
        if line_len == 0:
            dist = 0.0
        else:
            dist = abs(dy * x0 - dx * y0 + x2 * y1 - y2 * x1) / line_len
        distances.append(dist)

    elbow_idx = int(np.argmax(distances))
    return ks[elbow_idx]


# ─────────────────────────────────────────────
#  REVISI 6 — Kandidat Cluster dari hasil Elbow (Tahap 3: Modeling)
#  Silhouette Score TIDAK lagi dihitung untuk seluruh rentang k,
#  melainkan HANYA untuk kandidat k di sekitar titik Elbow.
#  Ini menjadikan Silhouette sebagai alat VALIDASI kandidat Elbow,
#  bukan pencarian k dari awal.
# ─────────────────────────────────────────────
def get_candidate_ks(elbow_k: int, k_min: int, k_max: int, window: int = 1) -> list:
    """
    Bangun daftar kandidat k di sekitar titik Elbow (elbow_k - window
    s.d. elbow_k + window), dibatasi oleh rentang k yang valid untuk
    Silhouette Score (k_min biasanya 2, k_max sesuai jumlah data).
    """
    candidates = []
    for offset in range(-window, window + 1):
        k = elbow_k + offset
        if k_min <= k <= k_max and k not in candidates:
            candidates.append(k)
    return sorted(candidates)


def compute_silhouette_per_k(X_scaled: np.ndarray, k_range) -> dict:
    """
    Tahap 4: Evaluasi — Hitung Silhouette Score untuk setiap nilai k pada
    k_range. k_range dapat berupa range() (seluruh rentang) ATAU list
    kandidat hasil get_candidate_ks (sesuai metodologi: Silhouette hanya
    dihitung untuk kandidat Elbow Method dari Tahap 3/Modeling, bukan
    seluruh k). Silhouette Score TIDAK termasuk Tahap 3 (Modeling).
    Return dict: {k: silhouette_score}
    """
    sil_scores = {}
    for k in k_range:
        km = KMeans(
            n_clusters=k, init="k-means++",
            n_init=10, max_iter=300, random_state=42,
        )
        labels = km.fit_predict(X_scaled)
        # Perlu minimal 2 cluster dengan >=1 sampel masing-masing
        if len(set(labels)) >= 2:
            sil_scores[k] = silhouette_score(X_scaled, labels)
        else:
            sil_scores[k] = -1.0
    return sil_scores


def find_best_sil_k(sil_scores: dict) -> int:
    """
    Tahap 4: Evaluasi — Kembalikan k dengan Silhouette Score tertinggi DI
    ANTARA kandidat yang diberikan (mis. kandidat hasil Elbow Method
    Tahap 3/Modeling).
    """
    return max(sil_scores, key=sil_scores.get)


def scale_features(df_feat: pd.DataFrame) -> tuple:
    """
    Data Preparation – Normalisasi (StandardScaler).
    Return: (X_scaled, scaler)
    """
    X = df_feat[FEATURES].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler


def run_elbow_method(X_scaled: np.ndarray, k_range: range = None) -> dict:
    """
    Tahap 3: Modeling — Elbow Method.
    Loop k = 1..10 (atau sesuai k_range), jalankan KMeans, hitung WCSS (inertia).
    Return dict: {k: wcss_value}
    """
    n_samples = X_scaled.shape[0]
    if k_range is None:
        k_range = range(1, min(11, n_samples + 1))
    else:
        k_range = range(max(1, k_range.start), min(k_range.stop, n_samples + 1))
    wcss_values = {}
    for k in k_range:
        km = KMeans(
            n_clusters=k,
            init="k-means++",
            n_init=10,
            max_iter=300,
            random_state=42,
        )
        km.fit(X_scaled)
        wcss_values[k] = km.inertia_
    return wcss_values


def fit_kmeans(X_scaled: np.ndarray, k: int) -> KMeans:
    """Tahap 3: Modeling — Implementasi algoritma K-Means dengan k tertentu."""
    model = KMeans(
        n_clusters=k,
        init="k-means++",
        n_init=10,
        max_iter=300,
        random_state=42,
    )
    model.fit(X_scaled)
    return model


def assign_clusters(df_feat: pd.DataFrame, model: KMeans) -> pd.DataFrame:
    """
    Tempelkan label cluster mentah (cluster_raw) dan ranking cluster
    (cluster_rank, 0 = kinerja terbaik) ke data.

    Catatan revisi: ranking TIDAK LAGI menggunakan Composite Score
    (dihapus karena bukan bagian dari fitur input K-Means). Sebagai
    gantinya, ranking memakai rata-rata posisi centroid pada RUANG
    TERSTANDARISASI (mean dari 3 nilai centroid ter-scale per cluster)
    — nilai ini sudah tersedia langsung dari hasil K-Means itu sendiri,
    sehingga tidak memperkenalkan metrik bisnis baru. Semakin tinggi
    rata-rata nilai centroid (omzet, konsistensi, jml_faktur semuanya
    terstandarisasi), semakin baik kinerja cluster tersebut.
    """
    df = df_feat.copy()
    df["cluster_raw"] = model.labels_

    centroid_means = model.cluster_centers_.mean(axis=1)  # index = cluster_raw id
    order = np.argsort(-centroid_means)  # urutan cluster_raw dari performa tertinggi
    rank_map = {int(cluster_id): rank for rank, cluster_id in enumerate(order)}
    df["cluster_rank"] = df["cluster_raw"].map(rank_map)  # 0 = terbaik

    return df


def get_cluster_labels(k: int) -> dict:
    if k == 2:
        return {0: "Kinerja Tinggi", 1: "Kinerja Rendah"}
    elif k == 3:
        return {0: "Kinerja Tinggi", 1: "Kinerja Sedang", 2: "Kinerja Rendah"}
    elif k == 4:
        return {0: "Kinerja Sangat Tinggi", 1: "Kinerja Tinggi", 2: "Kinerja Sedang", 3: "Kinerja Rendah"}
    else:
        labels = {}
        for i in range(k):
            if i == 0:
                labels[i] = "Kinerja Sangat Tinggi"
            elif i == k - 1:
                labels[i] = "Kinerja Sangat Rendah"
            else:
                labels[i] = f"Kinerja Level {i + 1}"
        return labels


def denormalize_centroids(model: KMeans, scaler: StandardScaler, rank_map: dict) -> pd.DataFrame:
    """
    Denormalisasi centroid ke skala asli untuk interpretasi bisnis.
    rank_map: {cluster_raw_id → cluster_rank} dari assign_clusters.
    """
    centroids_scaled  = model.cluster_centers_
    centroids_original = scaler.inverse_transform(centroids_scaled)
    df_centroids = pd.DataFrame(centroids_original, columns=FEATURES)
    df_centroids["cluster_raw"]  = list(range(len(df_centroids)))
    df_centroids["cluster_rank"] = df_centroids["cluster_raw"].map(rank_map)
    return df_centroids


def compute_pca_2d(X_scaled: np.ndarray) -> np.ndarray:
    """
    Proyeksi data ke 2D menggunakan PCA untuk visualisasi flat.
    """
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    explained = pca.explained_variance_ratio_
    return X_pca, explained