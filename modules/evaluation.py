import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score


# ─────────────────────────────────────────────
#  Tabel Interpretasi Silhouette Score
#  Batas menggunakan operator >= lo dan < hi (kecuali level teratas <= 1.0)
#  sehingga tidak ada celah maupun tumpang tindih.
# ─────────────────────────────────────────────
SILHOUETTE_TABLE = [
    (0.70, 1.00, "Sangat Baik",   "✅",  "#1a7a4a"),   # 0.70 ≤ s ≤ 1.00
    (0.50, 0.70, "Baik",          "✅",  "#2e86de"),   # 0.50 ≤ s < 0.70
    (0.25, 0.50, "Cukup",         "✅", "#f39c12"),   # 0.25 ≤ s < 0.50
    (-1.0, 0.25, "Tidak Berarti", "❌", "#e74c3c"),   # s   < 0.25
]


def compute_silhouette(X_scaled: np.ndarray, labels: np.ndarray) -> float:
    """
    Tahap 4: Evaluasi — Hitung Silhouette Score dari model K-Means final.
    Membutuhkan minimal 2 cluster dan 2 sampel per cluster.
    """
    unique_labels = np.unique(labels)
    if len(unique_labels) < 2:
        return None
    return silhouette_score(X_scaled, labels)


def interpret_silhouette(score: float) -> dict:
    """
    Kembalikan dict interpretasi berdasarkan Tabel Interpretasi Silhouette.
    Pengecekan menggunakan lo <= score (bukan lo < score) agar batas bawah
    tiap level selalu inklusif dan tidak ada nilai yang 'jatuh di celah'.
    """
    if score is None:
        return {
            "score": None,
            "label": "Tidak dapat dihitung",
            "icon": "⚠️",
            "color": "#f39c12",
            "pass": False,
            "target_met": False,
        }

    for lo, hi, label, icon, color in SILHOUETTE_TABLE:
        if lo <= score <= hi:
            return {
                "score": round(score, 4),
                "label": label,
                "icon": icon,
                "color": color,
                "pass": score >= 0.50,
                "target_met": score >= 0.50,
            }

    # Fallback defensif — seharusnya tidak pernah tercapai
    return {
        "score": round(score, 4),
        "label": "Tidak diketahui",
        "icon": "❓",
        "color": "#95a5a6",
        "pass": False,
        "target_met": False,
    }


def cluster_statistics(df_result: pd.DataFrame, label_col: str = "label_kinerja") -> dict:
    """
    Dipakai pada Tahap 5: Interpretasi Cluster — Hitung statistik deskriptif
    per cluster: mean, median, std untuk omzet, konsistensi, jml_faktur.

    Catatan revisi: metrik turunan yang tidak dipakai sebagai input
    K-Means (avg_faktur, omzet_per_hari, composite_score) telah
    dihapus dari perhitungan ini karena bukan bagian dari fitur
    penelitian.
    """
    metrics = ["omzet", "konsistensi", "jml_faktur"]
    stats = {}
    for label in df_result[label_col].unique():
        subset = df_result[df_result[label_col] == label]
        stats[label] = {
            "n": len(subset),
            "mean":   subset[metrics].mean().to_dict(),
            "median": subset[metrics].median().to_dict(),
            "std":    subset[metrics].std().to_dict(),
        }
    return stats