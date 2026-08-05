import io
import streamlit as st
import pandas as pd
import numpy as np

# ── Modules internal ─────────────────────────────────────────
from modules.preprocessing import (
    detect_columns,
    dataset_overview,
    load_and_clean,
    filter_by_month,
    aggregate_transactions,
    feature_engineering,
    FEATURE_EXPLANATION,
    detect_outliers_iqr,
    iqr_capping,
)
from modules.clustering import (
    scale_features,
    run_elbow_method,
    find_elbow_k,
    get_candidate_ks,
    compute_silhouette_per_k,
    find_best_sil_k,
    fit_kmeans,
    assign_clusters,
    get_cluster_labels,
    denormalize_centroids,
    compute_pca_2d,
    FEATURES,
)
from modules.evaluation import (
    compute_silhouette,
    interpret_silhouette,
    cluster_statistics,
    SILHOUETTE_TABLE,
)
from modules.visualization import (
    plot_elbow,
    plot_silhouette_per_k,
    plot_3d_scatter,
    plot_pca_2d,
    plot_boxplots,
    plot_centroid_comparison,
    plot_cluster_distribution,
    plot_histogram,
    plot_boxplot_single,
    plot_correlation_heatmap,
    plot_outlier_comparison,
)

# ════════════════════════════════════════════════════════════
#  KONFIGURASI HALAMAN
# ════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Dashboard Segmentasi Kinerja Sales",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────
st.markdown("""
<style>
/* Header utama */
.main-header {
    background: linear-gradient(135deg, #1a3a5c 0%, #2e86de 100%);
    padding: 1.6rem 2rem;
    border-radius: 12px;
    margin-bottom: 1.5rem;
    color: white;
}
.main-header h1 { margin: 0; font-size: 1.7rem; font-weight: 700; }
.main-header p  { margin: 0.3rem 0 0; font-size: 0.9rem; opacity: 0.88; }

/* Metric cards */
.metric-card {
    background: white;
    border-radius: 10px;
    padding: 1.1rem 1.3rem;
    box-shadow: 0 2px 8px rgba(0,0,0,0.08);
    border-left: 4px solid #2e86de;
    margin-bottom: 0.5rem;
}
.metric-card .value { font-size: 1.8rem; font-weight: 700; color: #1a3a5c; }
.metric-card .label { font-size: 0.82rem; color: #666; margin-top: 2px; }

/* Cluster badge */
.cluster-badge {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 20px;
    font-weight: 600;
    font-size: 0.85rem;
}

/* Silhouette box */
.silhouette-box {
    border-radius: 10px;
    padding: 1.2rem 1.5rem;
    margin: 0.8rem 0;
    border: 2px solid;
}

/* Step indicator */
.step-box {
    background: #f8f9fa;
    border-radius: 8px;
    padding: 0.8rem 1rem;
    border-left: 4px solid #2e86de;
    margin: 0.4rem 0;
    font-size: 0.88rem;
}

/* Flow indicator */
.flow-box {
    background: #eef5ff;
    border-radius: 8px;
    padding: 0.7rem 1rem;
    border-left: 4px solid #1a3a5c;
    margin: 0.3rem 0;
    font-size: 0.86rem;
    font-weight: 600;
    color: #1a3a5c;
}

/* Stage badge (label 5 tahap metodologi) */
.stage-badge {
    display: inline-block;
    padding: 3px 14px;
    border-radius: 20px;
    background: #1a3a5c;
    color: white;
    font-weight: 700;
    font-size: 0.78rem;
    letter-spacing: 0.5px;
    margin-bottom: 0.6rem;
}

/* Insight box */
.insight-box {
    background: #f6fbf8;
    border-radius: 8px;
    padding: 0.9rem 1.1rem;
    border-left: 4px solid #1a7a4a;
    margin: 0.4rem 0;
    font-size: 0.9rem;
}

/* Tab styling */
[data-testid="stTabs"] button { font-weight: 600; }

/* Progress bar color */
.stProgress > div > div { background-color: #2e86de; }

hr { margin: 1rem 0; border-color: #eee; }
</style>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════
#  HELPER FUNCTIONS
# ════════════════════════════════════════════════════════════
def fmt_rp(val: float) -> str:
    """Format Rupiah ringkas."""
    if val >= 1_000_000_000:
        return f"Rp {val/1_000_000_000:.2f}M"
    elif val >= 1_000_000:
        return f"Rp {val/1_000_000:.2f}Jt"
    else:
        return f"Rp {val:,.0f}"


def metric_card(label: str, value: str, border_color: str = "#2e86de") -> None:
    st.markdown(
        f'<div class="metric-card" style="border-left-color:{border_color};">'
        f'<div class="value">{value}</div>'
        f'<div class="label">{label}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def section_header(icon: str, title: str, subtitle: str = "", stage: str = "") -> None:
    """
    Header standar setiap sub-bagian. Jika `stage` diisi, tampilkan badge
    nama tahap metodologi (Data Understanding / Data Preprocessing / Modeling /
    Evaluasi / Interpretasi Cluster) di atas judul, agar konsisten dengan
    5 tahapan metodologi data mining yang direkomendasikan dosen penguji.
    """
    if stage:
        st.markdown(f'<span class="stage-badge">{stage}</span>', unsafe_allow_html=True)
    st.markdown(f"### {icon} {title}")
    if subtitle:
        st.caption(subtitle)
    st.markdown("---")


FEATURE_LABELS = {
    "omzet": "Omzet (Rp)",
    "konsistensi": "Konsistensi (Hari Aktif)",
    "jml_faktur": "Jumlah Faktur",
}
FEATURE_COLORS = {
    "omzet": "#2e86de",
    "konsistensi": "#1a7a4a",
    "jml_faktur": "#8e44ad",
}


# ════════════════════════════════════════════════════════════
#  HEADER UTAMA
# ════════════════════════════════════════════════════════════
st.markdown("""
<div class="main-header">
  <h1>📊 Dashboard Segmentasi Kinerja Tenaga Penjualan</h1>
  <p>PT Gonusa Prima Distribusi &nbsp;|&nbsp; K-Means Clustering &nbsp;|&nbsp;
     Elbow Method &amp; Silhouette Score Validation &nbsp;|&nbsp; Tugas Akhir D3 Informatika</p>
</div>
""", unsafe_allow_html=True)

st.info("""
### 🔄 Alur Metodologi Penelitian (5 Tahap Data Mining)

**1️⃣ Data Understanding** ➡️ **2️⃣ Data Preprocessing** ➡️ **3️⃣ Modeling**
➡️ **4️⃣ Evaluasi** ➡️ **5️⃣ Interpretasi Cluster**

Setiap tahap ditampilkan sebagai grup tab utama di bawah, dengan sub-tab untuk setiap langkah di dalamnya.
""")


# ════════════════════════════════════════════════════════════
#  SIDEBAR
# ════════════════════════════════════════════════════════════
with st.sidebar:
    st.image("https://img.icons8.com/color/96/bar-chart.png", width=60)
    st.markdown("## ⚙️ Panel Kontrol")
    st.markdown("---")

    # ── 1. Upload Data ────────────────────────────────────
    st.markdown("### 📂 Upload Data Transaksi")
    uploaded = st.file_uploader(
        "Format: Excel (.xlsx) atau CSV (.csv)",
        type=["xlsx", "xls", "csv"],
        help="Dataset harus memiliki kolom: ID Karyawan, Nama Karyawan, Tgl. Faktur, No Faktur, Faktur Netto",
    )

    st.markdown("---")

    # ── 2. Mode Analisis ─────────────────────────────────
    st.markdown("### 🔍 Mode Analisis")
    mode = st.radio(
        "Pilih rentang data:",
        options=["Semua Bulan", "Per Bulan (Filter)"],
        index=0,
        help="'Semua Bulan' menggunakan seluruh data. 'Per Bulan' memfilter berdasarkan bulan yang dipilih.",
    )

    selected_months = []
    BULAN = {
        1:"Januari", 2:"Februari", 3:"Maret", 4:"April",
        5:"Mei", 6:"Juni", 7:"Juli", 8:"Agustus",
        9:"September", 10:"Oktober", 11:"November", 12:"Desember"
    }
    if mode == "Per Bulan (Filter)":
        selected_months = st.multiselect(
            "Pilih Bulan:",
            options=list(BULAN.keys()),
            format_func=lambda x: BULAN[x],
            default=[1],
        )
        if not selected_months:
            st.warning("⚠️ Pilih minimal satu bulan.")

    st.markdown("---")

    # ── 3. Konfigurasi Kandidat Elbow (Tahap Modeling) ────
    st.markdown("### 🎯 Jumlah Cluster (k)")

    if "result" in st.session_state:
        R_side = st.session_state["result"]
        st.success(
            f"**k terpilih: {R_side['k_optimal']}**\n\n"
            f"Silhouette Score: **{R_side['sil_info']['score']:.4f}** "
            f"{R_side['sil_info']['icon']} {R_side['sil_info']['label']}"
        )
    else:
        st.info("k akan ditentukan **otomatis**: Elbow Method (Modeling) → validasi Silhouette (Evaluasi).")

    candidate_window = st.slider(
        "Lebar jendela kandidat di sekitar Elbow:",
        min_value=1, max_value=3, value=1,
        help="Jumlah nilai k di kiri/kanan titik Elbow yang akan diuji dengan Silhouette Score. "
             "Contoh: jika Elbow k=4 dan lebar=1, kandidat = {3, 4, 5}.",
    )

    st.caption(
        "Silhouette Score **hanya dihitung untuk kandidat di sekitar titik Elbow**, "
        "bukan untuk seluruh rentang k — sesuai pemisahan tahap Modeling (Elbow & Kandidat) "
        "dan Evaluasi (Silhouette Score) pada metodologi penelitian."
    )

    # Override manual (opsional)
    with st.expander("🔧 Override k manual (opsional)", expanded=False):
        st.warning(
            "⚠️ Override ini **hanya untuk eksplorasi**. "
            "Untuk hasil Tugas Akhir gunakan k hasil alur Elbow → Silhouette."
        )
        k_override = st.slider(
            "Pilih k secara manual:", min_value=2, max_value=10, value=3,
            help="Nilai ini menggantikan k yang dipilih sistem melalui alur Elbow → Silhouette.",
        )
        use_override = st.checkbox("Aktifkan override k manual", value=False)
    if not use_override:
        k_override = None

    st.markdown("---")

    # ── 4. Tombol Clustering ──────────────────────────────
    run_clustering = st.button(
        "▶️ Jalankan Clustering",
        type="primary",
        use_container_width=True,
        help="Klik untuk menjalankan seluruh pipeline: Data Preprocessing (cleaning → agregasi → "
             "feature engineering → deteksi outlier → IQR capping → normalisasi) → "
             "Modeling (elbow → kandidat → K-Means) → Evaluasi (silhouette score)",
    )

    st.markdown("---")
    st.caption(
        "📖 **Referensi**: K-Means Clustering | Elbow Method | "
        "Silhouette Score | IQR Capping (Winsorization) | StandardScaler | PCA\n\n"
        "🎓 Tugas Akhir — D3 Informatika"
    )


# ════════════════════════════════════════════════════════════
#  MAIN CONTENT
# ════════════════════════════════════════════════════════════
if uploaded is None:
    # ── Landing Page ──────────────────────────────────────
    st.info("👈 **Mulai dengan mengupload file data transaksi penjualan di sidebar kiri.**")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        **📋 Format Data yang Didukung**
        - Microsoft Excel (`.xlsx`, `.xls`)
        - CSV (`.csv`)

        **Kolom yang Dibutuhkan:**
        | Kolom | Keterangan |
        |---|---|
        | ID Karyawan | ID unik tenaga penjualan |
        | Nama Karyawan | Nama tenaga penjualan |
        | Tgl. Faktur | Tanggal transaksi |
        | No Faktur | Nomor faktur unik |
        | Faktur Netto | Nilai penjualan bersih |
        """)
    with col2:
        st.markdown("""
        **⚙️ 5 Tahap Metodologi Penelitian**

        1. 🔍 **Data Understanding** — EDA & deteksi outlier (eksploratif)
        2. 🛠️ **Data Preprocessing** — Cleaning, agregasi, feature engineering,
           IQR capping, normalisasi
        3. 🧩 **Modeling** — Elbow Method
        4. 📐 **Evaluasi** — Silhouette Score
        5. 🔍 **Interpretasi Cluster** — Visualisasi, profil, insight, kesimpulan
        """)
    with col3:
        st.markdown("""
        **📊 Output yang Dihasilkan**

        - 📊 EDA lengkap (histogram, boxplot, korelasi)
        - 🎯 Deteksi outlier (IQR) & ringkasan nilai yang dicapping
        - 📈 Grafik Elbow Curve & kandidat Silhouette
        - 🌐 3D Scatter Plot & 2D PCA Plot interaktif
        - 📦 Box Plot & Centroid Comparison
        - 📋 Karakteristik & kesimpulan
        - 💾 Download CSV hasil
        """)
    st.stop()


# ════════════════════════════════════════════════════════════
#  LOAD DATA
# ════════════════════════════════════════════════════════════
@st.cache_data(show_spinner=False)
def load_raw_data(file_bytes: bytes, file_name: str) -> pd.DataFrame:
    if file_name.endswith(".csv"):
        return pd.read_csv(io.BytesIO(file_bytes))
    else:
        return pd.read_excel(io.BytesIO(file_bytes))


with st.spinner("📂 Membaca file data..."):
    try:
        raw_df = load_raw_data(uploaded.read(), uploaded.name)
        st.success(f"✅ File **{uploaded.name}** berhasil dimuat — {len(raw_df):,} baris, {len(raw_df.columns)} kolom.")
    except Exception as e:
        st.error(f"❌ Gagal membaca file: {e}")
        st.stop()

# Deteksi kolom (bagian dari Tahap 2 — Data Preprocessing, ditampilkan di
# sub-tab Data Cleaning). Dilakukan di sini karena hasilnya (col_map)
# dibutuhkan oleh seluruh sub-tab lain sebagai variabel bersama.
try:
    col_map = detect_columns(raw_df)
except ValueError as e:
    st.error(f"❌ {e}")
    st.stop()


# ════════════════════════════════════════════════════════════
#  TAB UTAMA — 5 Tahap Metodologi Data Mining
# ════════════════════════════════════════════════════════════
(
    tab_understanding,
    tab_preprocessing,
    tab_modeling,
    tab_evaluation,
    tab_interpretation,
) = st.tabs([
    "1️⃣ Data Understanding",
    "2️⃣ Data Preprocessing",
    "3️⃣ Modeling",
    "4️⃣ Evaluasi",
    "5️⃣ Interpretasi Cluster",
])


# ════════════════════════════════════════════════════════════
#  PRA-KOMPUTASI BERSAMA (bersifat PRATINJAU/EKSPLORATIF saja)
#  Cleaning + agregasi + feature engineering + deteksi outlier di sini
#  HANYA untuk keperluan tampilan pada Tahap 1 (Data Understanding) dan
#  Tahap 2 (Data Preprocessing) SEBELUM tombol "Jalankan Clustering"
#  ditekan. Transformasi RESMI yang benar-benar dipakai untuk Modeling
#  dijalankan ulang di dalam blok PIPELINE (setelah tombol diklik).
# ════════════════════════════════════════════════════════════
try:
    df_clean, clean_report = load_and_clean(raw_df.copy(), col_map)
except Exception as e:
    st.error(f"❌ Preprocessing gagal: {e}")
    st.stop()

if mode == "Per Bulan (Filter)" and selected_months:
    df_filtered = filter_by_month(df_clean, selected_months)
else:
    df_filtered = df_clean

df_agg_preview = aggregate_transactions(df_filtered)
df_feat_preview = feature_engineering(df_agg_preview)

# Deteksi outlier (IQR) — TAHAP 1 (Data Understanding): murni analisis,
# TIDAK ada transformasi data di sini (nilai tidak diubah).
outlier_info = detect_outliers_iqr(df_feat_preview, FEATURES)

# IQR Capping (Winsorization) — TAHAP 2 (Data Preprocessing): baru di sinilah
# transformasi/perubahan NILAI benar-benar dilakukan (bounds yang dipakai
# persis sama dengan hasil deteksi outlier di atas).
df_feat_capped_preview, change_log_preview, cap_summary_preview = iqr_capping(
    df_feat_preview, outlier_info["bounds"], FEATURES
)


# ════════════════════════════════════════════════════════════════════
#  ██████  TAHAP 1 — DATA UNDERSTANDING  ██████
#  Tujuan: memahami dataset SEBELUM diolah. Murni eksplorasi & analisis
#  awal — TIDAK ADA proses transformasi data permanen pada tahap ini.
# ════════════════════════════════════════════════════════════════════
with tab_understanding:
    st.caption(
        "Tahap ini mencakup identifikasi masalah penelitian, pemahaman struktur dataset, "
        "dan Exploratory Data Analysis (EDA) — termasuk deteksi outlier. **Tidak ada data yang "
        "diubah/ditransformasi** pada tahap ini; nilai fitur yang ditampilkan bersifat pratinjau "
        "untuk keperluan eksplorasi."
    )

    sub_data, sub_info, sub_eda = st.tabs([
        "📋 Data Awal", "🔎 Info Dataset", "📊 EDA & Deteksi Outlier",
    ])

    # ──────────────────────────────────────────────────────
    #  1.1 — Data Awal
    # ──────────────────────────────────────────────────────
    with sub_data:
        section_header("📋", "Data Awal", "Preview dataset transaksi mentah, sebelum melalui proses apapun",
                        stage="DATA UNDERSTANDING")

        c1, c2, c3 = st.columns(3)
        with c1: metric_card("Jumlah Baris", f"{len(raw_df):,}", "#2e86de")
        with c2: metric_card("Jumlah Kolom", f"{len(raw_df.columns)}", "#1a7a4a")
        with c3: metric_card("Nama File", f"{uploaded.name}", "#8e44ad")

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown("#### 🗂️ Nama Kolom Dataset")
        st.dataframe(pd.DataFrame({"Kolom": raw_df.columns.astype(str)}), use_container_width=True, hide_index=True)

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown("#### 👀 Preview Dataset Mentah (50 baris pertama)")
        st.dataframe(raw_df.head(50), use_container_width=True)

        st.caption(
            "Data pada tab ini adalah data transaksi **mentah** hasil upload, "
            "sebelum melalui proses apapun. Lihat tab **🔎 Info Dataset** untuk "
            "ringkasan tipe data, missing value, dan duplikat."
        )

    # ──────────────────────────────────────────────────────
    #  1.2 — Informasi Dataset
    # ──────────────────────────────────────────────────────
    with sub_info:
        section_header("🔎", "Informasi Dataset", "Tipe data, missing value, duplikat, dan statistik singkat dataset mentah",
                        stage="DATA UNDERSTANDING")

        overview = dataset_overview(raw_df)

        c1, c2, c3 = st.columns(3)
        with c1: metric_card("Total Missing Value", f"{overview['missing']['Jumlah Missing'].sum():,}", "#e74c3c")
        with c2: metric_card("Baris Duplikat", f"{overview['n_duplicate']:,}", "#f39c12")
        with c3: metric_card("Jumlah Kolom", f"{len(raw_df.columns)}", "#2e86de")

        st.markdown("<br>", unsafe_allow_html=True)

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("#### 🏷️ Tipe Data per Kolom")
            st.dataframe(overview["dtypes"], use_container_width=True, hide_index=True)
        with col_b:
            st.markdown("#### ❓ Missing Value per Kolom")
            st.dataframe(overview["missing"], use_container_width=True, hide_index=True)

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown("#### 📐 Statistik Singkat (Kolom Numerik)")
        if not overview["describe"].empty:
            st.dataframe(overview["describe"].style.format("{:,.2f}"), use_container_width=True)
        else:
            st.info("Tidak ada kolom numerik pada dataset mentah.")

        st.caption(
            f"Ditemukan **{overview['n_duplicate']:,} baris duplikat penuh** pada dataset mentah. "
            "Baris duplikat akan dihapus pada tahap **Data Preprocessing → Data Cleaning**."
        )

    # ──────────────────────────────────────────────────────
    #  1.3 — EDA & Deteksi Outlier
    # ──────────────────────────────────────────────────────
    with sub_eda:
        section_header("📊", "Exploratory Data Analysis (EDA) & Deteksi Outlier",
                        "Analisis eksploratif atas 3 fitur input K-Means — murni analisis, belum ada transformasi",
                        stage="DATA UNDERSTANDING")

        st.markdown(
            "EDA dilakukan atas **pratinjau** hasil agregasi & feature engineering (Omzet, Konsistensi, "
            "Jumlah Faktur) untuk memahami sebaran, pola, dan hubungan antar fitur sebelum data benar-benar "
            "diproses lebih lanjut pada tahap Data Preprocessing."
        )

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown("#### 📐 Statistik Deskriptif")
        desc_eda = df_feat_preview[FEATURES].describe().T
        desc_eda.index = [FEATURE_LABELS[f] for f in FEATURES]
        desc_eda.columns = ["Count", "Mean", "Std", "Min", "Q1", "Median", "Q3", "Max"]
        st.dataframe(desc_eda.style.format("{:,.2f}"), use_container_width=True)

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown("#### 📊 Histogram Setiap Fitur (Distribusi Data)")
        st.caption("Histogram menunjukkan sebaran/distribusi nilai masing-masing fitur.")
        h1, h2, h3 = st.columns(3)
        for col_w, feat in zip([h1, h2, h3], FEATURES):
            with col_w:
                st.plotly_chart(
                    plot_histogram(df_feat_preview[feat], FEATURE_LABELS[feat], FEATURE_COLORS[feat]),
                    use_container_width=True, key=f"eda_hist_{feat}",
                )

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown("#### 📦 Boxplot Setiap Fitur")
        st.caption("Boxplot membantu melihat sebaran, median, dan indikasi awal keberadaan outlier.")
        b1, b2, b3 = st.columns(3)
        for col_w, feat in zip([b1, b2, b3], FEATURES):
            with col_w:
                st.plotly_chart(
                    plot_boxplot_single(df_feat_preview[feat], FEATURE_LABELS[feat], FEATURE_COLORS[feat]),
                    use_container_width=True, key=f"eda_box_{feat}",
                )

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown("#### 🔥 Correlation Matrix / Heatmap")
        st.caption("Mengukur kekuatan hubungan linear antar fitur. Nilai mendekati 1 atau -1 menunjukkan korelasi kuat.")
        st.plotly_chart(
            plot_correlation_heatmap(df_feat_preview, FEATURES, FEATURE_LABELS),
            use_container_width=True, key="eda_corr_heatmap",
        )

        st.markdown("---")

        # ── Deteksi Outlier (IQR) — bagian dari EDA, murni analisis ──
        st.markdown("#### 🎯 Deteksi Outlier (Metode IQR)")
        st.markdown(
            "Outlier dideteksi menggunakan metode **Interquartile Range (IQR)**: nilai dianggap outlier "
            "jika berada di luar rentang **[Q1 − 1,5×IQR, Q3 + 1,5×IQR]**. Pada tahap ini outlier "
            "**hanya dideteksi/diidentifikasi** — penanganannya (IQR Capping) dilakukan pada tahap "
            "**Data Preprocessing**, bukan di sini."
        )

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown("##### 📐 Statistik & Batas IQR per Fitur")
        df_bounds = pd.DataFrame([
            {
                "Fitur": FEATURE_LABELS[f],
                "Q1": outlier_info["bounds"][f]["Q1"],
                "Q3": outlier_info["bounds"][f]["Q3"],
                "IQR": outlier_info["bounds"][f]["IQR"],
                "Lower Bound": outlier_info["bounds"][f]["lower"],
                "Upper Bound": outlier_info["bounds"][f]["upper"],
            }
            for f in FEATURES
        ])
        st.dataframe(df_bounds.style.format({
            "Q1": "{:,.2f}", "Q3": "{:,.2f}", "IQR": "{:,.2f}",
            "Lower Bound": "{:,.2f}", "Upper Bound": "{:,.2f}",
        }), use_container_width=True, hide_index=True)

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown("##### 🚩 Data yang Terdeteksi sebagai Outlier")
        if len(outlier_info["detail"]) > 0:
            detail_display = outlier_info["detail"].copy()
            detail_display["omzet"] = detail_display["omzet"].apply(fmt_rp)
            st.dataframe(
                detail_display[["id_karyawan", "nama_karyawan", "omzet", "konsistensi", "jml_faktur", "fitur_outlier"]]
                .rename(columns={
                    "id_karyawan": "ID Karyawan", "nama_karyawan": "Nama Karyawan",
                    "omzet": "Omzet", "konsistensi": "Konsistensi", "jml_faktur": "Jml Faktur",
                    "fitur_outlier": "Fitur Penyebab Outlier",
                }),
                use_container_width=True, hide_index=True,
            )
            st.caption(
                "Penanganan baris-baris ini (IQR Capping/Winsorization) dilakukan pada tahap "
                "**Data Preprocessing → IQR Capping**."
            )
        else:
            st.success("✅ Tidak ada outlier terdeteksi pada data ini.")


# ════════════════════════════════════════════════════════════════════
#  ██████  TAHAP 2 — DATA PREPROCESSING  ██████
#  Seluruh transformasi data (cleaning, agregasi, feature engineering,
#  penanganan outlier, normalisasi) HANYA dilakukan pada tahap ini.
# ════════════════════════════════════════════════════════════════════
with tab_preprocessing:
    st.caption(
        "Seluruh proses persiapan data sebelum clustering: deteksi kolom, data cleaning, "
        "penanganan missing value & duplikat, agregasi data, feature engineering, "
        "IQR Capping (Winsorization), dan normalisasi (StandardScaler)."
    )

    sub_clean, sub_agg, sub_feat, sub_capping, sub_scaler = st.tabs([
        "🧹 Data Cleaning", "🔗 Agregasi Data", "🔢 Feature Engineering",
        "🧊 IQR Capping", "📏 Normalisasi",
    ])

    # ──────────────────────────────────────────────────────
    #  2.1 — Data Cleaning (termasuk Deteksi Kolom)
    # ──────────────────────────────────────────────────────
    with sub_clean:
        section_header("🧹", "Deteksi Kolom & Data Cleaning",
                        "Pemetaan kolom mentah ke kolom kerja standar, lalu pembersihan data transaksi",
                        stage="DATA PREPROCESSING")

        # ── Deteksi Kolom ──────────────────────────────────
        st.markdown("#### 🗺️ Deteksi Kolom")
        st.caption(
            "Sistem mendeteksi kolom secara otomatis (case-insensitive, mendukung beberapa alias nama "
            "kolom) sehingga dashboard tetap berfungsi meskipun nama kolom pada file mentah sedikit berbeda."
        )
        df_col_map = pd.DataFrame([
            {"Kolom Kerja Standar": std_name, "Terdeteksi dari Kolom Asli": raw_name}
            for std_name, raw_name in col_map.items()
        ])
        st.dataframe(df_col_map, use_container_width=True, hide_index=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Data Cleaning ──────────────────────────────────
        st.markdown("#### 🧹 Data Cleaning")
        st.markdown(
            "Tahap **Data Cleaning** bertujuan memastikan data transaksi yang digunakan valid dan konsisten. "
            "Proses yang dilakukan secara berurutan:\n\n"
            "1. Menghapus **baris duplikat penuh** — dicek pada **dataset mentah** (seluruh kolom asli), "
            "**sebelum** kolom dipotong menjadi 5 kolom kerja. Ini mencegah baris yang sebenarnya berbeda "
            "(mis. beberapa item produk dalam satu No Faktur yang sama) salah dianggap duplikat hanya karena "
            "kolom pembedanya sudah tidak ikut dipilih.\n"
            "2. Mengonversi kolom tanggal & nilai transaksi ke tipe data yang benar.\n"
            "3. Menghapus baris dengan **nilai kosong (missing value)** pada kolom kritis "
            "(ID Karyawan, Tgl. Faktur, No Faktur, Faktur Netto).\n"
            "4. Menghapus transaksi dengan **Faktur Netto ≤ 0** (tidak merepresentasikan penjualan valid)."
        )

        if mode == "Per Bulan (Filter)" and selected_months:
            st.info(f"🗓️ Mode **Per Bulan** aktif — menampilkan data bulan: {', '.join([BULAN[m] for m in selected_months])}")

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown("##### 🧹 Ringkasan Data Cleaning (Data Dapat Ditelusuri)")
        c1, c2, c3, c4, c5 = st.columns(5)
        with c1: metric_card("Data Mentah",         f"{clean_report['total_raw']:,}",        "#1a3a5c")
        with c2: metric_card("Duplikat Dihapus",    f"{clean_report['dropped_duplicate']:,}","#8e44ad")
        with c3: metric_card("Missing Dihapus",     f"{clean_report['dropped_na']:,}",       "#e74c3c")
        with c4: metric_card("Netto ≤ 0 Dihapus",   f"{clean_report['dropped_negative']:,}", "#f39c12")
        with c5: metric_card("Data Bersih",         f"{clean_report['total_clean']:,}",      "#2e86de")

        st.markdown("<br>", unsafe_allow_html=True)

        col_before, col_after = st.columns(2)
        with col_before:
            st.markdown("##### 🔹 Sebelum Cleaning (Data Mentah, 20 baris)")
            st.dataframe(raw_df.head(20), use_container_width=True)
        with col_after:
            st.markdown("##### 🔸 Sesudah Cleaning (20 baris)")
            st.dataframe(df_filtered.head(20), use_container_width=True)

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown("##### 📊 Statistik Data Setelah Cleaning")
        date_min = df_filtered["tgl_faktur"].min().strftime("%d %b %Y")
        date_max = df_filtered["tgl_faktur"].max().strftime("%d %b %Y")

        c1, c2, c3, c4 = st.columns(4)
        with c1: metric_card("Jumlah Tenaga Penjualan", f"{df_filtered['id_karyawan'].nunique()}", "#2e86de")
        with c2: metric_card("Total Transaksi (Baris)", f"{len(df_filtered):,}", "#1a7a4a")
        with c3: metric_card("Rentang Tanggal", f"{date_min} – {date_max}", "#8e44ad")
        with c4: metric_card("Total Faktur Unik", f"{df_filtered['no_faktur'].nunique():,}", "#f39c12")

    # ──────────────────────────────────────────────────────
    #  2.2 — Agregasi Data
    # ──────────────────────────────────────────────────────
    with sub_agg:
        section_header("🔗", "Agregasi Data", "Mengubah data transaksi menjadi data per tenaga penjualan (belum menjadi fitur K-Means)",
                        stage="DATA PREPROCESSING")

        st.markdown(
            "Tahap ini **hanya** mengubah data transaksi (banyak baris per sales) menjadi "
            "**data per tenaga penjualan** (satu baris per sales) melalui proses *groupby* "
            "berdasarkan ID Sales. Tahap ini **belum** menentukan fitur mana yang dipakai K-Means — "
            "penentuan fitur dilakukan terpisah pada tab **🔢 Feature Engineering**."
        )

        st.markdown("""
```
        Data Transaksi (banyak baris per sales)
                      ↓
           Group By ID Karyawan
                      ↓
      Total Omzet │ Hari Aktif │ Jumlah Faktur
                      ↓
     Data Agregasi (satu baris per tenaga penjualan)
```
""")

        st.markdown("<br>", unsafe_allow_html=True)

        c1, c2 = st.columns(2)
        with c1: metric_card("Jumlah Transaksi Sebelum Agregasi", f"{len(df_filtered):,}", "#1a7a4a")
        with c2: metric_card("Jumlah Tenaga Penjualan Setelah Agregasi", f"{len(df_agg_preview):,}", "#2e86de")

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown("#### 🔢 Hasil Agregasi Data")
        st.caption("Omzet = sum(Faktur Netto) | Konsistensi = n_unique(Tgl. Faktur) | Jml Faktur = n_unique(No Faktur)")
        df_agg_display = df_agg_preview.copy()
        df_agg_display["omzet"] = df_agg_display["omzet"].apply(fmt_rp)
        st.dataframe(
            df_agg_display.rename(columns={
                "id_karyawan": "ID Karyawan", "nama_karyawan": "Nama Karyawan",
                "omzet": "Omzet", "konsistensi": "Hari Aktif", "jml_faktur": "Jml Faktur",
            }),
            use_container_width=True, hide_index=True,
        )

    # ──────────────────────────────────────────────────────
    #  2.3 — Feature Engineering
    # ──────────────────────────────────────────────────────
    with sub_feat:
        section_header("🔢", "Feature Engineering", "Menentukan fitur akhir yang digunakan sebagai input K-Means",
                        stage="DATA PREPROCESSING")

        st.markdown(
            "Tahap ini **hanya** membentuk/mengonfirmasi fitur akhir yang menjadi input K-Means. "
            "Sesuai metodologi penelitian, fitur yang digunakan **hanya 3**, tanpa fitur turunan tambahan "
            "(Composite Score, Rata-rata Faktur, Omzet per Hari, dsb. telah dihapus dari proses maupun tampilan "
            "karena tidak digunakan sebagai input clustering)."
        )

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown("#### 📐 Penjelasan Setiap Fitur")
        for feat in FEATURES:
            st.markdown(
                f'<div class="step-box"><b>{FEATURE_LABELS[feat]}</b> — {FEATURE_EXPLANATION[feat]}</div>',
                unsafe_allow_html=True,
            )

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown("#### 🔢 Hasil Feature Engineering (Input K-Means)")
        df_feat_display = df_feat_preview.copy()
        df_feat_display["omzet_fmt"] = df_feat_display["omzet"].apply(fmt_rp)
        st.dataframe(
            df_feat_display[["id_karyawan", "nama_karyawan", "omzet_fmt", "konsistensi", "jml_faktur"]].rename(columns={
                "id_karyawan": "ID Karyawan", "nama_karyawan": "Nama Karyawan",
                "omzet_fmt": "Omzet", "konsistensi": "Konsistensi (Hari)", "jml_faktur": "Jumlah Faktur",
            }),
            use_container_width=True, hide_index=True,
        )

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown("#### 📐 Statistik Deskriptif Fitur")
        desc = df_feat_preview[FEATURES].describe().T
        desc.index = [FEATURE_LABELS[f] for f in FEATURES]
        desc.columns = ["Count", "Mean", "Std", "Min", "Q1", "Median", "Q3", "Max"]
        st.dataframe(desc.style.format("{:,.2f}"), use_container_width=True)

    # ──────────────────────────────────────────────────────
    #  2.4 — IQR Capping (Winsorization)
    # ──────────────────────────────────────────────────────
    with sub_capping:
        section_header("🧊", "Penanganan Outlier — IQR Capping (Winsorization)",
                        "Transformasi nilai ekstrem hasil deteksi outlier pada tahap Data Understanding",
                        stage="DATA PREPROCESSING")

        st.markdown(
            "Outlier yang **sudah dideteksi** pada tahap **Data Understanding → EDA & Deteksi Outlier** "
            "kini **ditangani** di sini. Nilai yang berada di luar batas IQR **tidak dihapus**, melainkan "
            "dilakukan **IQR Capping (Winsorization)**, yaitu membatasi nilai ekstrem menjadi batas bawah "
            "(*Lower Bound*) atau batas atas (*Upper Bound*). Pendekatan ini bertujuan mengurangi pengaruh "
            "nilai ekstrem terhadap proses clustering **tanpa menghilangkan data observasi** — seluruh "
            "tenaga penjualan tetap dianalisis."
        )

        n_total = len(df_feat_preview)
        n_capped_rows = df_feat_preview["id_karyawan"].isin(change_log_preview["id_karyawan"]).sum() if len(change_log_preview) else 0

        st.markdown("<br>", unsafe_allow_html=True)

        c1, c2, c3 = st.columns(3)
        with c1: metric_card("Data Sebelum Capping", f"{n_total:,}", "#1a3a5c")
        with c2: metric_card("Data Sesudah Capping", f"{n_total:,}", "#1a7a4a")
        with c3: metric_card("Tenaga Penjualan Terdampak Capping", f"{n_capped_rows:,}", "#f39c12")
        st.caption("Jumlah data sebelum dan sesudah proses outlier **selalu sama** — IQR Capping hanya mengubah nilai, bukan menghapus baris.")

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown("#### 📦 Boxplot Sebelum vs Sesudah Capping")
        oc1, oc2, oc3 = st.columns(3)
        for col_w, feat in zip([oc1, oc2, oc3], FEATURES):
            with col_w:
                st.plotly_chart(
                    plot_outlier_comparison(
                        df_feat_preview[feat], df_feat_capped_preview[feat], FEATURE_LABELS[feat]
                    ),
                    use_container_width=True, key=f"outlier_box_compare_{feat}",
                )

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown("#### 📋 Ringkasan Jumlah Nilai yang Dicapping per Fitur")
        df_cap_summary = pd.DataFrame([
            {"Fitur": FEATURE_LABELS[f], "Jumlah Nilai Dicapping": cap_summary_preview[f]}
            for f in FEATURES
        ])
        st.dataframe(df_cap_summary, use_container_width=True, hide_index=True)

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown("#### 🔄 Tabel Perubahan Nilai (Sebelum → Sesudah Capping)")
        if len(change_log_preview) > 0:
            change_display = change_log_preview.copy()
            change_display["fitur"] = change_display["fitur"].map(FEATURE_LABELS)

            def _fmt_val(row):
                if row["fitur"] == FEATURE_LABELS["omzet"]:
                    return fmt_rp(row["nilai_asli"]), fmt_rp(row["nilai_capped"])
                return f"{row['nilai_asli']:,.2f}", f"{row['nilai_capped']:,.2f}"

            formatted = change_display.apply(_fmt_val, axis=1, result_type="expand")
            change_display["Nilai Asli"] = formatted[0]
            change_display["Nilai Setelah Capping"] = formatted[1]

            st.dataframe(
                change_display[["nama_karyawan", "fitur", "Nilai Asli", "Nilai Setelah Capping"]]
                .rename(columns={"nama_karyawan": "Sales", "fitur": "Fitur"}),
                use_container_width=True, hide_index=True,
            )
            st.caption(f"Menampilkan {len(change_display)} nilai yang benar-benar berubah akibat IQR Capping.")
        else:
            st.success("✅ Tidak ada nilai yang perlu dicapping pada data ini.")

    # ──────────────────────────────────────────────────────
    #  2.5 — Normalisasi (StandardScaler)
    # ──────────────────────────────────────────────────────
    with sub_scaler:
        section_header("📏", "Normalisasi — StandardScaler", "Menstandarisasi fitur (mean=0, std=1) setelah IQR Capping",
                        stage="DATA PREPROCESSING")

        st.markdown(
            "**StandardScaler** mentransformasi setiap fitur agar memiliki **mean = 0** dan "
            "**standar deviasi = 1**. Normalisasi ini penting karena K-Means mengukur jarak Euclidean "
            "antar data — tanpa normalisasi, fitur dengan skala besar (misalnya Omzet dalam Rupiah) akan "
            "mendominasi fitur dengan skala lebih kecil (misalnya Konsistensi dalam satuan hari), sehingga "
            "hasil clustering menjadi bias. Normalisasi dilakukan **setelah** IQR Capping — seluruh "
            "tenaga penjualan (termasuk yang nilainya sempat dicapping) tetap ikut dinormalisasi. "
            "Ini adalah langkah **terakhir** pada tahap Data Preprocessing, sebelum masuk ke tahap Modeling."
        )

        if "result" not in st.session_state:
            st.info("⬅️ Klik **▶️ Jalankan Clustering** di sidebar untuk melihat data hasil normalisasi.")
        else:
            R_scaler = st.session_state["result"]
            df_feat_used = R_scaler["df_feat_capped"]
            X_scaled_used = R_scaler["X_scaled"]

            st.markdown("#### 🔹 Sebelum Normalisasi (Data Hasil IQR Capping)")
            st.caption("Data hasil Feature Engineering yang sudah melalui IQR Capping — inilah input StandardScaler.")
            st.dataframe(
                df_feat_used[["id_karyawan", "nama_karyawan"] + FEATURES],
                use_container_width=True, hide_index=True,
            )

            st.markdown("<br>", unsafe_allow_html=True)

            st.markdown("#### 🔸 Sesudah Normalisasi")
            st.caption("Hasil StandardScaler yang benar-benar dipakai pada proses K-Means Clustering (Tahap Modeling).")
            df_scaled_display = pd.DataFrame(X_scaled_used, columns=FEATURES)
            df_scaled_display.insert(0, "nama_karyawan", df_feat_used["nama_karyawan"].values)
            df_scaled_display.insert(0, "id_karyawan", df_feat_used["id_karyawan"].values)
            st.dataframe(
                df_scaled_display.style.format({f: "{:.4f}" for f in FEATURES}),
                use_container_width=True, hide_index=True,
            )


# ════════════════════════════════════════════════════════════
#  PIPELINE — dijalankan saat tombol diklik
#  Mengeksekusi Tahap 2 (Data Preprocessing) secara RESMI, lalu
#  Tahap 3 (Modeling: Elbow → Kandidat → K-Means) dan Tahap 4
#  (Evaluasi: Silhouette Score). Urutan eksekusi TIDAK diubah dari
#  versi sebelumnya — hanya label/komentar yang disesuaikan agar
#  konsisten dengan 5 tahap metodologi.
# ════════════════════════════════════════════════════════════
if run_clustering:
    pipeline_area = st.empty()
    with pipeline_area.container():
        with st.spinner("⏳ Menjalankan pipeline clustering..."):
            progress = st.progress(0)
            status   = st.empty()

            # ══ TAHAP 2 — DATA PREPROCESSING ══════════════════
            # ── Step 1: Data Cleaning ──────────────────────
            status.info("🧹 [Data Preprocessing] Data Cleaning...")
            df_clean_run, _ = load_and_clean(raw_df.copy(), col_map)
            if mode == "Per Bulan (Filter)" and selected_months:
                df_clean_run = filter_by_month(df_clean_run, selected_months)
            progress.progress(10)

            # ── Step 2: Agregasi Data ─────────────────────
            status.info("🔗 [Data Preprocessing] Agregasi Data...")
            df_agg_run = aggregate_transactions(df_clean_run)
            progress.progress(20)

            # ── Step 3: Feature Engineering ───────────────
            status.info("🔢 [Data Preprocessing] Feature Engineering...")
            df_feat_run = feature_engineering(df_agg_run)
            n_karyawan = len(df_feat_run)

            # Validasi jumlah data minimum — dicek di sini karena IQR Capping
            # TIDAK mengubah jumlah baris (berbeda dari penghapusan outlier).
            if n_karyawan < 3:
                st.error(
                    f"❌ Jumlah tenaga penjualan terlalu sedikit ({n_karyawan} karyawan). "
                    "Minimal 3 karyawan diperlukan untuk melanjutkan proses clustering."
                )
                st.stop()
            progress.progress(28)

            # ── Step 4: Deteksi Outlier (IQR) ─────────────
            # Catatan: pada dashboard, deteksi outlier ditampilkan sebagai
            # bagian dari Tahap 1 (Data Understanding/EDA). Perhitungan
            # bounds tetap dijalankan ulang di sini (secara resmi, atas
            # data hasil pipeline) sebelum dipakai IQR Capping di Step 5.
            status.info("🎯 [Data Preprocessing] Deteksi Outlier (IQR)...")
            outlier_info_run = detect_outliers_iqr(df_feat_run, FEATURES)
            progress.progress(34)

            # ── Step 5: IQR Capping (Winsorization) ───────
            # Outlier TIDAK dihapus — nilai ekstrem dibatasi ke Lower/Upper
            # Bound. Jumlah baris SEBELUM dan SESUDAH tahap ini selalu sama.
            status.info("🧊 [Data Preprocessing] IQR Capping (Winsorization)...")
            df_feat_capped_run, change_log_run, cap_summary_run = iqr_capping(
                df_feat_run, outlier_info_run["bounds"], FEATURES
            )
            progress.progress(40)

            # ── Step 6: Normalisasi (StandardScaler) ──────
            status.info("📏 [Data Preprocessing] Normalisasi — StandardScaler...")
            X_scaled_run, scaler = scale_features(df_feat_capped_run)
            progress.progress(48)

            # ══ TAHAP 3 — MODELING ══════════════════════════
            # ── Step 7: Elbow Method ───────────────────────
            status.info("📈 [Modeling] Elbow Method...")
            k_max_allowed = min(10, n_karyawan - 1)
            wcss_values   = run_elbow_method(X_scaled_run, range(1, k_max_allowed + 1))
            elbow_k       = find_elbow_k(wcss_values)
            progress.progress(58)

            # ── Step 8: Penentuan Kandidat Cluster ────────
            status.info("🎯 [Modeling] Penentuan Kandidat Cluster (sekitar Elbow)...")
            k_min_candidate = 2
            candidate_ks = get_candidate_ks(
                elbow_k, k_min_candidate, k_max_allowed, window=candidate_window
            )
            if not candidate_ks:
                candidate_ks = [max(k_min_candidate, min(elbow_k, k_max_allowed))]
            progress.progress(66)

            # ══ TAHAP 4 — EVALUASI ══════════════════════════
            # ── Step 9: Silhouette Score (HANYA kandidat) ─
            # Silhouette Score TIDAK termasuk tahap Modeling — di sinilah
            # tahap Evaluasi dimulai: setiap kandidat k hasil Elbow Method
            # dievaluasi kualitas clustering-nya menggunakan Silhouette Score.
            status.info("✅ [Evaluasi] Menghitung Silhouette Score untuk kandidat...")
            sil_per_k = compute_silhouette_per_k(X_scaled_run, candidate_ks)
            best_sil_k = find_best_sil_k(sil_per_k)

            # k yang digunakan: override manual jika diaktifkan, otherwise kandidat terbaik
            k_final = k_override if k_override else best_sil_k
            progress.progress(74)

            # ══ TAHAP 3 — MODELING (implementasi final) ════
            # ── Step 10: KMeans ────────────────────────────
            # Model final dibentuk menggunakan k yang telah divalidasi pada
            # tahap Evaluasi — bagian dari implementasi algoritma K-Means
            # (Modeling) yang menggunakan kandidat hasil Elbow Method.
            status.info(f"🤖 [Modeling] Menjalankan K-Means (k={k_final})...")
            model     = fit_kmeans(X_scaled_run, k_final)
            df_result_run = assign_clusters(df_feat_capped_run, model)

            # Label kinerja
            label_map = get_cluster_labels(k_final)
            df_result_run["label_kinerja"] = df_result_run["cluster_rank"].map(label_map)

            # ── Bangun rank_map, lalu kirim ke denormalize ──
            rank_map_raw_to_rank = (
                df_result_run[["cluster_raw", "cluster_rank"]]
                .drop_duplicates()
                .set_index("cluster_raw")["cluster_rank"]
                .to_dict()
            )
            df_centroids_run = denormalize_centroids(model, scaler, rank_map_raw_to_rank)
            df_centroids_run["label_kinerja"] = df_centroids_run["cluster_rank"].map(label_map)
            progress.progress(86)

            # ══ TAHAP 4 — EVALUASI (skor final) ═════════════
            # ── Step 11: Evaluasi hasil clustering ────────
            status.info("✅ [Evaluasi] Menghitung Silhouette Score final & PCA...")
            X_pca_run, explained_var_run = compute_pca_2d(X_scaled_run)

            sil_score_final = compute_silhouette(X_scaled_run, model.labels_)
            sil_info_run    = interpret_silhouette(sil_score_final)
            progress.progress(96)
            status.success("🎉 Proses selesai.")
            progress.progress(100)

            # ── Simpan ke session state ───────────────────
            st.session_state["result"] = {
                "df_result":     df_result_run,
                "df_centroids":  df_centroids_run,
                "df_feat_capped": df_feat_capped_run,  # data hasil IQR Capping — input scaler
                "change_log":    change_log_run,        # tabel nilai yang berubah akibat capping
                "cap_summary":   cap_summary_run,        # jumlah nilai dicapping per fitur
                "outlier_info":  outlier_info_run,       # bounds & detail deteksi outlier
                "X_scaled":      X_scaled_run,
                "wcss_values":   wcss_values,
                "candidate_ks":  candidate_ks,
                "sil_per_k":     sil_per_k,
                "elbow_k":       elbow_k,
                "k_optimal":     best_sil_k,
                "k_final":       k_final,
                "X_pca":         X_pca_run,
                "explained_var": explained_var_run,
                "sil_info":      sil_info_run,
                "label_map":     label_map,
                "candidate_window": candidate_window,
                "k":             k_final,
            }
    # Bersihkan area progress sementara — hasil lengkap tersedia di setiap tab.
    pipeline_area.empty()


# ════════════════════════════════════════════════════════════
#  AMBIL HASIL DARI SESSION STATE (dipakai oleh Tahap 3, 4, 5)
# ════════════════════════════════════════════════════════════
has_result = "result" in st.session_state
if has_result:
    R            = st.session_state["result"]
    df_result    = R["df_result"]
    df_centroids = R["df_centroids"]
    wcss_values  = R["wcss_values"]
    candidate_ks = R["candidate_ks"]
    sil_per_k    = R["sil_per_k"]
    elbow_k      = R["elbow_k"]
    k_optimal    = R["k_optimal"]
    k_used       = R["k_final"]
    X_pca        = R["X_pca"]
    explained    = R["explained_var"]
    sil_info     = R["sil_info"]
    label_map    = R["label_map"]
    candidate_window_used = R.get("candidate_window", candidate_window)


# ════════════════════════════════════════════════════════════════════
#  ██████  TAHAP 3 — MODELING  ██████
#  Hanya berisi proses pembentukan model clustering: penentuan kandidat
#  jumlah cluster (Elbow Method) dan implementasi algoritma K-Means.
#  Silhouette Score TIDAK termasuk di sini (lihat Tahap 4 — Evaluasi).
# ════════════════════════════════════════════════════════════════════
with tab_modeling:
    st.caption(
        "Tahap pembentukan model clustering: menentukan kandidat jumlah cluster menggunakan "
        "Elbow Method, kemudian mengimplementasikan algoritma K-Means Clustering menggunakan "
        "kandidat tersebut. Silhouette Score **tidak** dihitung di sini — lihat tahap **4️⃣ Evaluasi**."
    )

    sub_elbow, sub_kmeans_process = st.tabs([
        "📈 Elbow Method", "🤖 Proses K-Means",
    ])

    # ──────────────────────────────────────────────────────
    #  3.1 — Elbow Method & Kandidat Cluster
    # ──────────────────────────────────────────────────────
    with sub_elbow:
        section_header("📈", "Elbow Method",
                        "Menentukan kandidat jumlah cluster (k) menggunakan Elbow Method",
                        stage="MODELING")

        if not has_result:
            st.info("⬅️ Klik **▶️ Jalankan Clustering** di sidebar untuk memulai analisis.")
        else:
            st.markdown('<div class="flow-box">Langkah 1: Elbow Method (WCSS, k=1..{})</div>'.format(max(wcss_values.keys())), unsafe_allow_html=True)
            st.plotly_chart(plot_elbow(wcss_values, optimal_k=elbow_k), use_container_width=True, key="elbow_chart")
            st.caption(
                f"Titik Elbow terdeteksi otomatis (metode *maximum perpendicular distance*) pada **k = {elbow_k}**."
            )

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown(
                '<div class="flow-box">Langkah 2: Penentuan Kandidat Cluster di Sekitar Elbow</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f"Berdasarkan titik Elbow **k = {elbow_k}** (lebar jendela = ±{candidate_window_used}), "
                f"kandidat jumlah cluster yang akan diuji lebih lanjut pada tahap **Evaluasi** adalah "
                f"**{{{', '.join(map(str, candidate_ks))}}}**."
            )
            st.dataframe(
                pd.DataFrame({"Kandidat k": candidate_ks}),
                use_container_width=True, hide_index=True,
            )
            st.caption(
                "Kandidat di atas selanjutnya digunakan untuk membentuk model K-Means (lihat sub-tab "
                "**🤖 Proses K-Means**) dan divalidasi menggunakan Silhouette Score pada tahap "
                "**4️⃣ Evaluasi**."
            )

    # ──────────────────────────────────────────────────────
    #  3.2 — Proses K-Means
    # ──────────────────────────────────────────────────────
    with sub_kmeans_process:
        section_header("🤖", "Implementasi Algoritma K-Means",
                        "Parameter dan alur algoritma K-Means yang digunakan pada kandidat hasil Elbow Method",
                        stage="MODELING")

        if not has_result:
            st.info("⬅️ Klik **▶️ Jalankan Clustering** di sidebar untuk memulai analisis.")
        else:
            st.caption(
                "Tab ini hanya menjelaskan **proses/alur algoritma** K-Means secara visual — "
                "bukan implementasi ulang, dan tidak menghitung iterasi centroid secara manual."
            )

            st.markdown("#### ⚙️ Parameter K-Means yang Digunakan")
            df_params = pd.DataFrame([
                {"Parameter": "n_clusters",   "Nilai": str(k_used),      "Keterangan": "Jumlah cluster final (kandidat Elbow Method, divalidasi pada tahap Evaluasi)"},
                {"Parameter": "init",         "Nilai": "k-means++",      "Keterangan": "Metode inisialisasi centroid"},
                {"Parameter": "random_state", "Nilai": "42",             "Keterangan": "Seed untuk reproduksibilitas"},
                {"Parameter": "n_init",       "Nilai": "10",             "Keterangan": "Jumlah inisialisasi berbeda"},
                {"Parameter": "max_iter",     "Nilai": "300",            "Keterangan": "Batas maksimum iterasi"},
                {"Parameter": "Scaler",       "Nilai": "StandardScaler", "Keterangan": "Normalisasi fitur (mean=0, std=1) — dari tahap Data Preprocessing"},
            ])
            st.dataframe(df_params, use_container_width=True, hide_index=True)

            st.markdown("<br>", unsafe_allow_html=True)

            st.markdown("#### 🔄 Alur Algoritma K-Means")
            steps = [
                "Menggunakan kandidat jumlah cluster (k) hasil Elbow Method",
                "Inisialisasi centroid menggunakan k-means++",
                "Menghitung jarak Euclidean setiap data ke tiap centroid",
                "Assign data ke centroid terdekat",
                "Menghitung ulang posisi centroid baru",
                "Ulangi (iterasi) hingga konvergen atau mencapai max_iter",
                "Menghasilkan cluster akhir untuk dievaluasi pada tahap Evaluasi (Silhouette Score)",
            ]
            for i, step in enumerate(steps, start=1):
                st.markdown(f'<div class="step-box">Langkah {i}. {step}</div>', unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════
#  ██████  TAHAP 4 — EVALUASI  ██████
#  Mengevaluasi hasil model menggunakan Silhouette Score. Dihitung
#  HANYA pada kandidat jumlah cluster hasil Elbow Method (Tahap 3),
#  bukan pada seluruh rentang k=2..10.
# ════════════════════════════════════════════════════════════════════
with tab_evaluation:
    section_header("📐", "Evaluasi Model — Silhouette Score",
                    "Mengevaluasi kualitas cluster HANYA pada kandidat hasil Elbow Method, lalu memilih k terbaik",
                    stage="EVALUASI")

    if not has_result:
        st.info("⬅️ Klik **▶️ Jalankan Clustering** di sidebar untuk memulai analisis.")
    else:
        st.markdown(
            "**Mengapa Silhouette Score digunakan?** Silhouette Score dipilih sebagai metode evaluasi "
            "kualitas cluster karena mengukur **dua aspek sekaligus** dalam satu nilai: seberapa dekat "
            "suatu data dengan anggota clusternya sendiri (**kohesi**), dan seberapa jauh data tersebut "
            "dari cluster lain (**separasi**). Nilainya berkisar dari **-1 hingga 1** — semakin mendekati "
            "1, semakin baik struktur cluster yang terbentuk. Berbeda dengan WCSS pada Elbow Method (yang "
            "hanya mengukur kekompakan internal cluster tanpa mempertimbangkan pemisahan antar cluster), "
            "Silhouette Score memberikan gambaran yang lebih lengkap mengenai kualitas hasil clustering, "
            "sehingga cocok digunakan untuk **memvalidasi** kandidat k yang diperoleh dari Elbow Method."
        )

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(
            '<div class="flow-box">Langkah 1: Silhouette Score — HANYA untuk Kandidat Elbow</div>',
            unsafe_allow_html=True,
        )
        st.caption(
            "Silhouette Score dihitung **hanya untuk kandidat hasil Elbow Method** (Tahap Modeling), "
            "bukan untuk seluruh rentang k (k=2..10) — Silhouette berfungsi memvalidasi kandidat, "
            "bukan mencari k dari awal."
        )
        st.plotly_chart(plot_silhouette_per_k(sil_per_k, best_k=k_optimal, elbow_k=elbow_k), use_container_width=True, key="silhouette_chart")

        df_compare = pd.DataFrame({
            "Kandidat k": candidate_ks,
            "WCSS": [round(wcss_values.get(k, float("nan")), 2) for k in candidate_ks],
            "Silhouette Score": [round(sil_per_k.get(k, float("nan")), 4) for k in candidate_ks],
        })
        df_compare["Keterangan"] = df_compare["Kandidat k"].apply(
            lambda k: "⭐ TERPILIH — Silhouette Tertinggi" if k == k_optimal else ""
        )
        st.dataframe(df_compare, use_container_width=True, hide_index=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="flow-box">Langkah 2: Keputusan Final Jumlah Cluster</div>', unsafe_allow_html=True)
        st.success(
            f"✅ **k yang digunakan untuk clustering: {k_used}** "
            f"(Silhouette Score = **{sil_per_k[k_optimal]:.4f}** — {sil_info['label']} {sil_info['icon']})\n\n"
            f"**Alasan pemilihan:** k = {k_optimal} dipilih karena memberikan Silhouette Score **tertinggi** "
            f"di antara kandidat {{{', '.join(map(str, candidate_ks))}}} yang diperoleh dari titik Elbow (k={elbow_k}) "
            f"pada tahap Modeling. "
            + ("Nilai k ini menggantikan hasil sistem melalui **override manual**."
               if k_used != k_optimal else
               "Tidak ada override manual aktif, sehingga k hasil validasi Silhouette digunakan langsung.")
        )

        st.markdown("---")

        # ── Silhouette Score Final (model akhir) ──────────
        st.markdown('<div class="flow-box">Langkah 3: Silhouette Score Model Akhir</div>', unsafe_allow_html=True)
        col_s1, col_s2 = st.columns([1, 2])

        with col_s1:
            score_display = f"{sil_info['score']:.4f}" if sil_info["score"] is not None else "N/A"
            st.markdown(f"""
            <div class="silhouette-box" style="border-color:{sil_info['color']}; background:{sil_info['color']}15;">
                <div style="font-size:3rem; font-weight:800; color:{sil_info['color']}; text-align:center;">
                    {score_display}
                </div>
                <div style="text-align:center; font-size:1.1rem; font-weight:600; color:{sil_info['color']};">
                    {sil_info['icon']} {sil_info['label']}
                </div>
                <div style="text-align:center; font-size:0.85rem; margin-top:8px; color:#555;">
                </div>
            </div>
            """, unsafe_allow_html=True)

        with col_s2:
            st.markdown("**Tabel Interpretasi Silhouette Score**")
            df_sil_table = pd.DataFrame([
                {"Rentang Nilai": "0.71 – 1.00", "Interpretasi": "Struktur cluster sangat baik", "Status": "✅"},
                {"Rentang Nilai": "0.51 – 0.70", "Interpretasi": "Struktur cluster baik",        "Status": "✅"},
                {"Rentang Nilai": "0.26 – 0.50", "Interpretasi": "Struktur cluster cukup",       "Status": "✅"},
                {"Rentang Nilai": "≤ 0.25",       "Interpretasi": "Struktur cluster tidak berarti","Status":"❌"},
            ])
            st.dataframe(df_sil_table, use_container_width=True, hide_index=True)

        st.caption(
            "Nilai Silhouette Score model akhir ini identik dengan skor kandidat k terpilih pada tabel "
            "di atas — dihitung dari model K-Means final (tahap Modeling) yang menggunakan k tersebut."
        )


# ════════════════════════════════════════════════════════════════════
#  ██████  TAHAP 5 — INTERPRETASI CLUSTER  ██████
#  Interpretasi hasil clustering: karakteristik cluster, visualisasi,
#  profil, dan kesimpulan. TIDAK ADA
#  proses perhitungan baru di tahap ini — hanya interpretasi hasil.
# ════════════════════════════════════════════════════════════════════
with tab_interpretation:
    st.caption(
        "Interpretasi hasil clustering: visualisasi, profil & karakteristik setiap cluster, "
        "Kesimpulan akhir. Tahap ini **tidak melakukan proses "
        "perhitungan baru** — seluruh angka yang ditampilkan berasal dari tahap Modeling & Evaluasi."
    )

    sub_viz, sub_char, sub_concl = st.tabs([
        "🌐 Visualisasi Cluster", "🔍 Karakteristik & Insight Cluster", "📝 Kesimpulan",
    ])

    # ──────────────────────────────────────────────────────
    #  5.1 — Visualisasi Cluster
    # ──────────────────────────────────────────────────────
    with sub_viz:
        section_header("🌐", "Visualisasi Cluster", "Visualisasi segmentasi kinerja tenaga penjualan",
                        stage="INTERPRETASI CLUSTER")

        if not has_result:
            st.info("⬅️ Klik **▶️ Jalankan Clustering** di sidebar untuk memulai analisis.")
        else:
            st.markdown(f"#### 📊 Ringkasan Hasil — {k_used} Cluster Terbentuk")
            cols = st.columns(k_used + 1)
            with cols[0]:
                metric_card("Total Tenaga Penjualan", str(len(df_result)), "#1a3a5c")

            for i, (rank, label) in enumerate(label_map.items()):
                n = len(df_result[df_result["label_kinerja"] == label])
                colors = ["#1a7a4a", "#2e86de", "#f39c12", "#e74c3c", "#8e44ad", "#16a085", "#d35400"]
                with cols[i + 1]:
                    metric_card(label, str(n), colors[i % len(colors)])

            st.markdown("<br>", unsafe_allow_html=True)

            st.markdown("#### 🌐 3D Scatter Plot (Omzet × Konsistensi × Jumlah Faktur)")
            st.caption("Setiap titik mewakili satu tenaga penjualan. Hover untuk melihat detail.")
            st.plotly_chart(plot_3d_scatter(df_result), use_container_width=True, key="scatter_3d_chart")

            st.markdown("#### 🗺️ 2D PCA Plot (Proyeksi Flat)")
            st.caption("PCA memproyeksikan data 3D ke bidang 2D untuk melihat separasi antar cluster secara visual.")
            st.plotly_chart(plot_pca_2d(df_result, X_pca, explained), use_container_width=True, key="pca_2d_chart")

            st.markdown("#### 📦 Distribusi Metrik per Cluster")
            st.plotly_chart(plot_boxplots(df_result), use_container_width=True, key="cluster_boxplots_chart")

            st.markdown("#### 📊 Perbandingan Centroid Antar Cluster")
            st.plotly_chart(plot_centroid_comparison(df_result), use_container_width=True, key="centroid_comparison_chart")

            col_pie, col_centroid = st.columns([1, 1.6])
            with col_pie:
                st.plotly_chart(plot_cluster_distribution(df_result), use_container_width=True, key="cluster_distribution_chart")

            with col_centroid:
                st.markdown("#### 📍 Tabel Nilai Centroid (Skala Asli)")
                df_c_display = df_centroids[["label_kinerja", "omzet", "konsistensi", "jml_faktur", "cluster_rank"]].copy()
                df_c_display = df_c_display.sort_values("cluster_rank", ascending=True)
                df_c_display = df_c_display.drop(columns=["cluster_rank"])
                df_c_display.columns = ["Label Kinerja", "Omzet (Rp)", "Konsistensi (Hari)", "Jumlah Faktur"]
                df_c_display["Omzet (Rp)"]         = df_c_display["Omzet (Rp)"].apply(lambda x: f"Rp {x:,.0f}")
                df_c_display["Konsistensi (Hari)"]  = df_c_display["Konsistensi (Hari)"].apply(lambda x: f"{x:.1f}")
                df_c_display["Jumlah Faktur"]       = df_c_display["Jumlah Faktur"].apply(lambda x: f"{x:.1f}")
                st.dataframe(df_c_display, use_container_width=True, hide_index=True)

    # ──────────────────────────────────────────────────────
    #  5.2 — Karakteristik & Insight Cluster
    # ──────────────────────────────────────────────────────
    with sub_char:
        section_header("🔍", "Karakteristik",
                        "Profil statistik setiap cluster",
                        stage="INTERPRETASI CLUSTER")

        if not has_result:
            st.info("⬅️ Klik **▶️ Jalankan Clustering** di sidebar untuk memulai analisis.")
        else:
            st.markdown("#### 📐 Statistik Deskriptif per Cluster")
            cluster_stats = cluster_statistics(df_result)

            for label, stats in cluster_stats.items():
                with st.expander(f"🏷️ **{label}** — {stats['n']} karyawan", expanded=False):
                    cols_stat = st.columns(3)
                    for col_w, feat in zip(cols_stat, FEATURES):
                        with col_w:
                            st.markdown(f"**{FEATURE_LABELS[feat]}**")
                            m_df = pd.DataFrame({
                                "Statistik": ["Mean", "Median", "Std Dev"],
                                "Nilai": [
                                    f"{stats['mean'].get(feat, 0):,.2f}",
                                    f"{stats['median'].get(feat, 0):,.2f}",
                                    f"{stats['std'].get(feat, 0):,.2f}",
                                ],
                            })
                            st.dataframe(m_df, use_container_width=True, hide_index=True)

            st.markdown("<br>", unsafe_allow_html=True)
            st.caption(
                "Nilai Silhouette Score & keputusan jumlah cluster dapat dilihat pada tahap "
                "**4️⃣ Evaluasi**."
            )

    # ──────────────────────────────────────────────────────
    #  5.3 — Kesimpulan
    # ──────────────────────────────────────────────────────
    with sub_concl:
        section_header("📝", "Kesimpulan", "Ringkasan akhir hasil segmentasi kinerja tenaga penjualan",
                        stage="INTERPRETASI CLUSTER")

        if not has_result:
            st.info("⬅️ Klik **▶️ Jalankan Clustering** di sidebar untuk memulai analisis.")
        else:
            best_label = label_map[0]
            worst_label = label_map[max(label_map.keys())]
            n_best = len(df_result[df_result["label_kinerja"] == best_label])
            n_worst = len(df_result[df_result["label_kinerja"] == worst_label])

            total_capped = sum(R["cap_summary"].values())
            st.markdown(f"""
Berdasarkan proses **K-Means Clustering** dengan **k = {k_used}** cluster (kandidat diperoleh dari
Elbow Method pada tahap Modeling, divalidasi dengan Silhouette Score pada tahap Evaluasi), data
**{len(df_result)} tenaga penjualan** berhasil disegmentasikan berdasarkan tiga fitur: **Omzet**,
**Konsistensi**, dan **Jumlah Faktur**.

- **Silhouette Score akhir: {sil_info['score']:.4f}** ({sil_info['label']} {sil_info['icon']})
- Kategori **{best_label}** beranggotakan **{n_best} tenaga penjualan**, sedangkan kategori
  **{worst_label}** beranggotakan **{n_worst} tenaga penjualan**.
- Pada tahap Data Preprocessing, proses **deteksi outlier (IQR) & IQR Capping (Winsorization)**
  telah diterapkan pada {total_capped} nilai ekstrem di 3 fitur — nilai dibatasi ke batas IQR
  tanpa menghapus satu pun data observasi, sehingga seluruh **{len(df_result)} tenaga penjualan**
  tetap ikut dianalisis.
            """)

            st.markdown("<br>", unsafe_allow_html=True)

            st.markdown("#### 📋 Ringkasan Jumlah Anggota per Kategori Kinerja")
            df_summary = df_result["label_kinerja"].value_counts().reset_index()
            df_summary.columns = ["Kategori Kinerja", "Jumlah Tenaga Penjualan"]
            st.dataframe(df_summary, use_container_width=True, hide_index=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # ── Filter & Tabel Lengkap ─────────────────────
            st.markdown("#### 📄 Tabel Lengkap Hasil Clustering")
            col_filter1, col_filter2 = st.columns([2, 1])
            with col_filter1:
                selected_labels = st.multiselect(
                    "Filter berdasarkan Kategori Kinerja:",
                    options=sorted(df_result["label_kinerja"].unique()),
                    default=sorted(df_result["label_kinerja"].unique()),
                )
            with col_filter2:
                sort_by = st.selectbox(
                    "Urutkan berdasarkan:",
                    options=["omzet", "konsistensi", "jml_faktur"],
                    format_func=lambda x: FEATURE_LABELS[x],
                )

            df_show = df_result[df_result["label_kinerja"].isin(selected_labels)].copy()
            df_show = df_show.sort_values(sort_by, ascending=False).reset_index(drop=True)
            df_show.index += 1

            df_display = df_show[[
                "id_karyawan", "nama_karyawan", "label_kinerja",
                "omzet", "konsistensi", "jml_faktur",
            ]].copy()
            df_display.columns = [
                "ID Karyawan", "Nama Karyawan", "Kategori Kinerja",
                "Omzet (Rp)", "Konsistensi (Hari)", "Jumlah Faktur",
            ]
            df_display["Omzet (Rp)"] = df_display["Omzet (Rp)"].apply(lambda x: f"Rp {x:,.0f}")

            st.dataframe(df_display, use_container_width=True)
            st.caption(f"Menampilkan {len(df_display)} dari {len(df_result)} tenaga penjualan.")

            st.markdown("<br>", unsafe_allow_html=True)

            # ── Download CSV ──────────────────────────────
            st.markdown("#### 💾 Export Hasil Clustering")
            df_export = df_result[[
                "id_karyawan", "nama_karyawan", "label_kinerja", "cluster_rank",
                "omzet", "konsistensi", "jml_faktur",
            ]].copy()
            df_export.columns = [
                "ID Karyawan", "Nama Karyawan", "Kategori Kinerja", "Cluster Rank",
                "Omzet", "Konsistensi (Hari)", "Jumlah Faktur",
            ]
            df_export = df_export.sort_values("Cluster Rank", ascending=True)
            csv_bytes = df_export.to_csv(index=False).encode("utf-8-sig")  # BOM untuk Excel

            col_dl1, col_dl2 = st.columns([1, 3])
            with col_dl1:
                st.download_button(
                    label="⬇️ Download CSV",
                    data=csv_bytes,
                    file_name=f"hasil_clustering_k{k_used}.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            with col_dl2:
                st.info(
                    f"File CSV berisi {len(df_export)} baris dengan {len(df_export.columns)} kolom. "
                    f"Encoding UTF-8 BOM — kompatibel dengan Microsoft Excel."
                )