import pandas as pd
import numpy as np
import streamlit as st

# Fitur utama yang digunakan sebagai input K-Means (sesuai BAB III).
# Didefinisikan di sini juga (selain di modules.clustering) agar modul
# preprocessing tidak perlu bergantung/circular-import ke modules.clustering.
FEATURES = ["omzet", "konsistensi", "jml_faktur"]


# ─────────────────────────────────────────────
#  Deteksi nama kolom secara fleksibel
# ─────────────────────────────────────────────
COLUMN_ALIASES = {
    "id_karyawan": ["id karyawan", "id_karyawan", "employee id", "emp id"],
    "nama_karyawan": ["karyawan", "nama karyawan", "nama_karyawan", "salesperson", "nama sales"],
    "tgl_faktur": ["tgl. faktur", "tgl faktur", "tanggal faktur", "invoice date", "date"],
    "no_faktur": ["no faktur", "no. faktur", "nomor faktur", "invoice no", "invoice number"],
    "faktur_netto": ["faktur netto", "faktur_netto", "netto", "total netto", "net amount"],
}


def detect_columns(df: pd.DataFrame) -> dict:
    """
    Deteksi nama kolom dataset secara fleksibel (case-insensitive).
    Kembalikan dict mapping key standar → nama kolom asli di dataframe.
    Raise ValueError jika kolom wajib tidak ditemukan.
    """
    cols_lower = {c.lower().strip(): c for c in df.columns}
    mapping = {}
    missing = []

    for key, aliases in COLUMN_ALIASES.items():
        found = None
        for alias in aliases:
            if alias.lower() in cols_lower:
                found = cols_lower[alias.lower()]
                break
        if found:
            mapping[key] = found
        else:
            missing.append(key)

    if missing:
        raise ValueError(
            f"Kolom berikut tidak ditemukan di dataset: {missing}\n"
            f"Kolom yang tersedia: {list(df.columns)}"
        )
    return mapping


# ─────────────────────────────────────────────
#  REVISI 1 — Informasi Dataset (Tahap 1: Data Understanding)
#  Ringkasan tipe data, missing value, duplikat, dan statistik singkat
#  dari dataset MENTAH (sebelum proses cleaning apapun), agar pengguna
#  dapat menelusuri kondisi data sebelum diubah.
# ─────────────────────────────────────────────
def dataset_overview(df: pd.DataFrame) -> dict:
    """
    Data Understanding – Informasi Dataset.
    Kembalikan dict berisi:
      - dtypes:      DataFrame (Kolom, Tipe Data)
      - missing:     DataFrame (Kolom, Jumlah Missing, Persentase)
      - n_duplicate: int, jumlah baris duplikat penuh (semua kolom sama)
      - describe:    DataFrame statistik deskriptif kolom numerik
    """
    dtypes_df = pd.DataFrame({
        "Kolom": df.columns.astype(str),
        "Tipe Data": [str(t) for t in df.dtypes],
    })

    missing_count = df.isna().sum()
    missing_df = pd.DataFrame({
        "Kolom": missing_count.index.astype(str),
        "Jumlah Missing": missing_count.values,
        "Persentase (%)": (missing_count.values / max(len(df), 1) * 100).round(2),
    })

    n_duplicate = int(df.duplicated().sum())

    numeric_df = df.select_dtypes(include=[np.number])
    describe_df = numeric_df.describe().T if not numeric_df.empty else pd.DataFrame()

    return {
        "dtypes": dtypes_df,
        "missing": missing_df,
        "n_duplicate": n_duplicate,
        "describe": describe_df,
    }


def load_and_clean(df: pd.DataFrame, col_map: dict) -> pd.DataFrame:
    """
    Data Preparation – Data Cleaning:
    1. Cek & hapus baris duplikat PENUH pada dataset MENTAH (seluruh kolom
       asli, subset eksplisit) — dilakukan SEBELUM kolom dipotong menjadi 5
       kolom kerja. Ini penting: jika duplicate check dijalankan SETELAH
       kolom dipotong, baris yang sebenarnya berbeda (mis. beberapa item
       produk dalam satu No Faktur yang sama) bisa salah dianggap duplikat
       hanya karena kolom pembedanya (produk, qty, dll.) sudah hilang.
       Dengan mengecek pada dataset mentah, baris hanya dianggap duplikat
       jika SELURUH kolom yang ada benar-benar identik.
    2. Ambil hanya kolom yang dibutuhkan & rename ke nama standar
    3. Konversi Tgl. Faktur & Faktur Netto ke tipe data yang benar
    4. Drop baris dengan nilai kosong di kolom kritis
    5. Filter Faktur Netto > 0
    """
    total_raw = len(df)

    # 1. Duplicate check pada dataset MENTAH — subset eksplisit mencakup
    #    SEMUA kolom yang ada di file asli, apa pun jumlah/isinya, sehingga
    #    logikanya tidak diam-diam bergantung pada dataframe yang sedang aktif.
    raw_cols = list(df.columns)
    df = df.drop_duplicates(subset=raw_cols)
    after_dup = len(df)

    # 2. Pilih kolom yang dibutuhkan & rename ke nama standar
    needed = [col_map[k] for k in col_map]
    df_clean = df[needed].copy()
    df_clean.columns = list(col_map.keys())

    # 3. Konversi tipe
    df_clean["tgl_faktur"] = pd.to_datetime(df_clean["tgl_faktur"], errors="coerce")
    df_clean["faktur_netto"] = pd.to_numeric(df_clean["faktur_netto"], errors="coerce")

    # 4. Drop missing values pada kolom kritis
    before_na = len(df_clean)
    df_clean.dropna(subset=["id_karyawan", "tgl_faktur", "no_faktur", "faktur_netto"], inplace=True)
    after_na = len(df_clean)

    # 5. Filter transaksi negatif / nol
    df_clean = df_clean[df_clean["faktur_netto"] > 0]
    after_filter = len(df_clean)

    report = {
        "total_raw": total_raw,
        "dropped_duplicate": total_raw - after_dup,
        "dropped_na": before_na - after_na,
        "dropped_negative": after_na - after_filter,
        "total_clean": after_filter,
    }
    return df_clean, report


def filter_by_month(df: pd.DataFrame, months: list) -> pd.DataFrame:
    """
    Filter data berdasarkan daftar bulan (integer 1-12).
    Jika months kosong atau None → return semua data.
    """
    if not months:
        return df
    return df[df["tgl_faktur"].dt.month.isin(months)]


# ─────────────────────────────────────────────
#  REVISI 2 — Agregasi Data (Tahap 2: Data Preparation, TERPISAH dari Feature Engineering)
#  Tahap ini HANYA mengubah data transaksi menjadi data per sales:
#  group by ID Sales → total omzet, jumlah faktur, hari aktif.
#  Tidak ada perhitungan fitur turunan di sini.
# ─────────────────────────────────────────────
def aggregate_transactions(df_clean: pd.DataFrame) -> pd.DataFrame:
    """
    Data Preparation – Agregasi Data.
    Mengubah data transaksi (banyak baris per sales) menjadi
    data per tenaga penjualan (satu baris per sales).
    """
    # Standardisasi nama berdasarkan ID (mengatasi variasi ejaan nama yang sama)
    nama_map = (
        df_clean.groupby("id_karyawan")["nama_karyawan"]
        .agg(lambda x: x.mode().iloc[0])
    )
    df_clean = df_clean.copy()
    df_clean["nama_karyawan"] = df_clean["id_karyawan"].map(nama_map)

    # Agregasi berdasarkan ID sales saja
    df_agg = (
        df_clean.groupby("id_karyawan")
        .agg(
            nama_karyawan=("nama_karyawan", "first"),
            omzet=("faktur_netto", "sum"),
            konsistensi=("tgl_faktur", "nunique"),
            jml_faktur=("no_faktur", "nunique"),
        )
        .reset_index()
    )
    return df_agg


# ─────────────────────────────────────────────
#  REVISI 2 — Feature Engineering (Tahap 2: Data Preparation, TERPISAH dari Agregasi)
#  Tahap ini HANYA membentuk/mengonfirmasi fitur yang akan
#  digunakan oleh K-Means. TIDAK ADA fitur tambahan di luar:
#  Omzet, Konsistensi, Jumlah Faktur.
# ─────────────────────────────────────────────
FEATURE_EXPLANATION = {
    "omzet":       "Total nilai Faktur Netto (penjualan bersih) milik seorang tenaga penjualan "
                    "selama periode data — mencerminkan besar kontribusi omzet.",
    "konsistensi": "Jumlah hari unik seorang tenaga penjualan tercatat melakukan transaksi "
                    "(n_unique Tgl. Faktur) — mencerminkan keteraturan/konsistensi aktivitas penjualan.",
    "jml_faktur":  "Jumlah faktur unik (n_unique No Faktur) yang diterbitkan seorang tenaga "
                    "penjualan — mencerminkan volume transaksi yang ditangani.",
}


def feature_engineering(df_agg: pd.DataFrame) -> pd.DataFrame:
    """
    Data Preparation – Feature Engineering.
    Memilih & mengonfirmasi kolom fitur akhir yang menjadi input K-Means:
    omzet, konsistensi, jml_faktur. Tidak menambahkan fitur turunan lain
    (Composite Score, Omzet/Hari, dsb dihapus sesuai revisi sidang).
    """
    keep_cols = ["id_karyawan", "nama_karyawan"] + FEATURES
    df_feat = df_agg[keep_cols].copy()
    return df_feat


# ─────────────────────────────────────────────
#  REVISI 4 — Deteksi Outlier (Tahap 1: Data Understanding, metode IQR)
#  & IQR Capping / Winsorization (Tahap 2: Data Preparation)
#  Dilakukan SETELAH feature engineering & EDA, SEBELUM normalisasi.
#  Outlier TIDAK dihapus — nilai ekstrem dibatasi (capping) ke batas IQR
#  agar tidak ada observasi/baris yang hilang dari data penelitian.
# ─────────────────────────────────────────────
def detect_outliers_iqr(df_feat: pd.DataFrame, features: list = None) -> dict:
    """
    Deteksi outlier menggunakan metode IQR untuk setiap fitur.
    Kembalikan dict:
      - bounds: {fitur: {Q1, Q3, IQR, lower, upper}}
      - is_outlier: pd.Series boolean (True jika baris outlier di >=1 fitur)
      - detail: DataFrame baris yang terdeteksi sebagai outlier beserta
                fitur mana yang melebihi batas.
    """
    if features is None:
        features = FEATURES

    bounds = {}
    outlier_flags = pd.DataFrame(index=df_feat.index)

    for col in features:
        q1 = df_feat[col].quantile(0.25)
        q3 = df_feat[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        bounds[col] = {"Q1": q1, "Q3": q3, "IQR": iqr, "lower": lower, "upper": upper}
        outlier_flags[col] = (df_feat[col] < lower) | (df_feat[col] > upper)

    is_outlier = outlier_flags.any(axis=1)

    detail = df_feat[is_outlier].copy()
    detail["fitur_outlier"] = outlier_flags[is_outlier].apply(
        lambda row: ", ".join([c for c in features if row[c]]), axis=1
    )

    return {
        "bounds": bounds,
        "is_outlier": is_outlier,
        "detail": detail,
    }


def iqr_capping(df_feat: pd.DataFrame, bounds: dict, features: list = None) -> tuple:
    """
    REVISI — IQR Capping (Winsorization).
    Outlier TIDAK dihapus. Nilai yang berada di luar batas IQR "dipangkas"
    (clip) ke batas terdekat:
      - nilai < Lower Bound  → diganti Lower Bound
      - nilai > Upper Bound  → diganti Upper Bound
    Batas (bounds) yang dipakai adalah batas yang SUDAH dihitung sebelumnya
    oleh detect_outliers_iqr() pada data asli (sebelum capping) — sehingga
    tahap "Deteksi Outlier" dan "IQR Capping" tetap terpisah secara konsep,
    persis seperti alur Elbow → Kandidat → Silhouette (deteksi dulu, baru
    tindakan). Jumlah baris data SEBELUM dan SESUDAH capping selalu SAMA.

    Kembalikan:
      - df_capped:  DataFrame hasil capping (jumlah baris identik dengan input)
      - change_log: DataFrame berisi HANYA baris yang nilainya benar-benar
                     berubah (id_karyawan, nama_karyawan, fitur, nilai_asli,
                     nilai_capped)
      - summary:    dict {fitur: jumlah_nilai_yang_dicapping}
    """
    if features is None:
        features = FEATURES

    df_capped = df_feat.copy()
    change_records = []
    summary = {f: 0 for f in features}

    for col in features:
        lower = bounds[col]["lower"]
        upper = bounds[col]["upper"]
        original = df_capped[col].copy()

        # Winsorization: clip nilai ke [lower, upper]. Baris TIDAK dihapus.
        capped_values = original.clip(lower=lower, upper=upper)
        changed_mask = capped_values != original

        n_changed = int(changed_mask.sum())
        summary[col] = n_changed

        if n_changed > 0:
            changed_idx = df_capped.index[changed_mask]
            for idx in changed_idx:
                change_records.append({
                    "id_karyawan":   df_capped.loc[idx, "id_karyawan"],
                    "nama_karyawan": df_capped.loc[idx, "nama_karyawan"],
                    "fitur":         col,
                    "nilai_asli":    original.loc[idx],
                    "nilai_capped":  capped_values.loc[idx],
                })

        df_capped[col] = capped_values

    change_log = pd.DataFrame(
        change_records,
        columns=["id_karyawan", "nama_karyawan", "fitur", "nilai_asli", "nilai_capped"],
    )
    return df_capped, change_log, summary