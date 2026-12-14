"""Pipeline Machine Learning K-Means Clustering untuk Global YouTube Statistics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "subscribers",
    "video views",
    "uploads",
    "video_views_for_the_last_30_days",
]

FEATURE_LABELS = {
    "subscribers": "Subscribers",
    "video views": "Total Video Views",
    "uploads": "Jumlah Uploads",
    "video_views_for_the_last_30_days": "Video Views (30 Hari Terakhir)",
}


@dataclass
class PipelineResult:
    """Menyimpan seluruh artefak dan hasil evaluasi pipeline K-Means."""

    df_raw: pd.DataFrame
    df_clean: pd.DataFrame
    df_hasil: pd.DataFrame
    anomalous_rows: pd.DataFrame
    anomaly_summary: dict[str, int]
    missing_table: pd.DataFrame
    iqr_summary: pd.DataFrame
    skew_before: pd.Series
    skew_after: pd.Series
    X_log: pd.DataFrame
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    train_labels: np.ndarray
    test_labels: np.ndarray
    k_metrics: pd.DataFrame
    k_best: int
    k_final: int
    sil_train: float
    sil_test: float
    stability_df: pd.DataFrame
    pca: PCA
    pca_variance: float
    pca_variance_ratio: np.ndarray
    scaler: StandardScaler
    kmeans: KMeans
    profile_median: pd.DataFrame
    cluster_names: dict[int, str]
    cluster_descriptions: dict[int, str]


def load_raw_dataset(source: Any) -> pd.DataFrame:
    """Membaca CSV dataset dengan fallback encoding latin-1 sesuai notebook."""
    for encoding in ("utf-8", "latin-1"):
        try:
            if hasattr(source, "seek"):
                source.seek(0)
            df = pd.read_csv(source, encoding=encoding)
            missing_req = [col for col in FEATURES if col not in df.columns]
            if missing_req:
                raise ValueError(
                    f"Kolom wajib tidak ditemukan pada CSV: {', '.join(missing_req)}"
                )
            return df
        except UnicodeDecodeError:
            continue
    raise ValueError("Gagal membaca file CSV dengan encoding utf-8 maupun latin-1.")


def _build_cluster_metadata(
    profile_median: pd.DataFrame, k_final: int
) -> tuple[dict[int, str], dict[int, str]]:
    """Menghasilkan nama dan deskripsi interpretasi tiap klaster."""
    names: dict[int, str] = {}
    descriptions: dict[int, str] = {}

    if k_final == 2 and len(profile_median) == 2:
        low_cluster = int(profile_median["video_views_for_the_last_30_days"].idxmin())
        high_cluster = int(profile_median["video_views_for_the_last_30_days"].idxmax())
        names[low_cluster] = f"Klaster {low_cluster} — Audiens Besar, Aktivitas Terbaru Rendah"
        descriptions[low_cluster] = (
            "Memiliki jumlah subscribers dan total penayangan yang tinggi, tetapi jumlah "
            "uploads dan penayangan 30 hari terakhir relatif sangat rendah."
        )
        names[high_cluster] = f"Klaster {high_cluster} — Channel Aktif & Produktif"
        descriptions[high_cluster] = (
            "Memiliki frekuensi unggahan video yang tinggi serta memperoleh penayangan "
            "30 hari terakhir yang besar secara konsisten."
        )
    else:
        ordered = profile_median.sort_values(
            "video_views_for_the_last_30_days", ascending=False
        ).index.tolist()
        for rank_idx, cid in enumerate(ordered, start=1):
            cid_int = int(cid)
            names[cid_int] = f"Klaster {cid_int} (Peringkat Aktivitas #{rank_idx})"
            descriptions[cid_int] = (
                f"Kelompok dengan median {int(profile_median.loc[cid, 'uploads']):,} uploads "
                f"dan {int(profile_median.loc[cid, 'video_views_for_the_last_30_days']):,} views 30 hari."
            )

    return names, descriptions


def run_pipeline(df_raw: pd.DataFrame, k_override: int | None = None) -> PipelineResult:
    """Menjalankan seluruh tahapan preprocessing, K-Means, evaluasi, dan profiling."""
    df_clean = df_raw.copy()

    uploads_zero_mask = df_clean["uploads"] == 0
    views_zero_mask = df_clean["video views"] == 0
    if "created_year" in df_clean.columns:
        year_anom_mask = df_clean["created_year"] < 2005
    else:
        year_anom_mask = pd.Series(False, index=df_clean.index)

    anomaly_summary = {
        "total_rows": int(len(df_raw)),
        "total_cols": int(df_raw.shape[1]),
        "duplicates": int(df_raw.duplicated().sum()),
        "uploads_zero": int(uploads_zero_mask.sum()),
        "views_zero": int(views_zero_mask.sum()),
        "year_lt_2005": int(year_anom_mask.sum()),
    }

    mv_counts = df_raw.isnull().sum()
    missing_table = (
        pd.DataFrame(
            {
                "Kolom": mv_counts.index,
                "Jumlah Kosong": mv_counts.values,
                "Persentase (%)": (mv_counts.values / len(df_raw) * 100).round(2),
            }
        )
        .query("`Jumlah Kosong` > 0")
        .sort_values("Jumlah Kosong", ascending=False)
        .reset_index(drop=True)
    )

    # Pembersihan sesuai notebook
    df_clean["uploads"] = df_clean["uploads"].replace(0, np.nan)
    df_clean["video views"] = df_clean["video views"].replace(0, np.nan)
    if "created_year" in df_clean.columns:
        df_clean.loc[df_clean["created_year"] < 2005, "created_year"] = np.nan

    dropped_mask = df_clean[FEATURES].isnull().any(axis=1)
    anom_mask = uploads_zero_mask | views_zero_mask | year_anom_mask | dropped_mask
    anom_cols = [c for c in ["Youtuber", "category", "Country", "created_year"] + FEATURES if c in df_raw.columns]
    anomalous_rows = df_raw.loc[anom_mask, anom_cols].copy()
    anomalous_rows["Alasan Anomali / Dihapus"] = [
        ", ".join(
            reason
            for reason, flag in [
                ("uploads = 0", bool(uploads_zero_mask.loc[idx])),
                ("video views = 0", bool(views_zero_mask.loc[idx])),
                ("created_year < 2005", bool(year_anom_mask.loc[idx])),
                ("missing fitur utama", bool(dropped_mask.loc[idx])),
            ]
            if flag
        )
        for idx in anomalous_rows.index
    ]

    df_clean = df_clean.dropna(subset=FEATURES).copy()
    anomaly_summary["clean_rows"] = int(len(df_clean))
    anomaly_summary["removed_rows"] = int(len(df_raw) - len(df_clean))

    # Pemeriksaan outlier metode IQR (tidak dihapus)
    iqr_rows = []
    for col in FEATURES:
        q1, q3 = df_clean[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        n_out = int(((df_clean[col] < q1 - 1.5 * iqr) | (df_clean[col] > q3 + 1.5 * iqr)).sum())
        iqr_rows.append(
            {
                "Fitur": col,
                "Label": FEATURE_LABELS[col],
                "Q1": float(q1),
                "Q3": float(q3),
                "Jumlah Outlier": n_out,
                "Persentase (%)": round(n_out / len(df_clean) * 100, 1),
            }
        )
    iqr_summary = pd.DataFrame(iqr_rows)

    # Transformasi log1p
    X_log = np.log1p(df_clean[FEATURES])
    skew_before = df_clean[FEATURES].skew().round(2)
    skew_after = X_log.skew().round(2)

    # Split 80/20 & StandardScaler (fit pada training saja)
    X_train_log, X_test_log = train_test_split(X_log, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train = pd.DataFrame(
        scaler.fit_transform(X_train_log), columns=FEATURES, index=X_train_log.index
    )
    X_test = pd.DataFrame(
        scaler.transform(X_test_log), columns=FEATURES, index=X_test_log.index
    )

    # Evaluasi k = 2..10 pada data training
    k_range = list(range(2, 11))
    inertia_vals, sil_vals = [], []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_train)
        inertia_vals.append(round(float(km.inertia_), 2))
        sil_vals.append(round(float(silhouette_score(X_train, km.labels_)), 4))

    k_metrics = pd.DataFrame(
        {"k": k_range, "inertia": inertia_vals, "silhouette": sil_vals}
    )
    k_best = int(k_metrics.loc[k_metrics["silhouette"].idxmax(), "k"])
    k_final = int(k_override) if k_override is not None else k_best

    # Pelatihan model akhir
    kmeans = KMeans(n_clusters=k_final, random_state=42, n_init=10)
    kmeans.fit(X_train)
    train_labels = kmeans.labels_
    test_labels = kmeans.predict(X_test)

    sil_train = float(silhouette_score(X_train, train_labels))
    sil_test = float(silhouette_score(X_test, test_labels))

    # Uji kestabilan pada 6 random_state
    stability_rows = []
    for seed in [0, 1, 7, 21, 42, 100]:
        km = KMeans(n_clusters=k_final, random_state=seed, n_init=10).fit(X_train)
        stability_rows.append(
            {
                "random_state": seed,
                "inertia": round(float(km.inertia_), 2),
                "silhouette": round(float(silhouette_score(X_train, km.labels_)), 4),
            }
        )
    stability_df = pd.DataFrame(stability_rows)

    # Reduksi dimensi PCA 2 komponen
    pca = PCA(n_components=2, random_state=42)
    pca_train = pca.fit_transform(X_train)
    pca_test = pca.transform(X_test)
    pca_variance = float(pca.explained_variance_ratio_.sum())

    # Gabungkan seluruh hasil untuk profil klaster
    X_all = pd.concat([X_train, X_test])
    labels_all = kmeans.predict(X_all)
    pca_all = np.vstack([pca_train, pca_test])
    split_labels = ["Training"] * len(X_train) + ["Testing"] * len(X_test)

    meta_cols = [c for c in ["Youtuber", "category", "Country", "created_year", "rank"] if c in df_clean.columns]
    df_hasil = df_clean.loc[X_all.index, meta_cols + FEATURES].copy()
    df_hasil["cluster"] = labels_all
    df_hasil["PC1"] = pca_all[:, 0]
    df_hasil["PC2"] = pca_all[:, 1]
    df_hasil["split"] = split_labels

    profile_median = df_hasil.groupby("cluster")[FEATURES].median().round(0)
    profile_median["jumlah_channel"] = df_hasil["cluster"].value_counts().sort_index()
    profile_median["persentase"] = (
        profile_median["jumlah_channel"] / len(df_hasil) * 100
    ).round(1)

    cluster_names, cluster_descriptions = _build_cluster_metadata(profile_median, k_final)

    return PipelineResult(
        df_raw=df_raw,
        df_clean=df_clean,
        df_hasil=df_hasil,
        anomalous_rows=anomalous_rows,
        anomaly_summary=anomaly_summary,
        missing_table=missing_table,
        iqr_summary=iqr_summary,
        skew_before=skew_before,
        skew_after=skew_after,
        X_log=X_log,
        X_train=X_train,
        X_test=X_test,
        train_labels=train_labels,
        test_labels=test_labels,
        k_metrics=k_metrics,
        k_best=k_best,
        k_final=k_final,
        sil_train=sil_train,
        sil_test=sil_test,
        stability_df=stability_df,
        pca=pca,
        pca_variance=pca_variance,
        pca_variance_ratio=pca.explained_variance_ratio_,
        scaler=scaler,
        kmeans=kmeans,
        profile_median=profile_median,
        cluster_names=cluster_names,
        cluster_descriptions=cluster_descriptions,
    )


def predict_single_channel(
    result: PipelineResult,
    subscribers: float,
    video_views: float,
    uploads: float,
    views_30d: float,
) -> dict[str, Any]:
    """Memprediksi klaster dan koordinat PCA untuk satu input channel baru."""
    raw_df = pd.DataFrame(
        [[subscribers, video_views, uploads, views_30d]], columns=FEATURES
    )
    log_df = np.log1p(raw_df)
    scaled_arr = result.scaler.transform(log_df)
    scaled_df = pd.DataFrame(scaled_arr, columns=FEATURES)

    cluster_id = int(result.kmeans.predict(scaled_df)[0])
    distances = result.kmeans.transform(scaled_df)[0]
    pca_coords = result.pca.transform(scaled_df)[0]

    return {
        "cluster": cluster_id,
        "cluster_name": result.cluster_names[cluster_id],
        "description": result.cluster_descriptions[cluster_id],
        "distances": {i: float(d) for i, d in enumerate(distances)},
        "pc1": float(pca_coords[0]),
        "pc2": float(pca_coords[1]),
    }
