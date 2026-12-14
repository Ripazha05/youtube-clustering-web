"""Aplikasi Web Streamlit: Klasterisasi Channel YouTube Global (K-Means)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ml_pipeline import (
    FEATURE_LABELS,
    FEATURES,
    PipelineResult,
    load_raw_dataset,
    predict_single_channel,
    run_pipeline,
)

DEFAULT_DATASET_PATH = Path(__file__).parent / "data" / "Global YouTube Statistics.csv"
CLUSTER_COLORS = {
    0: "#FF6B6B",
    1: "#66B2FF",
    2: "#4ECDC4",
    3: "#FFD166",
    4: "#A78BFA",
    5: "#F472B6",
}

st.set_page_config(
    page_title="YouTube Clustering • K-Means ML",
    page_icon="📺",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css() -> None:
    """Menyesuaikan tampilan card dan metrik agar bersih dengan tema gelap."""
    st.markdown(
        """
        <style>
        .hero-card {
            border: 1px solid rgba(250, 250, 250, 0.14);
            border-radius: 12px;
            padding: 1.5rem 1.75rem;
            background: rgba(255, 255, 255, 0.02);
            margin-bottom: 1.25rem;
        }
        .hero-card h1 {
            margin: 0 0 0.4rem 0;
            font-size: 2.05rem;
            font-weight: 700;
            line-height: 1.2;
        }
        .hero-card p {
            margin: 0;
            color: rgba(250, 250, 250, 0.72);
            font-size: 0.96rem;
        }
        div[data-testid="stMetric"] {
            border: 1px solid rgba(250, 250, 250, 0.12);
            border-radius: 10px;
            padding: 0.9rem 1.1rem;
            background: rgba(255, 255, 255, 0.02);
        }
        .cluster-card {
            border: 1px solid rgba(250, 250, 250, 0.12);
            border-radius: 10px;
            padding: 1.1rem 1.25rem;
            background: rgba(255, 255, 255, 0.02);
            height: 100%;
        }
        .sidebar-title {
            font-size: 1.25rem;
            font-weight: 700;
            margin-bottom: 0.15rem;
        }
        .sidebar-subtitle {
            font-size: 0.82rem;
            color: rgba(250, 250, 250, 0.65);
            margin-bottom: 0.9rem;
        }
        .sidebar-footer {
            font-size: 0.78rem;
            color: rgba(250, 250, 250, 0.58);
            line-height: 1.45;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def format_compact_id(value: float) -> str:
    """Memformat angka besar ke satuan ringkas bahasa Indonesia."""
    if pd.isna(value):
        return "-"
    abs_val = abs(value)
    if abs_val >= 1_000_000_000:
        return f"{value / 1_000_000_000:.2f} miliar"
    if abs_val >= 1_000_000:
        return f"{value / 1_000_000:.2f} juta"
    if abs_val >= 1_000:
        return f"{value:,.0f}"
    return f"{value:.0f}"


def style_plotly_dark(fig: go.Figure, height: int = 380) -> go.Figure:
    """Menyeragamkan gaya grafik Plotly untuk mode gelap."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(l=20, r=20, t=42, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.08)", zerolinecolor="rgba(255,255,255,0.12)")
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.08)", zerolinecolor="rgba(255,255,255,0.12)")
    return fig


@st.cache_data(show_spinner="Memproses dataset dan melatih model K-Means...")
def compute_default_pipeline(dataset_path_str: str) -> PipelineResult:
    df_raw = load_raw_dataset(dataset_path_str)
    return run_pipeline(df_raw)


@st.cache_data(show_spinner="Memproses dataset kustom dan melatih ulang K-Means...")
def compute_uploaded_pipeline(file_bytes: bytes) -> PipelineResult:
    from io import BytesIO

    df_raw = load_raw_dataset(BytesIO(file_bytes))
    return run_pipeline(df_raw)


def render_beranda(res: PipelineResult) -> None:
    st.markdown(
        """
        <div class="hero-card">
            <h1>Mengelompokkan channel YouTube terbesar di dunia</h1>
            <p>
                Eksplorasi dataset Global YouTube Statistics 2023, pembersihan data &amp; transformasi log1p,
                pengelompokan performa dan pertumbuhan menggunakan K-Means Clustering, serta evaluasi model.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Data channel", f"{res.anomaly_summary['clean_rows']:,}")
    c2.metric("Variabel utama", f"{len(FEATURES)}")
    c3.metric("Entri dibersihkan", f"{res.anomaly_summary['removed_rows']:,}")
    c4.metric("Klaster K-Means", f"{res.k_final}")

    st.markdown("### Ringkasan kinerja pemodelan K-Means")
    m1, m2, m3 = st.columns(3)
    m1.metric("Silhouette Training", f"{res.sil_train:.4f}")
    m2.metric("Silhouette Testing", f"{res.sil_test:.4f}")
    m3.metric("Variansi PCA (2D)", f"{res.pca_variance * 100:.1f}%")

    if res.k_final == 2:
        counts = res.profile_median["jumlah_channel"]
        low_c = int(res.profile_median["video_views_for_the_last_30_days"].idxmin())
        high_c = int(res.profile_median["video_views_for_the_last_30_days"].idxmax())
        st.caption(
            f"Model K-Means (k={res.k_final}) membagi {res.anomaly_summary['clean_rows']:,} channel menjadi "
            f"Klaster {low_c} ({int(counts[low_c])} channel audiens besar dengan aktivitas terbaru rendah) dan "
            f"Klaster {high_c} ({int(counts[high_c])} channel relatif aktif)."
        )

    st.markdown("### Distribusi fitur performa channel (skala log1p)")
    selected_feature = st.selectbox(
        "Pilih fitur yang ditampilkan",
        FEATURES,
        format_func=lambda col: f"{FEATURE_LABELS[col]} ({col})",
        label_visibility="collapsed",
    )
    hist_df = pd.DataFrame(
        {
            "nilai_log": res.X_log[selected_feature],
            "nilai_asli": res.df_clean[selected_feature],
        }
    )
    fig = px.histogram(
        hist_df,
        x="nilai_log",
        nbins=32,
        labels={"nilai_log": f"log1p({selected_feature})", "count": "count"},
        color_discrete_sequence=["#66B2FF"],
    )
    fig.update_layout(bargap=0.04, yaxis_title="count")
    st.plotly_chart(style_plotly_dark(fig, height=360), width="stretch")


def render_prediksi(res: PipelineResult) -> None:
    st.markdown("## Prediksi Klaster Channel")
    st.caption(
        "Masukkan metrik channel atau pilih contoh channel dari dataset untuk memprediksi kelompok klaster berdasarkan model K-Means terlatih."
    )

    sample_options = ["Input manual"]
    if "Youtuber" in res.df_hasil.columns:
        top_names = (
            res.df_hasil.sort_values("subscribers", ascending=False)["Youtuber"]
            .dropna()
            .head(30)
            .tolist()
        )
        sample_options.extend(top_names)

    selected_preset = st.selectbox("Gunakan contoh channel (opsional)", sample_options)

    if selected_preset != "Input manual" and "Youtuber" in res.df_hasil.columns:
        row = res.df_hasil[res.df_hasil["Youtuber"] == selected_preset].iloc[0]
        def_subs = float(row["subscribers"])
        def_views = float(row["video views"])
        def_uploads = float(row["uploads"])
        def_v30 = float(row["video_views_for_the_last_30_days"])
    else:
        def_subs = 18_000_000.0
        def_views = 7_500_000_000.0
        def_uploads = 950.0
        def_v30 = 75_000_000.0

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        subs = col1.number_input(
            "Jumlah Subscribers", min_value=0.0, value=def_subs, step=500_000.0, format="%.0f"
        )
        views = col2.number_input(
            "Total Video Views", min_value=0.0, value=def_views, step=50_000_000.0, format="%.0f"
        )
        uploads = col1.number_input(
            "Jumlah Uploads", min_value=1.0, value=max(1.0, def_uploads), step=10.0, format="%.0f"
        )
        v30 = col2.number_input(
            "Video Views 30 Hari Terakhir", min_value=0.0, value=def_v30, step=1_000_000.0, format="%.0f"
        )
        submitted = st.form_submit_button("Prediksi Klaster", type="primary")

    if submitted or selected_preset != "Input manual":
        pred = predict_single_channel(res, subs, views, uploads, v30)
        cid = pred["cluster"]
        st.success(f"Hasil Prediksi: **{pred['cluster_name']}**")
        st.write(pred["description"])

        dcols = st.columns(len(pred["distances"]) + 2)
        dcols[0].metric("Koordinat PC1", f"{pred['pc1']:.3f}")
        dcols[1].metric("Koordinat PC2", f"{pred['pc2']:.3f}")
        for idx, (c_key, dist_val) in enumerate(pred["distances"].items(), start=2):
            dcols[idx].metric(f"Jarak ke Centroid {c_key}", f"{dist_val:.3f}")

        plot_df = res.df_hasil.copy()
        plot_df["Klaster"] = plot_df["cluster"].astype(str)
        fig = px.scatter(
            plot_df,
            x="PC1",
            y="PC2",
            color="Klaster",
            hover_name="Youtuber" if "Youtuber" in plot_df.columns else None,
            color_discrete_map={str(k): v for k, v in CLUSTER_COLORS.items()},
            opacity=0.6,
            title="Posisi Channel Input pada Ruang PCA 2D",
        )
        fig.add_trace(
            go.Scatter(
                x=[pred["pc1"]],
                y=[pred["pc2"]],
                mode="markers+text",
                name="Input Channel",
                text=["Channel Input"],
                textposition="top center",
                marker=dict(size=15, color="#FFD166", symbol="star", line=dict(width=1.5, color="#111")),
            )
        )
        st.plotly_chart(style_plotly_dark(fig, height=430), width="stretch")


def render_profil_klaster(res: PipelineResult) -> None:
    st.markdown("## Profil Klaster (K-Means)")
    st.caption(
        "Ringkasan karakteristik 936 channel setelah pengelompokan. Nilai median digunakan karena distribusi fitur miring dan memiliki nilai ekstrem."
    )

    cols = st.columns(len(res.profile_median))
    for idx, cid in enumerate(res.profile_median.index):
        row = res.profile_median.loc[cid]
        cid_int = int(cid)
        color = CLUSTER_COLORS.get(cid_int, "#66B2FF")
        with cols[idx]:
            st.markdown(
                f"""
                <div class="cluster-card" style="border-left: 4px solid {color};">
                    <h4 style="margin-top:0;">{res.cluster_names[cid_int]}</h4>
                    <p style="font-size:0.9rem; color:rgba(250,250,250,0.75);">{res.cluster_descriptions[cid_int]}</p>
                    <p style="margin-bottom:0;"><b>{int(row['jumlah_channel']):,} channel</b> ({row['persentase']}% dari total)</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("### Tabel Profil Median Tiap Klaster")
    display_profile = res.profile_median.copy()
    formatted_df = pd.DataFrame(
        {
            "Klaster": [f"Klaster {int(c)}" for c in display_profile.index],
            "Jumlah Channel": [f"{int(v):,}" for v in display_profile["jumlah_channel"]],
            "Porsi (%)": [f"{v}%" for v in display_profile["persentase"]],
            "Median Subscribers": [format_compact_id(v) for v in display_profile["subscribers"]],
            "Median Video Views": [format_compact_id(v) for v in display_profile["video views"]],
            "Median Uploads": [f"{int(v):,}" for v in display_profile["uploads"]],
            "Median Views 30 Hari": [
                format_compact_id(v) for v in display_profile["video_views_for_the_last_30_days"]
            ],
        }
    )
    st.dataframe(formatted_df, width="stretch", hide_index=True)

    st.markdown("### Visualisasi Sebaran Klaster (PCA 2 Komponen)")
    scatter_df = res.df_hasil.copy()
    scatter_df["Klaster"] = scatter_df["cluster"].apply(lambda c: f"Klaster {int(c)}")
    hover_cols = [c for c in ["category", "Country", "subscribers", "uploads", "video_views_for_the_last_30_days"] if c in scatter_df.columns]
    fig_pca = px.scatter(
        scatter_df,
        x="PC1",
        y="PC2",
        color="Klaster",
        hover_name="Youtuber" if "Youtuber" in scatter_df.columns else None,
        hover_data=hover_cols,
        color_discrete_map={f"Klaster {k}": v for k, v in CLUSTER_COLORS.items()},
        opacity=0.78,
    )
    fig_pca.update_traces(marker=dict(size=7))
    st.plotly_chart(style_plotly_dark(fig_pca, height=440), width="stretch")

    col_kat, col_neg = st.columns(2)
    if "category" in res.df_hasil.columns:
        with col_kat:
            st.markdown("#### Top 5 Kategori per Klaster")
            top_kat = res.df_hasil["category"].value_counts().head(5).index
            ct_kat = (
                pd.crosstab(res.df_hasil["cluster"], res.df_hasil["category"])[top_kat]
                .reset_index()
                .melt(id_vars="cluster", var_name="Kategori", value_name="Jumlah")
            )
            ct_kat["Klaster"] = ct_kat["cluster"].apply(lambda c: f"Klaster {int(c)}")
            fig_kat = px.bar(
                ct_kat,
                x="Kategori",
                y="Jumlah",
                color="Klaster",
                barmode="group",
                color_discrete_map={f"Klaster {k}": v for k, v in CLUSTER_COLORS.items()},
            )
            st.plotly_chart(style_plotly_dark(fig_kat, height=340), width="stretch")

    if "Country" in res.df_hasil.columns:
        with col_neg:
            st.markdown("#### Top 5 Negara per Klaster")
            top_neg = res.df_hasil["Country"].value_counts().head(5).index
            ct_neg = (
                pd.crosstab(res.df_hasil["cluster"], res.df_hasil["Country"])[top_neg]
                .reset_index()
                .melt(id_vars="cluster", var_name="Negara", value_name="Jumlah")
            )
            ct_neg["Klaster"] = ct_neg["cluster"].apply(lambda c: f"Klaster {int(c)}")
            fig_neg = px.bar(
                ct_neg,
                x="Negara",
                y="Jumlah",
                color="Klaster",
                barmode="group",
                color_discrete_map={f"Klaster {k}": v for k, v in CLUSTER_COLORS.items()},
            )
            st.plotly_chart(style_plotly_dark(fig_neg, height=340), width="stretch")

    st.markdown("### Jelajahi Anggota Tiap Klaster")
    filter_cluster = st.selectbox(
        "Filter klaster",
        ["Semua Klaster"] + [f"Klaster {int(c)}" for c in sorted(res.df_hasil["cluster"].unique())],
    )
    table_df = res.df_hasil.copy()
    if filter_cluster != "Semua Klaster":
        selected_cid = int(filter_cluster.replace("Klaster ", ""))
        table_df = table_df[table_df["cluster"] == selected_cid]

    search_q = st.text_input("Cari nama channel (Youtuber)", "")
    if search_q and "Youtuber" in table_df.columns:
        table_df = table_df[table_df["Youtuber"].astype(str).str.contains(search_q, case=False, na=False)]

    show_cols = [c for c in ["Youtuber", "cluster", "category", "Country"] + FEATURES if c in table_df.columns]
    st.dataframe(
        table_df.sort_values("subscribers", ascending=False)[show_cols].head(100),
        width="stretch",
        hide_index=True,
    )


def render_eksplorasi(res: PipelineResult) -> None:
    st.markdown("## Eksplorasi Dataset")
    st.caption(
        "Gambaran struktur data mentah, perubahan skewness sebelum dan sesudah transformasi log1p, korelasi fitur, dan komposisi kategori/negara."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Baris Awal", f"{res.anomaly_summary['total_rows']:,}")
    c2.metric("Jumlah Kolom", f"{res.anomaly_summary['total_cols']}")
    c3.metric("Baris Bersih", f"{res.anomaly_summary['clean_rows']:,}")
    c4.metric("Korelasi Tertinggi", f"{res.df_clean[FEATURES].corr().loc['subscribers', 'video views']:.2f}")

    st.markdown("### Perbandingan Skewness (Sebelum vs Sesudah log1p)")
    skew_df = pd.DataFrame(
        {
            "Fitur": FEATURES,
            "Label": [FEATURE_LABELS[f] for f in FEATURES],
            "Skewness Awal": [res.skew_before[f] for f in FEATURES],
            "Skewness Setelah log1p": [res.skew_after[f] for f in FEATURES],
        }
    )
    st.dataframe(skew_df, width="stretch", hide_index=True)

    col_hist, col_corr = st.columns([1.2, 1])
    with col_hist:
        st.markdown("#### Distribusi Sebelum vs Sesudah log1p")
        feat_pick = st.selectbox("Pilih fitur eksplorasi", FEATURES, format_func=lambda f: FEATURE_LABELS[f])
        mode_scale = st.radio("Skala", ["Setelah log1p", "Asli (Raw)"], horizontal=True)
        vals = res.X_log[feat_pick] if mode_scale == "Setelah log1p" else res.df_clean[feat_pick]
        fig_h = px.histogram(x=vals, nbins=35, color_discrete_sequence=["#66B2FF"], labels={"x": feat_pick})
        fig_h.update_layout(yaxis_title="Jumlah Channel", bargap=0.04)
        st.plotly_chart(style_plotly_dark(fig_h, height=340), width="stretch")

    with col_corr:
        st.markdown("#### Korelasi Antarfitur Utama")
        corr_mat = res.df_clean[FEATURES].corr().round(2)
        fig_corr = px.imshow(
            corr_mat,
            text_auto=True,
            color_continuous_scale="Blues",
            zmin=0,
            zmax=1,
            aspect="auto",
        )
        st.plotly_chart(style_plotly_dark(fig_corr, height=390), width="stretch")

    st.markdown("### Top 10 Kategori & Negara (Dataset Awal)")
    col_a, col_b = st.columns(2)
    if "category" in res.df_raw.columns:
        with col_a:
            top_cat = res.df_raw["category"].value_counts().head(10).reset_index()
            top_cat.columns = ["Kategori", "Jumlah"]
            fig_cat = px.bar(top_cat, x="Kategori", y="Jumlah", color_discrete_sequence=["#66B2FF"], title="Top 10 Kategori")
            st.plotly_chart(style_plotly_dark(fig_cat, height=340), width="stretch")
    if "Country" in res.df_raw.columns:
        with col_b:
            top_cnt = res.df_raw["Country"].value_counts().head(10).reset_index()
            top_cnt.columns = ["Negara", "Jumlah"]
            fig_cnt = px.bar(top_cnt, x="Negara", y="Jumlah", color_discrete_sequence=["#4ECDC4"], title="Top 10 Negara")
            st.plotly_chart(style_plotly_dark(fig_cnt, height=340), width="stretch")

    st.markdown("### Statistik Deskriptif Fitur Utama (Data Bersih)")
    st.dataframe(res.df_clean[FEATURES].describe().T.round(2), width="stretch")


def render_anomali(res: PipelineResult) -> None:
    st.markdown("## Deteksi Anomali & Pembersihan Data")
    st.caption(
        "Pemeriksaan duplikat, nilai nol tidak wajar, tahun pembuatan anomali (< 2005), nilai kosong, serta inspeksi outlier IQR."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Baris Duplikat", f"{res.anomaly_summary['duplicates']}")
    c2.metric("uploads = 0", f"{res.anomaly_summary['uploads_zero']}")
    c3.metric("video views = 0", f"{res.anomaly_summary['views_zero']}")
    c4.metric("created_year < 2005", f"{res.anomaly_summary['year_lt_2005']}")

    col_mv, col_iqr = st.columns(2)
    with col_mv:
        st.markdown("### Nilai Kosong pada Dataset Awal")
        st.dataframe(res.missing_table, width="stretch", hide_index=True)

    with col_iqr:
        st.markdown("### Inspeksi Outlier (Metode IQR — Dipertahankan)")
        st.dataframe(
            res.iqr_summary[["Label", "Jumlah Outlier", "Persentase (%)"]],
            width="stretch",
            hide_index=True,
        )
        st.caption(
            "Outlier tidak dihapus karena nilai ekstrem merepresentasikan channel raksasa yang memang menjadi objek utama penelitian."
        )

    st.markdown(f"### Daftar Entri Anomali / Dihapus ({len(res.anomalous_rows)} baris)")
    st.dataframe(res.anomalous_rows, width="stretch", hide_index=True)


def render_evaluasi(res: PipelineResult) -> None:
    st.markdown("## Evaluasi Model K-Means")
    st.caption(
        "Pemilihan jumlah klaster (k=2..10), perbandingan Silhouette Score training vs testing, uji kestabilan 6 random_state, dan visualisasi PCA 2 komponen."
    )

    e1, e2, e3, e4 = st.columns(4)
    e1.metric("k Terpilih (Silhouette Max)", f"k = {res.k_final}")
    e2.metric("Silhouette Training", f"{res.sil_train:.4f}")
    e3.metric("Silhouette Testing", f"{res.sil_test:.4f}")
    e4.metric("Selisih Train - Test", f"{abs(res.sil_train - res.sil_test):.4f}")

    col_el, col_sil = st.columns(2)
    with col_el:
        fig_elbow = px.line(
            res.k_metrics,
            x="k",
            y="inertia",
            markers=True,
            title="Elbow Method (Inertia pada Data Training)",
            color_discrete_sequence=["#66B2FF"],
        )
        fig_elbow.update_xaxes(dtick=1)
        st.plotly_chart(style_plotly_dark(fig_elbow, height=340), width="stretch")

    with col_sil:
        fig_sil = px.line(
            res.k_metrics,
            x="k",
            y="silhouette",
            markers=True,
            title="Silhouette Score (k = 2 sampai 10)",
            color_discrete_sequence=["#4ECDC4"],
        )
        fig_sil.update_xaxes(dtick=1)
        st.plotly_chart(style_plotly_dark(fig_sil, height=340), width="stretch")

    col_tbl1, col_tbl2 = st.columns(2)
    with col_tbl1:
        st.markdown("### Tabel Nilai k = 2..10")
        st.dataframe(res.k_metrics, width="stretch", hide_index=True)

    with col_tbl2:
        st.markdown("### Uji Kestabilan (6 Random State)")
        st.dataframe(res.stability_df, width="stretch", hide_index=True)

    st.markdown(
        f"### Visualisasi PCA 2 Komponen (Menjelaskan {res.pca_variance * 100:.1f}% Variansi)"
    )
    col_tr, col_te = st.columns(2)
    train_df = res.df_hasil[res.df_hasil["split"] == "Training"].copy()
    test_df = res.df_hasil[res.df_hasil["split"] == "Testing"].copy()
    train_df["Klaster"] = train_df["cluster"].apply(lambda c: f"Klaster {int(c)}")
    test_df["Klaster"] = test_df["cluster"].apply(lambda c: f"Klaster {int(c)}")

    with col_tr:
        fig_tr = px.scatter(
            train_df,
            x="PC1",
            y="PC2",
            color="Klaster",
            hover_name="Youtuber" if "Youtuber" in train_df.columns else None,
            title=f"Training Data ({len(train_df)} channel)",
            color_discrete_map={f"Klaster {k}": v for k, v in CLUSTER_COLORS.items()},
            opacity=0.78,
        )
        st.plotly_chart(style_plotly_dark(fig_tr, height=370), width="stretch")

    with col_te:
        fig_te = px.scatter(
            test_df,
            x="PC1",
            y="PC2",
            color="Klaster",
            hover_name="Youtuber" if "Youtuber" in test_df.columns else None,
            title=f"Testing Data ({len(test_df)} channel)",
            color_discrete_map={f"Klaster {k}": v for k, v in CLUSTER_COLORS.items()},
            opacity=0.78,
        )
        st.plotly_chart(style_plotly_dark(fig_te, height=370), width="stretch")

    with st.expander("Eksperimen Tambahan: Bandingkan Jumlah Klaster Lain (mis. k = 4 sesuai Saran Laporan)"):
        k_sim = st.slider("Pilih k simulasi", min_value=2, max_value=6, value=4)
        sim_res = run_pipeline(res.df_raw, k_override=k_sim)
        s1, s2, s3 = st.columns(3)
        s1.metric("k Simulasi", f"{k_sim}")
        s2.metric("Silhouette Training", f"{sim_res.sil_train:.4f}")
        s3.metric("Silhouette Testing", f"{sim_res.sil_test:.4f}")
        st.dataframe(
            sim_res.profile_median[["jumlah_channel", "persentase"] + FEATURES],
            width="stretch",
        )


def main() -> None:
    inject_custom_css()

    with st.sidebar:
        st.markdown('<div class="sidebar-title">📺 YouTube Analytics</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="sidebar-subtitle">Klasterisasi K-Means • Profil Channel • Evaluasi</div>',
            unsafe_allow_html=True,
        )

        status_placeholder = st.empty()

        st.markdown("**Ganti dataset (opsional)**")
        uploaded_file = st.file_uploader(
            "Upload CSV",
            type=["csv"],
            label_visibility="collapsed",
            help="Unggah CSV dengan kolom subscribers, video views, uploads, dan video_views_for_the_last_30_days.",
        )

        if uploaded_file is not None:
            try:
                result = compute_uploaded_pipeline(uploaded_file.getvalue())
                status_placeholder.success(f"Dataset kustom dimuat ({uploaded_file.name}).")
            except Exception as exc:
                status_placeholder.error(f"Gagal memuat dataset: {exc}")
                st.stop()
        elif DEFAULT_DATASET_PATH.exists():
            result = compute_default_pipeline(str(DEFAULT_DATASET_PATH))
            status_placeholder.success("Dataset ditemukan di aplikasi.")
        else:
            status_placeholder.warning("Dataset default tidak ditemukan. Silakan unggah file CSV.")
            st.stop()

        page = st.radio(
            "Navigasi",
            [
                "Beranda",
                "Prediksi Klaster",
                "Profil Klaster (K-Means)",
                "Eksplorasi Dataset",
                "Deteksi Anomali",
                "Evaluasi Model",
            ],
        )

        st.divider()
        st.markdown(
            """
            <div class="sidebar-footer">
                Sumber data: Global YouTube Statistics 2023 (Kaggle), oleh Nidula Elgiriyewithana.<br><br>
                Proyek UAS Machine Learning — Rifa Aulia Musyafa (2455301168), 3 TI E, Politeknik Caltex Riau.
            </div>
            """,
            unsafe_allow_html=True,
        )

    if page == "Beranda":
        render_beranda(result)
    elif page == "Prediksi Klaster":
        render_prediksi(result)
    elif page == "Profil Klaster (K-Means)":
        render_profil_klaster(result)
    elif page == "Eksplorasi Dataset":
        render_eksplorasi(result)
    elif page == "Deteksi Anomali":
        render_anomali(result)
    elif page == "Evaluasi Model":
        render_evaluasi(result)


if __name__ == "__main__":
    main()
