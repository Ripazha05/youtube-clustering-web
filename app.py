"""YouTube Studio Analytics — Dashboard Klasterisasi Channel Global (K-Means)."""

from __future__ import annotations

from io import BytesIO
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
    0: "#FF2E4C",  # YouTube Crimson
    1: "#00D2A0",  # Emerald Teal
    2: "#FFB703",  # Amber Gold
    3: "#3A86FF",  # Electric Blue
    4: "#A78BFA",  # Soft Violet
    5: "#FB7185",  # Rose
}

st.set_page_config(
    page_title="YT Cluster Studio • K-Means Analytics",
    page_icon="▶",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def inject_studio_css() -> None:
    """Styling bernuansa YouTube Studio gelap dengan aksen crimson & teal."""
    st.markdown(
        """
        <style>
        .studio-banner {
            background: linear-gradient(120deg, rgba(255, 46, 76, 0.16) 0%, rgba(19, 23, 34, 0.95) 55%, rgba(0, 210, 160, 0.10) 100%);
            border: 1px solid rgba(255, 255, 255, 0.10);
            border-left: 5px solid #FF2E4C;
            border-radius: 14px;
            padding: 1.35rem 1.65rem;
            margin-bottom: 1rem;
        }
        .studio-badge {
            display: inline-block;
            font-size: 0.74rem;
            font-weight: 600;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            color: #FF6B81;
            background: rgba(255, 46, 76, 0.14);
            border: 1px solid rgba(255, 46, 76, 0.35);
            border-radius: 999px;
            padding: 0.2rem 0.7rem;
            margin-bottom: 0.55rem;
        }
        .studio-banner h1 {
            margin: 0 0 0.35rem 0;
            font-size: 1.85rem;
            font-weight: 750;
            line-height: 1.25;
        }
        .studio-banner p {
            margin: 0;
            color: rgba(244, 246, 251, 0.76);
            font-size: 0.94rem;
        }
        .kpi-strip {
            display: grid;
            grid-template-columns: repeat(5, minmax(0, 1fr));
            gap: 0.75rem;
            margin-bottom: 1.15rem;
        }
        @media (max-width: 900px) {
            .kpi-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        }
        .kpi-pill {
            background: #131722;
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 12px;
            padding: 0.85rem 1rem;
        }
        .kpi-label {
            font-size: 0.78rem;
            color: rgba(244, 246, 251, 0.62);
            margin-bottom: 0.25rem;
        }
        .kpi-value {
            font-size: 1.45rem;
            font-weight: 700;
            color: #F4F6FB;
        }
        .kpi-sub {
            font-size: 0.74rem;
            color: #00D2A0;
            margin-top: 0.15rem;
        }
        .cluster-panel {
            background: #131722;
            border: 1px solid rgba(255, 255, 255, 0.09);
            border-radius: 12px;
            padding: 1.05rem 1.2rem;
            margin-bottom: 0.75rem;
        }
        .cluster-stat-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.55rem;
            margin-top: 0.7rem;
        }
        .cluster-mini {
            background: rgba(255, 255, 255, 0.03);
            border-radius: 8px;
            padding: 0.5rem 0.7rem;
        }
        .cluster-mini span {
            display: block;
            font-size: 0.74rem;
            color: rgba(244, 246, 251, 0.6);
        }
        .cluster-mini strong {
            font-size: 0.98rem;
            color: #F4F6FB;
        }
        div[data-testid="stMetric"] {
            background: #131722;
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 10px;
            padding: 0.85rem 1rem;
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
        return f"{value / 1_000_000_000:.2f} Miliar"
    if abs_val >= 1_000_000:
        return f"{value / 1_000_000:.2f} Juta"
    if abs_val >= 1_000:
        return f"{value:,.0f}"
    return f"{value:.0f}"


def style_chart(fig: go.Figure, height: int = 360) -> go.Figure:
    """Menyeragamkan tema gelap Plotly."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(l=16, r=16, t=42, b=16),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.06)", zerolinecolor="rgba(255,255,255,0.10)")
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.06)", zerolinecolor="rgba(255,255,255,0.10)")
    return fig


@st.cache_data(show_spinner="Menjalankan pipeline K-Means...")
def compute_default_pipeline(dataset_path_str: str) -> PipelineResult:
    return run_pipeline(load_raw_dataset(dataset_path_str))


@st.cache_data(show_spinner="Memproses dataset unggahan...")
def compute_uploaded_pipeline(file_bytes: bytes) -> PipelineResult:
    return run_pipeline(load_raw_dataset(BytesIO(file_bytes)))


def render_top_header(res: PipelineResult, source_label: str) -> None:
    st.markdown(
        f"""
        <div class="studio-banner">
            <div class="studio-badge">▶ YT Cluster Studio • {source_label}</div>
            <h1>Analisis Pengelompokan Channel YouTube Global (K-Means)</h1>
            <p>
                Segmentasi performa &amp; aktivitas terkini menggunakan 4 fitur numerik (subscribers, video views,
                uploads, video views 30 hari) — Proyek UAS Machine Learning, Rifa Aulia Musyafa (Politeknik Caltex Riau).
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="kpi-strip">
            <div class="kpi-pill">
                <div class="kpi-label">Channel Valid</div>
                <div class="kpi-value">{res.anomaly_summary['clean_rows']:,}</div>
                <div class="kpi-sub">dari {res.anomaly_summary['total_rows']:,} baris mentah</div>
            </div>
            <div class="kpi-pill">
                <div class="kpi-label">Jumlah Klaster Optimal</div>
                <div class="kpi-value">k = {res.k_final}</div>
                <div class="kpi-sub">Silhouette tertinggi (k=2..10)</div>
            </div>
            <div class="kpi-pill">
                <div class="kpi-label">Silhouette Training</div>
                <div class="kpi-value">{res.sil_train:.4f}</div>
                <div class="kpi-sub">748 data latih (80%)</div>
            </div>
            <div class="kpi-pill">
                <div class="kpi-label">Silhouette Testing</div>
                <div class="kpi-value">{res.sil_test:.4f}</div>
                <div class="kpi-sub">188 data uji (20%)</div>
            </div>
            <div class="kpi-pill">
                <div class="kpi-label">Variansi PCA (2D)</div>
                <div class="kpi-value">{res.pca_variance * 100:.1f}%</div>
                <div class="kpi-sub">4 fitur → 2 komponen utama</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_tab_ringkasan(res: PipelineResult) -> None:
    col_left, col_right = st.columns([1.05, 1.15], gap="large")

    with col_left:
        st.markdown("#### Peta Sebaran Klaster (PCA 2D)")
        scatter_df = res.df_hasil.copy()
        scatter_df["Klaster"] = scatter_df["cluster"].apply(lambda c: f"Klaster {int(c)}")
        fig_pca = px.scatter(
            scatter_df,
            x="PC1",
            y="PC2",
            color="Klaster",
            hover_name="Youtuber" if "Youtuber" in scatter_df.columns else None,
            hover_data=[c for c in ["category", "Country", "uploads", "video_views_for_the_last_30_days"] if c in scatter_df.columns],
            color_discrete_map={f"Klaster {k}": v for k, v in CLUSTER_COLORS.items()},
            opacity=0.8,
        )
        fig_pca.update_traces(marker=dict(size=7))
        st.plotly_chart(style_chart(fig_pca, height=340), width="stretch")

        donut_df = res.profile_median[["jumlah_channel"]].reset_index()
        donut_df["Klaster"] = donut_df["cluster"].apply(lambda c: f"Klaster {int(c)}")
        fig_donut = px.pie(
            donut_df,
            names="Klaster",
            values="jumlah_channel",
            hole=0.58,
            color="Klaster",
            color_discrete_map={f"Klaster {k}": v for k, v in CLUSTER_COLORS.items()},
            title="Proporsi Anggota Klaster",
        )
        st.plotly_chart(style_chart(fig_donut, height=260), width="stretch")

    with col_right:
        st.markdown("#### Perbandingan Profil Median Tiap Klaster")
        for cid in res.profile_median.index:
            cid_int = int(cid)
            row = res.profile_median.loc[cid]
            accent = CLUSTER_COLORS.get(cid_int, "#FF2E4C")
            st.markdown(
                f"""
                <div class="cluster-panel" style="border-left: 4px solid {accent};">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <strong style="font-size:1.03rem;">{res.cluster_names[cid_int]}</strong>
                        <span style="color:{accent}; font-weight:700;">{int(row['jumlah_channel']):,} channel ({row['persentase']}%)</span>
                    </div>
                    <p style="margin:0.35rem 0 0 0; font-size:0.86rem; color:rgba(244,246,251,0.72);">
                        {res.cluster_descriptions[cid_int]}
                    </p>
                    <div class="cluster-stat-grid">
                        <div class="cluster-mini"><span>Median Subscribers</span><strong>{format_compact_id(row['subscribers'])}</strong></div>
                        <div class="cluster-mini"><span>Median Video Views</span><strong>{format_compact_id(row['video views'])}</strong></div>
                        <div class="cluster-mini"><span>Median Uploads</span><strong>{int(row['uploads']):,}</strong></div>
                        <div class="cluster-mini"><span>Median Views 30 Hari</span><strong>{format_compact_id(row['video_views_for_the_last_30_days'])}</strong></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.info(
            "Temuan Utama: Kedua klaster memiliki median subscribers dan total views yang hampir setara (~17–20 juta subscribers), "
            "namun terpisah tajam pada jumlah uploads (8 vs 1.002) dan views 30 hari terakhir (48 vs 80,7 juta)."
        )

    st.markdown("#### Top 5 Channel Berdasarkan Subscribers per Klaster")
    top_cols = st.columns(len(res.profile_median))
    for idx, cid in enumerate(sorted(res.df_hasil["cluster"].unique())):
        cid_int = int(cid)
        sub_df = (
            res.df_hasil[res.df_hasil["cluster"] == cid]
            .nlargest(5, "subscribers")
            .copy()
        )
        disp_cols = [c for c in ["Youtuber", "category", "Country", "subscribers", "uploads", "video_views_for_the_last_30_days"] if c in sub_df.columns]
        with top_cols[idx]:
            st.markdown(f"**Klaster {cid_int}**")
            st.dataframe(sub_df[disp_cols], width="stretch", hide_index=True)


def render_tab_prediksi(res: PipelineResult) -> None:
    st.markdown("#### Simulasi & Prediksi Klaster Channel")
    st.caption(
        "Uji model K-Means dengan memasukkan statistik channel baru atau memilih contoh channel dari dataset untuk melihat klaster serta perbandingan terhadap median kelompok."
    )

    col_form, col_viz = st.columns([0.95, 1.25], gap="large")

    with col_form:
        sample_options = ["Input Manual"]
        if "Youtuber" in res.df_hasil.columns:
            sample_options.extend(
                res.df_hasil.sort_values("subscribers", ascending=False)["Youtuber"]
                .dropna()
                .head(35)
                .tolist()
            )
        preset = st.selectbox("Ambil Contoh Channel (opsional)", sample_options)

        if preset != "Input Manual" and "Youtuber" in res.df_hasil.columns:
            row = res.df_hasil[res.df_hasil["Youtuber"] == preset].iloc[0]
            def_subs = float(row["subscribers"])
            def_views = float(row["video views"])
            def_uploads = float(row["uploads"])
            def_v30 = float(row["video_views_for_the_last_30_days"])
        else:
            def_subs = 18_500_000.0
            def_views = 7_500_000_000.0
            def_uploads = 900.0
            def_v30 = 65_000_000.0

        with st.form("studio_predict_form"):
            subs = st.number_input("Subscribers", min_value=0.0, value=def_subs, step=500_000.0, format="%.0f")
            views = st.number_input("Total Video Views", min_value=0.0, value=def_views, step=50_000_000.0, format="%.0f")
            uploads = st.number_input("Jumlah Uploads", min_value=1.0, value=max(1.0, def_uploads), step=10.0, format="%.0f")
            v30 = st.number_input("Video Views 30 Hari Terakhir", min_value=0.0, value=def_v30, step=1_000_000.0, format="%.0f")
            run_pred = st.form_submit_button("Hitung Klaster", type="primary", width="stretch")

    pred = predict_single_channel(res, subs, views, uploads, v30)
    with col_viz:
        cid = pred["cluster"]
        accent = CLUSTER_COLORS.get(cid, "#FF2E4C")
        st.markdown(
            f"""
            <div class="cluster-panel" style="border-left: 5px solid {accent};">
                <span style="font-size:0.78rem; text-transform:uppercase; color:{accent}; font-weight:700;">Hasil Prediksi</span>
                <h3 style="margin:0.2rem 0 0.3rem 0;">{pred['cluster_name']}</h3>
                <p style="margin:0; font-size:0.9rem; color:rgba(244,246,251,0.75);">{pred['description']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        dcols = st.columns(len(pred["distances"]) + 2)
        dcols[0].metric("PC1", f"{pred['pc1']:.3f}")
        dcols[1].metric("PC2", f"{pred['pc2']:.3f}")
        for idx, (ck, dv) in enumerate(pred["distances"].items(), start=2):
            dcols[idx].metric(f"Jarak Centroid {ck}", f"{dv:.3f}")

        plot_df = res.df_hasil.copy()
        plot_df["Klaster"] = plot_df["cluster"].apply(lambda c: f"Klaster {int(c)}")
        fig_p = px.scatter(
            plot_df,
            x="PC1",
            y="PC2",
            color="Klaster",
            hover_name="Youtuber" if "Youtuber" in plot_df.columns else None,
            color_discrete_map={f"Klaster {k}": v for k, v in CLUSTER_COLORS.items()},
            opacity=0.48,
            title="Posisi Channel Uji terhadap Peta Klaster (PCA)",
        )
        fig_p.add_trace(
            go.Scatter(
                x=[pred["pc1"]],
                y=[pred["pc2"]],
                mode="markers+text",
                name="Channel Uji",
                text=["Channel Uji"],
                textposition="top center",
                marker=dict(size=16, color="#FFB703", symbol="diamond", line=dict(width=1.5, color="#0B0D12")),
            )
        )
        st.plotly_chart(style_chart(fig_p, height=360), width="stretch")


def render_tab_profil(res: PipelineResult) -> None:
    st.markdown("#### Profil Lengkap, Komposisi & Pencarian Channel")

    col_kat, col_neg = st.columns(2)
    if "category" in res.df_hasil.columns:
        with col_kat:
            top_kat = res.df_hasil["category"].value_counts().head(5).index
            ct_kat = (
                pd.crosstab(res.df_hasil["cluster"], res.df_hasil["category"])[top_kat]
                .reset_index()
                .melt(id_vars="cluster", var_name="Kategori", value_name="Jumlah")
            )
            ct_kat["Klaster"] = ct_kat["cluster"].apply(lambda c: f"Klaster {int(c)}")
            fig_k = px.bar(
                ct_kat,
                y="Kategori",
                x="Jumlah",
                color="Klaster",
                orientation="h",
                barmode="group",
                title="Top 5 Kategori Konten per Klaster",
                color_discrete_map={f"Klaster {k}": v for k, v in CLUSTER_COLORS.items()},
            )
            st.plotly_chart(style_chart(fig_k, height=330), width="stretch")

    if "Country" in res.df_hasil.columns:
        with col_neg:
            top_neg = res.df_hasil["Country"].value_counts().head(5).index
            ct_neg = (
                pd.crosstab(res.df_hasil["cluster"], res.df_hasil["Country"])[top_neg]
                .reset_index()
                .melt(id_vars="cluster", var_name="Negara", value_name="Jumlah")
            )
            ct_neg["Klaster"] = ct_neg["cluster"].apply(lambda c: f"Klaster {int(c)}")
            fig_n = px.bar(
                ct_neg,
                y="Negara",
                x="Jumlah",
                color="Klaster",
                orientation="h",
                barmode="group",
                title="Top 5 Negara Asal Channel per Klaster",
                color_discrete_map={f"Klaster {k}": v for k, v in CLUSTER_COLORS.items()},
            )
            st.plotly_chart(style_chart(fig_n, height=330), width="stretch")

    st.markdown("#### Explorer Daftar Channel")
    f1, f2, f3 = st.columns([1, 1, 1.2])
    with f1:
        cluster_opts = ["Semua Klaster"] + [f"Klaster {int(c)}" for c in sorted(res.df_hasil["cluster"].unique())]
        sel_cluster = st.selectbox("Klaster", cluster_opts)
    with f2:
        cat_opts = ["Semua Kategori"]
        if "category" in res.df_hasil.columns:
            cat_opts += sorted(res.df_hasil["category"].dropna().unique().tolist())
        sel_cat = st.selectbox("Kategori", cat_opts)
    with f3:
        search_txt = st.text_input("Cari Nama Channel", placeholder="Contoh: T-Series, MrBeast, Goldmines...")

    filtered = res.df_hasil.copy()
    if sel_cluster != "Semua Klaster":
        filtered = filtered[filtered["cluster"] == int(sel_cluster.replace("Klaster ", ""))]
    if sel_cat != "Semua Kategori" and "category" in filtered.columns:
        filtered = filtered[filtered["category"] == sel_cat]
    if search_txt and "Youtuber" in filtered.columns:
        filtered = filtered[filtered["Youtuber"].astype(str).str.contains(search_txt, case=False, na=False)]

    show_cols = [c for c in ["Youtuber", "cluster", "category", "Country"] + FEATURES if c in filtered.columns]
    st.caption(f"Menampilkan {min(len(filtered), 150)} dari {len(filtered):,} channel yang cocok.")
    st.dataframe(
        filtered.sort_values("subscribers", ascending=False)[show_cols].head(150),
        width="stretch",
        hide_index=True,
    )


def render_tab_audit(res: PipelineResult) -> None:
    st.markdown("#### Audit Pembersihan Data, Anomali & Transformasi Fitur")

    a1, a2, a3, a4, a5 = st.columns(5)
    a1.metric("Baris Mentah", f"{res.anomaly_summary['total_rows']:,}")
    a2.metric("Duplikat", f"{res.anomaly_summary['duplicates']}")
    a3.metric("uploads = 0", f"{res.anomaly_summary['uploads_zero']}")
    a4.metric("video views = 0", f"{res.anomaly_summary['views_zero']}")
    a5.metric("Tahun < 2005", f"{res.anomaly_summary['year_lt_2005']}")

    col_left, col_right = st.columns([1.15, 1])
    with col_left:
        st.markdown("##### Perbandingan Distribusi Sebelum vs Sesudah `np.log1p`")
        feat_sel = st.selectbox(
            "Pilih fitur untuk dibandingkan",
            FEATURES,
            format_func=lambda f: f"{FEATURE_LABELS[f]} ({f})",
        )
        c_raw, c_log = st.columns(2)
        with c_raw:
            fig_r = px.histogram(
                x=res.df_clean[feat_sel],
                nbins=28,
                title=f"Asli (Skew = {res.skew_before[feat_sel]})",
                color_discrete_sequence=["#FF2E4C"],
            )
            fig_r.update_layout(xaxis_title=feat_sel, yaxis_title="Jumlah")
            st.plotly_chart(style_chart(fig_r, height=280), width="stretch")
        with c_log:
            fig_l = px.histogram(
                x=res.X_log[feat_sel],
                nbins=28,
                title=f"Setelah log1p (Skew = {res.skew_after[feat_sel]})",
                color_discrete_sequence=["#00D2A0"],
            )
            fig_l.update_layout(xaxis_title=f"log1p({feat_sel})", yaxis_title="Jumlah")
            st.plotly_chart(style_chart(fig_l, height=280), width="stretch")

    with col_right:
        st.markdown("##### Korelasi Antarfitur Model")
        corr_mat = res.df_clean[FEATURES].corr().round(2)
        fig_corr = px.imshow(
            corr_mat,
            text_auto=True,
            color_continuous_scale="RdBu_r",
            zmin=0,
            zmax=1,
            aspect="auto",
        )
        st.plotly_chart(style_chart(fig_corr, height=345), width="stretch")

    col_m, col_iqr = st.columns(2)
    with col_m:
        st.markdown("##### Kolom dengan Nilai Kosong (Dataset Awal)")
        st.dataframe(res.missing_table, width="stretch", hide_index=True)
    with col_iqr:
        st.markdown("##### Pemeriksaan Outlier IQR (Dipertahankan)")
        st.dataframe(
            res.iqr_summary[["Label", "Jumlah Outlier", "Persentase (%)"]],
            width="stretch",
            hide_index=True,
        )

    with st.expander(f"Lihat Daftar {len(res.anomalous_rows)} Baris yang Mengalami Anomali / Dihapus"):
        st.dataframe(res.anomalous_rows, width="stretch", hide_index=True)


def render_tab_evaluasi(res: PipelineResult) -> None:
    st.markdown("#### Evaluasi Pemilihan Klaster, Kestabilan & PCA")

    col_el, col_sil = st.columns(2)
    with col_el:
        fig_el = px.line(
            res.k_metrics,
            x="k",
            y="inertia",
            markers=True,
            title="Elbow Method (Inertia Data Training)",
            color_discrete_sequence=["#FF2E4C"],
        )
        fig_el.update_xaxes(dtick=1)
        st.plotly_chart(style_chart(fig_el, height=330), width="stretch")

    with col_sil:
        fig_s = px.line(
            res.k_metrics,
            x="k",
            y="silhouette",
            markers=True,
            title="Silhouette Score (k = 2 s.d. 10)",
            color_discrete_sequence=["#00D2A0"],
        )
        fig_s.update_xaxes(dtick=1)
        st.plotly_chart(style_chart(fig_s, height=330), width="stretch")

    t1, t2 = st.columns(2)
    with t1:
        st.markdown("##### Ringkasan Pengujian k = 2..10")
        st.dataframe(res.k_metrics, width="stretch", hide_index=True)
    with t2:
        st.markdown("##### Uji Kestabilan Model (6 Random State)")
        st.dataframe(res.stability_df, width="stretch", hide_index=True)

    st.markdown(f"##### Visualisasi PCA Training vs Testing (Variansi Dijelaskan: {res.pca_variance * 100:.1f}%)")
    train_df = res.df_hasil[res.df_hasil["split"] == "Training"].copy()
    test_df = res.df_hasil[res.df_hasil["split"] == "Testing"].copy()
    train_df["Klaster"] = train_df["cluster"].apply(lambda c: f"Klaster {int(c)}")
    test_df["Klaster"] = test_df["cluster"].apply(lambda c: f"Klaster {int(c)}")

    p1, p2 = st.columns(2)
    with p1:
        fig_tr = px.scatter(
            train_df,
            x="PC1",
            y="PC2",
            color="Klaster",
            hover_name="Youtuber" if "Youtuber" in train_df.columns else None,
            title=f"Training Set ({len(train_df)} channel • Silhouette {res.sil_train:.4f})",
            color_discrete_map={f"Klaster {k}": v for k, v in CLUSTER_COLORS.items()},
            opacity=0.78,
        )
        st.plotly_chart(style_chart(fig_tr, height=350), width="stretch")

    with p2:
        fig_te = px.scatter(
            test_df,
            x="PC1",
            y="PC2",
            color="Klaster",
            hover_name="Youtuber" if "Youtuber" in test_df.columns else None,
            title=f"Testing Set ({len(test_df)} channel • Silhouette {res.sil_test:.4f})",
            color_discrete_map={f"Klaster {k}": v for k, v in CLUSTER_COLORS.items()},
            opacity=0.78,
        )
        st.plotly_chart(style_chart(fig_te, height=350), width="stretch")

    with st.expander("Simulasi Saran Penelitian Lanjutan (Coba k = 3 s.d. 6)"):
        k_sim = st.slider("Pilih jumlah klaster (k) pembanding", min_value=2, max_value=6, value=4)
        sim_res = run_pipeline(res.df_raw, k_override=k_sim)
        s1, s2, s3 = st.columns(3)
        s1.metric("k Pembanding", f"{k_sim}")
        s2.metric("Silhouette Training", f"{sim_res.sil_train:.4f}")
        s3.metric("Silhouette Testing", f"{sim_res.sil_test:.4f}")
        st.dataframe(sim_res.profile_median[["jumlah_channel", "persentase"] + FEATURES], width="stretch")


def main() -> None:
    inject_studio_css()

    with st.sidebar:
        st.markdown("### Pengaturan Dataset")
        uploaded_file = st.file_uploader(
            "Unggah CSV lain (opsional)",
            type=["csv"],
            help="Harus memuat kolom: subscribers, video views, uploads, video_views_for_the_last_30_days.",
        )
        st.markdown(
            """
            ---
            **Identitas Proyek**
            - Nama: Rifa Aulia Musyafa
            - NIM: `2455301168` (3 TI E)
            - Politeknik Caltex Riau
            - Sumber data: Kaggle (*Global YouTube Statistics 2023*)
            """
        )

    if uploaded_file is not None:
        try:
            result = compute_uploaded_pipeline(uploaded_file.getvalue())
            source_label = f"Dataset Kustom ({uploaded_file.name})"
        except Exception as exc:
            st.error(f"Gagal membaca dataset unggahan: {exc}")
            st.stop()
    elif DEFAULT_DATASET_PATH.exists():
        result = compute_default_pipeline(str(DEFAULT_DATASET_PATH))
        source_label = "Global YouTube Statistics 2023"
    else:
        st.warning("Dataset default tidak ditemukan. Silakan buka sidebar kiri dan unggah file CSV.")
        st.stop()

    render_top_header(result, source_label)

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "Ringkasan & Klaster",
            "Simulasi Prediksi",
            "Profil & Daftar Channel",
            "Audit Data & Eksplorasi",
            "Evaluasi Model",
        ]
    )

    with tab1:
        render_tab_ringkasan(result)
    with tab2:
        render_tab_prediksi(result)
    with tab3:
        render_tab_profil(result)
    with tab4:
        render_tab_audit(result)
    with tab5:
        render_tab_evaluasi(result)


if __name__ == "__main__":
    main()
