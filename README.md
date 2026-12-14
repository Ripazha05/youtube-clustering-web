# Pengelompokan Channel YouTube Terbesar di Dunia (K-Means Clustering)

Aplikasi web interaktif berbasis **Streamlit** untuk proyek UAS Pembelajaran Machine Learning:

- **Penulis:** Rifa Aulia Musyafa (NIM `2455301168`, Kelas `3 TI E`)
- **Institusi:** Politeknik Caltex Riau
- **Dataset:** Global YouTube Statistics 2023 (Kaggle, Nidula Elgiriyewithana)

## Fitur Aplikasi

1. **Beranda**: Ringkasan metrik dataset (`936` channel bersih dari `995` baris), performa model (`Silhouette Training 0.5483`, `Silhouette Testing 0.5550`, `Variansi PCA 79.3%`), dan distribusi fitur skala `log1p`.
2. **Prediksi Klaster**: Simulasi prediksi klaster untuk metrik channel baru atau contoh channel dari dataset beserta posisinya di ruang PCA 2D.
3. **Profil Klaster (K-Means)**: Perbandingan profil median Klaster 0 & Klaster 1, visualisasi PCA 2D, top kategori/negara, dan tabel channel yang dapat dicari.
4. **Eksplorasi Dataset**: Statistik deskriptif, perbandingan skewness sebelum & sesudah `log1p`, heatmap korelasi, serta top 10 kategori dan negara.
5. **Deteksi Anomali**: Ringkasan pembersihan data (`uploads = 0`, `video views = 0`, `created_year < 2005`, missing values) dan inspeksi outlier IQR.
6. **Evaluasi Model**: Elbow Method & Silhouette Score (`k=2..10`), uji kestabilan `random_state`, visualisasi PCA train vs test, dan simulasi nilai `k` lainnya.

## Menjalankan Secara Lokal

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Web (Streamlit Community Cloud)

1. Buat repository baru di GitHub dan push seluruh isi folder ini.
2. Buka [share.streamlit.io](https://share.streamlit.io) dan login dengan akun GitHub.
3. Klik **Create app** / **New app**, pilih repository tersebut, branch `main`, dan **Main file path**: `app.py`.
4. Klik **Deploy!** — aplikasi akan aktif di URL `https://<nama-app>.streamlit.app`.
