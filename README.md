# YT Cluster Studio — Pengelompokan Channel YouTube Global (K-Means Clustering)

Dashboard interaktif untuk mengelompokkan channel YouTube terbesar di dunia berdasarkan performa dan aktivitas menggunakan algoritma K-Means Clustering pada dataset Global YouTube Statistics 2023. Proyek UAS Pembelajaran Machine Learning oleh Rifa Aulia Musyafa, Politeknik Caltex Riau.

- **Penulis:** Rifa Aulia Musyafa (NIM `2455301168`, Kelas `3 TI E`)
- **Institusi:** Politeknik Caltex Riau
- **Dataset:** Global YouTube Statistics 2023 (Kaggle, Nidula Elgiriyewithana)

## Fitur Aplikasi (5 Tab Utama)

1. **Ringkasan & Klaster**: Banner ringkasan, KPI strip (`936` channel valid, `k=2`, Silhouette training `0.5483`, testing `0.5550`, variansi PCA `79.3%`), peta sebaran PCA 2D, donut proporsi klaster, kartu perbandingan median Klaster 0 vs Klaster 1, dan top 5 channel per klaster.
2. **Simulasi Prediksi**: Pengujian klaster channel baru maupun contoh channel dari dataset beserta jarak ke centroid dan posisinya di peta PCA.
3. **Profil & Daftar Channel**: Perbandingan top kategori & top negara per klaster serta explorer tabel channel dengan filter klaster, kategori, dan pencarian nama.
4. **Audit Data & Eksplorasi**: Ringkasan pembersihan anomali (`uploads = 0`, `video views = 0`, `created_year < 2005`, missing values), perbandingan distribusi sebelum vs sesudah `np.log1p`, heatmap korelasi, dan inspeksi outlier IQR.
5. **Evaluasi Model**: Elbow Method & Silhouette Score (`k=2..10`), uji kestabilan 6 `random_state`, visualisasi PCA training vs testing, serta simulasi eksperimen jumlah `k` lain.

## Menjalankan Secara Lokal

```powershell
cd C:\Users\HaHa\Documents\youtube-clustering-web
.\.venv\Scripts\streamlit.exe run app.py
```

## Deploy ke Web (Streamlit Community Cloud)

1. Push seluruh isi folder ini ke repository GitHub Anda.
2. Buka [share.streamlit.io](https://share.streamlit.io) dan login dengan GitHub.
3. Klik **Create app**, pilih repository, branch `main`, dan **Main file path**: `app.py`.
4. Klik **Deploy**.
