# Metode Orang 2 — Stage 2 Forecasting 7 Hari (Blueprint v4.3)

## Status bukti
Dokumen ini merangkum metode Stage 2 yang diimplementasikan pada kode proyek untuk dataset **FreshRetailNet-50K**. Nilai RMSE, WAPE, WPE, p-value, dan klaim RQ2 hanya dilaporkan dari hasil eksekusi pipeline pada data riil (`scripts/run_stage1.py`, `scripts/run_stage2.py`, dan `scripts/run_stage3_eval.py`). Test 91–97 tetap terkunci sampai fase Seleksi (70–79) dan Kalibrasi (80–90) selesai.

## Objek dan protokol
Model memprediksi `sale_amount` untuk horizon harian T+1 hingga T+7, dengan T sebagai forecast origin. Target latih harus memenuhi `target_day <= fit_cutoff`. Tuning dilakukan pada tiga fold: train <=39, skor 40–49; train <=49, skor 50–59; train <=59, skor 60–69. Model kandidat disiapkan pada <=69 untuk seleksi 70–79. Kalibrasi 80–90 dan tes final 91–97 merupakan tanggung jawab Orang 3; Stage 2 tidak membuka test.

## Fitur dan anti-leakage
Riwayat target paling banyak 14 hari, fitur lag dan rolling dihitung sampai origin T. Informasi masa depan dibatasi hari dan kalender yang dapat dihitung dari waktu T, serta atribut *rencana* yang benar-benar diketahui pada T. Discount reaktif, stockout mendatang, penjualan aktual masa depan, cuaca aktual masa depan, dan ID sebagai numerik tidak masuk model. Origin 91+ ditolak langsung. Kolom promo `planned_discount` yang tidak ada di dataset disimpan sebagai missing, bukan diperkirakan dari diskon aktual.

## Algoritma dan tuning
Ridge memakai imputasi, missing indicator, standardisasi, dan one-hot kategori. Random Forest memakai imputasi, missing indicator, one-hot kategori tanpa scaling. XGBoost memakai dataframe dengan kategori native `enable_categorical=True`, tanpa scaling; early stopping pada tujuh hari terakhir dalam *training fold* lalu refit semua training fold. Sampling hyperparameter deterministik, hingga 50 trial per algoritma. Nilai evaluasi adalah RMSE pada target penjualan asli di hari bersih, pada rolling origins yang seluruh horizon berakhir dalam window. Pemilihan parameter menerapkan threshold 1-SE dan proksi kompleksitas. Transformasi log1p dapat diaktifkan dan prediksi dikembalikan dengan expm1 serta dipotong minimum nol.

## Matriks ablation
- Raw: riwayat dan target `sale_amount` mentah.
- Clean-only: target pelatihan dibatasi hari bersih.
- Two-stage tanpa pseudo-labeling: riwayat dan target latih dari `recovered_daily_no_pseudo_cutoff_*.parquet` (`pseudo_rounds=0`).
- Two-stage: riwayat dan target latih dari `recovered_daily_cutoff_*.parquet`.
- Two-stage tanpa fitur substitusi: seperti two-stage, tetapi fitur tingkat stockout historis dihilangkan.

## Serah-terima ke Orang 3
File kandidat `.joblib` mengandung model beserta preprocessor/encoding dan cutoff yang dipakai, log `tuning_trials_*.csv`, serta `selection_predictions_*.csv` berisi prediksi 70–79. Evaluasi final dijalankan via `scripts/run_stage3_eval.py` yang menghasilkan model champion terkunci `<= 79`, kuantil conformal `80–90`, ekstraksi SHAP/koefisien, dan evaluasi satu kali pada `91–97`.

## Batasan implementasi
Atribut libur masa depan hanya dipakai jika tersedia sebagai jadwal eksplisit yang diketahui sejak T (belum diintegrasikan dalam kode utama); tampilan fitur `is_holiday` berisi missing secara konservatif. Fitur planned promo memakai nilai origin dan belum mendukung jadwal promo per target day. Polinomial derajat 2 untuk Ridge, pengulangan finalis dengan banyak seed, SHAP, serta varian recovery tanpa pseudo-labeling memerlukan pengembangan lanjutan. Model langsung kumulatif lead time tersedia, tetapi belum dievaluasi menggunakan data riil.
