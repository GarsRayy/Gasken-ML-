# Rencana Kerja Paralel — Censoring-Aware Inventory & Demand Planner (Blueprint v4.3)

Dokumen ini adalah panduan kerja paralel untuk tim beranggotakan 3 orang (**Bimas**, **Awi**, **Garis**) berdasarkan spesifikasi teknis di [`penelitianML_revisi.txt`](penelitianML_revisi.txt).

---

## 1. Keputusan Arsitektur: Kenapa Tidak 1 File `.ipynb` yang Sama?

**Jangan mengerjakan proyek ini di 1 file `.ipynb` tunggal secara bersamaan.**
1. **Merge conflict JSON:** File `.ipynb` menyimpan output sel, execution count, dan gambar base64. Edit paralel oleh 3 orang di 1 `.ipynb` hampir pasti merusak file saat merge Git.
2. **Beban RAM & waktu eksekusi:** FreshRetailNet-50K memiliki 50.000 deret × 90 hari, ditambah tuning 3 algoritma × 50 trial. Jika digabung dalam 1 notebook, setiap perubahan kecil memaksa seluruh tim menjalankan ulang dari nol.
3. **Aturan Anti-Leakage Blueprint (Bagian 8):** Hari `91–97` wajib disimpan terpisah dan tidak boleh pernah dimuat oleh skrip EDA/tuning.

**Solusi Tim:**
- **Kode inti bersama** disimpan sebagai modul Python di `src/` (bersih, mudah di-review dan di-merge di Git).
- **Notebook terpisah per fase & owner** di `notebooks/` untuk eksplorasi, training, plotting, dan dokumentasi hasil.
- **Kontrak Artefak (`.parquet` / `.joblib`)** disimpan di `artifacts/` dan `data/` (di-gitignore; disinkronkan via Google Drive / folder bersama).
- *(Opsional pengumpulan tugas)*: Di akhir Fase 4, buat 1 notebook ringkasan ringan yang hanya memanggil `src/` dan menampilkan tabel/grafik hasil dari `artifacts/`.

---

## 2. Rumusan Masalah & Model Utama (Acuan Bersama)

- **Dataset:** FreshRetailNet-50K (`CC-BY-4.0`), 50.000 deret toko-produk, 898 toko, 863/865 SKU (verifikasi langsung di kode), train resmi 90 hari (`hari 1–90`) & eval resmi 7 hari (`hari 91–97`).
- **3 Algoritma Utama:**
  1. **Ridge Regression** (regresi linier multivariat + L2)
  2. **XGBoost** (gradient boosted trees)
  3. **Random Forest** (bagging trees)
  *(Catatan: LightGBM, CatBoost, dan loss Tweedie/Tobit tidak menjadi model utama).*
- **RQ1:** Algoritma mana (Ridge, XGBoost, Random Forest) yang paling akurat memulihkan permintaan pada *stockout* buatan (*synthetic censoring*)?
- **RQ2:** Apakah pemulihan permintaan (*two-stage*) menurunkan error forecast 7 hari dibanding data mentah pada algoritma yang sama (dengan CI 95% selisih RMSE tidak melewati nol pada test final)?

### Protokol Split Waktu (Wajib Identik untuk Semua Orang)
| Jendela | Batas Fit (`target_day <=`) | Dinilai Pada | Fungsi |
| :--- | :--- | :--- | :--- |
| Fold 1 | 39 | 40–49 | Tuning |
| Fold 2 | 49 | 50–59 | Tuning |
| Fold 3 | 59 | 60–69 | Tuning |
| Seleksi | 69 | 70–79 | Pilih champion |
| Kalibrasi | 79 | 80–90 | Koreksi interval (conformal) |
| Test final | model `<= 79` | 91–97 | **Dibuka SATU kali saja** |

- Semua variabel kontrol (`split`, `sampel deret`, `seed = 42`, `sumber fitur`) dijaga tetap di `src/config.py`.
- Jika memakai sampel deret terstratifikasi untuk pengembangan/Colab, sampel **wajib dipilih hanya dari data `<= hari 39`**, sementara fitur kategori tetap dihitung dari seluruh SKU toko terkait.

---

## 3. Pembagian Tugas & Kepemilikan File (Zero-Conflict Ownership)

### Orang 1 — Bimas (`Data, Leakage Guard, EDA, Baseline & Tahap 1: Demand Recovery`)
**Branch Git:** `feat/bimas-stage1`  
**File Milik Bimas:** `src/data_loader.py`, `src/recovery.py`, `notebooks/00_setup_eda_baseline.ipynb`, `notebooks/01_stage1_demand_recovery.ipynb`  
*(Plus inisialisasi awal `src/splits.py`, `src/leakage_tests.py`, `src/metrics.py` jika ada penyesuaian).*

**Checklist Tugas Bimas:**
1. **Setup Data & Verifikasi (Bagian 1):**
   - Load dataset FreshRetailNet-50K ke `data/`.
   - Hitung `s_t = 1 - hours_stock_status[t]` (1 = tersedia, 0 = habis).
   - Verifikasi wajib: `assert sum(hours_stock_status[6:22]) == stock_hour6_22_cnt`.
   - Verifikasi jumlah SKU unik (863 vs 865) dan periksa nilai ekstrem `discount` (tercatat sampai `1.09`).
   - Simpan dan **kunci** hari `91–97` di `data/test_91_97_LOCKED.parquet` serta hari `1–90` di `data/train_1_90.parquet`.
   - Buat daftar `series_id` sampel terstratifikasi (`<= hari 39`) di `artifacts/sample_series_ids.parquet` agar Awi & Garis memakai deret yang 100% sama.
2. **EDA (`<= hari 69` saja) & Baseline (Bagian 1 & 7):**
   - Buat scatter plot lag/rolling vs target, koefisien korelasi `r`, heatmap, dan cek multikolinearitas antar lag (alasan penggunaan Ridge).
   - Cek plot residual setelah fit (catat bahwa asumsi normalitas error tidak terpenuhi karena banyak nilai nol; hindari klaim inferensi koefisien).
   - Implementasi & catat skor baseline: **Moving Average 7 hari**, **Seasonal Naive**, **Simple Linear Regression** (1 fitur: rata-rata 7 hari terakhir), dan **SSA** (buang cuaca masa depan atau beri label *perfect foresight*).
3. **Tahap 1: Demand Recovery per Jam — Menjawab RQ1 (Bagian 2):**
   - Bangun simulator *synthetic censoring* pada **hari bersih dari semua deret (`<= hari 69`)**; distribusi jam mulai & durasi stockout disampel bersyarat pada kategori, hari, dan diskon dengan seed tetap. Nilai yang di-mask harus hilang dari semua turunan (`y`, lag, rolling, agregat, encoding).
   - Latih **masked regression** (hanya pada jam `s_t = 1`, loss MSE) untuk **Ridge, XGBoost, dan Random Forest**:
     - Fitur: jam, hari, libur, diskon, activity, cuaca hari itu (retrospektif), kategori, rasio stockout kategori **leave-one-out** (tanpa SKU itu sendiri), lag/rolling hari sebelumnya.
     - **DILARANG:** `sale_amount` hari yang sama atau agregat yang memuat jam target.
   - Uji capping `P99` (per SKU / fallback kategori untuk sampel sedikit) dan uji putaran *pseudo-labeling* (`0, 1, 2` putaran cross-fitted per blok hari di dalam window latih).
   - Pilih pemulih terbaik berdasarkan `RMSE` synthetic censoring dengan syarat `|WPE| <= 3%`.
   - Ekspor hasil pemulihan per cutoff fold (`<= 39`, `<= 49`, `<= 59`, `<= 69`, `<= 79`, `<= 90`) ke `artifacts/recovered_daily_cutoff_*.parquet` tanpa bocor masa depan.

---

### Orang 2 — Awi (`Tahap 2: Feature Engineering, Tuning 3 Algoritma & Ablation`)
**Branch Git:** `feat/awi-stage2`  
**File Milik Awi:** `src/features.py`, `src/forecasting.py`, `notebooks/02_stage2_forecasting_tuning.ipynb`

**Cara Kerja Paralel Sejak Hari-1 (Tanpa Menunggu Bimas):**
Mulai kerjakan `src/features.py` dan pipeline tuning langsung menggunakan target **data mentah** dan **hari bersih saja** (`sale_amount` asli, yang juga wajib dilaporkan sebagai pembanding). Saat Bimas merilis `recovered_daily_cutoff_*.parquet`, Awi tinggal mengganti sumber target latihnya untuk menjalankan eksperimen *Two-Stage*.

**Checklist Tugas Awi:**
1. **Feature Engineering Origin-Anchored (Bagian 4):**
   - Jangkar seluruh fitur di forecast origin `T` untuk target `T+h` (`h = 1..7`, maksimal lag/rolling 14 hari): *shift* dulu sebelum *rolling*.
   - Fitur masa depan (`T+h`) yang boleh dipakai: hari, libur, rencana diskon/promo yang ditetapkan pada `T` (bukan markdown reaktif).
   - **Tanpa cuaca masa depan** untuk model utama (sediakan flag opsional untuk skenario pembanding berlabel *"perfect foresight"*).
   - Statistik kategori & encoding cold-start dihitung hanya dari data `<= T`. ID toko/produk tidak boleh masuk sebagai angka biasa.
   - **Wajib lolos `test_no_future_leak()`** dan `assert max(target_day) <= cutoff` sebelum tuning dijalankan.
2. **Preprocessing Adil per Algoritma (di dalam fold latih):**
   - **Ridge:** `StandardScaler` + encoding kategori + imputasi + missing flag.
   - **XGBoost:** `enable_categorical` (tanpa scaling).
   - **Random Forest:** encoding kategori + imputasi + missing flag (tanpa scaling).
   - Uji transformasi target `log1p` (balikkan dengan `expm1` dan periksa bias `WPE`).
3. **Tuning Adil pada Fold 1–3 (Bagian 5):**
   - Maksimum **50 trial per algoritma**, anggaran waktu & seed dicatat, semua log trial disimpan ke `artifacts/tuning_trials_*.csv`.
   - Ruang pencarian:
     - **Ridge:** `alpha` (`0.001–1000` log), polinomial derajat 1 atau 2 (lag utama).
     - **XGBoost:** `learning_rate` (`0.01–0.1`), `max_depth` (`3–10`), `min_child_weight` (`1–100`), `subsample` & `colsample_bytree` (`0.6–1.0`), `reg_alpha` & `reg_lambda` (`0.001–10`). *Early stopping* memakai **7 hari terakhir di dalam window latih** (maks. 5000 iterasi, patience 100), lalu refit sampai batas fit.
     - **Random Forest:** `n_estimators` (`100–500`), `max_depth` (`8–24`), `min_samples_leaf` (`5–200`), `max_features` (`0.3–1.0`), `max_samples` (`0.1–0.7` untuk cegah OOM). Tidak pakai OOB untuk tuning.
   - Pilih trial paling sederhana yang selisih skornya berada dalam 1 standard error (1-SE) dari terbaik; ulang finalis XGBoost & Random Forest dengan `3–5` seed.
4. **Matriks Ablation & Model Kumulatif Lead Time (Bagian 4 & 7):**
   - Bandingkan secara seragam:
     1. Ridge / XGBoost / RF pada **data mentah**
     2. Ketiganya pada **data mentah (hari bersih saja untuk target latih)**
     3. **Two-stage tanpa pseudo-labeling**
     4. **Two-stage penuh**
     5. **Two-stage tanpa fitur substitusi**
   - Bangun **model terpisah** untuk prediksi permintaan kumulatif selama *lead time*.
   - Simpan semua model kandidat & prediksi jendela seleksi (`70–79`) ke `artifacts/`.

---

### Orang 3 — Garis (`Seleksi Champion, Conformal Calibration, Test Final & Web MVP`)
**Branch Git:** `feat/garis-eval-web`  
**File Milik Garis:** `src/calibration.py`, `src/evaluation.py`, `notebooks/03_champion_calibration_test.ipynb`, `app/backend_fastapi.py`, `app/frontend_streamlit.py`

**Cara Kerja Paralel Sejak Hari-1 (Tanpa Menunggu Awi/Bimas):**
Bangun `calibration.py`, `evaluation.py` (*block bootstrap*), serta backend **FastAPI** + frontend **Streamlit** menggunakan model *dummy*/Ridge cepat di data sampel. Begitu kandidat model & prediksi final tersedia di `artifacts/`, Garis tinggal memuat artefak champion dan menjalankan Test Final (`91–97`) **SATU KALI**.

**Checklist Tugas Garis:**
1. **Seleksi Champion (Jendela `70–79`, Bagian 6):**
   - Evaluasi seluruh kandidat dari Awi & Bimas pada **penjualan asli hari bersih** (`RMSE` utama; `WAPE` & `WPE` dilaporkan).
   - Jika selisih `RMSE` relatif antar kandidat `< 0.5%`, pilih model dengan latensi inferensi terendah.
2. **Kalibrasi Conformal & Simulasi Order (Jendela `80–90`, Bagian 4):**
   - Hitung residual terstandar: $r = (y - \hat{y}) / \sqrt{\hat{y} + c}$ (dengan $c$ konstanta kecil tetap, $\hat{y} \ge 0$) per kelompok volume (kelompok volume ditentukan dari window latih).
   - Bentuk interval **P15 / P50 / P85** ($P_a = \hat{y} + q_a \sqrt{\hat{y} + c}$, potong nilai negatif ke `0`) serta kuantil rasio kritis Newsvendor $C_u / (C_u + C_o)$.
   - Jalankan juga **analisis sensitivitas kalibrasi pada permintaan pulihan** (untuk mendokumentasikan bias kalibrasi hari bersih).
   - Implementasi formula order: `max(0, kuantil_kumulatif - on_hand - in_transit)`, dibulatkan ke MOQ/pack-size.
3. **Test Final SATU KALI & Uji Statistik (`91–97`, Bagian 6 & 7):**
   - **JANGAN sentuh `test_91_97_LOCKED.parquet` sebelum seluruh model & parameter kalibrasi dikunci.**
   - Jalankan origin = hari 90 (bobot model dari fit `<= 79`).
   - Hitung **paired block bootstrap** (di-cluster per toko, dicek ulang per blok tanggal) untuk **CI 95% selisih RMSE** (*Two-Stage vs Data Mentah* pada algoritma yang sama) guna menjawab RQ2.
   - Tambahkan uji Wilcoxon + koreksi Holm sebagai pelengkap.
   - Laporkan metrik lengkap: `RMSE`, `MAE`, `WAPE` (versi rata-rata per-hari paper & *pooled*), `WPE`, `MAPE (y > 0)`, `R2`, `Pinball loss`, dan `PICP` aktual (nominal P15–P85 = 70%), dipecah per kelompok volume, kategori, horizon (`1..7`), dan tingkat stockout historis.
   - Laporkan simulasi dampak Rupiah secara eksplisit sebagai skenario dengan asumsi harga/biaya dan analisis sensitivitas.
4. **Implementasi Web MVP (Bagian 9):**
   - **Backend (`app/backend_fastapi.py`):**
     - Load model champion + scaler/encoder bersama-sama.
     - Endpoint penjelasan: koefisien (Ridge) atau SHAP (XGBoost/Random Forest).
     - Dukungan 2 mode unggahan: **per jam** (pipeline dua tahap) & **harian** (model tersensor harian **tersendiri**, divalidasi dengan mengagregasi data per jam).
     - Dukungan fine-tuning lokal toko pengguna dengan **wajib holdout waktu** (pakai model lokal hanya jika mengalahkan model global pada holdout tersebut).
   - **Frontend (`app/frontend_streamlit.py`):**
     - Audit permintaan hilang (berlabel *estimasi*), slider risiko / Newsvendor, simulasi *What-If* (dengan catatan bahwa output adalah prediksi model, bukan efek kausal), dan ekspor **Purchase Order (PO)**.

---

## 4. Timeline & Titik Sinkronisasi (Merge Milestones)

| Fase | Fokus Bimas | Fokus Awi | Fokus Garis | Target Merge ke `main` |
| :--- | :--- | :--- | :--- | :--- |
| **Fase 1: Pondasi** | Data loader, verifikasi `s_t`, kunci `91–97`, sampel `<=39`, `leakage_tests.py`, `metrics.py` | Desain `features.py` & kerangka pipeline tuning | Kerangka `calibration.py`, `evaluation.py`, kerangka FastAPI + Streamlit | **PR #1:** Kontrak `src/` + `sample_series_ids.parquet` siap |
| **Fase 2: Eksekusi Paralel** | EDA `<=69`, Baseline (MA7, Naive, SLR, SSA), Tahap 1 (*synthetic censoring* + 3 model) | Loloskan `features.py` ke `test_no_future_leak`; tuning 50 trial pada Data Mentah & Hari Bersih saja | Uji `calibration.py` pada baseline/Ridge cepat; bangun UI Streamlit & logic PO | **PR #2:** `recovered_daily*.parquet`, `features.py`, `app/` MVP |
| **Fase 3: Two-Stage & Ablation** | Finalisasi analisis RQ1 & audit bias WPE | Run tuning Two-Stage penuh, seluruh *ablation*, & model kumulatif lead time | Evaluasi kandidat di jendela Seleksi (`70–79`) & Kalibrasi (`80–90`) | **PR #3:** Log trial, model champion & artefak kalibrasi terkunci |
| **Fase 4: Final Test & Demo** | Review bagian RQ1, metode, dan keterbatasan | Review bagian RQ2, tabel ablation, & hyperparameter | **Eksekusi Test Final 1x (`91–97`)**, *block bootstrap*, integrasi final Web | **PR #4 (Final):** Laporan lengkap & demo Web siap |

---

## 5. Aturan Main Git & Kolaborasi Harian

1. **Jangan push langsung ke `main` setelah fase awal.** Kerja di branch masing-masing:
   - `feat/bimas-stage1`
   - `feat/awi-stage2`
   - `feat/garis-eval-web`
2. **Pull dari `main` sebelum mulai sesi ngoding** agar selalu sinkron dengan `src/config.py`, `src/splits.py`, dan `src/metrics.py`.
3. **Wajib jalankan unit test sebelum PR:**
   ```bash
   python -m unittest discover -s tests -v
   ```
4. **Jangan commit file data/model besar** (`*.parquet`, `*.csv`, `*.joblib`). File di `data/` dan `artifacts/` disinkronkan via Google Drive / link bersama tim.
5. **Konvensi pesan commit:**
   - `feat(stage1): ...`
   - `feat(stage2): ...`
   - `feat(eval): ...` / `feat(app): ...`
   - `fix(...): ...` / `docs(...): ...`
