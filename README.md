# Gasken-ML: Censoring-Aware Inventory & Demand Planner

Implementasi **Blueprint v4.3** ([penelitianML_revisi.txt](penelitianML_revisi.txt)) pada dataset **FreshRetailNet-50K** menggunakan **Ridge Regression**, **XGBoost**, dan **Random Forest**.

Untuk pembagian kerja paralel tim (**Bimas**, **Awi**, **Garis**), baca panduan lengkap di [planning.md](planning.md).

## Struktur Proyek

```text
Gasken-ML-/
├── Document/                    # Modul kuliah & referensi (IF25-31020)
├── penelitianML_revisi.txt      # Blueprint v4.3 (Acuan teknis utama)
├── planning.md                  # Rencana kerja paralel 3 orang (Bimas, Awi, Garis)
├── requirements.txt             # Dependensi Python
├── data/                        # Dataset mentah & test_91_97_LOCKED.parquet (gitignored)
├── artifacts/                   # Hasil intermediate .parquet, trial logs, & model (gitignored)
├── src/                         # Modul Python bersama (source of truth)
│   ├── config.py                # Konstanta split waktu, seed, & path
│   ├── splits.py                # Utilitas split waktu & window rolling
│   ├── leakage_tests.py         # Tes kebocoran otomatis (wajib lulus sebelum merge)
│   ├── metrics.py               # RMSE, MAE, WAPE, WPE, MAPE, R2, Pinball, PICP
│   ├── data_loader.py           # [Bimas] Load data, verifikasi s_t, stratified sampling
│   ├── recovery.py              # [Bimas] Tahap 1: synthetic censoring & masked regression
│   ├── features.py              # [Awi]   Tahap 2: fitur origin-anchored (T -> T+h)
│   ├── forecasting.py           # [Awi]   Tuning & training Ridge, XGBoost, Random Forest
│   ├── calibration.py           # [Garis] Conformal P15/P50/P85, Newsvendor, MOQ order
│   └── evaluation.py            # [Garis] Block bootstrap, Wilcoxon-Holm, analisis segmen
├── notebooks/                   # Notebook terpisah per fase/owner (anti-konflik Git)
│   ├── 00_setup_eda_baseline.ipynb
│   ├── 01_stage1_demand_recovery.ipynb
│   ├── 02_stage2_forecasting_tuning.ipynb
│   └── 03_champion_calibration_test.ipynb
├── app/                         # [Garis] Web MVP (FastAPI + Streamlit)
│   ├── backend_fastapi.py
│   └── frontend_streamlit.py
└── tests/                       # Unit test kontrak & anti-leakage
    └── test_baseline_contracts.py
```

## Setup Cepat

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/Mac:
# source .venv/bin/activate

pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## Aturan Wajib Sebelum Merge ke `main`

1. Pastikan tes kontrak & anti-kebocoran lulus (`python -m unittest discover -s tests -v`).
2. Jangan pernah memuat `test_91_97_LOCKED.parquet` di skrip EDA atau tuning.
3. Jangan commit file data/artefak berukuran besar (`*.parquet`, `*.joblib`, `*.csv`).
