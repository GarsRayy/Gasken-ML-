# STATUS ORANG 2 — 14 Desember 2026

## Sudah disiapkan
- `src/features.py`: fitur forecast-origin T untuk T+1..T+7, maksimum 14 hari, penguncian tanggal, dan inspeksi tanpa target.
- `src/forecasting.py`: Ridge, XGBoost native categorical, RF, preprocessing fold-only, hyperparameter random search <=50 trial per model, selection 1-SE, transformasi log1p, `.predict`, model kumulatif lead-time.
- `scripts/run_stage2.py`: entrypoint ablation `raw`, `clean`, `two_stage`, `two_stage_no_pseudo`, dan `two_stage_no_substitution`, log trial, kandidat `.joblib`, dan prediksi selection 70–79.
- `scripts/run_stage3_eval.py`: seleksi champion (70–79), kalibrasi conformal P15/P50/P85 (80–90), ekstraksi SHAP/koefisien, *paired block bootstrap*, Wilcoxon-Holm, dan pembukaan test final 91–97 satu kali.
- `tests/test_stage2.py`: unit test Stage 2 langsung pada sampel riil FreshRetailNet-50K (`artifacts/mini_sample_200.parquet`), mencakup `test_no_future_leak`, cutoff latih, calendar-gap, Ridge, tuning 1 trial, lead-time, penguncian hari 91+, dan integrasi handoff Stage 1 -> Stage 2.
- `report/orang2_stage2_methods.md` dan `report/orang2_video_outline.md`.

## Catatan pengembangan lanjutan
- Grid polynomial Ridge derajat 2 dan pengulangan finalis dengan 3–5 seed terpisah masih perlu dijalankan setelah pemilihan kandidat terbaik pada skala sampel penuh (5.000 deret).
- Jadwal libur/promo masa depan rinci memakai skema konservatif (`is_holiday` missing jika jadwal belum tersedia saat origin T).

## Perintah eksekusi
```bash
pip install -r requirements.txt
python scripts/run_stage1.py --prepare
python scripts/run_stage1.py --input artifacts/mini_sample_200.parquet
python scripts/run_stage2.py --input artifacts/mini_sample_200.parquet --trials 50 --mode raw
python scripts/run_stage2.py --input artifacts/mini_sample_200.parquet --trials 50 --mode clean
python scripts/run_stage2.py --input artifacts/mini_sample_200.parquet --trials 50 --mode two_stage_no_pseudo
python scripts/run_stage2.py --input artifacts/mini_sample_200.parquet --trials 50 --mode two_stage
python scripts/run_stage2.py --input artifacts/mini_sample_200.parquet --trials 50 --mode two_stage_no_substitution
python scripts/run_stage3_eval.py --input artifacts/mini_sample_200.parquet --open-locked-test
```
