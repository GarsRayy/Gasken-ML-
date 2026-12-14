# Naskah singkat video Orang 2

1. **Tujuan (20 detik).** Jelaskan RQ2 dan alasan memisahkan demand recovery dari peramalan 7 hari.
2. **Mencegah kebocoran (45 detik).** Tunjukkan origin T, label T+h, maksimum lag 14 hari, dan tes `test_no_future_leak()`; buka `src/features.py`.
3. **Algoritma (45 detik).** Paparkan Ridge, XGBoost, Random Forest dan preprocessing masing-masing yang dipasang di dalam fold.
4. **Eksperimen (60 detik).** Jelaskan fold 39→40–49, 49→50–59, 59→60–69; 50 trial maksimal, RMSE di hari bersih, dan logging.
5. **Ablation (45 detik).** Raw / clean-only / two-stage / tanpa substitusi, juga kebutuhan recovery tanpa pseudo-labeling sebagai artefak terpisah.
6. **Hasil (setelah eksperimen riil).** Masukkan hanya grafik dan angka yang benar-benar keluar dari `artifacts/stage2/`; jangan membuat skor palsu.
7. **Serah-terima.** Tunjukkan kandidat `.joblib` dan selection predictions 70–79 untuk Orang 3. Tegaskan test 91–97 belum dibuka.
