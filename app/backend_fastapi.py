"""Owner: Garis — Backend FastAPI untuk Censoring-Aware Inventory & Demand Planner.

Blueprint v4.3 Bagian 9:
- Memuat model champion bersama scaler & encoder dari artifacts/.
- Penjelasan prediksi: koefisien (Ridge) atau SHAP (XGBoost / Random Forest).
- Dukungan unggahan per jam (pipeline dua tahap) & unggahan harian (model tersensor harian tersendiri).
- Fine-tuning toko pengguna wajib memakai holdout waktu.
"""

from fastapi import FastAPI

app = FastAPI(title="Gasken-ML Inventory & Demand Planner API", version="0.1.0")


@app.get("/health")
def health_check():
    return {"status": "ok", "blueprint": "v4.3"}
