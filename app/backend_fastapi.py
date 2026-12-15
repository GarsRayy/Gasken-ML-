"""Owner: Garis — Backend FastAPI untuk Censoring-Aware Inventory & Demand Planner.

Blueprint v4.3 Bagian 9:
- Memuat model champion bersama preprocessing/encoder & kuantil conformal dari artifacts/final_eval/.
- Penjelasan prediksi: koefisien (Ridge) atau SHAP (XGBoost / Random Forest).
- Dukungan unggahan per jam (pipeline dua tahap) & unggahan harian (model tersensor harian tersendiri).
- Fine-tuning toko pengguna wajib memakai holdout waktu; model lokal dipakai hanya jika mengalahkan global.
- What-If & penjelasan mencerminkan prediksi model, BUKAN efek kausal.
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from src.calibration import apply_conformal_intervals, compute_order_quantity
from src.config import ARTIFACTS_DIR, CONFORMAL_SCALE_EPS
from src.daily_censored import fine_tune_store_with_holdout
from src.features import build_features
from src.forecasting import Stage2Model, _prepare_xy
from src.recovery import predict_and_reconstruct_dataset

FINAL_EVAL_DIR = ARTIFACTS_DIR / "final_eval"

app = FastAPI(
    title="Gasken-ML Censoring-Aware Inventory & Demand Planner API",
    version="1.0.0",
)


class SeriesForecastRequest(BaseModel):
    series_id: int
    on_hand: float = Field(default=0.0, ge=0.0)
    in_transit: float = Field(default=0.0, ge=0.0)
    moq_pack_size: int = Field(default=6, ge=1)
    risk_level: str = Field(default="p85", pattern="^(p15|p50|p85|newsvendor)$")
    cu_idr: float = Field(default=15000.0, gt=0.0)
    co_idr: float = Field(default=5000.0, gt=0.0)
    what_if_discount: Optional[float] = Field(default=None, ge=0.0, le=1.5)


def _load_artifacts() -> Dict[str, Any]:
    champ_path = FINAL_EVAL_DIR / "champion_model_le79.joblib"
    conf_path = FINAL_EVAL_DIR / "conformal_quantiles_80_90.joblib"
    daily_path = FINAL_EVAL_DIR / "daily_censored_model_le79.joblib"
    summary_path = FINAL_EVAL_DIR / "final_eval_summary.json"
    stage1_imputer_path = ARTIFACTS_DIR / "stage1_imputer_cutoff_90.joblib"
    if not stage1_imputer_path.exists():
        stage1_imputer_path = ARTIFACTS_DIR / "stage1_imputer_cutoff_79.joblib"

    return {
        "champion": joblib.load(champ_path) if champ_path.exists() else None,
        "conformal": joblib.load(conf_path) if conf_path.exists() else None,
        "daily_model": joblib.load(daily_path) if daily_path.exists() else None,
        "summary": json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else None,
        "stage1_imputer": joblib.load(stage1_imputer_path) if stage1_imputer_path.exists() else None,
    }


def _find_dev_dataset_path() -> Optional[Path]:
    for candidate in (
        ARTIFACTS_DIR / "sample_5000.parquet",
        ARTIFACTS_DIR / "sample_2000.parquet",
        ARTIFACTS_DIR / "mini_sample_200.parquet",
    ):
        if candidate.exists():
            return candidate
    return None


def _read_uploaded_table(content: bytes, filename: str) -> pd.DataFrame:
    name = (filename or "").lower()
    if name.endswith(".parquet"):
        return pd.read_parquet(io.BytesIO(content))
    if name.endswith(".csv"):
        return pd.read_csv(io.BytesIO(content))
    raise HTTPException(status_code=400, detail="Format file harus .csv atau .parquet.")


def _local_feature_contributions(model: Stage2Model, feat_row: pd.DataFrame, top_k: int = 8) -> List[Dict[str, Any]]:
    X_raw = _prepare_xy(feat_row, model.columns)
    try:
        if model.algorithm == "ridge":
            pre = model.model.named_steps["preprocess"]
            est = model.model.named_steps["model"]
            names = list(pre.get_feature_names_out())
            Xt = pre.transform(X_raw)
            if hasattr(Xt, "toarray"):
                Xt = Xt.toarray()
            contrib = np.asarray(Xt[0], dtype=float) * np.asarray(est.coef_, dtype=float).ravel()
        elif model.algorithm in ("xgboost", "random_forest"):
            import shap

            if model.algorithm == "xgboost":
                for c, levels in model.category_levels.items():
                    X_raw[c] = pd.Categorical(X_raw[c], categories=levels)
                names = list(X_raw.columns)
                sv = shap.TreeExplainer(model.model).shap_values(X_raw)
            else:
                pre = model.model.named_steps["preprocess"]
                est = model.model.named_steps["model"]
                names = list(pre.get_feature_names_out())
                Xt = pre.transform(X_raw)
                if hasattr(Xt, "toarray"):
                    Xt = Xt.toarray()
                sv = shap.TreeExplainer(est).shap_values(Xt)
            contrib = np.asarray(sv[0], dtype=float).ravel()
        else:
            return []
    except Exception:
        return []

    pairs = sorted(zip(names, contrib), key=lambda x: abs(float(x[1])), reverse=True)[:top_k]
    return [{"feature": str(n), "contribution": float(v)} for n, v in pairs]


@app.get("/health")
def health_check() -> Dict[str, Any]:
    arts = _load_artifacts()
    champ = arts["champion"]
    return {
        "status": "ok",
        "blueprint": "v4.3",
        "champion_ready": champ is not None,
        "champion_name": champ.get("champion_name") if champ else None,
        "algorithm": champ.get("algorithm") if champ else None,
        "daily_censored_ready": arts["daily_model"] is not None,
        "stage1_imputer_ready": arts["stage1_imputer"] is not None,
        "conformal_ready": arts["conformal"] is not None,
    }


@app.get("/summary")
def get_research_summary() -> Dict[str, Any]:
    arts = _load_artifacts()
    stage1_path = ARTIFACTS_DIR / "stage1_summary.json"
    stage1_summary = json.loads(stage1_path.read_text(encoding="utf-8")) if stage1_path.exists() else None
    return {
        "stage1_summary": stage1_summary,
        "final_eval_summary": arts["summary"],
    }


@app.post("/predict/series")
def predict_series(req: SeriesForecastRequest) -> Dict[str, Any]:
    arts = _load_artifacts()
    champ_bundle = arts["champion"]
    conformal_map = arts["conformal"]
    data_path = _find_dev_dataset_path()
    if champ_bundle is None or data_path is None:
        raise HTTPException(status_code=503, detail="Artefak model champion atau data sampel belum tersedia.")

    df = pd.read_parquet(data_path)
    sub = df.loc[df["series_id"] == req.series_id].sort_values("day").copy()
    if sub.empty:
        raise HTTPException(status_code=404, detail=f"series_id {req.series_id} tidak ditemukan.")

    origin = int(min(90, sub["day"].max()))
    hist_col = str(champ_bundle["history_col"])
    rec_path = ARTIFACTS_DIR / f"recovered_daily_cutoff_{90 if origin >= 90 else 79}.parquet"
    if hist_col == "recovered_sales" and rec_path.exists():
        rec = pd.read_parquet(rec_path)
        rec = rec.loc[rec["series_id"] == req.series_id, ["series_id", "day", "recovered_sales"]]
        sub = sub.merge(rec, on=["series_id", "day"], how="left")
        sub["recovered_sales"] = sub["recovered_sales"].fillna(sub["sale_amount"])
    elif hist_col not in sub.columns:
        hist_col = "sale_amount"

    if req.what_if_discount is not None:
        sub.loc[sub["day"] == origin, "planned_discount"] = float(req.what_if_discount)

    feats = build_features(
        sub.loc[sub["day"] <= origin],
        cutoff=origin,
        history_col=hist_col,
        include_substitution=bool(champ_bundle["include_substitution"]),
    )
    if feats.empty:
        raise HTTPException(status_code=400, detail="Fitur origin tidak dapat dibentuk untuk seri ini.")

    model: Stage2Model = champ_bundle["model"]
    point_preds = model.predict(feats)
    q_map = (conformal_map or {}).get("__global__", {0.15: -0.5, 0.50: 0.0, 0.85: 0.8})
    intervals = apply_conformal_intervals(point_preds, q_map, c=CONFORMAL_SCALE_EPS)

    # Kuantil risiko sesuai pilihan pengguna atau rasio kritis Newsvendor
    critical_ratio = float(req.cu_idr / (req.cu_idr + req.co_idr))
    if req.risk_level == "p15":
        selected_daily = intervals[0.15]
    elif req.risk_level == "p50":
        selected_daily = intervals[0.50]
    elif req.risk_level == "p85":
        selected_daily = intervals[0.85]
    else:
        # Interpolasi linier sederhana antara P50 dan P85 (atau P15-P50) sesuai rasio kritis
        if critical_ratio >= 0.5:
            w = min(1.0, (critical_ratio - 0.5) / 0.35)
            selected_daily = (1.0 - w) * intervals[0.50] + w * intervals[0.85]
        else:
            w = max(0.0, (critical_ratio - 0.15) / 0.35)
            selected_daily = (1.0 - w) * intervals[0.15] + w * intervals[0.50]

    cum_qty = float(np.sum(selected_daily))
    order_qty = compute_order_quantity(
        cumulative_quantile=cum_qty,
        on_hand=req.on_hand,
        in_transit=req.in_transit,
        moq_pack_size=req.moq_pack_size,
    )

    forecast_rows = []
    for i, row in feats.iterrows():
        forecast_rows.append(
            {
                "horizon_day": int(row["horizon_day"]),
                "target_day": int(row["target_day"]),
                "point": float(point_preds[i]),
                "p15": float(intervals[0.15][i]),
                "p50": float(intervals[0.50][i]),
                "p85": float(intervals[0.85][i]),
                "risk_selected": float(selected_daily[i]),
            }
        )

    drivers = _local_feature_contributions(model, feats.iloc[[0]])
    return {
        "series_id": req.series_id,
        "origin_day": origin,
        "critical_ratio": critical_ratio,
        "cumulative_risk_demand": cum_qty,
        "recommended_order_units": order_qty,
        "forecasts": forecast_rows,
        "local_explainability": drivers,
        "disclaimer": (
            "Hasil What-If dan penjelasan fitur mencerminkan prediksi model berdasarkan "
            "pola historis, BUKAN efek kausal dari diskon atau cuaca."
        ),
    }


@app.post("/upload/hourly")
async def upload_hourly(file: UploadFile = File(...)) -> Dict[str, Any]:
    """Unggahan per jam: jalankan pipeline dua tahap (Stage 1 recovery + Stage 2 forecast)."""
    raw = _read_uploaded_table(await file.read(), file.filename or "upload.csv")
    required = {"series_id", "day", "hours_sale", "hours_stock_status", "sale_amount"}
    missing = sorted(required - set(raw.columns))
    if missing:
        raise HTTPException(status_code=400, detail=f"Kolom wajib per jam belum lengkap: {missing}")

    arts = _load_artifacts()
    champ_bundle = arts["champion"]
    imputer = arts["stage1_imputer"]
    if champ_bundle is None:
        raise HTTPException(status_code=503, detail="Model champion belum tersedia.")

    cutoff = int(min(90, raw["day"].max()))
    if imputer is not None:
        rec_df, _ = predict_and_reconstruct_dataset(imputer, raw, cutoff_day=cutoff)
        rec_col = "recovered_sales" if "recovered_sales" in rec_df.columns else "sale_amount_recovered"
        rec_sub = rec_df[["series_id", "day", rec_col]].rename(columns={rec_col: "recovered_sales"})
        raw = raw.merge(rec_sub, on=["series_id", "day"], how="left")
        raw["recovered_sales"] = raw["recovered_sales"].fillna(raw["sale_amount"])
        hist_col = "recovered_sales"
    else:
        raw["recovered_sales"] = raw["sale_amount"]
        hist_col = "sale_amount"

    feats = build_features(
        raw.loc[raw["day"] <= cutoff],
        cutoff=cutoff,
        history_col=hist_col,
        include_substitution=bool(champ_bundle["include_substitution"]),
    )
    preds = champ_bundle["model"].predict(feats)
    feats["prediction"] = preds
    lost_est = float(np.maximum(0.0, raw["recovered_sales"] - raw["sale_amount"]).sum())
    return {
        "mode": "hourly_two_stage",
        "n_series": int(raw["series_id"].nunique()),
        "origin_day": cutoff,
        "estimated_lost_demand_total": lost_est,
        "lost_demand_label": "Estimasi (hasil pemulihan Tahap 1)",
        "forecast_preview": feats[["series_id", "horizon_day", "target_day", "prediction"]].head(35).to_dict(orient="records"),
    }


@app.post("/upload/daily")
async def upload_daily(file: UploadFile = File(...)) -> Dict[str, Any]:
    """Unggahan harian: gunakan model tersensor harian tersendiri (stok_akhir == 0 hanya indikasi)."""
    raw = _read_uploaded_table(await file.read(), file.filename or "upload.csv")
    required = {"series_id", "day", "sale_amount"}
    missing = sorted(required - set(raw.columns))
    if missing:
        raise HTTPException(status_code=400, detail=f"Kolom wajib harian belum lengkap: {missing}")

    arts = _load_artifacts()
    daily_bundle = arts["daily_model"]
    if daily_bundle is None:
        raise HTTPException(status_code=503, detail="Model tersensor harian belum tersedia.")

    cutoff = int(min(90, raw["day"].max()))
    feats = build_features(
        raw.loc[raw["day"] <= cutoff],
        cutoff=cutoff,
        history_col="sale_amount",
        include_substitution=False,
    )
    preds = daily_bundle["model"].predict(feats)
    feats["prediction"] = preds
    return {
        "mode": "daily_censored_standalone",
        "n_series": int(raw["series_id"].nunique()),
        "origin_day": cutoff,
        "notice": "Model tersensor harian tersendiri: stok_akhir == 0 hanya indikasi; jam habis tidak diketahui.",
        "forecast_preview": feats[["series_id", "horizon_day", "target_day", "prediction"]].head(35).to_dict(orient="records"),
    }


@app.post("/finetune/store")
async def finetune_store(
    file: UploadFile = File(...),
    holdout_days: int = Query(default=7, ge=3, le=14),
) -> Dict[str, Any]:
    """Fine-tuning toko pengguna dengan holdout waktu wajib."""
    raw = _read_uploaded_table(await file.read(), file.filename or "store.csv")
    arts = _load_artifacts()
    champ_bundle = arts["champion"]
    if champ_bundle is None:
        raise HTTPException(status_code=503, detail="Model champion global belum tersedia.")

    try:
        result = fine_tune_store_with_holdout(
            raw,
            global_model=champ_bundle["model"],
            holdout_days=holdout_days,
            history_col="sale_amount",
            include_substitution=bool(champ_bundle["include_substitution"]),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "selected_source": result["selected_source"],
        "use_local": result["use_local"],
        "holdout_cutoff_day": result["holdout_cutoff_day"],
        "holdout_eval_days": result["holdout_eval_days"],
        "n_holdout_rows": result["n_holdout_rows"],
        "rmse_global": result["rmse_global"],
        "rmse_local": result["rmse_local"],
    }
