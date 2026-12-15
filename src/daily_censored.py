"""Model tersensor harian tersendiri & fine-tuning lokal toko dengan holdout waktu.

Blueprint v4.3 Bagian 9:
- Unggahan harian memakai model tersensor harian TERSENDIRI (tanpa jam habis pasti;
  stok_akhir == 0 hanya indikasi), divalidasi terhadap agregasi data per jam.
- Fine-tuning toko pengguna wajib holdout waktu; model lokal dipakai hanya jika
  lebih baik daripada model global pada holdout tersebut.
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

from src.config import SEED
from src.features import build_features, build_training_examples
from src.forecasting import Stage2Model, forecast_origin
from src.metrics import rmse, wape_pooled, wpe


def build_daily_censored_flag(df: pd.DataFrame) -> pd.Series:
    """Indikasi tersensor harian: end_of_day_stockout (stok_akhir == 0) atau stock_hour6_22_cnt > 0."""
    if "stok_akhir" in df.columns:
        return (pd.to_numeric(df["stok_akhir"], errors="coerce").fillna(1) <= 0).astype(int)
    if "is_censored_day" in df.columns:
        return pd.to_numeric(df["is_censored_day"], errors="coerce").fillna(0).astype(int)
    if "stock_hour6_22_cnt" in df.columns:
        return (pd.to_numeric(df["stock_hour6_22_cnt"], errors="coerce").fillna(0) > 0).astype(int)
    if "is_clean_day" in df.columns:
        return (~df["is_clean_day"].astype(bool)).astype(int)
    return pd.Series(0, index=df.index, dtype=int)


def train_daily_censored_model(
    df: pd.DataFrame,
    cutoff_day: int = 79,
    algorithm: str = "xgboost",
    params: Dict[str, Any] | None = None,
    seed: int = SEED,
) -> Dict[str, Any]:
    """Latih model tersensor harian tersendiri (hanya baris hari bersih/tak tersensor sebagai target)."""
    work = df.copy()
    censored = build_daily_censored_flag(work)
    work["is_clean_day"] = censored == 0
    # Tanpa jam habis pasti: tidak menggunakan rasio stockout per jam (include_substitution=False)
    training = build_training_examples(
        work,
        cutoff=cutoff_day,
        history_col="sale_amount",
        target_col="sale_amount",
        clean_only=True,
        include_substitution=False,
    )
    if training.empty:
        # Fallback jika terlalu sedikit hari bersih
        training = build_training_examples(
            work,
            cutoff=cutoff_day,
            history_col="sale_amount",
            target_col="sale_amount",
            clean_only=False,
            include_substitution=False,
        )
    model_params = dict(params or {})
    model = Stage2Model(algorithm=algorithm, params=model_params, seed=seed, use_log1p=False).fit(training)
    return {
        "model": model,
        "algorithm": algorithm,
        "fit_cutoff": cutoff_day,
        "history_col": "sale_amount",
        "include_substitution": False,
        "n_training_rows": int(len(training)),
        "note": "Daily censored model (stok_akhir==0 only indication; exact stockout hours unknown).",
    }


def validate_daily_model_vs_hourly_agg(
    daily_bundle: Dict[str, Any],
    hourly_df: pd.DataFrame,
    eval_start: int = 80,
    eval_end: int = 90,
) -> Dict[str, float]:
    """Validasi model harian tersendiri terhadap target agregasi per jam pada hari bersih."""
    work = hourly_df.copy()
    if "hours_sale" in work.columns:
        # Agregasi eksplisit penjualan 24 jam sebagai ground truth harian dari data per jam
        work["hourly_agg_sale"] = work["hours_sale"].apply(lambda arr: float(np.sum(arr)))
        truth_col = "hourly_agg_sale"
    else:
        truth_col = "sale_amount"

    model: Stage2Model = daily_bundle["model"]
    preds = []
    for origin in range(eval_start - 1, eval_end - 6):
        part = forecast_origin(
            model,
            work.loc[work["day"] <= origin],
            origin=origin,
            history_col="sale_amount",
            include_substitution=False,
        )
        if not part.empty:
            preds.append(part.loc[part["target_day"].between(eval_start, eval_end)])
    if not preds:
        return {"n_rows": 0, "rmse": float("nan"), "wape": float("nan"), "wpe": float("nan")}

    pred_df = pd.concat(preds, ignore_index=True)
    truth = work.loc[work["day"].between(eval_start, eval_end), ["series_id", "day", truth_col, "is_clean_day"]].rename(
        columns={"day": "target_day", truth_col: "target"}
    )
    joined = pred_df.merge(truth, on=["series_id", "target_day"], how="inner")
    clean = joined.loc[joined["is_clean_day"].eq(True)] if "is_clean_day" in joined.columns else joined
    if clean.empty:
        clean = joined
    return {
        "n_rows": int(len(clean)),
        "rmse": rmse(clean["target"], clean["prediction"]),
        "wape": wape_pooled(clean["target"], clean["prediction"]),
        "wpe": wpe(clean["target"], clean["prediction"]),
    }


def fine_tune_store_with_holdout(
    store_df: pd.DataFrame,
    global_model: Stage2Model,
    holdout_days: int = 7,
    history_col: str = "sale_amount",
    include_substitution: bool = False,
    seed: int = SEED,
) -> Dict[str, Any]:
    """Fine-tuning toko pengguna dengan holdout waktu wajib.

    Model lokal hanya dipilih jika RMSE pada holdout waktu lebih rendah
    daripada model global.
    """
    df = store_df.sort_values(["series_id", "day"]).reset_index(drop=True)
    max_day = int(df["day"].max())
    min_day = int(df["day"].min())
    cutoff = max_day - holdout_days
    if cutoff - min_day < 14:
        raise ValueError("Riwayat toko terlalu pendek untuk split holdout waktu (minimal > 21 hari).")

    train_examples = build_training_examples(
        df.loc[df["day"] <= cutoff],
        cutoff=cutoff,
        history_col=history_col,
        target_col=history_col,
        clean_only=False,
        include_substitution=include_substitution,
    )
    if train_examples.empty:
        raise ValueError("Tidak ada baris latih yang cukup sebelum cutoff holdout.")

    local_model = Stage2Model(
        algorithm=global_model.algorithm,
        params=dict(global_model.params),
        seed=seed,
        use_log1p=global_model.use_log1p,
    ).fit(train_examples)

    # Evaluasi keduanya pada holdout waktu [cutoff+1 .. max_day]
    holdout_feats = build_features(
        df.loc[df["day"] <= cutoff],
        cutoff=cutoff,
        history_col=history_col,
        include_substitution=include_substitution,
        lead_time_days=min(7, holdout_days),
    )
    truth = df.loc[df["day"] > cutoff, ["series_id", "day", "sale_amount"]].rename(
        columns={"day": "target_day", "sale_amount": "target"}
    )
    if "is_clean_day" in df.columns:
        clean_flags = df.loc[df["day"] > cutoff, ["series_id", "day", "is_clean_day"]].rename(
            columns={"day": "target_day"}
        )
        truth = truth.merge(clean_flags, on=["series_id", "target_day"], how="left")

    eval_df = holdout_feats.merge(truth, on=["series_id", "target_day"], how="inner")
    if "is_clean_day" in eval_df.columns and eval_df["is_clean_day"].any():
        eval_df = eval_df.loc[eval_df["is_clean_day"].eq(True)].copy()

    pred_global = global_model.predict(eval_df)
    pred_local = local_model.predict(eval_df)
    rmse_global = rmse(eval_df["target"], pred_global)
    rmse_local = rmse(eval_df["target"], pred_local)
    use_local = bool(rmse_local < rmse_global)

    return {
        "selected_source": "local_finetuned" if use_local else "global_champion",
        "use_local": use_local,
        "holdout_cutoff_day": cutoff,
        "holdout_eval_days": [cutoff + 1, max_day],
        "n_holdout_rows": int(len(eval_df)),
        "rmse_global": float(rmse_global),
        "rmse_local": float(rmse_local),
        "selected_model": local_model if use_local else global_model,
    }
