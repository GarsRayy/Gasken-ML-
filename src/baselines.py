"""Owner: Bimas — EDA (<= hari 69) dan Baseline Pembanding (Blueprint v4.3 Bagian 1 & 7)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.linear_model import LinearRegression

from src.config import ARTIFACTS_DIR, HORIZONS, SEED, TUNING_FOLDS
from src.leakage_tests import assert_target_within_cutoff
from src.metrics import (
    mae,
    mape_positive_only,
    mse,
    r2_score_safe,
    rmse,
    wape_daily_mean,
    wape_pooled,
    wpe,
)
from src.splits import assert_no_eval_leak, filter_fit_rows, get_rolling_origins

EDA_MAX_DAY = 69

SSA_CLEAN_SCENARIO_COLS: Tuple[str, ...] = (
    "day_of_week",
    "holiday_flag",
    "activity_flag",
    "discount",
)
SSA_WEATHER_COLS: Tuple[str, ...] = (
    "precpt",
    "avg_temperature",
    "avg_humidity",
    "avg_wind_level",
)
SSA_PERFECT_FORESIGHT_COLS: Tuple[str, ...] = SSA_CLEAN_SCENARIO_COLS + SSA_WEATHER_COLS


def build_eda_lag_frame(df: pd.DataFrame, max_day: int = EDA_MAX_DAY) -> pd.DataFrame:
    """Bangun fitur lag & rolling pada data <= max_day (shift dulu sebelum rolling)."""
    assert max_day <= EDA_MAX_DAY, f"EDA hanya boleh memakai data <= {EDA_MAX_DAY}, bukan {max_day}."
    sub = df.loc[df["day"] <= max_day].copy()
    assert_no_eval_leak(sub, day_col="day")
    sub = sub.sort_values(["series_id", "day"], kind="mergesort").reset_index(drop=True)

    grp_sale = sub.groupby("series_id", sort=False)["sale_amount"]
    for lag in (1, 2, 3, 7, 14):
        sub[f"lag_{lag}"] = grp_sale.shift(lag)

    shifted_1 = grp_sale.shift(1)
    sub["roll_mean_7"] = shifted_1.groupby(sub["series_id"], sort=False).transform(
        lambda s: s.rolling(7, min_periods=1).mean()
    )
    sub["roll_mean_14"] = shifted_1.groupby(sub["series_id"], sort=False).transform(
        lambda s: s.rolling(14, min_periods=1).mean()
    )
    sub["roll_std_7"] = shifted_1.groupby(sub["series_id"], sort=False).transform(
        lambda s: s.rolling(7, min_periods=2).std()
    )

    if "stock_hour6_22_cnt" in sub.columns:
        sub["stock_cnt_lag1"] = sub.groupby("series_id", sort=False)["stock_hour6_22_cnt"].shift(1)
    return sub


def compute_lag_correlations(
    eda_df: pd.DataFrame,
    feature_cols: Sequence[str],
    target_col: str = "sale_amount",
) -> pd.DataFrame:
    """Hitung korelasi Pearson r berpasangan antara tiap fitur dengan target."""
    cols = [c for c in feature_cols if c in eda_df.columns]
    rows = []
    y = eda_df[target_col]
    for col in cols:
        pair = pd.concat([y, eda_df[col]], axis=1).dropna()
        r_val = float(pair.iloc[:, 0].corr(pair.iloc[:, 1])) if len(pair) >= 2 else float("nan")
        rows.append(
            {
                "feature": col,
                "n_valid": int(len(pair)),
                "pearson_r": r_val,
                "abs_r": abs(r_val) if not np.isnan(r_val) else float("nan"),
            }
        )
    return pd.DataFrame(rows).sort_values("abs_r", ascending=False).reset_index(drop=True)


def compute_vif_table(eda_df: pd.DataFrame, feature_cols: Sequence[str]) -> Tuple[pd.DataFrame, float]:
    """Hitung VIF tiap fitur dan condition number untuk memeriksa multikolinearitas lag."""
    cols = [c for c in feature_cols if c in eda_df.columns]
    X_df = eda_df[cols].dropna()
    X = X_df.to_numpy(dtype=float)
    std = np.std(X, axis=0)
    keep_mask = std > 0
    cols = [c for c, k in zip(cols, keep_mask) if k]
    X = (X[:, keep_mask] - np.mean(X[:, keep_mask], axis=0)) / std[keep_mask]

    cond_num = float(np.linalg.cond(X)) if X.shape[1] > 0 else float("nan")
    rows = []
    for idx, col in enumerate(cols):
        y_j = X[:, idx]
        X_other = np.delete(X, idx, axis=1)
        if X_other.shape[1] == 0:
            rows.append({"feature": col, "r2_against_others": 0.0, "vif": 1.0})
            continue
        beta, *_ = np.linalg.lstsq(X_other, y_j, rcond=None)
        y_hat = X_other @ beta
        sse = float(np.sum((y_j - y_hat) ** 2))
        sst = float(np.sum((y_j - np.mean(y_j)) ** 2))
        r2_j = 1.0 - sse / sst if sst > 0 else 0.0
        vif_val = float("inf") if r2_j >= 1.0 - 1e-12 else float(1.0 / (1.0 - r2_j))
        rows.append({"feature": col, "r2_against_others": float(r2_j), "vif": vif_val})

    vif_df = pd.DataFrame(rows).sort_values("vif", ascending=False).reset_index(drop=True)
    return vif_df, cond_num


def fit_residual_diagnostics(
    eda_df: pd.DataFrame,
    feature_cols: Sequence[str] = ("roll_mean_7",),
    target_col: str = "sale_amount",
) -> Dict[str, object]:
    """Fit regresi linier pada <= 69 dan ekstrak diagnostik residual (normalitas & varian)."""
    cols = [c for c in feature_cols if c in eda_df.columns]
    work = eda_df[[target_col, *cols]].dropna()
    X = work[cols].to_numpy(dtype=float)
    y = work[target_col].to_numpy(dtype=float)

    model = LinearRegression()
    model.fit(X, y)
    y_hat = model.predict(X)
    resid = y - y_hat

    resid_series = pd.Series(resid)
    abs_resid_corr = float(pd.Series(np.abs(resid)).corr(pd.Series(y_hat)))
    return {
        "n_obs": int(len(work)),
        "zero_target_pct": float(np.mean(y == 0.0) * 100.0),
        "r2_in_sample": r2_score_safe(y, y_hat),
        "rmse_in_sample": rmse(y, y_hat),
        "resid_mean": float(np.mean(resid)),
        "resid_std": float(np.std(resid)),
        "resid_skewness": float(resid_series.skew()),
        "resid_excess_kurtosis": float(resid_series.kurt()),
        "corr_abs_resid_vs_fitted": abs_resid_corr,
        "y_hat": y_hat,
        "residuals": resid,
    }


def _history_slice(raw: pd.DataFrame, origin_day: int) -> pd.DataFrame:
    """Ambil data historis sah strictly <= origin_day terurut deterministik."""
    hist = raw.loc[raw["day"] <= origin_day].copy()
    return hist.sort_values(["series_id", "day"], kind="mergesort").reset_index(drop=True)


def _rolling_mean_7_at_origin(hist: pd.DataFrame, origin_day: int) -> pd.DataFrame:
    """Rata-rata 7 hari terakhir [origin_day - 6, origin_day] per series_id."""
    recent = hist.loc[hist["day"] >= origin_day - 6]
    ma7 = recent.groupby("series_id", sort=True)["sale_amount"].mean()
    all_series = hist["series_id"].drop_duplicates().sort_values()
    fallback = hist.groupby("series_id", sort=True)["sale_amount"].mean()
    aligned = ma7.reindex(all_series).fillna(fallback).fillna(0.0)
    return aligned.rename("roll_mean_7").reset_index()


def predict_ma7_for_origin(
    raw: pd.DataFrame,
    origin_day: int,
    horizons: Sequence[int] = HORIZONS,
) -> pd.DataFrame:
    """Baseline 1: Moving Average 7 hari terakhir (<= origin_day) konstan untuk h=1..7."""
    hist = _history_slice(raw, origin_day)
    base = _rolling_mean_7_at_origin(hist, origin_day)
    frames = []
    for h in horizons:
        part = base.rename(columns={"roll_mean_7": "y_pred"}).copy()
        part["origin_day"] = int(origin_day)
        part["horizon_day"] = int(h)
        part["target_day"] = int(origin_day + h)
        frames.append(part[["series_id", "origin_day", "horizon_day", "target_day", "y_pred"]])
    return pd.concat(frames, ignore_index=True).sort_values(
        ["series_id", "horizon_day"], kind="mergesort"
    ).reset_index(drop=True)


def predict_seasonal_naive_for_origin(
    raw: pd.DataFrame,
    origin_day: int,
    horizons: Sequence[int] = HORIZONS,
) -> pd.DataFrame:
    """Baseline 2: Seasonal Naive (penjualan hari yang sama 7 hari lalu: T+h-7)."""
    hist = _history_slice(raw, origin_day)
    all_series = hist["series_id"].drop_duplicates().sort_values()
    fallback = hist.groupby("series_id", sort=True)["sale_amount"].mean().reindex(all_series).fillna(0.0)

    frames = []
    for h in horizons:
        ref_day = origin_day + int(h) - 7
        ref_vals = (
            hist.loc[hist["day"] == ref_day]
            .set_index("series_id")["sale_amount"]
            .reindex(all_series)
            .fillna(fallback)
        )
        part = pd.DataFrame(
            {
                "series_id": all_series.to_numpy(),
                "origin_day": int(origin_day),
                "horizon_day": int(h),
                "target_day": int(origin_day + h),
                "y_pred": ref_vals.to_numpy(dtype=float),
            }
        )
        frames.append(part)
    return pd.concat(frames, ignore_index=True).sort_values(
        ["series_id", "horizon_day"], kind="mergesort"
    ).reset_index(drop=True)


def _build_simple_lr_training_table(
    hist: pd.DataFrame,
    cutoff_day: int,
    horizons: Sequence[int] = HORIZONS,
) -> pd.DataFrame:
    """Bangun baris (series_id, origin_day, horizon_day) dengan target_day <= cutoff_day."""
    work = hist.loc[hist["day"] <= cutoff_day].sort_values(["series_id", "day"], kind="mergesort").copy()
    work["roll_mean_7"] = (
        work.groupby("series_id", sort=False)["sale_amount"]
        .transform(lambda s: s.rolling(7, min_periods=1).mean())
    )
    target_lookup = work[["series_id", "day", "sale_amount"]].rename(
        columns={"day": "target_day", "sale_amount": "y_target"}
    )
    rows = []
    for h in horizons:
        part = work[["series_id", "day", "roll_mean_7"]].rename(columns={"day": "origin_day"}).copy()
        part["horizon_day"] = int(h)
        part["target_day"] = part["origin_day"] + int(h)
        part = filter_fit_rows(part, cutoff_day=cutoff_day)
        rows.append(part)
    train_grid = pd.concat(rows, ignore_index=True)
    assert_target_within_cutoff(train_grid, cutoff=cutoff_day)
    merged = train_grid.merge(target_lookup, on=["series_id", "target_day"], how="inner")
    return merged.dropna(subset=["roll_mean_7", "y_target"]).reset_index(drop=True)


@dataclass
class SimpleLRModel:
    """Model regresi linier sederhana dengan satu fitur rata-rata 7 hari terakhir."""

    slope: float
    intercept: float

    def predict(self, roll_mean_7: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, self.intercept + self.slope * np.asarray(roll_mean_7, dtype=float))


def fit_simple_lr_for_cutoff(
    raw: pd.DataFrame,
    cutoff_day: int,
    horizons: Sequence[int] = HORIZONS,
) -> SimpleLRModel:
    """Fit Simple Linear Regression (1 fitur: roll_mean_7) hanya pada target_day <= cutoff_day."""
    hist = _history_slice(raw, cutoff_day)
    train_tbl = _build_simple_lr_training_table(hist, cutoff_day=cutoff_day, horizons=horizons)
    if train_tbl.empty:
        return SimpleLRModel(slope=1.0, intercept=0.0)
    lr = LinearRegression()
    lr.fit(train_tbl[["roll_mean_7"]].to_numpy(dtype=float), train_tbl["y_target"].to_numpy(dtype=float))
    return SimpleLRModel(slope=float(lr.coef_[0]), intercept=float(lr.intercept_))


def predict_simple_lr_for_origin(
    raw: pd.DataFrame,
    origin_day: int,
    model: SimpleLRModel | None = None,
    horizons: Sequence[int] = HORIZONS,
) -> pd.DataFrame:
    """Prediksi Simple LR untuk origin_day; jika model=None, fit hanya dari <= origin_day."""
    hist = _history_slice(raw, origin_day)
    fitted = model if model is not None else fit_simple_lr_for_cutoff(hist, cutoff_day=origin_day, horizons=horizons)
    base = _rolling_mean_7_at_origin(hist, origin_day)
    preds = fitted.predict(base["roll_mean_7"].to_numpy(dtype=float))
    frames = []
    for h in horizons:
        part = pd.DataFrame(
            {
                "series_id": base["series_id"].to_numpy(),
                "origin_day": int(origin_day),
                "horizon_day": int(h),
                "target_day": int(origin_day + h),
                "y_pred": preds,
            }
        )
        frames.append(part)
    return pd.concat(frames, ignore_index=True).sort_values(
        ["series_id", "horizon_day"], kind="mergesort"
    ).reset_index(drop=True)


def _encode_ssa_matrix(df: pd.DataFrame, cols: Sequence[str]) -> np.ndarray:
    """Ubah kolom skenario menjadi matriks fitur numerik (day_of_week -> sin/cos)."""
    features = []
    for col in cols:
        if col not in df.columns:
            continue
        vals = df[col].to_numpy(dtype=float)
        if col == "day_of_week":
            angle = 2.0 * np.pi * vals / 7.0
            features.append(np.sin(angle))
            features.append(np.cos(angle))
        else:
            features.append(vals)
    if not features:
        return np.zeros((len(df), 1), dtype=float)
    return np.column_stack(features)


def predict_ssa_for_origin(
    raw: pd.DataFrame,
    origin_day: int,
    horizons: Sequence[int] = HORIZONS,
    use_future_weather: bool = False,
    bandwidth: float = 1.0,
) -> pd.DataFrame:
    """Baseline 4: Similar Scenario Average (SSA).

    Jika `use_future_weather=False` (utama, bebas bocor), hanya menggunakan fitur
    yang diketahui di origin T (`day_of_week`, `holiday_flag`, `activity_flag`, `discount`).
    Jika `use_future_weather=True` (wajib berlabel *perfect foresight*), menyertakan
    cuaca aktual hari target (`precpt`, `avg_temperature`, `avg_humidity`, `avg_wind_level`).
    """
    scenario_cols = SSA_PERFECT_FORESIGHT_COLS if use_future_weather else SSA_CLEAN_SCENARIO_COLS
    avail_cols = [c for c in scenario_cols if c in raw.columns]

    hist = (
        raw.loc[raw["day"] <= origin_day]
        .sort_values(["series_id", "day"], kind="mergesort")
        .reset_index(drop=True)
    )
    target_days = [origin_day + int(h) for h in horizons]
    fut = (
        raw.loc[raw["day"].isin(target_days)]
        .sort_values(["series_id", "day"], kind="mergesort")
        .reset_index(drop=True)
    )
    if fut.empty or hist.empty:
        return pd.DataFrame(columns=["series_id", "origin_day", "horizon_day", "target_day", "y_pred"])

    # Standardisasi fitur skenario HANYA dari histori <= origin_day
    X_hist_all = _encode_ssa_matrix(hist, avail_cols)
    mean = np.nan_to_num(np.nanmean(X_hist_all, axis=0), nan=0.0)
    std = np.nan_to_num(np.nanstd(X_hist_all, axis=0), nan=1.0)
    std = np.where(std < 1e-8, 1.0, std)

    X_hist_scaled = np.nan_to_num((X_hist_all - mean) / std, nan=0.0)
    X_fut_all = _encode_ssa_matrix(fut, avail_cols)
    X_fut_scaled = np.nan_to_num((X_fut_all - mean) / std, nan=0.0)

    n_series = int(hist["series_id"].nunique())
    n_hist_days = int(hist["day"].nunique())
    n_horizons = len(horizons)
    n_feats = X_hist_scaled.shape[1]

    is_rectangular = (
        len(hist) == n_series * n_hist_days
        and len(fut) == n_series * n_horizons
        and np.array_equal(hist["series_id"].unique(), fut["series_id"].unique())
    )

    if is_rectangular:
        series_ids = hist["series_id"].unique()
        X_h = X_hist_scaled.reshape(n_series, n_hist_days, n_feats)
        y_h = hist["sale_amount"].to_numpy(dtype=float).reshape(n_series, n_hist_days)
        X_f = X_fut_scaled.reshape(n_series, n_horizons, n_feats)
        fut_days = fut["day"].to_numpy(dtype=int).reshape(n_series, n_horizons)

        # Proses dalam batch untuk hemat memori pada 5000+ deret
        preds = np.empty((n_series, n_horizons), dtype=float)
        denom = 2.0 * (bandwidth ** 2) * max(1, n_feats)
        batch_size = 1000
        for start in range(0, n_series, batch_size):
            end = min(start + batch_size, n_series)
            diff = X_f[start:end, :, None, :] - X_h[start:end, None, :, :]
            dist2 = np.sum(diff * diff, axis=-1)
            weights = np.exp(-dist2 / denom)
            w_sum = np.maximum(np.sum(weights, axis=-1), 1e-12)
            preds[start:end] = np.sum(weights * y_h[start:end, None, :], axis=-1) / w_sum

        out = pd.DataFrame(
            {
                "series_id": np.repeat(series_ids, n_horizons),
                "origin_day": int(origin_day),
                "horizon_day": (fut_days - int(origin_day)).ravel(),
                "target_day": fut_days.ravel(),
                "y_pred": preds.ravel(),
            }
        )
        return out.sort_values(["series_id", "horizon_day"], kind="mergesort").reset_index(drop=True)

    # Fallback jika panel tidak simetris (mis. data uji sintetis kecil)
    hist_idx = {sid: grp.index.to_numpy() for sid, grp in hist.groupby("series_id", sort=False)}
    y_hist_vec = hist["sale_amount"].to_numpy(dtype=float)
    denom = 2.0 * (bandwidth ** 2) * max(1, n_feats)

    rows = []
    for row_i, row in enumerate(fut.itertuples(index=False)):
        sid = row.series_id
        idx = hist_idx.get(sid)
        if idx is None or len(idx) == 0:
            pred = 0.0
        else:
            diff = X_fut_scaled[row_i : row_i + 1] - X_hist_scaled[idx]
            dist2 = np.sum(diff * diff, axis=1)
            w = np.exp(-dist2 / denom)
            pred = float(np.sum(w * y_hist_vec[idx]) / max(np.sum(w), 1e-12))
        rows.append(
            {
                "series_id": sid,
                "origin_day": int(origin_day),
                "horizon_day": int(row.day - origin_day),
                "target_day": int(row.day),
                "y_pred": pred,
            }
        )
    return pd.DataFrame(rows).sort_values(["series_id", "horizon_day"], kind="mergesort").reset_index(drop=True)


def compute_forecast_metrics(
    merged_clean: pd.DataFrame,
    y_col: str = "sale_amount",
    pred_col: str = "y_pred",
    day_col: str = "target_day",
) -> Dict[str, float]:
    """Hitung seluruh metrik standar Blueprint Bagian 7 pada hari bersih."""
    y_t = merged_clean[y_col].to_numpy(dtype=float)
    y_p = merged_clean[pred_col].to_numpy(dtype=float)
    return {
        "n_eval_clean_rows": int(len(merged_clean)),
        "mse": mse(y_t, y_p),
        "rmse": rmse(y_t, y_p),
        "mae": mae(y_t, y_p),
        "wape_pooled": wape_pooled(y_t, y_p),
        "wape_daily_mean": wape_daily_mean(merged_clean, y_col=y_col, pred_col=pred_col, day_col=day_col),
        "wpe": wpe(y_t, y_p),
        "mape_y_gt_0": mape_positive_only(y_t, y_p),
        "r2": r2_score_safe(y_t, y_p),
    }


def evaluate_baselines_on_folds(
    df: pd.DataFrame,
    folds: Sequence[Tuple[int, int, int]] = TUNING_FOLDS,
    horizons: Sequence[int] = HORIZONS,
    include_ssa_perfect_foresight: bool = True,
) -> pd.DataFrame:
    """Evaluasi MA-7, Seasonal Naive, Simple LR, dan SSA pada Fold 1-3 (hari <= 69)."""
    max_fold_day = max(end for _, _, end in folds)
    assert max_fold_day <= EDA_MAX_DAY, (
        f"Evaluasi baseline awal hanya boleh pada <= hari {EDA_MAX_DAY}, ditemukan {max_fold_day}."
    )
    work = df.loc[df["day"] <= max_fold_day].copy()
    assert_no_eval_leak(work, day_col="day")
    if "is_clean_day" not in work.columns:
        work["is_clean_day"] = work["stock_hour6_22_cnt"] == 0

    clean_truth = work.loc[work["is_clean_day"], ["series_id", "day", "sale_amount"]].rename(
        columns={"day": "target_day"}
    )

    model_preds: Dict[str, List[pd.DataFrame]] = {
        "ma7": [],
        "seasonal_naive": [],
        "simple_lr_ma7": [],
        "ssa_clean": [],
    }
    if include_ssa_perfect_foresight:
        model_preds["ssa_perfect_foresight"] = []

    for fold_idx, (cutoff_day, eval_start, eval_end) in enumerate(folds, start=1):
        origins = get_rolling_origins(eval_start, eval_end, max_horizon=max(horizons))
        slr_model = fit_simple_lr_for_cutoff(work, cutoff_day=cutoff_day, horizons=horizons)

        for origin in origins:
            fold_tag = fold_idx
            for name, pred_df in (
                ("ma7", predict_ma7_for_origin(work, origin, horizons=horizons)),
                ("seasonal_naive", predict_seasonal_naive_for_origin(work, origin, horizons=horizons)),
                ("simple_lr_ma7", predict_simple_lr_for_origin(work, origin, model=slr_model, horizons=horizons)),
                ("ssa_clean", predict_ssa_for_origin(work, origin, horizons=horizons, use_future_weather=False)),
            ):
                pred_df["fold"] = fold_tag
                model_preds[name].append(pred_df)

            if include_ssa_perfect_foresight:
                pf_df = predict_ssa_for_origin(work, origin, horizons=horizons, use_future_weather=True)
                pf_df["fold"] = fold_tag
                model_preds["ssa_perfect_foresight"].append(pf_df)

    summary_rows = []
    for model_name, parts in model_preds.items():
        all_preds = pd.concat(parts, ignore_index=True)
        merged = all_preds.merge(clean_truth, on=["series_id", "target_day"], how="inner")

        pooled_metrics = compute_forecast_metrics(merged)
        pooled_metrics["model"] = model_name
        pooled_metrics["scope"] = "overall_folds_1_to_3"
        summary_rows.append(pooled_metrics)

        for fold_id, grp in merged.groupby("fold", sort=True):
            f_metrics = compute_forecast_metrics(grp)
            f_metrics["model"] = model_name
            f_metrics["scope"] = f"fold_{int(fold_id)}"
            summary_rows.append(f_metrics)

    cols_order = [
        "model",
        "scope",
        "n_eval_clean_rows",
        "rmse",
        "mae",
        "mse",
        "wape_pooled",
        "wape_daily_mean",
        "wpe",
        "mape_y_gt_0",
        "r2",
    ]
    return pd.DataFrame(summary_rows)[cols_order]


def plot_eda_scatter_lags(
    eda_df: pd.DataFrame,
    lag_cols: Sequence[str] = ("lag_1", "lag_7", "roll_mean_7", "roll_mean_14"),
    sample_n: int = 12000,
    seed: int = SEED,
    save_path: Optional[Path] = None,
    show: bool = False,
) -> plt.Figure:
    """Plot scatter lag/rolling vs target (<= hari 69) beserta nilai korelasi Pearson r."""
    valid_cols = [c for c in lag_cols if c in eda_df.columns]
    sub = eda_df[["sale_amount", *valid_cols]].dropna()
    if len(sub) > sample_n:
        sub = sub.sample(n=sample_n, random_state=seed)

    n_cols = len(valid_cols)
    fig, axes = plt.subplots(1, n_cols, figsize=(4.5 * n_cols, 4.0), sharey=True)
    if n_cols == 1:
        axes = [axes]

    for ax, col in zip(axes, valid_cols):
        r_val = float(sub[col].corr(sub["sale_amount"]))
        ax.scatter(sub[col], sub["sale_amount"], alpha=0.18, s=8, color="#1f77b4", edgecolors="none")
        slope, intercept = np.polyfit(sub[col].to_numpy(), sub["sale_amount"].to_numpy(), 1)
        x_line = np.linspace(sub[col].min(), sub[col].max(), 100)
        ax.plot(x_line, intercept + slope * x_line, color="#d62728", linewidth=1.5)
        ax.set_title(f"{col} vs sale_amount\nr = {r_val:.3f}")
        ax.set_xlabel(col)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("sale_amount")
    fig.suptitle("EDA (Hari <= 69): Scatter Lag & Rolling vs Target", y=1.03)
    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if not show:
        plt.close(fig)
    return fig


def plot_eda_correlation_heatmap(
    eda_df: pd.DataFrame,
    cols: Sequence[str] = (
        "sale_amount",
        "lag_1",
        "lag_2",
        "lag_3",
        "lag_7",
        "lag_14",
        "roll_mean_7",
        "roll_mean_14",
        "discount",
        "holiday_flag",
        "activity_flag",
        "precpt",
        "avg_temperature",
        "avg_humidity",
        "avg_wind_level",
    ),
    save_path: Optional[Path] = None,
    show: bool = False,
) -> plt.Figure:
    """Plot heatmap korelasi fitur historis, eksogen, dan multikolinearitas antar lag."""
    avail = [c for c in cols if c in eda_df.columns]
    corr = eda_df[avail].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        annot_kws={"size": 7},
        ax=ax,
    )
    ax.set_title("EDA (Hari <= 69): Heatmap Korelasi Fitur & Multikolinearitas Lag")
    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if not show:
        plt.close(fig)
    return fig


def plot_residual_diagnostics(
    diag: Dict[str, object],
    sample_n: int = 12000,
    seed: int = SEED,
    save_path: Optional[Path] = None,
    show: bool = False,
) -> plt.Figure:
    """Plot residual vs fitted, histogram residual, dan Q-Q plot (<= hari 69)."""
    y_hat = np.asarray(diag["y_hat"], dtype=float)
    resid = np.asarray(diag["residuals"], dtype=float)
    if len(resid) > sample_n:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(resid), size=sample_n, replace=False)
        y_hat_plot = y_hat[idx]
        resid_plot = resid[idx]
    else:
        y_hat_plot = y_hat
        resid_plot = resid

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    axes[0].scatter(y_hat_plot, resid_plot, alpha=0.18, s=8, color="#2ca02c", edgecolors="none")
    axes[0].axhline(0.0, color="#d62728", linestyle="--", linewidth=1.2)
    axes[0].set_title("Residuals vs Fitted")
    axes[0].set_xlabel("Fitted (roll_mean_7 LR)")
    axes[0].set_ylabel("Residual (y - y_hat)")
    axes[0].grid(alpha=0.25)

    axes[1].hist(resid_plot, bins=50, color="#1f77b4", alpha=0.8, density=True)
    axes[1].axvline(0.0, color="#d62728", linestyle="--", linewidth=1.2)
    axes[1].set_title(
        f"Distribusi Residual\nskew={diag['resid_skewness']:.2f}, kurt={diag['resid_excess_kurtosis']:.2f}"
    )
    axes[1].set_xlabel("Residual")
    axes[1].grid(alpha=0.25)

    stats.probplot(resid_plot, dist="norm", plot=axes[2])
    axes[2].set_title("Q-Q Plot vs Normal\n(Non-normal: ekor berat & nol tinggi)")
    axes[2].grid(alpha=0.25)

    fig.suptitle("Diagnostik Residual Regresi Linier Sederhana (Hari <= 69)", y=1.03)
    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if not show:
        plt.close(fig)
    return fig


def plot_baseline_comparison(
    summary_df: pd.DataFrame,
    save_path: Optional[Path] = None,
    show: bool = False,
) -> plt.Figure:
    """Plot perbandingan RMSE dan WAPE baseline Fold 1-3 pada hari bersih."""
    overall = summary_df.loc[summary_df["scope"] == "overall_folds_1_to_3"].sort_values("rmse")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))

    axes[0].barh(overall["model"], overall["rmse"], color="#1f77b4")
    axes[0].set_title("RMSE Keseluruhan Fold 1-3 (Hari Bersih)")
    axes[0].set_xlabel("RMSE (lebih kecil lebih baik)")
    axes[0].invert_yaxis()
    axes[0].grid(axis="x", alpha=0.25)

    x = np.arange(len(overall))
    width = 0.36
    w_pooled = overall["wape_pooled"] * 100.0
    w_daily = overall["wape_daily_mean"] * 100.0
    axes[1].bar(x - width / 2, w_pooled, width, label="WAPE pooled (%)")
    axes[1].bar(x + width / 2, w_daily, width, label="WAPE daily mean (%)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(overall["model"], rotation=20, ha="right")
    axes[1].set_ylabel("WAPE (%)")
    axes[1].set_ylim(0.0, float(max(w_pooled.max(), w_daily.max())) * 1.22)
    axes[1].set_title("WAPE Pooled vs Daily Mean (Fold 1-3)")
    axes[1].legend(loc="upper right", frameon=True)
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if not show:
        plt.close(fig)
    return fig


def plot_eda_hourly_stockout_profile(
    eda_df: pd.DataFrame,
    save_path: Optional[Path] = None,
    show: bool = False,
) -> plt.Figure:
    """Plot profil penjualan & stockout per jam (0..23) dan perbandingan hari bersih."""
    if "hours_sale" not in eda_df.columns or "hours_stock_status" not in eda_df.columns:
        raise ValueError("Kolom hours_sale dan hours_stock_status dibutuhkan untuk profil per jam.")

    hs = np.stack(eda_df["hours_sale"].to_numpy())
    hss = np.stack(eda_df["hours_stock_status"].to_numpy())
    hours = np.arange(24)

    mean_sale_hr = hs.mean(axis=0)
    stockout_rate_hr = hss.mean(axis=0) * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
    axes[0].axvspan(5.5, 21.5, color="#ffeeba", alpha=0.5, label="Jendela rekonstruksi (06-21)")
    ax0_r = axes[0].twinx()
    l1 = axes[0].plot(hours, mean_sale_hr, marker="o", markersize=4, color="#1f77b4", label="Rata-rata penjualan")
    l2 = ax0_r.plot(
        hours,
        stockout_rate_hr,
        marker="s",
        markersize=4,
        linestyle="--",
        color="#d62728",
        label="Stockout rate (%)",
    )
    axes[0].set_title("Profil Penjualan & Stockout per Jam (Hari <= 69)")
    axes[0].set_xlabel("Jam (0..23)")
    axes[0].set_ylabel("Rata-rata Penjualan", color="#1f77b4")
    ax0_r.set_ylabel("Stockout Rate (%)", color="#d62728")
    axes[0].set_xticks(range(0, 24, 2))
    axes[0].grid(alpha=0.25)
    lines = l1 + l2
    labels = [ln.get_label() for ln in lines]
    axes[0].legend(lines, labels, loc="upper left", fontsize=8)

    clean_flag = eda_df["stock_hour6_22_cnt"] == 0
    grp_means = [
        float(eda_df.loc[clean_flag, "sale_amount"].mean()),
        float(eda_df.loc[~clean_flag, "sale_amount"].mean()),
    ]
    axes[1].bar(["Hari Bersih\n(stock_cnt == 0)", "Hari Stockout\n(stock_cnt > 0)"], grp_means, color=["#2ca02c", "#ff7f0e"])
    for idx, val in enumerate(grp_means):
        axes[1].text(idx, val + 0.02, f"{val:.3f}", ha="center", va="bottom", fontsize=9)
    axes[1].set_ylim(0.0, max(grp_means) * 1.18)
    axes[1].set_title("Bias Seleksi: Mean Penjualan Hari Bersih vs Stockout")
    axes[1].set_ylabel("Mean sale_amount Harian")
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if not show:
        plt.close(fig)
    return fig


def run_eda_and_baseline_pipeline(
    df: pd.DataFrame,
    output_dir: Path = ARTIFACTS_DIR,
    show_plots: bool = False,
) -> Dict[str, object]:
    """Jalankan seluruh EDA (<= hari 69) dan baseline Fold 1-3 lalu simpan artefak."""
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    eda_df = build_eda_lag_frame(df, max_day=EDA_MAX_DAY)
    corr_features = [
        "lag_1",
        "lag_2",
        "lag_3",
        "lag_7",
        "lag_14",
        "roll_mean_7",
        "roll_mean_14",
        "roll_std_7",
        "stock_cnt_lag1",
        "discount",
        "holiday_flag",
        "activity_flag",
        "precpt",
        "avg_temperature",
        "avg_humidity",
        "avg_wind_level",
    ]
    corr_tbl = compute_lag_correlations(eda_df, corr_features)
    corr_tbl.to_csv(output_dir / "eda_correlations_le69.csv", index=False)

    lag_only = ["lag_1", "lag_2", "lag_3", "lag_7", "lag_14", "roll_mean_7", "roll_mean_14"]
    vif_tbl, cond_num = compute_vif_table(eda_df, lag_only)
    vif_tbl.to_csv(output_dir / "eda_vif_le69.csv", index=False)

    diag = fit_residual_diagnostics(eda_df, feature_cols=("roll_mean_7",))
    baseline_summary = evaluate_baselines_on_folds(eda_df, folds=TUNING_FOLDS)
    baseline_summary.to_csv(output_dir / "baseline_fold1_3_metrics.csv", index=False)

    plot_eda_scatter_lags(eda_df, save_path=figures_dir / "eda_scatter_lags_vs_target.png", show=show_plots)
    plot_eda_correlation_heatmap(eda_df, save_path=figures_dir / "eda_correlation_heatmap.png", show=show_plots)
    plot_residual_diagnostics(diag, save_path=figures_dir / "eda_residual_diagnostics.png", show=show_plots)
    plot_baseline_comparison(baseline_summary, save_path=figures_dir / "baseline_fold1_3_comparison.png", show=show_plots)
    if "hours_sale" in eda_df.columns and "hours_stock_status" in eda_df.columns:
        plot_eda_hourly_stockout_profile(
            eda_df, save_path=figures_dir / "eda_hourly_stockout_profile.png", show=show_plots
        )

    return {
        "n_eda_rows": int(len(eda_df)),
        "eda_max_day": int(eda_df["day"].max()),
        "condition_number_lags": cond_num,
        "correlations": corr_tbl,
        "vif": vif_tbl,
        "residual_summary": {k: v for k, v in diag.items() if k not in {"y_hat", "residuals"}},
        "baseline_summary": baseline_summary,
    }
