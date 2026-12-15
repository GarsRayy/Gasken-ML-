"""Owner: Bimas — Tahap 1: Synthetic censoring, Masked regression & RQ1 (Blueprint v4.3 Bagian 2)."""

from __future__ import annotations

import gc
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.config import ARTIFACTS_DIR, RECONSTRUCTION_HOURS, SAMPLE_SELECTION_MAX_DAY, SEED, STAGE1_MAX_WPE_ABS
from src.data_loader import (
    SAMPLE_SERIES_IDS_PATH,
    compute_stock_availability,
    extract_hourly_matrix,
    load_train_dataset,
    select_stratified_series_ids,
)
from src.metrics import mae, rmse, wpe
from src.splits import assert_no_eval_leak

STAGE1_VALIDATION_SPLIT_DAY = 55
STAGE1_MAX_DAY = 69

STAGE1_CAT_COLS: Tuple[str, ...] = (
    "hour",
    "day_of_week",
    "management_group_id",
    "first_category_id",
    "second_category_id",
)

STAGE1_NUM_COLS: Tuple[str, ...] = (
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "holiday_flag",
    "activity_flag",
    "discount_clean",
    "discount_gt1_flag",
    "precpt",
    "avg_temperature",
    "avg_humidity",
    "avg_wind_level",
    "third_category_id",
    "loo_cat_stockout_rate",
    "lag_1_daily_sale",
    "lag_7_daily_sale",
    "roll_mean_7_daily",
    "lag_1_stock_cnt",
    "lag_1_same_hour_sale",
    "lag_7_same_hour_sale",
    "roll_mean_7_same_hour_sale",
    "sku_hist_avail_hour_mean",
)


@dataclass
class Stage1Result:
    """Ringkasan hasil evaluasi kandidat pemulih pada synthetic censoring."""

    model_name: str
    rmse: float
    wpe: float
    mae: float = float("nan")
    cap_percentile: float = 99.0
    pseudo_rounds: int = 0
    n_masked_hours: int = 0
    train_seconds: float = 0.0

    @property
    def passes_wpe_guard(self) -> bool:
        return abs(self.wpe) <= STAGE1_MAX_WPE_ABS


def reconstruct_hourly_demand(
    y_observed: np.ndarray,
    s_available: np.ndarray,
    d_hat: np.ndarray,
    cap: np.ndarray,
) -> np.ndarray:
    """Rekonstruksi jam tersedia (d = y) dan jam habis (d = max(y, min(d_hat, cap)))."""
    y = np.asarray(y_observed, dtype=float)
    s = np.asarray(s_available, dtype=int)
    pred = np.asarray(d_hat, dtype=float)
    upper = np.asarray(cap, dtype=float)

    censored_fill = np.maximum(y, np.minimum(pred, upper))
    return np.where(s == 1, y, censored_fill)


def _compute_loo_stockout_matrix(
    target_df: pd.DataFrame,
    context_df: Optional[pd.DataFrame] = None,
) -> np.ndarray:
    """Hitung rasio stockout kategori leave-one-out per toko dan jam (06-21)."""
    ctx = target_df if context_df is None else context_df
    start, end = RECONSTRUCTION_HOURS[0], RECONSTRUCTION_HOURS[-1] + 1
    n_hours = end - start

    hss_target = extract_hourly_matrix(target_df, "hours_stock_status")[:, start:end].astype(np.float32)
    hss_ctx = extract_hourly_matrix(ctx, "hours_stock_status")[:, start:end].astype(np.float32)

    hour_cols = [f"_oos_h{i}" for i in range(n_hours)]
    ctx_keys = ctx[["store_id", "first_category_id", "day"]].copy()
    for i, col in enumerate(hour_cols):
        ctx_keys[col] = hss_ctx[:, i]

    # Agregasi toko-kategori-hari dan kategori-hari global dari konteks <= cutoff
    sc_agg = ctx_keys.groupby(["store_id", "first_category_id", "day"], sort=False)[hour_cols].agg(["sum", "count"])
    sc_sum = sc_agg.xs("sum", axis=1, level=1).reset_index()
    sc_cnt = sc_agg.xs("count", axis=1, level=1)[[hour_cols[0]]].rename(columns={hour_cols[0]: "_sc_cnt"}).reset_index()
    sc_merged = sc_sum.merge(sc_cnt, on=["store_id", "first_category_id", "day"], how="left")

    gc_agg = ctx_keys.groupby(["first_category_id", "day"], sort=False)[hour_cols].agg(["sum", "count"])
    gc_sum = gc_agg.xs("sum", axis=1, level=1).reset_index()
    gc_cnt = gc_agg.xs("count", axis=1, level=1)[[hour_cols[0]]].rename(columns={hour_cols[0]: "_gc_cnt"}).reset_index()
    gc_merged = gc_sum.merge(gc_cnt, on=["first_category_id", "day"], how="left")

    tgt_sc = target_df[["store_id", "first_category_id", "day"]].merge(
        sc_merged, on=["store_id", "first_category_id", "day"], how="left"
    )
    tgt_gc = target_df[["first_category_id", "day"]].merge(
        gc_merged, on=["first_category_id", "day"], how="left"
    )

    sc_sum_mat = tgt_sc[hour_cols].to_numpy(dtype=np.float32)
    sc_cnt_vec = tgt_sc["_sc_cnt"].fillna(0).to_numpy(dtype=np.float32)[:, None]

    gc_sum_mat = tgt_gc[hour_cols].to_numpy(dtype=np.float32)
    gc_cnt_vec = tgt_gc["_gc_cnt"].fillna(0).to_numpy(dtype=np.float32)[:, None]

    # Leave-one-out: kurangi status SKU itu sendiri dari total toko-kategori (atau kategori global)
    loo_sc = np.where(
        sc_cnt_vec > 1.0,
        np.clip((sc_sum_mat - hss_target) / np.maximum(sc_cnt_vec - 1.0, 1.0), 0.0, 1.0),
        np.nan,
    )
    loo_gc = np.where(
        gc_cnt_vec > 1.0,
        np.clip((gc_sum_mat - hss_target) / np.maximum(gc_cnt_vec - 1.0, 1.0), 0.0, 1.0),
        0.0,
    )
    return np.where(np.isnan(loo_sc), loo_gc, loo_sc).astype(np.float32)


def build_synthetic_censoring_mask(
    clean_df: pd.DataFrame,
    seed: int = SEED,
    val_days: Optional[Tuple[int, int]] = None,
    pattern_max_day: Optional[int] = None,
) -> pd.DataFrame:
    """Buat mask stockout buatan bersyarat kategori/hari/diskon pada <= hari 69.

    Mengembalikan copy `clean_df` (dan kolom mask) di mana nilai yang di-mask telah
    dihapus dari `hours_sale`, `sale_amount`, `hours_stock_status`, `stock_hour6_22_cnt`,
    dan `is_clean_day`, serta menyediakan ground truth jam yang di-mask secara terpisah.
    """
    assert_no_eval_leak(clean_df, day_col="day")
    max_d = int(clean_df["day"].max()) if not clean_df.empty else 0
    assert max_d <= STAGE1_MAX_DAY, f"Synthetic censoring Stage 1 dibatasi <= hari {STAGE1_MAX_DAY}, ditemukan {max_d}."

    work = clean_df.sort_values(["series_id", "day"], kind="mergesort").reset_index(drop=True).copy()
    start, end = RECONSTRUCTION_HOURS[0], RECONSTRUCTION_HOURS[-1] + 1
    n_hours = end - start

    hs_full = extract_hourly_matrix(work, "hours_sale").astype(np.float64)
    hss_full = extract_hourly_matrix(work, "hours_stock_status").astype(np.int8)
    work_hss_window = hss_full[:, start:end].copy()

    # Simpan ground truth asli sebelum masking (HANYA untuk skor evaluasi synthetic censoring)
    gt_window = hs_full[:, start:end].copy()

    # Ambil pola empiris stockout (jam mulai & durasi) dari data <= pattern_max_day
    pat_df = work if pattern_max_day is None else work.loc[work["day"] <= pattern_max_day]
    pat_hss = extract_hourly_matrix(pat_df, "hours_stock_status")[:, start:end].astype(np.int8)
    pat_oos = pat_df["stock_hour6_22_cnt"].to_numpy() > 0

    if not np.any(pat_oos):
        raise ValueError("Tidak ditemukan baris stockout untuk mengambil distribusi mask empiris.")

    pat_cat = pat_df["first_category_id"].to_numpy()
    pat_dow = pat_df["day_of_week"].to_numpy()
    pat_disc = (pat_df["discount"].to_numpy() < 0.999).astype(np.int8)

    # Indeks pool pola bersyarat (cat, dow, disc) -> (cat, dow) -> (cat,) -> global
    oos_indices = np.flatnonzero(pat_oos)
    pool_3: Dict[Tuple[int, int, int], np.ndarray] = {}
    pool_2: Dict[Tuple[int, int], np.ndarray] = {}
    pool_1: Dict[int, np.ndarray] = {}
    for idx in oos_indices:
        c, d, dc = int(pat_cat[idx]), int(pat_dow[idx]), int(pat_disc[idx])
        pool_3.setdefault((c, d, dc), []).append(idx)
        pool_2.setdefault((c, d), []).append(idx)
        pool_1.setdefault(c, []).append(idx)
    pool_3 = {k: np.asarray(v, dtype=np.int64) for k, v in pool_3.items()}
    pool_2 = {k: np.asarray(v, dtype=np.int64) for k, v in pool_2.items()}
    pool_1 = {k: np.asarray(v, dtype=np.int64) for k, v in pool_1.items()}

    # Probabilitas hari mengalami stockout bersyarat kategori & diskon
    p_df = pd.DataFrame({"cat": pat_cat, "disc": pat_disc, "oos": pat_oos.astype(float)})
    rate_cd = p_df.groupby(["cat", "disc"])["oos"].mean().to_dict()
    rate_c = p_df.groupby("cat")["oos"].mean().to_dict()
    rate_global = float(np.mean(pat_oos))

    # Tentukan baris hari bersih target yang boleh diberi synthetic censoring
    is_clean = work["stock_hour6_22_cnt"].to_numpy() == 0
    if val_days is not None:
        in_val = (work["day"].to_numpy() >= val_days[0]) & (work["day"].to_numpy() <= val_days[1])
        candidate_idx = np.flatnonzero(is_clean & in_val)
    else:
        candidate_idx = np.flatnonzero(is_clean)

    rng = np.random.default_rng(seed)
    syn_mask = np.zeros((len(work), n_hours), dtype=np.int8)

    w_cat = work["first_category_id"].to_numpy()
    w_dow = work["day_of_week"].to_numpy()
    w_disc = (work["discount"].to_numpy() < 0.999).astype(np.int8)

    for row_i in candidate_idx:
        c, d, dc = int(w_cat[row_i]), int(w_dow[row_i]), int(w_disc[row_i])
        prob = rate_cd.get((c, dc), rate_c.get(c, rate_global))
        if rng.random() >= prob:
            continue
        pool = pool_3.get((c, d, dc))
        if pool is None or len(pool) < 5:
            pool = pool_2.get((c, d))
        if pool is None or len(pool) < 5:
            pool = pool_1.get(c)
        if pool is None or len(pool) == 0:
            pool = oos_indices
        chosen = int(rng.choice(pool))
        syn_mask[row_i] = pat_hss[chosen]

    # Hapus nilai yang di-mask dari seluruh data observasi (y, hours_sale, stock, daily sum)
    hs_censored = hs_full.copy()
    hss_censored = hss_full.copy()
    mask_bool = syn_mask == 1
    hs_win_view = hs_censored[:, start:end]
    hss_win_view = hss_censored[:, start:end]
    hs_win_view[mask_bool] = 0.0
    hss_win_view[mask_bool] = 1

    work["hours_sale"] = list(hs_censored)
    work["hours_stock_status"] = list(hss_censored)
    work["stock_hour6_22_cnt"] = hss_censored[:, start:end].sum(axis=1).astype(np.int32)
    work["sale_amount"] = hs_censored.sum(axis=1).astype(np.float64)
    work["is_clean_day"] = work["stock_hour6_22_cnt"] == 0
    work["synthetic_mask_06_21"] = list(syn_mask)
    work["ground_truth_06_21"] = list(gt_window)
    work["has_synthetic_mask"] = syn_mask.sum(axis=1) > 0
    return work


def _grouped_shift_2d(values_2d: np.ndarray, series_ids: np.ndarray, shift: int) -> np.ndarray:
    """Shift per series_id pada matriks 2D terurut secara vektorisasi murni."""
    out = np.full(values_2d.shape, np.nan, dtype=np.float32)
    if shift <= 0 or shift >= len(values_2d):
        return out
    same = series_ids[shift:] == series_ids[:-shift]
    out[shift:] = np.where(same[:, None], values_2d[:-shift], np.nan)
    return out


def _grouped_rolling_mean_after_shift1(
    values_2d: np.ndarray,
    series_ids: np.ndarray,
    window: int = 7,
) -> np.ndarray:
    """Rata-rata rolling setelah shift(1) per series_id tanpa Python lambda."""
    n_rows, n_cols = values_2d.shape
    acc_sum = np.zeros((n_rows, n_cols), dtype=np.float64)
    acc_cnt = np.zeros((n_rows, n_cols), dtype=np.float64)
    for k in range(1, window + 1):
        if k >= n_rows:
            break
        same = series_ids[k:] == series_ids[:-k]
        valid = same[:, None] & ~np.isnan(values_2d[:-k])
        acc_sum[k:] += np.where(valid, values_2d[:-k], 0.0)
        acc_cnt[k:] += valid
    return np.where(acc_cnt > 0.0, acc_sum / np.maximum(acc_cnt, 1.0), np.nan).astype(np.float32)


def _compute_stage1_daily_and_hourly_lags(
    df: pd.DataFrame,
    daily_sale_override: Optional[np.ndarray] = None,
    hourly_sale_override: Optional[np.ndarray] = None,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """Hitung fitur lag/rolling harian & per-jam (strictly <= day - 1, tanpa kebocoran hari sama)."""
    start, end = RECONSTRUCTION_HOURS[0], RECONSTRUCTION_HOURS[-1] + 1
    n_hours = end - start

    series_ids = df["series_id"].to_numpy()
    daily_sale = (
        np.asarray(daily_sale_override, dtype=np.float32)
        if daily_sale_override is not None
        else df["sale_amount"].to_numpy(dtype=np.float32)
    )[:, None]
    stock_cnt = df["stock_hour6_22_cnt"].to_numpy(dtype=np.float32)[:, None]

    lag_1_daily = _grouped_shift_2d(daily_sale, series_ids, 1).ravel()
    lag_7_daily = _grouped_shift_2d(daily_sale, series_ids, 7).ravel()
    roll_mean_7_daily = _grouped_rolling_mean_after_shift1(daily_sale, series_ids, window=7).ravel()
    lag_1_stock = _grouped_shift_2d(stock_cnt, series_ids, 1).ravel()

    hs_win = (
        np.asarray(hourly_sale_override, dtype=np.float32)
        if hourly_sale_override is not None
        else extract_hourly_matrix(df, "hours_sale")[:, start:end].astype(np.float32)
    )
    hss_win = extract_hourly_matrix(df, "hours_stock_status")[:, start:end].astype(np.int8)
    s_win = compute_stock_availability(hss_win)

    lag_1_hr = _grouped_shift_2d(hs_win, series_ids, 1)
    lag_7_hr = _grouped_shift_2d(hs_win, series_ids, 7)
    roll_7_hr = _grouped_rolling_mean_after_shift1(hs_win, series_ids, window=7)

    # Rata-rata historis SKU per jam pada jam tersedia (s_t == 1) untuk hari < d saja
    avail_y = np.where(s_win == 1, hs_win, 0.0).astype(np.float64)
    avail_cnt = (s_win == 1).astype(np.float64)
    cum_y = pd.DataFrame(avail_y, index=df.index).groupby(df["series_id"], sort=False).cumsum().to_numpy() - avail_y
    cum_n = pd.DataFrame(avail_cnt, index=df.index).groupby(df["series_id"], sort=False).cumsum().to_numpy() - avail_cnt
    sku_hist_hr_mean = np.where(cum_n > 0.0, cum_y / np.maximum(cum_n, 1.0), np.nan).astype(np.float32)

    daily_lags = pd.DataFrame(
        {
            "lag_1_daily_sale": lag_1_daily,
            "lag_7_daily_sale": lag_7_daily,
            "roll_mean_7_daily": roll_mean_7_daily,
            "lag_1_stock_cnt": lag_1_stock,
        },
        index=df.index,
    )
    hourly_mats = {
        "hs_win": hs_win,
        "s_win": s_win,
        "lag_1_same_hour_sale": lag_1_hr,
        "lag_7_same_hour_sale": lag_7_hr,
        "roll_mean_7_same_hour_sale": roll_7_hr,
        "sku_hist_avail_hour_mean": sku_hist_hr_mean,
        "n_hours": n_hours,
    }
    return daily_lags, hourly_mats


def build_stage1_hourly_frame(
    df: pd.DataFrame,
    cutoff_day: int,
    context_df: Optional[pd.DataFrame] = None,
    daily_sale_override: Optional[np.ndarray] = None,
    hourly_sale_override: Optional[np.ndarray] = None,
    precomputed_loo_mat: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Bangun tabel per jam (06-21) bebas bocor untuk seluruh baris `day <= cutoff_day`."""
    sub = df.loc[df["day"] <= cutoff_day].sort_values(["series_id", "day"], kind="mergesort").reset_index(drop=True)
    ctx = None if context_df is None else context_df.loc[context_df["day"] <= cutoff_day]

    # Pastikan override selaras jika diberikan pada df yang sama panjang & terurut
    d_ovr = daily_sale_override
    h_ovr = hourly_sale_override
    if (d_ovr is not None or h_ovr is not None) and len(sub) != len(df):
        keep_mask = (df["day"] <= cutoff_day).to_numpy()
        if d_ovr is not None:
            d_ovr = np.asarray(d_ovr)[keep_mask]
        if h_ovr is not None:
            h_ovr = np.asarray(h_ovr)[keep_mask]

    daily_lags, h_mats = _compute_stage1_daily_and_hourly_lags(sub, d_ovr, h_ovr)
    loo_mat = (
        np.asarray(precomputed_loo_mat, dtype=np.float32)
        if precomputed_loo_mat is not None
        else _compute_loo_stockout_matrix(sub, context_df=ctx)
    )

    n_days = len(sub)
    n_hours = int(h_mats["n_hours"])
    hours_vec = np.tile(np.asarray(RECONSTRUCTION_HOURS, dtype=np.int16), n_days)

    hour_angle = 2.0 * np.pi * hours_vec.astype(np.float32) / 24.0
    dow_rep = np.repeat(sub["day_of_week"].to_numpy(dtype=np.int16), n_hours)
    dow_angle = 2.0 * np.pi * dow_rep.astype(np.float32) / 7.0

    disc = np.repeat(sub["discount"].to_numpy(dtype=np.float32), n_hours)
    out = pd.DataFrame(
        {
            "series_id": np.repeat(sub["series_id"].to_numpy(dtype=np.int64), n_hours),
            "store_id": np.repeat(sub["store_id"].to_numpy(dtype=np.int32), n_hours),
            "product_id": np.repeat(sub["product_id"].to_numpy(dtype=np.int32), n_hours),
            "day": np.repeat(sub["day"].to_numpy(dtype=np.int16), n_hours),
            "hour": hours_vec,
            "s_t": h_mats["s_win"].ravel().astype(np.int8),
            "y_obs": h_mats["hs_win"].ravel().astype(np.float32),
            "day_of_week": dow_rep,
            "management_group_id": np.repeat(sub["management_group_id"].to_numpy(dtype=np.int32), n_hours),
            "first_category_id": np.repeat(sub["first_category_id"].to_numpy(dtype=np.int32), n_hours),
            "second_category_id": np.repeat(sub["second_category_id"].to_numpy(dtype=np.int32), n_hours),
            "third_category_id": np.repeat(sub["third_category_id"].to_numpy(dtype=np.float32), n_hours),
            "hour_sin": np.sin(hour_angle).astype(np.float32),
            "hour_cos": np.cos(hour_angle).astype(np.float32),
            "dow_sin": np.sin(dow_angle).astype(np.float32),
            "dow_cos": np.cos(dow_angle).astype(np.float32),
            "holiday_flag": np.repeat(sub["holiday_flag"].to_numpy(dtype=np.float32), n_hours),
            "activity_flag": np.repeat(sub["activity_flag"].to_numpy(dtype=np.float32), n_hours),
            "discount_clean": np.clip(disc, 0.0, 1.0).astype(np.float32),
            "discount_gt1_flag": (disc > 1.0).astype(np.float32),
            "precpt": np.repeat(sub["precpt"].to_numpy(dtype=np.float32), n_hours),
            "avg_temperature": np.repeat(sub["avg_temperature"].to_numpy(dtype=np.float32), n_hours),
            "avg_humidity": np.repeat(sub["avg_humidity"].to_numpy(dtype=np.float32), n_hours),
            "avg_wind_level": np.repeat(sub["avg_wind_level"].to_numpy(dtype=np.float32), n_hours),
            "loo_cat_stockout_rate": loo_mat.ravel().astype(np.float32),
            "lag_1_daily_sale": np.repeat(daily_lags["lag_1_daily_sale"].to_numpy(dtype=np.float32), n_hours),
            "lag_7_daily_sale": np.repeat(daily_lags["lag_7_daily_sale"].to_numpy(dtype=np.float32), n_hours),
            "roll_mean_7_daily": np.repeat(daily_lags["roll_mean_7_daily"].to_numpy(dtype=np.float32), n_hours),
            "lag_1_stock_cnt": np.repeat(daily_lags["lag_1_stock_cnt"].to_numpy(dtype=np.float32), n_hours),
            "lag_1_same_hour_sale": h_mats["lag_1_same_hour_sale"].ravel().astype(np.float32),
            "lag_7_same_hour_sale": h_mats["lag_7_same_hour_sale"].ravel().astype(np.float32),
            "roll_mean_7_same_hour_sale": h_mats["roll_mean_7_same_hour_sale"].ravel().astype(np.float32),
            "sku_hist_avail_hour_mean": h_mats["sku_hist_avail_hour_mean"].ravel().astype(np.float32),
        }
    )
    return out


def fit_p_percentile_caps(
    hourly_df: pd.DataFrame,
    percentile: float = 99.0,
    min_series_samples: int = 40,
) -> Dict[str, object]:
    """Hitung batas atas cap P_q hanya dari jam tersedia (s_t == 1) <= cutoff."""
    avail = hourly_df.loc[hourly_df["s_t"] == 1, ["series_id", "first_category_id", "y_obs"]]
    if avail.empty:
        return {"series_cap": {}, "cat_cap": {}, "global_cap": 1.0}

    q = float(percentile) / 100.0
    global_cap = float(avail["y_obs"].quantile(q))
    cat_cap = avail.groupby("first_category_id")["y_obs"].quantile(q).to_dict()

    s_grp = avail.groupby("series_id")["y_obs"]
    s_counts = s_grp.count()
    valid_series = s_counts.loc[s_counts >= min_series_samples].index
    series_cap = (
        avail.loc[avail["series_id"].isin(valid_series)].groupby("series_id")["y_obs"].quantile(q).to_dict()
    )
    return {
        "series_cap": {int(k): float(v) for k, v in series_cap.items()},
        "cat_cap": {int(k): float(v) for k, v in cat_cap.items()},
        "global_cap": global_cap,
    }


def resolve_caps_for_frame(hourly_df: pd.DataFrame, cap_bundle: Dict[str, object]) -> np.ndarray:
    """Ambil nilai cap per baris (series_cap -> fallback cat_cap -> global_cap)."""
    s_map = cap_bundle["series_cap"]
    c_map = cap_bundle["cat_cap"]
    g_cap = float(cap_bundle["global_cap"])

    s_vals = hourly_df["series_id"].map(s_map)
    c_vals = hourly_df["first_category_id"].map(c_map)
    return s_vals.fillna(c_vals).fillna(g_cap).to_numpy(dtype=float)


def _prepare_model_inputs(
    hourly_df: pd.DataFrame,
    algo: str,
    cat_dtypes: Optional[Dict[str, pd.CategoricalDtype]] = None,
) -> Tuple[pd.DataFrame, Optional[Dict[str, pd.CategoricalDtype]]]:
    """Siapkan matriks fitur sesuai kontrak adil per algoritma (kategori konsisten)."""
    cols = [*STAGE1_CAT_COLS, *STAGE1_NUM_COLS]
    X = hourly_df[cols].copy()
    if algo != "xgboost":
        return X, None

    fitted_dtypes: Dict[str, pd.CategoricalDtype] = {}
    for c in STAGE1_CAT_COLS:
        if cat_dtypes is not None and c in cat_dtypes:
            X[c] = X[c].astype(cat_dtypes[c])
            fitted_dtypes[c] = cat_dtypes[c]
        else:
            cats = np.sort(X[c].dropna().unique())
            dtype = pd.CategoricalDtype(categories=cats)
            X[c] = X[c].astype(dtype)
            fitted_dtypes[c] = dtype
    return X, fitted_dtypes


def _build_stage1_estimator(
    algo: str,
    seed: int = SEED,
    n_train: int = 100000,
    n_jobs: int = 2,
) -> object:
    """Bangun estimator masked regression MSE untuk Ridge, XGBoost, atau Random Forest."""
    num_cols = list(STAGE1_NUM_COLS)
    cat_cols = list(STAGE1_CAT_COLS)

    if algo == "ridge":
        pre = ColumnTransformer(
            transformers=[
                (
                    "num",
                    Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), ("sc", StandardScaler())]),
                    num_cols,
                ),
                ("cat", OneHotEncoder(handle_unknown="ignore", dtype=np.float32), cat_cols),
            ]
        )
        return Pipeline(
            [
                ("pre", pre),
                ("model", Ridge(alpha=10.0, solver="lsqr", tol=1e-3, max_iter=300, random_state=seed)),
            ]
        )

    if algo == "xgboost":
        from xgboost import XGBRegressor

        return XGBRegressor(
            n_estimators=350,
            learning_rate=0.06,
            max_depth=6,
            min_child_weight=20,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            objective="reg:squarederror",
            tree_method="hist",
            enable_categorical=True,
            n_jobs=n_jobs,
            random_state=seed,
        )

    if algo == "random_forest":
        pre = ColumnTransformer(
            transformers=[
                ("num", SimpleImputer(strategy="median", add_indicator=True), num_cols),
                (
                    "cat",
                    OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                    cat_cols,
                ),
            ]
        )
        rf_max_samples = min(0.10, max(0.03, 100_000.0 / max(1, n_train)))
        rf = RandomForestRegressor(
            n_estimators=80,
            max_depth=14,
            min_samples_leaf=20,
            max_features=0.7,
            max_samples=rf_max_samples,
            n_jobs=n_jobs,
            random_state=seed,
        )
        return Pipeline([("pre", pre), ("model", rf)])

    raise ValueError(f"Algoritma Tahap 1 tidak dikenal: {algo!r}. Pilih dari ridge/xgboost/random_forest.")


def _fit_and_predict_masked(
    train_hourly: pd.DataFrame,
    pred_hourly: pd.DataFrame,
    algo: str,
    seed: int = SEED,
    n_jobs: int = 2,
) -> Tuple[object, Optional[Dict[str, pd.CategoricalDtype]], np.ndarray]:
    """Latih estimator hanya pada baris s_t == 1 (loss MSE) dan prediksi `pred_hourly`."""
    avail_mask = train_hourly["s_t"].to_numpy() == 1
    train_avail = train_hourly.loc[avail_mask]
    if train_avail.empty:
        raise ValueError("Tidak ada baris tersedia (s_t == 1) untuk melatih masked regression.")

    X_train, cat_dtypes = _prepare_model_inputs(train_avail, algo)
    y_train = train_avail["y_obs"].to_numpy(dtype=np.float32)

    est = _build_stage1_estimator(algo, seed=seed, n_train=len(X_train), n_jobs=n_jobs)
    est.fit(X_train, y_train)
    del X_train, y_train

    X_pred, _ = _prepare_model_inputs(pred_hourly, algo, cat_dtypes=cat_dtypes)
    d_hat = np.maximum(0.0, est.predict(X_pred))
    del X_pred
    return est, cat_dtypes, d_hat


def _cross_fit_block_assignments(days: np.ndarray, n_blocks: int = 4) -> np.ndarray:
    """Bagi hari unik di window latih menjadi K blok kontigu untuk cross-fitting."""
    uniq = np.sort(np.unique(days))
    if len(uniq) <= 1:
        return np.zeros_like(days, dtype=np.int32)
    k = min(n_blocks, len(uniq))
    splits = np.array_split(uniq, k)
    day_to_blk = {}
    for blk_id, arr in enumerate(splits):
        for d in arr:
            day_to_blk[int(d)] = blk_id
    return np.asarray([day_to_blk[int(d)] for d in days], dtype=np.int32)


def _reconstruct_daily_and_hourly_arrays(
    daily_df: pd.DataFrame,
    hourly_df: pd.DataFrame,
    d_hat: np.ndarray,
    cap_bundle: Dict[str, object],
) -> Tuple[np.ndarray, np.ndarray]:
    """Gabungkan prediksi jam 06-21 menjadi matriks jam & total harian pulihan."""
    start, end = RECONSTRUCTION_HOURS[0], RECONSTRUCTION_HOURS[-1] + 1
    n_hours = end - start

    caps = resolve_caps_for_frame(hourly_df, cap_bundle)
    rec_flat = reconstruct_hourly_demand(
        y_observed=hourly_df["y_obs"].to_numpy(dtype=float),
        s_available=hourly_df["s_t"].to_numpy(dtype=int),
        d_hat=d_hat,
        cap=caps,
    )
    rec_win = rec_flat.reshape(len(daily_df), n_hours).astype(np.float32)

    hs_full = extract_hourly_matrix(daily_df, "hours_sale").astype(np.float32)
    outside_sum = hs_full.sum(axis=1) - hs_full[:, start:end].sum(axis=1)
    rec_daily = (outside_sum + rec_win.sum(axis=1)).astype(np.float32)
    return rec_daily, rec_win


def fit_masked_imputer(
    train_hourly: pd.DataFrame,
    cutoff_day: int,
    algo: str = "xgboost",
    pseudo_rounds: int = 0,
    cap_percentile: float = 99.0,
    context_df: Optional[pd.DataFrame] = None,
    seed: int = SEED,
    n_crossfit_blocks: int = 4,
    precomputed_loo_mat: Optional[np.ndarray] = None,
    n_jobs: int = 2,
) -> Dict[str, object]:
    """Latih masked regression (s_t == 1) <= cutoff_day dengan cross-fitted pseudo-label.

    `train_hourly` dapat berupa DataFrame harian (memuat kolom `hours_sale`,
    `hours_stock_status`, dll.) — akan dikonversi aman ke fitur per jam `<= cutoff_day`.
    """
    assert cutoff_day < 91, f"cutoff_day={cutoff_day} tidak boleh menyentuh hari eval >= 91."
    assert pseudo_rounds in (0, 1, 2), f"pseudo_rounds harus 0, 1, atau 2; diterima {pseudo_rounds}."

    daily_train = (
        train_hourly.loc[train_hourly["day"] <= cutoff_day]
        .sort_values(["series_id", "day"], kind="mergesort")
        .reset_index(drop=True)
    )
    assert_no_eval_leak(daily_train, day_col="day")
    ctx_cut = None if context_df is None else context_df.loc[context_df["day"] <= cutoff_day]

    loo_cached = (
        np.asarray(precomputed_loo_mat, dtype=np.float32)
        if precomputed_loo_mat is not None
        else _compute_loo_stockout_matrix(daily_train, context_df=ctx_cut)
    )
    cur_hourly = build_stage1_hourly_frame(
        daily_train,
        cutoff_day=cutoff_day,
        context_df=ctx_cut,
        precomputed_loo_mat=loo_cached,
    )
    cap_bundle = fit_p_percentile_caps(cur_hourly, percentile=cap_percentile)

    est, cat_dtypes, _ = _fit_and_predict_masked(cur_hourly, cur_hourly, algo=algo, seed=seed, n_jobs=n_jobs)

    # Pseudo-labeling dengan cross-fitting per blok hari di dalam window latih
    daily_work = None
    hourly_work = None
    if pseudo_rounds > 0:
        day_blocks = _cross_fit_block_assignments(cur_hourly["day"].to_numpy(), n_blocks=n_crossfit_blocks)
        unique_blocks = np.unique(day_blocks)

        for _round in range(pseudo_rounds):
            oof_d_hat = np.zeros(len(cur_hourly), dtype=np.float64)
            if len(unique_blocks) <= 1:
                _, _, oof_d_hat = _fit_and_predict_masked(cur_hourly, cur_hourly, algo=algo, seed=seed, n_jobs=n_jobs)
            else:
                for blk in unique_blocks:
                    in_blk = day_blocks == blk
                    train_part = cur_hourly.loc[~in_blk]
                    val_part = cur_hourly.loc[in_blk]
                    _, _, pred_blk = _fit_and_predict_masked(train_part, val_part, algo=algo, seed=seed, n_jobs=n_jobs)
                    oof_d_hat[in_blk] = pred_blk

            daily_work, hourly_work = _reconstruct_daily_and_hourly_arrays(
                daily_train, cur_hourly, oof_d_hat, cap_bundle
            )
            del cur_hourly
            gc.collect()
            cur_hourly = build_stage1_hourly_frame(
                daily_train,
                cutoff_day=cutoff_day,
                context_df=ctx_cut,
                daily_sale_override=daily_work,
                hourly_sale_override=hourly_work,
                precomputed_loo_mat=loo_cached,
            )
            est, cat_dtypes, _ = _fit_and_predict_masked(cur_hourly, cur_hourly, algo=algo, seed=seed, n_jobs=n_jobs)

    del cur_hourly
    gc.collect()
    return {
        "algo": algo,
        "cutoff_day": int(cutoff_day),
        "pseudo_rounds": int(pseudo_rounds),
        "cap_percentile": float(cap_percentile),
        "estimator": est,
        "cat_dtypes": cat_dtypes,
        "cap_bundle": cap_bundle,
        "train_daily_imputed": daily_work,
        "train_hourly_imputed": hourly_work,
    }


def _splice_imputed_train_lags(
    sub: pd.DataFrame,
    imputer_bundle: Dict[str, object],
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Sisipkan nilai pulihan window latih pada hari <= fit_cutoff agar lag tetap konsisten."""
    d_imp = imputer_bundle.get("train_daily_imputed")
    h_imp = imputer_bundle.get("train_hourly_imputed")
    if d_imp is None or h_imp is None:
        return None, None

    fit_cutoff = int(imputer_bundle["cutoff_day"])
    fit_mask = (sub["day"] <= fit_cutoff).to_numpy()
    if int(np.sum(fit_mask)) != len(d_imp):
        return None, None

    start, end = RECONSTRUCTION_HOURS[0], RECONSTRUCTION_HOURS[-1] + 1
    d_ovr = sub["sale_amount"].to_numpy(dtype=np.float32).copy()
    h_ovr = extract_hourly_matrix(sub, "hours_sale")[:, start:end].astype(np.float32).copy()
    d_ovr[fit_mask] = np.asarray(d_imp, dtype=np.float32)
    h_ovr[fit_mask] = np.asarray(h_imp, dtype=np.float32)
    return d_ovr, h_ovr


def predict_and_reconstruct_dataset(
    imputer_bundle: Dict[str, object],
    daily_df: pd.DataFrame,
    cutoff_day: int,
    context_df: Optional[pd.DataFrame] = None,
    use_imputed_train_lags: bool = False,
    precomputed_loo_mat: Optional[np.ndarray] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Prediksi jam stockout pada `daily_df <= cutoff_day` dan rekonstruksi ke harian."""
    sub = (
        daily_df.loc[daily_df["day"] <= cutoff_day]
        .sort_values(["series_id", "day"], kind="mergesort")
        .reset_index(drop=True)
    )
    assert_no_eval_leak(sub, day_col="day")
    ctx = None if context_df is None else context_df.loc[context_df["day"] <= cutoff_day]

    d_ovr, h_ovr = (
        _splice_imputed_train_lags(sub, imputer_bundle)
        if use_imputed_train_lags
        else (None, None)
    )

    hourly_df = build_stage1_hourly_frame(
        sub,
        cutoff_day=cutoff_day,
        context_df=ctx,
        daily_sale_override=d_ovr,
        hourly_sale_override=h_ovr,
        precomputed_loo_mat=precomputed_loo_mat,
    )
    algo = str(imputer_bundle["algo"])
    est = imputer_bundle["estimator"]
    cat_dtypes = imputer_bundle.get("cat_dtypes")
    cap_bundle = imputer_bundle["cap_bundle"]

    X_pred, _ = _prepare_model_inputs(hourly_df, algo, cat_dtypes=cat_dtypes)
    d_hat = np.maximum(0.0, est.predict(X_pred))
    rec_daily, rec_win = _reconstruct_daily_and_hourly_arrays(sub, hourly_df, d_hat, cap_bundle)

    hourly_df["d_hat"] = d_hat.astype(np.float32)
    hourly_df["d_recovered"] = rec_win.ravel()

    out_daily = sub.copy()
    out_daily["sale_amount_recovered"] = rec_daily.astype(np.float64)
    out_daily["hours_sale_recovered_06_21"] = list(rec_win)
    return out_daily, hourly_df


def _sync_censored_context(context_df: pd.DataFrame, censored_df: pd.DataFrame) -> pd.DataFrame:
    """Sinkronkan status stok hasil synthetic censoring ke context_df secara tervektorisasi."""
    cens_sub = censored_df[["series_id", "day", "hours_stock_status"]].rename(
        columns={"hours_stock_status": "_cens_hss"}
    )
    merged = context_df.merge(cens_sub, on=["series_id", "day"], how="left")
    has_new = merged["_cens_hss"].notna().to_numpy()
    if np.any(has_new):
        merged["hours_stock_status"] = np.where(
            has_new, merged["_cens_hss"].to_numpy(), merged["hours_stock_status"].to_numpy()
        )
    return merged.drop(columns=["_cens_hss"])


def evaluate_stage1_candidates_on_synthetic(
    df_le69: pd.DataFrame,
    fit_cutoff_day: int = STAGE1_VALIDATION_SPLIT_DAY,
    val_range: Tuple[int, int] = (56, STAGE1_MAX_DAY),
    algos: Sequence[str] = ("ridge", "xgboost", "random_forest"),
    pseudo_rounds_list: Sequence[int] = (0, 1, 2),
    cap_percentiles: Sequence[float] = (99.0,),
    context_df: Optional[pd.DataFrame] = None,
    seed: int = SEED,
    n_jobs: int = 2,
    verbose: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Evaluasi kandidat pemulih Tahap 1 pada blok validasi synthetic censoring (menjawab RQ1)."""
    assert int(df_le69["day"].max()) <= STAGE1_MAX_DAY
    assert val_range[0] > fit_cutoff_day and val_range[1] <= STAGE1_MAX_DAY

    censored_df = build_synthetic_censoring_mask(
        df_le69,
        seed=seed,
        val_days=val_range,
        pattern_max_day=fit_cutoff_day,
    )
    ctx = None
    if context_df is not None:
        ctx = _sync_censored_context(
            context_df.loc[context_df["day"] <= val_range[1]],
            censored_df,
        )

    # Hitung matriks LOO sekali saja untuk dipakai ulang di seluruh kandidat
    loo_all = _compute_loo_stockout_matrix(censored_df, context_df=ctx)
    del ctx
    gc.collect()

    fit_daily_mask = (censored_df["day"] <= fit_cutoff_day).to_numpy()
    loo_fit = loo_all[fit_daily_mask]

    # Ekstrak mask & ground truth pada blok validasi (56..69) sebelum evaluasi
    val_daily_mask = (censored_df["day"] >= val_range[0]) & (censored_df["day"] <= val_range[1])
    syn_mask_mat = np.stack(censored_df.loc[val_daily_mask, "synthetic_mask_06_21"].to_numpy()).ravel() == 1
    gt_mat = np.stack(censored_df.loc[val_daily_mask, "ground_truth_06_21"].to_numpy()).ravel()[syn_mask_mat]

    fit_df = censored_df.loc[fit_daily_mask].reset_index(drop=True)

    results: List[Stage1Result] = []
    for cap_p in cap_percentiles:
        for algo in algos:
            prev_rmse = float("inf")
            for p_rounds in pseudo_rounds_list:
                t0 = time.time()
                bundle = fit_masked_imputer(
                    fit_df,
                    cutoff_day=fit_cutoff_day,
                    algo=algo,
                    pseudo_rounds=p_rounds,
                    cap_percentile=cap_p,
                    seed=seed,
                    precomputed_loo_mat=loo_fit,
                    n_jobs=n_jobs,
                )
                # Bangun fitur blok validasi dari histori tersensor (hari <= val_range[1])
                # Model tetap 100% di-fit hanya dari <= fit_cutoff_day!
                _, pred_hourly = predict_and_reconstruct_dataset(
                    bundle,
                    censored_df,
                    cutoff_day=val_range[1],
                    use_imputed_train_lags=(p_rounds > 0),
                    precomputed_loo_mat=loo_all,
                )
                val_hr = pred_hourly.loc[
                    (pred_hourly["day"] >= val_range[0]) & (pred_hourly["day"] <= val_range[1])
                ]
                assert len(val_hr) == len(syn_mask_mat), "Ketidakcocokan panjang baris validasi Stage 1."
                y_rec = val_hr["d_recovered"].to_numpy(dtype=float)[syn_mask_mat]
                score_rmse = rmse(gt_mat, y_rec)
                score_wpe = wpe(gt_mat, y_rec)
                score_mae = mae(gt_mat, y_rec)
                elapsed = time.time() - t0
                if verbose:
                    print(
                        f"  [RQ1] algo={algo:13s} rounds={p_rounds} P{cap_p:g} -> "
                        f"RMSE={score_rmse:.5f}, WPE={score_wpe*100:+.2f}%, time={elapsed:.1f}s",
                        flush=True,
                    )

                results.append(
                    Stage1Result(
                        model_name=algo,
                        rmse=score_rmse,
                        wpe=score_wpe,
                        mae=score_mae,
                        cap_percentile=float(cap_p),
                        pseudo_rounds=int(p_rounds),
                        n_masked_hours=int(np.sum(syn_mask_mat)),
                        train_seconds=round(elapsed, 2),
                    )
                )
                del bundle, pred_hourly, val_hr
                gc.collect()
                # Blueprint Bagian 2: berhenti jika putaran pseudo-labeling tidak membaik
                if p_rounds > 0 and score_rmse >= prev_rmse:
                    break
                prev_rmse = score_rmse

    table = pd.DataFrame(
        [
            {
                "algo": r.model_name,
                "pseudo_rounds": r.pseudo_rounds,
                "cap_percentile": r.cap_percentile,
                "rmse": r.rmse,
                "mae": r.mae,
                "wpe": r.wpe,
                "abs_wpe": abs(r.wpe),
                "passes_wpe_guard": r.passes_wpe_guard,
                "n_masked_hours": r.n_masked_hours,
                "train_seconds": r.train_seconds,
            }
            for r in results
        ]
    ).sort_values(["passes_wpe_guard", "rmse"], ascending=[False, True]).reset_index(drop=True)

    passing = table.loc[table["passes_wpe_guard"]]
    best_row = passing.iloc[0].to_dict() if not passing.empty else table.iloc[0].to_dict()
    return table, best_row


def evaluate_cap_sensitivity(
    df_le69: pd.DataFrame,
    algo: str,
    pseudo_rounds: int = 0,
    cap_percentiles: Sequence[float] = (95.0, 97.5, 99.0, 99.5),
    fit_cutoff_day: int = STAGE1_VALIDATION_SPLIT_DAY,
    val_range: Tuple[int, int] = (56, STAGE1_MAX_DAY),
    context_df: Optional[pd.DataFrame] = None,
    seed: int = SEED,
) -> pd.DataFrame:
    """Uji sensitivitas level persentil cap (`P95`, `P97.5`, `P99`, `P99.5`) pada synthetic censoring."""
    table, _ = evaluate_stage1_candidates_on_synthetic(
        df_le69,
        fit_cutoff_day=fit_cutoff_day,
        val_range=val_range,
        algos=(algo,),
        pseudo_rounds_list=(pseudo_rounds,),
        cap_percentiles=cap_percentiles,
        context_df=context_df,
        seed=seed,
    )
    return table.sort_values("cap_percentile").reset_index(drop=True)


def plot_stage1_rq1_comparison(
    rq1_table: pd.DataFrame,
    save_path: Optional[Path] = None,
    show: bool = False,
) -> plt.Figure:
    """Plot perbandingan RMSE dan |WPE| kandidat Tahap 1 pada synthetic censoring (RQ1)."""
    df_plot = rq1_table.copy()
    df_plot["label"] = (
        df_plot["algo"].astype(str)
        + " (r="
        + df_plot["pseudo_rounds"].astype(str)
        + ", P"
        + df_plot["cap_percentile"].map(lambda v: f"{v:g}")
        + ")"
    )
    df_plot = df_plot.sort_values("rmse").reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, max(4.2, 0.55 * len(df_plot) + 1.5)))
    colors = ["#2ca02c" if ok else "#d62728" for ok in df_plot["passes_wpe_guard"]]

    axes[0].barh(df_plot["label"], df_plot["rmse"], color=colors)
    axes[0].invert_yaxis()
    axes[0].set_title("RQ1: RMSE Synthetic Censoring\n(Hijau = Lolos |WPE| <= 3%)")
    axes[0].set_xlabel("RMSE (lebih kecil lebih baik)")
    axes[0].grid(axis="x", alpha=0.25)

    axes[1].barh(df_plot["label"], df_plot["wpe"] * 100.0, color=colors)
    axes[1].invert_yaxis()
    axes[1].axvline(0.0, color="#333333", linewidth=1.0)
    axes[1].axvline(-STAGE1_MAX_WPE_ABS * 100.0, color="#d62728", linestyle="--", linewidth=1.2, label="Batas -3%")
    axes[1].axvline(STAGE1_MAX_WPE_ABS * 100.0, color="#d62728", linestyle="--", linewidth=1.2, label="Batas +3%")
    axes[1].set_title("RQ1: Bias WPE Synthetic Censoring (%)")
    axes[1].set_xlabel("WPE (%)")
    axes[1].legend(loc="best", fontsize=8)
    axes[1].grid(axis="x", alpha=0.25)

    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if not show:
        plt.close(fig)
    return fig


def prepare_stage1_cache(
    n_series: Optional[int] = 1500,
    sample_ids_path: Path = SAMPLE_SERIES_IDS_PATH,
    fit_cutoff_day: int = STAGE1_VALIDATION_SPLIT_DAY,
    val_range: Tuple[int, int] = (56, STAGE1_MAX_DAY),
    use_full_store_context: bool = True,
    cache_dir: Path = ARTIFACTS_DIR / "stage1_cache",
    seed: int = SEED,
) -> Dict[str, object]:
    """Siapkan cache `censored_df.parquet` & `loo_all.npy` sekali jalan agar tiap model hemat RAM."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    df69 = load_train_dataset(sample_ids_path=sample_ids_path, max_day=val_range[1])

    if n_series is not None and df69["series_id"].nunique() > n_series:
        sub_ids = select_stratified_series_ids(
            df69, n_series=int(n_series), max_day=SAMPLE_SELECTION_MAX_DAY, seed=seed
        )
        df69 = df69.loc[df69["series_id"].isin(sub_ids)].sort_values(["series_id", "day"]).reset_index(drop=True)

    censored_df = build_synthetic_censoring_mask(
        df69,
        seed=seed,
        val_days=val_range,
        pattern_max_day=fit_cutoff_day,
    )
    del df69
    gc.collect()

    if use_full_store_context:
        ctx69 = load_train_dataset(
            max_day=val_range[1],
            columns=["series_id", "store_id", "first_category_id", "day", "hours_stock_status"],
        )
        ctx = _sync_censored_context(ctx69, censored_df)
        del ctx69
        gc.collect()
    else:
        ctx = None

    loo_all = _compute_loo_stockout_matrix(censored_df, context_df=ctx)
    del ctx
    gc.collect()

    cens_path = cache_dir / "censored_df.parquet"
    loo_path = cache_dir / "loo_all.npy"
    meta_path = cache_dir / "meta.json"

    censored_df.to_parquet(cens_path, index=False)
    np.save(loo_path, loo_all.astype(np.float32))
    meta = {
        "n_series": int(censored_df["series_id"].nunique()),
        "n_rows": int(len(censored_df)),
        "fit_cutoff_day": int(fit_cutoff_day),
        "val_start": int(val_range[0]),
        "val_end": int(val_range[1]),
        "use_full_store_context": bool(use_full_store_context),
        "seed": int(seed),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def run_stage1_candidate_step(
    algo: str,
    pseudo_rounds: int = 0,
    cap_percentile: float = 99.0,
    cache_dir: Path = ARTIFACTS_DIR / "stage1_cache",
    results_csv: Path = ARTIFACTS_DIR / "stage1_rq1_results.csv",
    n_jobs: int = 2,
    force: bool = False,
) -> Dict[str, object]:
    """Jalankan tepat 1 kandidat (algo, pseudo_rounds, cap_percentile) dari cache dan simpan ke CSV."""
    if not force and results_csv.exists():
        existing = pd.read_csv(results_csv)
        dup = existing.loc[
            (existing["algo"] == algo)
            & (existing["pseudo_rounds"] == int(pseudo_rounds))
            & (np.isclose(existing["cap_percentile"], float(cap_percentile)))
        ]
        if not dup.empty:
            row = dup.iloc[0].to_dict()
            print(f"[SKIP] {algo} r={pseudo_rounds} P{cap_percentile:g} sudah ada di {results_csv.name}", flush=True)
            return row

    meta = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))
    fit_cutoff_day = int(meta["fit_cutoff_day"])
    val_range = (int(meta["val_start"]), int(meta["val_end"]))
    seed = int(meta["seed"])

    censored_df = pd.read_parquet(cache_dir / "censored_df.parquet")
    loo_all = np.load(cache_dir / "loo_all.npy")

    fit_daily_mask = (censored_df["day"] <= fit_cutoff_day).to_numpy()
    loo_fit = loo_all[fit_daily_mask]
    fit_df = censored_df.loc[fit_daily_mask].reset_index(drop=True)

    val_daily_mask = (censored_df["day"] >= val_range[0]) & (censored_df["day"] <= val_range[1])
    syn_mask_mat = np.stack(censored_df.loc[val_daily_mask, "synthetic_mask_06_21"].to_numpy()).ravel() == 1
    gt_mat = np.stack(censored_df.loc[val_daily_mask, "ground_truth_06_21"].to_numpy()).ravel()[syn_mask_mat]

    t0 = time.time()
    bundle = fit_masked_imputer(
        fit_df,
        cutoff_day=fit_cutoff_day,
        algo=algo,
        pseudo_rounds=pseudo_rounds,
        cap_percentile=cap_percentile,
        seed=seed,
        precomputed_loo_mat=loo_fit,
        n_jobs=n_jobs,
    )
    _, pred_hourly = predict_and_reconstruct_dataset(
        bundle,
        censored_df,
        cutoff_day=val_range[1],
        use_imputed_train_lags=(pseudo_rounds > 0),
        precomputed_loo_mat=loo_all,
    )
    val_hr = pred_hourly.loc[(pred_hourly["day"] >= val_range[0]) & (pred_hourly["day"] <= val_range[1])]
    y_rec = val_hr["d_recovered"].to_numpy(dtype=float)[syn_mask_mat]
    elapsed = time.time() - t0

    res = Stage1Result(
        model_name=algo,
        rmse=rmse(gt_mat, y_rec),
        wpe=wpe(gt_mat, y_rec),
        mae=mae(gt_mat, y_rec),
        cap_percentile=float(cap_percentile),
        pseudo_rounds=int(pseudo_rounds),
        n_masked_hours=int(np.sum(syn_mask_mat)),
        train_seconds=round(elapsed, 2),
    )
    row = {
        "algo": res.model_name,
        "pseudo_rounds": res.pseudo_rounds,
        "cap_percentile": res.cap_percentile,
        "rmse": res.rmse,
        "mae": res.mae,
        "wpe": res.wpe,
        "abs_wpe": abs(res.wpe),
        "passes_wpe_guard": res.passes_wpe_guard,
        "n_masked_hours": res.n_masked_hours,
        "train_seconds": res.train_seconds,
    }

    results_csv.parent.mkdir(parents=True, exist_ok=True)
    if results_csv.exists():
        cur = pd.read_csv(results_csv)
        cur = cur.loc[
            ~(
                (cur["algo"] == algo)
                & (cur["pseudo_rounds"] == int(pseudo_rounds))
                & (np.isclose(cur["cap_percentile"], float(cap_percentile)))
            )
        ]
        out_df = pd.concat([cur, pd.DataFrame([row])], ignore_index=True)
    else:
        out_df = pd.DataFrame([row])

    out_df = out_df.sort_values(["passes_wpe_guard", "rmse"], ascending=[False, True]).reset_index(drop=True)
    out_df.to_csv(results_csv, index=False)
    print(
        f"[DONE] algo={algo:13s} rounds={pseudo_rounds} P{cap_percentile:g} -> "
        f"RMSE={res.rmse:.5f}, WPE={res.wpe*100:+.2f}%, time={elapsed:.1f}s",
        flush=True,
    )
    del bundle, pred_hourly, val_hr, censored_df, loo_all
    gc.collect()
    return row


def export_recovered_daily_handoff(
    imputer_bundle: Dict[str, object],
    daily_df: pd.DataFrame,
    cutoff_day: int,
    output_path: Optional[str | Path] = None,
    context_df: Optional[pd.DataFrame] = None,
    use_imputed_train_lags: bool = True,
    precomputed_loo_mat: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Ekspor artefak harian Stage 1 sesuai kontrak handoff ke Stage 2."""
    out_daily, _ = predict_and_reconstruct_dataset(
        imputer_bundle=imputer_bundle,
        daily_df=daily_df,
        cutoff_day=cutoff_day,
        context_df=context_df,
        use_imputed_train_lags=use_imputed_train_lags,
        precomputed_loo_mat=precomputed_loo_mat,
    )
    stockout_hours = out_daily["stock_hour6_22_cnt"].astype(int)
    is_clean = (
        out_daily["is_clean_day"].astype(bool)
        if "is_clean_day" in out_daily.columns
        else stockout_hours.eq(0)
    )
    handoff = pd.DataFrame(
        {
            "series_id": out_daily["series_id"],
            "day": out_daily["day"].astype(int),
            "observed_sales": out_daily["sale_amount"].astype(np.float64),
            "recovered_sales": out_daily["sale_amount_recovered"].astype(np.float64),
            "stockout_hours": stockout_hours,
            "is_clean_day": is_clean,
            "recovery_algorithm": str(imputer_bundle["algo"]),
            "fit_cutoff_day": int(cutoff_day),
        }
    )
    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        handoff.to_parquet(target, index=False)
    return handoff
