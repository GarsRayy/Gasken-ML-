"""Origin-anchored demand features for Stage 2, never consulting unknown future sales.

The output of build_features contains forecasts for T+1..T+7 at a *single* origin T.
Labels for training are joined separately and never affect feature construction.
"""
from __future__ import annotations

from typing import Iterable, Tuple
import numpy as np
import pandas as pd
from src.config import HORIZONS, MAX_LAG_ROLLING_DAYS

DEFAULT_FUTURE_KNOWN_COLS: Tuple[str, ...] = (
    "day_of_week", "is_holiday", "planned_discount", "planned_activity",
)
CATEGORICAL_FEATURES = ("first_category_id", "store_id")
FORBIDDEN = {"sale_amount", "observed_sales", "recovered_sales", "target", "hours_sale",
             "discount", "activity_flag", "precpt", "avg_temperature", "avg_humidity",
             "avg_wind_level", "stock_hour6_22_cnt", "product_id"}


def _standardize(raw: pd.DataFrame) -> pd.DataFrame:
    required = {"series_id", "day"}
    if not required.issubset(raw.columns):
        raise ValueError(f"Missing required columns: {sorted(required - set(raw.columns))}")
    result = raw.copy()
    result["day"] = pd.to_numeric(result.day, errors="raise").astype(int)
    if result.duplicated(["series_id", "day"]).any():
        raise ValueError("Expected exactly one daily row per series and day")
    if "sale_amount" not in result:
        if "observed_sales" in result:
            result["sale_amount"] = result["observed_sales"]
        else:
            raise ValueError("Need sale_amount or observed_sales as daily observations")
    return result


def build_features(raw: pd.DataFrame, cutoff: int,
                   max_lag: int = MAX_LAG_ROLLING_DAYS,
                   future_known_cols: Iterable[str] = DEFAULT_FUTURE_KNOWN_COLS,
                   history_col: str = "sale_amount", include_substitution: bool = True,
                   perfect_foresight: bool = False,
                   lead_time_days: int = 7) -> pd.DataFrame:
    """Build feature-only predictions anchored at origin <=90.

    No future sales, stock, actual discount, or weather enter features. Future calendar
    values are deterministic from the day index; planned fields are read ONLY from
    origin rows (as a declared plan for the upcoming days), not ex-post future rows.
    ``perfect_foresight`` is deliberately disallowed in the primary implementation.
    """
    if perfect_foresight:
        raise ValueError("Perfect-foresight weather is not supported in the primary pipeline")
    if cutoff < 1 or cutoff > 90:
        raise ValueError("Forecast origin must be in days 1..90; test remains locked")
    if max_lag < 1 or max_lag > MAX_LAG_ROLLING_DAYS:
        raise ValueError("Lag must be within 1..14 days")
    if lead_time_days < 1 or lead_time_days > 7:
        raise ValueError("Horizon/lead time must be within 1..7")
    d = _standardize(raw)
    if history_col not in d:
        raise ValueError(f"Missing history source {history_col}")
    # Hard security boundary: ignore all rows after cutoff, including future known columns.
    hist = d.loc[d.day.le(cutoff)].copy()
    if hist.empty:
        return pd.DataFrame()
    hist = hist.sort_values(["series_id", "day"])
    at_origin = hist.loc[hist.day.eq(cutoff)].sort_values("series_id").reset_index(drop=True)
    if at_origin.empty:
        return pd.DataFrame()

    origin_sids = at_origin["series_id"].to_numpy()
    n_series = len(origin_sids)
    start_day = max(1, cutoff - max_lag + 1)
    win_len = cutoff - start_day + 1

    # Map history rows within [start_day, cutoff] for origin series into a dense (n_series, win_len) array
    hist_win = hist.loc[(hist["day"] >= start_day) & (hist["series_id"].isin(origin_sids))].copy()
    sid_idx = np.searchsorted(origin_sids, hist_win["series_id"].to_numpy())
    day_idx = hist_win["day"].to_numpy(dtype=int) - start_day

    mat = np.full((n_series, win_len), np.nan, dtype=float)
    vals_num = pd.to_numeric(hist_win[history_col], errors="coerce").to_numpy(dtype=float)
    vals_num = np.where(np.isfinite(vals_num), np.clip(vals_num, 0.0, None), np.nan)
    mat[sid_idx, day_idx] = vals_num

    finite_mask = np.isfinite(mat)
    hist_count = finite_mask.sum(axis=1).astype(int)
    any_finite = hist_count > 0
    hist_mean = np.full(n_series, np.nan, dtype=float)
    hist_std = np.full(n_series, np.nan, dtype=float)
    hist_nz = np.full(n_series, np.nan, dtype=float)
    if np.any(any_finite):
        sub_m = mat[any_finite]
        hist_mean[any_finite] = np.nanmean(sub_m, axis=1)
        hist_std[any_finite] = np.nanstd(sub_m, axis=1)
        with np.errstate(invalid="ignore"):
            nz_sum = np.nansum(sub_m > 0, axis=1)
        hist_nz[any_finite] = nz_sum / hist_count[any_finite]

    base_data = {
        "series_id": origin_sids,
        "origin_day": np.full(n_series, cutoff, dtype=int),
        "history_count": hist_count,
        "history_mean": hist_mean,
        "history_std": hist_std,
        "history_nonzero_share": hist_nz,
    }
    for lag in (1, 2, 3, 7, 14):
        if lag <= max_lag:
            target_d = cutoff - lag + 1
            if start_day <= target_d <= cutoff:
                base_data[f"lag_{lag}"] = mat[:, target_d - start_day]
            else:
                base_data[f"lag_{lag}"] = np.full(n_series, np.nan, dtype=float)

    for n in (3, 7, 14):
        if n <= max_lag:
            r_start = max(start_day, cutoff - n + 1)
            slice_m = mat[:, (r_start - start_day):]
            has_val = np.isfinite(slice_m).any(axis=1)
            rm = np.full(n_series, np.nan, dtype=float)
            rs = np.full(n_series, np.nan, dtype=float)
            if np.any(has_val):
                rm[has_val] = np.nanmean(slice_m[has_val], axis=1)
                rs[has_val] = np.nanstd(slice_m[has_val], axis=1)
            base_data[f"roll_mean_{n}"] = rm
            base_data[f"roll_std_{n}"] = rs

    for name in CATEGORICAL_FEATURES:
        if name in at_origin.columns:
            col_vals = []
            for v in at_origin[name].tolist():
                if pd.notna(v) and isinstance(v, (int, float, np.integer, np.floating)) and float(v).is_integer():
                    col_vals.append(str(int(v)))
                elif pd.notna(v):
                    col_vals.append(str(v))
                else:
                    col_vals.append("missing")
            base_data[name] = col_vals

    if include_substitution:
        if "stock_hour6_22_cnt" in hist_win.columns:
            so_start = max(1, cutoff - 6)
            so_len = cutoff - so_start + 1
            so_mat = np.full((n_series, so_len), np.nan, dtype=float)
            so_mask = hist_win["day"].to_numpy(dtype=int) >= so_start
            if np.any(so_mask):
                so_vals = pd.to_numeric(hist_win.loc[so_mask, "stock_hour6_22_cnt"], errors="coerce").to_numpy(dtype=float)
                so_mat[sid_idx[so_mask], hist_win.loc[so_mask, "day"].to_numpy(dtype=int) - so_start] = so_vals
            has_so = np.isfinite(so_mat).any(axis=1)
            so_mean = np.full(n_series, np.nan, dtype=float)
            if np.any(has_so):
                so_mean[has_so] = np.nanmean(so_mat[has_so], axis=1)
            base_data["historical_stockout_mean_7"] = so_mean
        else:
            base_data["historical_stockout_mean_7"] = np.full(n_series, np.nan, dtype=float)

    base_df = pd.DataFrame(base_data)
    if "day_of_week" in at_origin.columns:
        origin_dow = pd.to_numeric(at_origin["day_of_week"], errors="coerce").to_numpy()
    else:
        origin_dow = np.full(n_series, np.nan, dtype=float)

    extra_future_cols = [c for c in future_known_cols if c not in ("day_of_week", "is_holiday")]
    for col in extra_future_cols:
        if col in at_origin.columns:
            base_df[col] = at_origin[col].to_numpy()
        else:
            base_df[col] = np.nan

    horizon_frames = []
    for h in range(1, lead_time_days + 1):
        target_day = cutoff + h
        h_df = base_df.copy()
        h_df["horizon_day"] = h
        h_df["target_day"] = target_day
        default_dow = (target_day - 1) % 7
        dow_arr = np.where(np.isfinite(origin_dow), (np.nan_to_num(origin_dow, nan=0).astype(int) + h) % 7, default_dow)
        h_df["day_of_week"] = dow_arr.astype(int)
        h_df["is_weekend"] = np.isin(dow_arr, (5, 6)).astype(int)
        h_df["is_holiday"] = np.nan
        horizon_frames.append(h_df)

    result = pd.concat(horizon_frames, ignore_index=True)
    assert not (FORBIDDEN & set(result.columns)), "Future-unknown or target field in feature frame"
    return result.sort_values(["series_id", "horizon_day"]).reset_index(drop=True)


def build_training_examples(raw: pd.DataFrame, cutoff: int,
                            history_col: str = "sale_amount", target_col: str = "sale_amount",
                            clean_only: bool = False, include_substitution: bool = True,
                            earliest_origin: int = 14, lead_time_days: int = 7) -> pd.DataFrame:
    """Join targets only after origin features are built; enforce target_day <= cutoff."""
    from src.leakage_tests import assert_target_within_cutoff
    d = _standardize(raw)
    if cutoff > 90:
        raise ValueError("Never train on locked test days")
    if target_col not in d:
        raise ValueError(f"Missing target {target_col}")
    d = d.loc[d.day.le(cutoff)]
    pieces = []
    for origin in range(max(1, earliest_origin), cutoff):
        part = build_features(d, origin, history_col=history_col,
                              include_substitution=include_substitution,
                              lead_time_days=lead_time_days)
        if not part.empty:
            pieces.append(part)
    if not pieces:
        return pd.DataFrame()
    features = pd.concat(pieces, ignore_index=True)
    labels = d[["series_id", "day", target_col] + (["is_clean_day"] if "is_clean_day" in d else [])].copy()
    labels = labels.rename(columns={"day": "target_day", target_col: "target"})
    out = features.merge(labels, on=["series_id", "target_day"], how="inner", validate="many_to_one")
    out = out.loc[out.target_day.le(cutoff)].copy()
    if clean_only:
        if "is_clean_day" not in out:
            raise ValueError("clean_only requires is_clean_day column")
        out = out.loc[out.is_clean_day.eq(True)].copy()
    assert_target_within_cutoff(out, cutoff)
    return out.reset_index(drop=True)
