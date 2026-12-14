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
    at_origin = hist.loc[hist.day.eq(cutoff)].copy()
    if at_origin.empty:
        return pd.DataFrame()
    records = []
    series_groups = {sid: group.set_index("day") for sid, group in hist.groupby("series_id", sort=False)}
    # Build a fixed calendar indexed by actual day, so a missing date does not turn
    # 'lag_1' into the previous *observed* row rather than T-1.
    for _, origin in at_origin.iterrows():
        sid = origin.series_id
        past = series_groups[sid]
        series = pd.to_numeric(past[history_col], errors="coerce").reindex(
            range(max(1, cutoff - max_lag + 1), cutoff + 1))
        series = series.clip(lower=0)
        history = series.to_numpy(dtype=float)
        safe = history[np.isfinite(history)]
        feats = {"series_id": sid, "origin_day": cutoff,
                 "history_count": int(len(safe)),
                 "history_mean": float(safe.mean()) if len(safe) else np.nan,
                 "history_std": float(safe.std()) if len(safe) else np.nan,
                 "history_nonzero_share": float(np.mean(safe > 0)) if len(safe) else np.nan}
        for lag in (1, 2, 3, 7, 14):
            if lag <= max_lag:
                feats[f"lag_{lag}"] = float(series.get(cutoff - lag + 1, np.nan))
        for n in (3, 7, 14):
            if n <= max_lag:
                vals = series.reindex(range(cutoff - n + 1, cutoff + 1)).to_numpy(dtype=float)
                feats[f"roll_mean_{n}"] = float(np.nanmean(vals)) if np.isfinite(vals).any() else np.nan
                feats[f"roll_std_{n}"] = float(np.nanstd(vals)) if np.isfinite(vals).any() else np.nan
        for name in CATEGORICAL_FEATURES:
            if name in at_origin:
                feats[name] = (str(int(origin[name])) if pd.notna(origin[name]) and isinstance(origin[name], (int, float, np.integer, np.floating)) and float(origin[name]).is_integer() else (str(origin[name]) if pd.notna(origin[name]) else "missing"))
        # Origin-known stockout profile, no same-day target leakage.
        if include_substitution:
            if "stock_hour6_22_cnt" in past:
                stock = pd.to_numeric(past["stock_hour6_22_cnt"], errors="coerce").reindex(
                    range(max(1, cutoff - 6), cutoff + 1))
                feats["historical_stockout_mean_7"] = float(stock.mean())
            else:
                feats["historical_stockout_mean_7"] = np.nan
        for h in range(1, lead_time_days + 1):
            target_day = cutoff + h
            row = dict(feats)
            row["horizon_day"] = h
            row["target_day"] = target_day
            # day_of_week: anchor from source at T; no future rows are accessed.
            if "day_of_week" in origin and pd.notna(origin["day_of_week"]):
                dow = (int(origin["day_of_week"]) + h) % 7
            else:
                dow = (target_day - 1) % 7
            row["day_of_week"] = dow
            row["is_weekend"] = int(dow in (5, 6))
            # Only explicit pre-declared origin-known future plans are usable.
            for col in future_known_cols:
                if col in ("day_of_week", "is_holiday"):
                    continue
                row[col] = origin[col] if col in origin and pd.notna(origin[col]) else np.nan
            # Holidays in T+h cannot be read ex post; only origin-known plan fields.
            row["is_holiday"] = np.nan
            records.append(row)
    result = pd.DataFrame.from_records(records)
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
