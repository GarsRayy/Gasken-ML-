"""Utilitas split waktu dan validasi batas cutoff (Blueprint v4.3 Bagian 3)."""

from typing import Tuple

import pandas as pd

from src.config import EVAL_START_DAY, HORIZONS


def filter_fit_rows(
    df: pd.DataFrame,
    cutoff_day: int,
    origin_col: str = "origin_day",
    horizon_col: str = "horizon_day",
) -> pd.DataFrame:
    """Ambil baris latih multi-horizon yang sah: origin + horizon <= cutoff_day."""
    target_day = df[origin_col] + df[horizon_col]
    return df.loc[target_day <= cutoff_day].copy()


def filter_day_range(
    df: pd.DataFrame,
    start_day: int,
    end_day: int,
    day_col: str = "day",
) -> pd.DataFrame:
    """Filter DataFrame berdasarkan rentang hari inklusif [start_day, end_day]."""
    mask = (df[day_col] >= start_day) & (df[day_col] <= end_day)
    return df.loc[mask].copy()


def get_rolling_origins(
    window_start: int,
    window_end: int,
    max_horizon: int = max(HORIZONS),
) -> Tuple[int, ...]:
    """Kembalikan daftar origin harian yang seluruh target (T+1..T+h) masuk window."""
    first_origin = window_start - 1
    last_origin = window_end - max_horizon
    if last_origin < first_origin:
        return tuple()
    return tuple(range(first_origin, last_origin + 1))


def split_train_and_early_stopping(
    df: pd.DataFrame,
    cutoff_day: int,
    val_days: int = 7,
    target_day_col: str = "target_day",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Pisahkan window latih untuk early stopping XGBoost (val_days terakhir di dalam fit)."""
    fit_df = df.loc[df[target_day_col] <= cutoff_day].copy()
    val_start = cutoff_day - val_days + 1
    train_part = fit_df.loc[fit_df[target_day_col] < val_start].copy()
    val_part = fit_df.loc[fit_df[target_day_col] >= val_start].copy()
    return train_part, val_part


def assert_no_eval_leak(df: pd.DataFrame, day_col: str = "day") -> None:
    """Pastikan hari 91-97 tidak pernah dimuat ke pipeline tuning/seleksi."""
    max_day = int(df[day_col].max()) if not df.empty else 0
    assert max_day < EVAL_START_DAY, (
        f"Data bocor ke test final! Ditemukan {day_col}={max_day} >= {EVAL_START_DAY}."
    )
