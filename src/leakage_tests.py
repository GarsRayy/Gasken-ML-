"""Tes kebocoran otomatis (wajib lulus sebelum tuning & merge ke main).

Mengimplementasikan tes pada Blueprint v4.3 Bagian 8.
"""

from typing import Callable, Iterable

import pandas as pd


def test_no_future_leak(
    raw: pd.DataFrame,
    cutoff: int,
    build_features: Callable[[pd.DataFrame, int], pd.DataFrame],
    future_known_cols: Iterable[str],
) -> None:
    """Verifikasi build_features(raw, cutoff) tidak membaca informasi hari > cutoff.

    build_features harus mencakup fit imputer, encoder, cap, dan agregasi,
    serta mengembalikan fitur untuk origin = cutoff (tanpa kolom target).
    """
    altered = raw.copy()
    future = altered["day"] > cutoff
    protected = {"series_id", "day", *future_known_cols}
    cols = [c for c in altered.columns if c not in protected]
    for col in cols:
        altered[col] = altered[col].mask(future)

    feat_raw = build_features(raw, cutoff)
    feat_altered = build_features(altered, cutoff)
    pd.testing.assert_frame_equal(feat_raw, feat_altered, check_dtype=False)


test_no_future_leak.__test__ = False


def assert_target_within_cutoff(
    df: pd.DataFrame,
    cutoff: int,
    origin_col: str = "origin_day",
    horizon_col: str = "horizon_day",
) -> None:
    """Pastikan semua baris latih memiliki target_day <= cutoff."""
    if df.empty:
        return
    max_target = int((df[origin_col] + df[horizon_col]).max())
    assert max_target <= cutoff, (
        f"Leakage target! max(target_day)={max_target} melebihi cutoff={cutoff}."
    )
