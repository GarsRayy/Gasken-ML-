"""Owner: Bimas — Pemuatan data FreshRetailNet-50K, verifikasi stok, dan sampling.

Blueprint v4.3 Bagian 1 & 10.
"""

from typing import Sequence

import numpy as np
import pandas as pd

from src.config import RECONSTRUCTION_HOURS, SAMPLE_SELECTION_MAX_DAY, SEED


def verify_stock_encoding(df: pd.DataFrame) -> None:
    """Verifikasi wajib: sum(hours_stock_status[6:22]) == stock_hour6_22_cnt."""
    start, end = RECONSTRUCTION_HOURS[0], RECONSTRUCTION_HOURS[-1] + 1
    computed = df["hours_stock_status"].apply(lambda arr: int(np.sum(arr[start:end])))
    mismatches = (computed != df["stock_hour6_22_cnt"]).sum()
    assert mismatches == 0, (
        f"Ditemukan {mismatches} baris tidak cocok antara hours_stock_status[6:22] "
        "dan stock_hour6_22_cnt. Periksa arti kode & indeks jam sebelum lanjut."
    )


def compute_stock_availability(hours_stock_status: Sequence[int]) -> np.ndarray:
    """Konversi out-of-stock (1 = habis) ke s_t (1 = tersedia, 0 = habis)."""
    arr = np.asarray(hours_stock_status, dtype=np.int8)
    return 1 - arr


def select_stratified_series_ids(
    df: pd.DataFrame,
    n_series: int = 5000,
    max_day: int = SAMPLE_SELECTION_MAX_DAY,
    seed: int = SEED,
) -> pd.Series:
    """Pilih series_id sampel terstratifikasi hanya dari data <= max_day (hari 39)."""
    sub = df.loc[df["day"] <= max_day]
    # TODO(Bimas): stratifikasi berdasarkan kategori / tingkat volume & stockout <= hari 39
    unique_ids = sub["series_id"].drop_duplicates()
    if len(unique_ids) <= n_series:
        return unique_ids.reset_index(drop=True)
    return unique_ids.sample(n=n_series, random_state=seed).reset_index(drop=True)
