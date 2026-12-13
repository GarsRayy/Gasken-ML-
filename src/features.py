"""Owner: Awi — Tahap 2: Feature engineering origin-anchored (T -> T+h).

Blueprint v4.3 Bagian 4 & 8.
"""

from typing import Iterable, Tuple

import pandas as pd

from src.config import MAX_LAG_ROLLING_DAYS

# Kolom yang sah diketahui pada origin T untuk target T+h (tanpa cuaca aktual masa depan)
DEFAULT_FUTURE_KNOWN_COLS: Tuple[str, ...] = (
    "day_of_week",
    "is_holiday",
    "planned_discount",
    "planned_activity",
)


def build_features(
    raw: pd.DataFrame,
    cutoff: int,
    max_lag: int = MAX_LAG_ROLLING_DAYS,
    future_known_cols: Iterable[str] = DEFAULT_FUTURE_KNOWN_COLS,
) -> pd.DataFrame:
    """TODO(Awi): Bangun fitur dijangkarkan pada origin T <= cutoff.

    Aturan wajib:
    1. Seluruh statistik kategori, encoding, dan scaling di-fit hanya pada data <= cutoff.
    2. Shift dulu sebelum rolling agar tidak bocor.
    3. Harus lulus src.leakage_tests.test_no_future_leak(raw, cutoff, build_features, future_known_cols).
    """
    raise NotImplementedError("Diimplementasikan oleh Awi di Fase 1-2.")
