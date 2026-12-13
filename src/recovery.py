"""Owner: Bimas — Tahap 1: Synthetic censoring & Masked regression (RQ1).

Blueprint v4.3 Bagian 2.
"""

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd

from src.config import STAGE1_MAX_WPE_ABS


@dataclass
class Stage1Result:
    """Ringkasan hasil evaluasi kandidat pemulih pada synthetic censoring."""

    model_name: str
    rmse: float
    wpe: float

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


def build_synthetic_censoring_mask(
    clean_df: pd.DataFrame,
    seed: int = 42,
) -> pd.DataFrame:
    """TODO(Bimas): Buat mask stockout buatan bersyarat kategori/hari/diskon pada <= hari 69."""
    raise NotImplementedError("Diimplementasikan oleh Bimas di Fase 2.")


def fit_masked_imputer(
    train_hourly: pd.DataFrame,
    cutoff_day: int,
    algo: str = "xgboost",
    pseudo_rounds: int = 0,
) -> Dict[str, object]:
    """TODO(Bimas): Latih masked regression (s_t == 1) <= cutoff_day dengan cross-fitted pseudo-label."""
    raise NotImplementedError("Diimplementasikan oleh Bimas di Fase 2.")
