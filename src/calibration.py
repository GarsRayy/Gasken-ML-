"""Owner: Garis — Kalibrasi conformal P15/P50/P85, Newsvendor, dan kalkulasi Order.

Blueprint v4.3 Bagian 4.
"""

import math
from typing import Dict, Tuple

import numpy as np

from src.config import CONFORMAL_QUANTILES, CONFORMAL_SCALE_EPS


def standardized_residuals(
    y_true: np.ndarray,
    y_hat: np.ndarray,
    c: float = CONFORMAL_SCALE_EPS,
) -> np.ndarray:
    """Hitung residual terstandar r = (y - y_hat) / sqrt(max(y_hat, 0) + c)."""
    yt = np.asarray(y_true, dtype=float)
    yh = np.maximum(np.asarray(y_hat, dtype=float), 0.0)
    return (yt - yh) / np.sqrt(yh + c)


def fit_conformal_quantiles(
    residuals: np.ndarray,
    quantiles: Tuple[float, ...] = CONFORMAL_QUANTILES,
) -> Dict[float, float]:
    """Ambil kuantil residual pada jendela kalibrasi (hari 80-90)."""
    res = np.asarray(residuals, dtype=float)
    return {q: float(np.quantile(res, q)) for q in quantiles}


def apply_conformal_intervals(
    y_hat: np.ndarray,
    quantile_residuals: Dict[float, float],
    c: float = CONFORMAL_SCALE_EPS,
) -> Dict[float, np.ndarray]:
    """Terapkan P_a = max(0, y_hat + q_a * sqrt(max(y_hat, 0) + c))."""
    yh = np.maximum(np.asarray(y_hat, dtype=float), 0.0)
    scale = np.sqrt(yh + c)
    return {
        q: np.maximum(0.0, yh + q_val * scale)
        for q, q_val in quantile_residuals.items()
    }


def compute_order_quantity(
    cumulative_quantile: float,
    on_hand: float,
    in_transit: float,
    moq_pack_size: int = 1,
) -> int:
    """Order = max(0, kuantil kumulatif - on_hand - in_transit), dibulatkan ke MOQ/pack-size."""
    raw_order = max(0.0, float(cumulative_quantile) - float(on_hand) - float(in_transit))
    if raw_order == 0.0:
        return 0
    pack = max(1, int(moq_pack_size))
    return int(math.ceil(raw_order / pack) * pack)
