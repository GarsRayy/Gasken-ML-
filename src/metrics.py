"""Metrik evaluasi standar untuk Tahap 1 dan Tahap 2 (Blueprint v4.3 Bagian 7)."""

import numpy as np
import pandas as pd


def mse(y_true, y_pred) -> float:
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    return float(np.mean((y_t - y_p) ** 2))


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mse(y_true, y_pred)))


def mae(y_true, y_pred) -> float:
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_t - y_p)))


def wape_pooled(y_true, y_pred) -> float:
    """Weighted Absolute Percentage Error gabungan (pooled)."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    denom = np.sum(np.abs(y_t))
    if denom == 0:
        return float("nan")
    return float(np.sum(np.abs(y_t - y_p)) / denom)


def wpe(y_true, y_pred) -> float:
    """Weighted Percentage Error: sum(prediksi - aktual) / sum(aktual)."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    denom = np.sum(y_t)
    if denom == 0:
        return float("nan")
    return float(np.sum(y_p - y_t) / denom)


def wape_daily_mean(df: pd.DataFrame, y_col: str, pred_col: str, day_col: str = "day") -> float:
    """WAPE dihitung per hari lalu dirata-ratakan (sesuai skrip resmi paper)."""
    daily_scores = []
    for _, grp in df.groupby(day_col):
        score = wape_pooled(grp[y_col].to_numpy(), grp[pred_col].to_numpy())
        if not np.isnan(score):
            daily_scores.append(score)
    return float(np.mean(daily_scores)) if daily_scores else float("nan")


def mape_positive_only(y_true, y_pred) -> float:
    """MAPE hanya pada baris y > 0 agar nilai nol tidak meledak."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    mask = y_t > 0
    if not np.any(mask):
        return float("nan")
    return float(np.mean(np.abs((y_t[mask] - y_p[mask]) / y_t[mask])))


def r2_score_safe(y_true, y_pred) -> float:
    """R2 = 1 - SSE/SST (bisa bernilai negatif pada data uji)."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    sse = np.sum((y_t - y_p) ** 2)
    sst = np.sum((y_t - np.mean(y_t)) ** 2)
    if sst == 0:
        return float("nan")
    return float(1.0 - sse / sst)


def pinball_loss(y_true, y_pred_quantile, quantile: float) -> float:
    """Pinball loss untuk evaluasi prediksi kuantil (mis. 0.15, 0.50, 0.85)."""
    y_t = np.asarray(y_true, dtype=float)
    y_q = np.asarray(y_pred_quantile, dtype=float)
    diff = y_t - y_q
    return float(np.mean(np.maximum(quantile * diff, (quantile - 1.0) * diff)))


def picp(y_true, lower, upper) -> float:
    """Prediction Interval Coverage Probability (proporsi aktual di dalam [lower, upper])."""
    y_t = np.asarray(y_true, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    return float(np.mean((y_t >= lo) & (y_t <= hi)))
