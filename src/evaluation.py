"""Owner: Garis — Seleksi champion (hari 70-79), paired block bootstrap, dan Test Final (91-97).

Blueprint v4.3 Bagian 6 & 7.
"""

from typing import Dict, Tuple

import numpy as np
import pandas as pd

from src.config import SEED
from src.metrics import rmse


def paired_block_bootstrap_rmse_diff(
    df: pd.DataFrame,
    y_col: str,
    pred_two_stage_col: str,
    pred_raw_col: str,
    cluster_col: str = "store_id",
    n_bootstrap: int = 1000,
    seed: int = SEED,
) -> Dict[str, float]:
    """Hitung selisih RMSE (two_stage - raw) dan CI 95% dengan block bootstrap per cluster."""
    rng = np.random.default_rng(seed)
    clusters = df[cluster_col].unique()
    grouped = {k: grp for k, grp in df.groupby(cluster_col)}

    point_diff = rmse(df[y_col], df[pred_two_stage_col]) - rmse(df[y_col], df[pred_raw_col])
    diffs = np.empty(n_bootstrap, dtype=float)
    n_clusters = len(clusters)

    for i in range(n_bootstrap):
        sampled_keys = rng.choice(clusters, size=n_clusters, replace=True)
        boot_df = pd.concat([grouped[k] for k in sampled_keys], ignore_index=True)
        diffs[i] = rmse(boot_df[y_col], boot_df[pred_two_stage_col]) - rmse(
            boot_df[y_col], boot_df[pred_raw_col]
        )

    ci_low, ci_high = np.quantile(diffs, [0.025, 0.975])
    return {
        "rmse_diff_two_stage_minus_raw": float(point_diff),
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "significant_improvement": bool(ci_high < 0.0),
    }
