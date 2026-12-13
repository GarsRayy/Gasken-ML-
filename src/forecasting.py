"""Owner: Awi — Tahap 2: Training & tuning adil Ridge, XGBoost, dan Random Forest.

Blueprint v4.3 Bagian 4, 5, dan 7.
"""

from dataclasses import dataclass
from typing import Any, Dict

from src.config import MAX_TUNING_TRIALS, SEED


@dataclass
class TuningSpec:
    """Anggaran tuning seragam antar algoritma."""

    algorithm: str
    max_trials: int = MAX_TUNING_TRIALS
    seed: int = SEED
    use_log1p: bool = False


def run_fair_tuning(
    train_df: Any,
    spec: TuningSpec,
) -> Dict[str, Any]:
    """TODO(Awi): Jalankan maks. 50 trial pada Fold 1-3 dan simpan seluruh log trial."""
    raise NotImplementedError("Diimplementasikan oleh Awi di Fase 2.")


def train_cumulative_leadtime_model(
    train_df: Any,
    lead_time_days: int,
    spec: TuningSpec,
) -> Dict[str, Any]:
    """TODO(Awi): Model terpisah untuk permintaan kumulatif selama lead time."""
    raise NotImplementedError("Diimplementasikan oleh Awi di Fase 3.")
