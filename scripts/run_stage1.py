"""Reproducible Stage 1 runner backed by Bimas's `src.recovery` + Stage 2 Parquet handoff.

Never reads held-out test days 91-97.

Commands:
 python scripts/run_stage1.py --prepare
 python scripts/run_stage1.py --input artifacts/mini_sample_200.parquet
 python scripts/run_stage1.py --input data/train_1_90.parquet --series-limit 5000
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import pandas as pd

from src.config import ARTIFACTS_DIR, SEED, STAGE1_MAX_WPE_ABS
from src.baselines import run_eda_and_baseline_pipeline
from src.data_loader import prepare_and_lock_datasets, select_stratified_series_ids
from src.recovery import (
    STAGE1_MAX_DAY,
    STAGE1_VALIDATION_SPLIT_DAY,
    evaluate_stage1_candidates_on_synthetic,
    export_recovered_daily_handoff,
    fit_masked_imputer,
    plot_stage1_rq1_comparison,
)


def _available_algos(requested: Sequence[str]) -> tuple[str, ...]:
    algos = []
    for algo in requested:
        if algo == "xgboost" and importlib.util.find_spec("xgboost") is None:
            continue
        algos.append(algo)
    if not algos:
        raise RuntimeError("No requested Stage 1 algorithms are available in this environment.")
    return tuple(algos)


def make_eda(df: pd.DataFrame, out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fit = df.loc[df["day"] <= STAGE1_MAX_DAY]
    out_dir.mkdir(exist_ok=True, parents=True)
    panels = [
        ("mean_daily_sale", fit.groupby("day")["sale_amount"].mean(), "Average observed daily sales"),
        (
            "stockout_pct",
            fit.groupby("day")["stock_hour6_22_cnt"].apply(lambda x: (x > 0).mean() * 100.0),
            "Stockout days (%)",
        ),
    ]
    for name, series, title in panels:
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(series.index, series.values)
        ax.set(xlabel=f"Day (<={STAGE1_MAX_DAY})", ylabel=title, title=title)
        fig.tight_layout()
        fig.savefig(out_dir / f"eda_{name}.png", dpi=140)
        plt.close(fig)


def run(
    input_file: Path,
    output: Path,
    series_limit: int | None,
    seed: int = SEED,
    algorithms: Sequence[str] = ("ridge", "xgboost", "random_forest"),
    pseudo_rounds_list: Sequence[int] = (0, 1, 2),
) -> dict:
    if not input_file.exists():
        raise FileNotFoundError(f"{input_file} not found. Run --prepare first.")
    df = pd.read_parquet(input_file)
    needed = {"series_id", "day", "hours_sale", "hours_stock_status", "stock_hour6_22_cnt", "sale_amount"}
    if needed - set(df.columns):
        raise ValueError(f"Missing required dataset columns: {sorted(needed - set(df.columns))}")
    if df["day"].max() > 90:
        raise ValueError("Refusing to access evaluation day 91-97")

    if series_limit is not None:
        ids = select_stratified_series_ids(df, n_series=series_limit, max_day=39, seed=seed)
        df = df[df["series_id"].isin(ids)].copy()
    if df["series_id"].nunique() > 5000:
        raise ValueError("Stage 1 full dataset is too large in RAM; specify --series-limit 5000")

    output.mkdir(parents=True, exist_ok=True)
    make_eda(df, output)
    eda_baseline_info = run_eda_and_baseline_pipeline(df, output_dir=output, show_plots=False)

    algos = _available_algos(algorithms)
    df_le69 = df.loc[df["day"] <= STAGE1_MAX_DAY].copy()
    rq1_table, best_row = evaluate_stage1_candidates_on_synthetic(
        df_le69,
        fit_cutoff_day=STAGE1_VALIDATION_SPLIT_DAY,
        val_range=(STAGE1_VALIDATION_SPLIT_DAY + 1, STAGE1_MAX_DAY),
        algos=algos,
        pseudo_rounds_list=tuple(pseudo_rounds_list),
        cap_percentiles=(99.0,),
        seed=seed,
        verbose=True,
    )
    rq1_table.to_csv(output / "stage1_synthetic_metrics.csv", index=False)
    plot_stage1_rq1_comparison(rq1_table, save_path=output / "figures" / "stage1_rq1_comparison.png", show=False)

    report = {
        "n_series": int(df["series_id"].nunique()),
        "n_rows": int(len(df)),
        "observed_days": [int(df["day"].min()), int(df["day"].max())],
        "fit_cutoff": STAGE1_VALIDATION_SPLIT_DAY,
        "synthetic_validation_window": [STAGE1_VALIDATION_SPLIT_DAY + 1, STAGE1_MAX_DAY],
        "wpe_absolute_guard": STAGE1_MAX_WPE_ABS,
        "eda_condition_number_lags": eda_baseline_info["condition_number_lags"],
        "eda_residual_summary": eda_baseline_info["residual_summary"],
        "baseline_summary": eda_baseline_info["baseline_summary"].to_dict(orient="records"),
        "metrics": rq1_table.to_dict(orient="records"),
    }

    good = rq1_table.loc[rq1_table["passes_wpe_guard"] & rq1_table["rmse"].notna()].sort_values("rmse")
    if len(good):
        choice = good.iloc[0]
        best_algo = str(choice["algo"])
        best_rounds = int(choice["pseudo_rounds"])
        report["selected"] = {
            "algorithm": best_algo,
            "pseudo_rounds": best_rounds,
            "rmse": float(choice["rmse"]),
            "wpe": float(choice["wpe"]),
        }
        for cutoff in (39, 49, 59, 69, 79, 90):
            earlier = df.loc[df["day"] <= cutoff].copy()
            fitted = fit_masked_imputer(
                earlier,
                cutoff_day=cutoff,
                algo=best_algo,
                pseudo_rounds=best_rounds,
                seed=seed,
            )
            export_recovered_daily_handoff(
                fitted,
                earlier,
                cutoff_day=cutoff,
                output_path=output / f"recovered_daily_cutoff_{cutoff}.parquet",
                use_imputed_train_lags=(best_rounds > 0),
            )
            joblib.dump(fitted, output / f"stage1_imputer_cutoff_{cutoff}.joblib")

            # Also export no-pseudo-labeling ablation variant (pseudo_rounds=0)
            if best_rounds == 0:
                export_recovered_daily_handoff(
                    fitted,
                    earlier,
                    cutoff_day=cutoff,
                    output_path=output / f"recovered_daily_no_pseudo_cutoff_{cutoff}.parquet",
                    use_imputed_train_lags=False,
                )
            else:
                fitted_nopseudo = fit_masked_imputer(
                    earlier,
                    cutoff_day=cutoff,
                    algo=best_algo,
                    pseudo_rounds=0,
                    seed=seed,
                )
                export_recovered_daily_handoff(
                    fitted_nopseudo,
                    earlier,
                    cutoff_day=cutoff,
                    output_path=output / f"recovered_daily_no_pseudo_cutoff_{cutoff}.parquet",
                    use_imputed_train_lags=False,
                )
    else:
        report["selected"] = None
        report["reason"] = "No candidate met abs(WPE)<=3%. Do not silently waive selection guard."

    (output / "stage1_summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--input", type=Path, default=ARTIFACTS_DIR / "mini_sample_200.parquet")
    parser.add_argument("--output", type=Path, default=ARTIFACTS_DIR)
    parser.add_argument("--series-limit", type=int, default=None)
    parser.add_argument(
        "--algorithms",
        nargs="+",
        choices=["ridge", "xgboost", "random_forest"],
        default=["ridge", "xgboost", "random_forest"],
    )
    parser.add_argument("--pseudo-rounds", nargs="+", type=int, default=[0, 1, 2])
    args = parser.parse_args()
    if args.prepare:
        print(json.dumps(prepare_and_lock_datasets(), indent=2, default=str))
    else:
        print(
            json.dumps(
                run(
                    args.input,
                    args.output,
                    args.series_limit,
                    algorithms=args.algorithms,
                    pseudo_rounds_list=args.pseudo_rounds,
                ),
                indent=2,
                default=str,
            )
        )
