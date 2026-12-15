"""Stage 2 experiment runner: trial logs, selection predictions; never opens locked test."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import pandas as pd
from src.config import ARTIFACTS_DIR, SEED, SELECTION_WINDOW
from src.features import build_training_examples
from src.forecasting import TuningSpec, run_fair_tuning, Stage2Model, forecast_origin


def load_daily(path):
    frame = pd.read_parquet(path)
    if "sale_amount" not in frame and "observed_sales" in frame:
        frame["sale_amount"] = frame.observed_sales
    if frame.empty or frame.day.max() > 90:
        raise ValueError("Only train days 1..90 are permitted; test must stay locked")
    if "series_id" not in frame or "sale_amount" not in frame:
        raise ValueError("Daily input requires series_id, day, sale_amount")
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="artifacts/mini_sample_200.parquet")
    parser.add_argument("--output-dir", default="artifacts/stage2")
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--algorithms", nargs="+", choices=["ridge", "xgboost", "random_forest"],
                        default=["ridge", "xgboost", "random_forest"])
    parser.add_argument("--mode", choices=["raw", "clean", "two_stage", "two_stage_no_pseudo", "two_stage_no_substitution"], default="raw")
    parser.add_argument("--recovered-dir", default="artifacts")
    parser.add_argument("--log1p", action="store_true")
    args = parser.parse_args()
    input_path = Path(args.input)
    if not input_path.exists():
        raise SystemExit(f"Dataset input not found: {input_path}. Run Stage 1 --prepare first.")
    df = load_daily(input_path)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if args.mode.startswith("two_stage"):
        rec = {}
        prefix = "recovered_daily_no_pseudo_cutoff_" if args.mode == "two_stage_no_pseudo" else "recovered_daily_cutoff_"
        for cutoff in [39, 49, 59, 69, 79]:
            path = Path(args.recovered_dir) / f"{prefix}{cutoff}.parquet"
            if not path.exists():
                raise SystemExit(f"Missing recovery cutoff: {path}; cannot claim RQ2 results")
            rec[cutoff] = pd.read_parquet(path)
        history_col = "recovered_sales"
        target_col = "recovered_sales"
    else:
        rec = None
        history_col = target_col = "sale_amount"
    clean_only = args.mode == "clean"
    substitution = args.mode != "two_stage_no_substitution"

    selection_cutoff = 69
    select_source = df
    if rec is not None:
        handoff = rec[selection_cutoff][["series_id", "day", "recovered_sales"]]
        select_source = df.merge(handoff, on=["series_id", "day"], how="left", validate="one_to_one")
        select_source["recovered_sales"] = select_source.recovered_sales.fillna(select_source.sale_amount)
    selection_training = build_training_examples(
        select_source,
        selection_cutoff,
        history_col=history_col,
        target_col=target_col,
        clean_only=clean_only,
        include_substitution=substitution,
    )

    summary = []
    for algo in args.algorithms:
        print(f"[Stage2] mode={args.mode} algo={algo} trials={args.trials} ...", flush=True)
        start = time.perf_counter()
        spec = TuningSpec(algo, max_trials=args.trials, seed=SEED, use_log1p=args.log1p)
        result = run_fair_tuning(df, spec, history_col=history_col,
                                 target_col=target_col, clean_only=clean_only,
                                 include_substitution=substitution, recovered_by_cutoff=rec)
        suffix = f"{args.mode}_{algo}{'_log1p' if args.log1p else ''}"
        result["trials"].to_csv(out / f"tuning_trials_{suffix}.csv", index=False)
        # Stage 2 model: fixed fit <=69 for 70..79; this is a candidate, not champion.
        model = Stage2Model(algo, result["best_params"], SEED, args.log1p).fit(selection_training)
        joblib.dump({"model": model, "mode": args.mode, "fit_cutoff": selection_cutoff,
                     "history_col": history_col, "include_substitution": substitution},
                    out / f"candidate_{suffix}.joblib")
        preds = []
        for origin in range(69, 73):
            part = forecast_origin(model, select_source.loc[select_source.day.le(origin)], origin,
                                   history_col, substitution)
            if not part.empty:
                preds.append(part.loc[part.target_day.between(70, 79)])
        if preds:
            pd.concat(preds, ignore_index=True).to_csv(out / f"selection_predictions_{suffix}.csv", index=False)
        elapsed = time.perf_counter() - start
        print(f"[Stage2] DONE mode={args.mode} algo={algo} rmse={result['selected_mean_rmse']:.5f} time={elapsed:.1f}s", flush=True)
        summary.append({"algorithm": algo, "mode": args.mode, "mean_rmse": result["best_mean_rmse"],
                        "selected_mean_rmse": result["selected_mean_rmse"],
                        "n_trials": result["n_trials"], "elapsed_seconds": elapsed,
                        "selected_params": result["best_params"], "seed": SEED})
    (out / f"summary_{args.mode}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print("Only selection candidates exported. Days 80..97 are NOT evaluated here.")


if __name__ == "__main__":
    main()
