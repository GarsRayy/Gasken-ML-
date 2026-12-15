"""Stage 3 / Final Evaluation runner: Selection (70-79), Calibration (80-90), SHAP, & 1x Test (91-97).

Follows Blueprint v4.3 strictly:
- Never reads `data/test_91_97_LOCKED.parquet` until `--open-locked-test` is passed
  and Selection + Calibration are finalized.
- Saves champion artifacts, conformal quantiles, SHAP/coefficients, block bootstrap CI,
  and Wilcoxon-Holm tests to `artifacts/final_eval/`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from src.calibration import (
    apply_conformal_intervals,
    compute_order_quantity,
    fit_conformal_quantiles,
    standardized_residuals,
)
from src.config import (
    ARTIFACTS_DIR,
    CALIBRATION_WINDOW,
    CONFORMAL_QUANTILES,
    CONFORMAL_SCALE_EPS,
    FINALIST_SEEDS,
    SEED,
    SELECTION_WINDOW,
    TEST_WINDOW,
)
from src.daily_censored import train_daily_censored_model, validate_daily_model_vs_hourly_agg
from src.data_loader import load_locked_test_dataset
from src.evaluation import paired_block_bootstrap_rmse_diff
from src.features import build_features, build_training_examples
from src.forecasting import Stage2Model, TuningSpec, forecast_origin, train_cumulative_leadtime_model
from src.metrics import (
    mae,
    mape_positive_only,
    picp,
    pinball_loss,
    r2_score_safe,
    rmse,
    wape_daily_mean,
    wape_pooled,
    wpe,
)
from src.splits import get_rolling_origins


def _compute_all_point_metrics(df: pd.DataFrame, y_col: str = "target", pred_col: str = "prediction") -> Dict[str, float]:
    y = df[y_col].to_numpy(dtype=float)
    p = df[pred_col].to_numpy(dtype=float)
    day_col = "target_day" if "target_day" in df.columns else "day"
    return {
        "n_rows": int(len(df)),
        "rmse": rmse(y, p),
        "mae": mae(y, p),
        "wape_pooled": wape_pooled(y, p),
        "wape_daily_mean": wape_daily_mean(df, y_col=y_col, pred_col=pred_col, day_col=day_col),
        "wpe": wpe(y, p),
        "mape_positive": mape_positive_only(y, p),
        "r2": r2_score_safe(y, p),
    }


def _evaluate_window_clean(
    model: Stage2Model,
    source_df: pd.DataFrame,
    window: Tuple[int, int, int],
    history_col: str,
    include_substitution: bool,
) -> Tuple[pd.DataFrame, float]:
    _, win_start, win_end = window
    origins = get_rolling_origins(win_start, win_end, max_horizon=7)
    preds = []
    t0 = time.perf_counter()
    for origin in origins:
        part = forecast_origin(
            model,
            source_df.loc[source_df["day"] <= origin],
            origin=origin,
            history_col=history_col,
            include_substitution=include_substitution,
        )
        if not part.empty:
            preds.append(part.loc[part["target_day"].between(win_start, win_end)])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if not preds:
        raise ValueError(f"No predictions produced for window {win_start}..{win_end}")
    pred_df = pd.concat(preds, ignore_index=True)

    truth_cols = ["series_id", "day", "sale_amount", "is_clean_day"]
    for extra in ("store_id", "first_category_id", "stock_hour6_22_cnt"):
        if extra in source_df.columns:
            truth_cols.append(extra)
    truth = source_df.loc[source_df["day"].between(win_start, win_end), truth_cols].rename(
        columns={"day": "target_day", "sale_amount": "target"}
    )
    joined = pred_df.merge(truth, on=["series_id", "target_day"], how="inner", validate="many_to_one")
    clean = joined.loc[joined["is_clean_day"].eq(True)].copy()
    return clean, float(elapsed_ms)


def _merge_recovered(df: pd.DataFrame, rec_path: Path) -> pd.DataFrame:
    rec = pd.read_parquet(rec_path)[["series_id", "day", "recovered_sales"]]
    merged = df.merge(rec, on=["series_id", "day"], how="left", validate="one_to_one")
    merged["recovered_sales"] = merged["recovered_sales"].fillna(merged["sale_amount"])
    return merged


def _assign_volume_tiers(train_df: pd.DataFrame, cutoff_day: int) -> pd.DataFrame:
    sub = train_df.loc[train_df["day"] <= cutoff_day]
    means = sub.groupby("series_id", as_index=False)["sale_amount"].mean().rename(
        columns={"sale_amount": "hist_mean_sale"}
    )
    try:
        means["volume_tier"] = pd.qcut(
            means["hist_mean_sale"].rank(method="first"),
            q=3,
            labels=["low", "medium", "high"],
        ).astype(str)
    except ValueError:
        means["volume_tier"] = "all"
    return means[["series_id", "volume_tier"]]


def _assign_stockout_tiers(train_df: pd.DataFrame, cutoff_day: int) -> pd.DataFrame:
    sub = train_df.loc[train_df["day"] <= cutoff_day].copy()
    sub["_has_so"] = (sub["stock_hour6_22_cnt"] > 0).astype(float)
    rates = sub.groupby("series_id", as_index=False)["_has_so"].mean().rename(
        columns={"_has_so": "hist_stockout_rate"}
    )
    bins = [-0.01, 0.10, 0.30, 1.01]
    labels = ["low_stockout(<10%)", "mid_stockout(10-30%)", "high_stockout(>30%)"]
    rates["stockout_tier"] = pd.cut(rates["hist_stockout_rate"], bins=bins, labels=labels).astype(str)
    return rates[["series_id", "stockout_tier"]]


def _extract_explainability(
    model: Stage2Model,
    train_examples: pd.DataFrame,
    out_dir: Path,
    fig_dir: Path,
) -> pd.DataFrame:
    from src.forecasting import _prepare_xy

    sample_n = min(150, len(train_examples))
    sample_df = train_examples.sample(n=sample_n, random_state=SEED) if len(train_examples) > sample_n else train_examples
    X_raw = _prepare_xy(sample_df, model.columns)

    rows: List[Dict[str, object]] = []
    if model.algorithm == "ridge":
        pre = model.model.named_steps["preprocess"]
        est = model.model.named_steps["model"]
        feat_names = pre.get_feature_names_out()
        coefs = np.asarray(est.coef_, dtype=float).ravel()
        for name, coef in zip(feat_names, coefs):
            rows.append({"feature": str(name), "importance": float(abs(coef)), "signed_coef": float(coef), "method": "ridge_coef"})
    elif model.algorithm in ("xgboost", "random_forest"):
        import shap

        if model.algorithm == "xgboost":
            for c, levels in model.category_levels.items():
                X_raw[c] = pd.Categorical(X_raw[c], categories=levels)
            explainer = shap.TreeExplainer(model.model)
            sv = np.asarray(explainer.shap_values(X_raw), dtype=float)
            feat_names = list(X_raw.columns)
        else:
            pre = model.model.named_steps["preprocess"]
            est = model.model.named_steps["model"]
            X_trans = pre.transform(X_raw)
            if hasattr(X_trans, "toarray"):
                X_trans = X_trans.toarray()
            feat_names = list(pre.get_feature_names_out())
            explainer = shap.TreeExplainer(est)
            sv = np.asarray(explainer.shap_values(X_trans, check_additivity=False), dtype=float)
        mean_abs = np.mean(np.abs(sv), axis=0)
        mean_signed = np.mean(sv, axis=0)
        for name, imp, sgn in zip(feat_names, mean_abs, mean_signed):
            rows.append({"feature": str(name), "importance": float(imp), "signed_mean_shap": float(sgn), "method": "shap_tree"})

    imp_df = pd.DataFrame(rows).sort_values("importance", ascending=False).reset_index(drop=True)
    imp_df.to_csv(out_dir / "champion_feature_importance.csv", index=False)

    top = imp_df.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh(top["feature"], top["importance"], color="#1f77b4")
    ax.set_title(f"Top 15 Feature Importance ({model.algorithm})")
    ax.set_xlabel("Mean |SHAP| or |Coefficient|")
    fig.tight_layout()
    fig.savefig(fig_dir / "champion_feature_importance.png", dpi=150)
    plt.close(fig)
    return imp_df


def _holm_bonferroni(p_values: List[float]) -> List[float]:
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.empty(m, dtype=float)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p_values[idx])
        prev = max(prev, val)
        adjusted[idx] = prev
    return adjusted.tolist()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ARTIFACTS_DIR / "mini_sample_200.parquet")
    parser.add_argument("--stage2-dir", type=Path, default=ARTIFACTS_DIR / "stage2")
    parser.add_argument("--recovered-dir", type=Path, default=ARTIFACTS_DIR)
    parser.add_argument("--output-dir", type=Path, default=ARTIFACTS_DIR / "final_eval")
    parser.add_argument("--open-locked-test", action="store_true")
    args = parser.parse_args()

    out_dir = args.output_dir
    fig_dir = ARTIFACTS_DIR / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(args.input)
    if df["day"].max() > 90:
        raise ValueError("Input development dataset must not contain days > 90")

    # 1. Selection Window (70..79, fit <= 69)
    rec69_path = args.recovered_dir / "recovered_daily_cutoff_69.parquet"
    df_rec69 = _merge_recovered(df, rec69_path) if rec69_path.exists() else df

    candidate_files = sorted(args.stage2_dir.glob("candidate_*.joblib"))
    if not candidate_files:
        raise SystemExit(f"No candidate_*.joblib found in {args.stage2_dir}")

    sel_rows = []
    candidate_meta = {}
    for cpath in candidate_files:
        bundle = joblib.load(cpath)
        mode = str(bundle["mode"])
        model: Stage2Model = bundle["model"]
        hist_col = str(bundle["history_col"])
        sub_flag = bool(bundle["include_substitution"])
        src_df = df_rec69 if mode.startswith("two_stage") else df
        clean_df, latency_ms = _evaluate_window_clean(
            model, src_df, SELECTION_WINDOW, history_col=hist_col, include_substitution=sub_flag
        )
        m = _compute_all_point_metrics(clean_df)
        row = {
            "candidate": cpath.stem.replace("candidate_", ""),
            "mode": mode,
            "algorithm": model.algorithm,
            "use_log1p": model.use_log1p,
            "params": json.dumps(model.params),
            "inference_ms": round(latency_ms, 2),
            **m,
        }
        sel_rows.append(row)
        candidate_meta[row["candidate"]] = bundle

    sel_df = pd.DataFrame(sel_rows).sort_values("rmse").reset_index(drop=True)
    sel_df.to_csv(out_dir / "selection_70_79_metrics.csv", index=False)

    best_rmse = float(sel_df["rmse"].iloc[0])
    near_best = sel_df.loc[sel_df["rmse"] <= best_rmse * 1.005].sort_values(["inference_ms", "rmse"])
    champ_row = near_best.iloc[0]
    champ_name = str(champ_row["candidate"])
    champ_bundle = candidate_meta[champ_name]
    champ_algo = str(champ_row["algorithm"])

    # Also locate the matching raw baseline for RQ2 (same algorithm)
    raw_matches = sel_df.loc[(sel_df["mode"] == "raw") & (sel_df["algorithm"] == champ_algo)]
    if raw_matches.empty:
        raw_matches = sel_df.loc[sel_df["mode"] == "raw"]
    raw_name = str(raw_matches.iloc[0]["candidate"])
    raw_bundle = candidate_meta[raw_name]

    # 2. Refit Champion & Raw Counterpart at cutoff <= 79, then Calibrate on 80..90
    cal_cutoff = CALIBRATION_WINDOW[0]  # 79
    rec79_path = args.recovered_dir / "recovered_daily_cutoff_79.parquet"
    df_rec79 = _merge_recovered(df, rec79_path) if rec79_path.exists() else df

    def _refit_at_79(bundle: dict) -> Tuple[Stage2Model, pd.DataFrame]:
        mode = str(bundle["mode"])
        old_m: Stage2Model = bundle["model"]
        hist_col = str(bundle["history_col"])
        target_col = hist_col
        sub_flag = bool(bundle["include_substitution"])
        clean_only = mode == "clean"
        src_df = df_rec79 if mode.startswith("two_stage") else df
        tr = build_training_examples(
            src_df,
            cutoff=cal_cutoff,
            history_col=hist_col,
            target_col=target_col,
            clean_only=clean_only,
            include_substitution=sub_flag,
        )
        fitted = Stage2Model(old_m.algorithm, old_m.params, SEED, old_m.use_log1p).fit(tr)
        return fitted, tr

    champ_79, champ_train_79 = _refit_at_79(champ_bundle)
    raw_79, _ = _refit_at_79(raw_bundle)

    # Also train cumulative lead-time model (7 days) at cutoff 79
    champ_mode = str(champ_bundle["mode"])
    champ_hist_col = str(champ_bundle["history_col"])
    champ_src_79 = df_rec79 if champ_mode.startswith("two_stage") else df
    leadtime_bundle = train_cumulative_leadtime_model(
        champ_src_79,
        lead_time_days=7,
        spec=TuningSpec(champ_79.algorithm, max_trials=1, seed=SEED, use_log1p=champ_79.use_log1p),
        cutoff=cal_cutoff,
        history_col=champ_hist_col,
        target_col=champ_hist_col,
        params=champ_79.params,
    )

    joblib.dump(
        {
            "champion_name": champ_name,
            "mode": champ_mode,
            "algorithm": champ_79.algorithm,
            "model": champ_79,
            "fit_cutoff": cal_cutoff,
            "history_col": champ_hist_col,
            "include_substitution": bool(champ_bundle["include_substitution"]),
            "leadtime_model": leadtime_bundle["model"],
        },
        out_dir / "champion_model_le79.joblib",
    )

    # Separate Daily Censored Model (Blueprint Bagian 9: validated vs aggregated hourly truth)
    daily_bundle = train_daily_censored_model(
        df,
        cutoff_day=cal_cutoff,
        algorithm=champ_79.algorithm,
        params=champ_79.params,
        seed=SEED,
    )
    daily_val_metrics = validate_daily_model_vs_hourly_agg(
        daily_bundle,
        hourly_df=df,
        eval_start=CALIBRATION_WINDOW[1],
        eval_end=CALIBRATION_WINDOW[2],
    )
    joblib.dump(daily_bundle, out_dir / "daily_censored_model_le79.joblib")

    # Multi-seed stability check for finalist (3 seeds for XGBoost / Random Forest)
    multiseed_rows = []
    if champ_79.algorithm in ("xgboost", "random_forest"):
        for s_val in FINALIST_SEEDS[:3]:
            m_seed = Stage2Model(champ_79.algorithm, champ_79.params, int(s_val), champ_79.use_log1p).fit(champ_train_79)
            eval_s, _ = _evaluate_window_clean(
                m_seed,
                champ_src_79,
                CALIBRATION_WINDOW,
                history_col=champ_hist_col,
                include_substitution=bool(champ_bundle["include_substitution"]),
            )
            multiseed_rows.append({"seed": int(s_val), "rmse_80_90": rmse(eval_s["target"], eval_s["prediction"])})

    # Calibration residuals on clean days 80..90
    cal_clean, _ = _evaluate_window_clean(
        champ_79,
        champ_src_79,
        CALIBRATION_WINDOW,
        history_col=champ_hist_col,
        include_substitution=bool(champ_bundle["include_substitution"]),
    )
    vol_tiers = _assign_volume_tiers(df, cutoff_day=cal_cutoff)
    cal_clean = cal_clean.merge(vol_tiers, on="series_id", how="left")
    cal_clean["volume_tier"] = cal_clean["volume_tier"].fillna("all")

    global_res = standardized_residuals(
        cal_clean["target"].to_numpy(), cal_clean["prediction"].to_numpy(), c=CONFORMAL_SCALE_EPS
    )
    conformal_by_tier: Dict[str, Dict[float, float]] = {
        "__global__": fit_conformal_quantiles(global_res, CONFORMAL_QUANTILES)
    }
    for tier, grp in cal_clean.groupby("volume_tier"):
        if len(grp) >= 20:
            r_t = standardized_residuals(grp["target"].to_numpy(), grp["prediction"].to_numpy(), c=CONFORMAL_SCALE_EPS)
            conformal_by_tier[str(tier)] = fit_conformal_quantiles(r_t, CONFORMAL_QUANTILES)

    # Sensitivity check: calibration on recovered demand (if cutoff_90 exists)
    rec90_path = args.recovered_dir / "recovered_daily_cutoff_90.parquet"
    cal_sensitivity = {}
    if rec90_path.exists():
        rec90 = pd.read_parquet(rec90_path)[["series_id", "day", "recovered_sales"]].rename(
            columns={"day": "target_day"}
        )
        cal_all_origins = []
        for origin in get_rolling_origins(CALIBRATION_WINDOW[1], CALIBRATION_WINDOW[2], 7):
            p = forecast_origin(
                champ_79,
                champ_src_79.loc[champ_src_79["day"] <= origin],
                origin=origin,
                history_col=champ_hist_col,
                include_substitution=bool(champ_bundle["include_substitution"]),
            )
            if not p.empty:
                cal_all_origins.append(p.loc[p["target_day"].between(CALIBRATION_WINDOW[1], CALIBRATION_WINDOW[2])])
        cal_all = pd.concat(cal_all_origins, ignore_index=True).merge(
            rec90, on=["series_id", "target_day"], how="inner"
        )
        r_rec = standardized_residuals(
            cal_all["recovered_sales"].to_numpy(), cal_all["prediction"].to_numpy(), c=CONFORMAL_SCALE_EPS
        )
        cal_sensitivity = {str(k): v for k, v in fit_conformal_quantiles(r_rec, CONFORMAL_QUANTILES).items()}

    joblib.dump(conformal_by_tier, out_dir / "conformal_quantiles_80_90.joblib")

    # 3. Explainability (SHAP / Coefficients)
    imp_df = _extract_explainability(champ_79, champ_train_79, out_dir=out_dir, fig_dir=fig_dir)

    summary_payload: Dict[str, object] = {
        "selection_champion": champ_name,
        "selection_champion_metrics": champ_row.to_dict(),
        "rq2_raw_counterpart": raw_name,
        "calibration_rows_clean": int(len(cal_clean)),
        "conformal_quantiles": {
            tier: {str(q): val for q, val in qm.items()} for tier, qm in conformal_by_tier.items()
        },
        "conformal_recovered_sensitivity_80_90": cal_sensitivity,
        "daily_censored_model_val_80_90": daily_val_metrics,
        "finalist_multiseed_80_90": multiseed_rows,
        "top5_features": imp_df.head(5).to_dict(orient="records"),
    }

    if not args.open_locked_test:
        (out_dir / "final_eval_summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
        print("Selection & Calibration finished. Pass --open-locked-test to evaluate days 91..97 once.")
        return

    # 4. ONE-TIME Locked Final Test (91..97, origin = 90)
    locked_eval = load_locked_test_dataset(allow_final_test=True)
    target_series = set(df["series_id"].unique())
    locked_eval = locked_eval.loc[
        locked_eval["series_id"].isin(target_series) & locked_eval["day"].between(TEST_WINDOW[1], TEST_WINDOW[2])
    ].copy()

    # Build origin-90 features strictly from day <= 90
    rec90_df = _merge_recovered(df, rec90_path) if rec90_path.exists() else df_rec79
    champ_hist_src_90 = rec90_df if champ_mode.startswith("two_stage") else df
    raw_hist_src_90 = df

    test_origin = 90
    pred_champ = forecast_origin(
        champ_79,
        champ_hist_src_90.loc[champ_hist_src_90["day"] <= test_origin],
        origin=test_origin,
        history_col=champ_hist_col,
        include_substitution=bool(champ_bundle["include_substitution"]),
    ).rename(columns={"prediction": "pred_champion"})

    pred_raw = forecast_origin(
        raw_79,
        raw_hist_src_90.loc[raw_hist_src_90["day"] <= test_origin],
        origin=test_origin,
        history_col=str(raw_bundle["history_col"]),
        include_substitution=bool(raw_bundle["include_substitution"]),
    ).rename(columns={"prediction": "pred_raw"})

    # Also compare same-algorithm two_stage vs raw even if champion wasn't two_stage
    ts_matches = sel_df.loc[(sel_df["mode"] == "two_stage") & (sel_df["algorithm"] == champ_algo)]
    if not ts_matches.empty and champ_mode != "two_stage":
        ts_79, _ = _refit_at_79(candidate_meta[str(ts_matches.iloc[0]["candidate"])])
        ts_hist_src_90 = rec90_df
        pred_ts = forecast_origin(
            ts_79,
            ts_hist_src_90.loc[ts_hist_src_90["day"] <= test_origin],
            origin=test_origin,
            history_col="recovered_sales",
            include_substitution=True,
        ).rename(columns={"prediction": "pred_two_stage"})
    else:
        pred_ts = pred_champ.rename(columns={"pred_champion": "pred_two_stage"})

    truth_test = locked_eval[
        ["series_id", "day", "store_id", "first_category_id", "sale_amount", "is_clean_day"]
    ].rename(columns={"day": "target_day", "sale_amount": "target"})

    merged = (
        truth_test.merge(
            pred_champ[["series_id", "target_day", "horizon_day", "pred_champion"]],
            on=["series_id", "target_day"],
            how="inner",
        )
        .merge(pred_raw[["series_id", "target_day", "pred_raw"]], on=["series_id", "target_day"], how="inner")
        .merge(
            pred_ts[["series_id", "target_day", "pred_two_stage"]],
            on=["series_id", "target_day"],
            how="inner",
        )
    )
    merged = merged.merge(vol_tiers, on="series_id", how="left")
    merged["volume_tier"] = merged["volume_tier"].fillna("all")
    merged = merged.merge(_assign_stockout_tiers(df, cutoff_day=cal_cutoff), on="series_id", how="left")
    merged["stockout_tier"] = merged["stockout_tier"].fillna("all")

    # Apply conformal P15/P50/P85 per volume tier
    p15_arr = np.zeros(len(merged), dtype=float)
    p50_arr = np.zeros(len(merged), dtype=float)
    p85_arr = np.zeros(len(merged), dtype=float)
    for tier, idx in merged.groupby("volume_tier").groups.items():
        q_map = conformal_by_tier.get(str(tier), conformal_by_tier["__global__"])
        iv = apply_conformal_intervals(merged.loc[idx, "pred_champion"].to_numpy(), q_map, c=CONFORMAL_SCALE_EPS)
        p15_arr[list(idx)] = iv[0.15]
        p50_arr[list(idx)] = iv[0.50]
        p85_arr[list(idx)] = iv[0.85]
    merged["p15"] = p15_arr
    merged["p50"] = p50_arr
    merged["p85"] = p85_arr

    clean_test = merged.loc[merged["is_clean_day"].eq(True)].copy()
    clean_test.to_csv(out_dir / "test_91_97_predictions_clean.csv", index=False)

    champ_metrics = _compute_all_point_metrics(clean_test.rename(columns={"pred_champion": "prediction"}))
    raw_metrics = _compute_all_point_metrics(clean_test.rename(columns={"pred_raw": "prediction"}))
    ts_metrics = _compute_all_point_metrics(clean_test.rename(columns={"pred_two_stage": "prediction"}))

    # Interval metrics on clean test rows
    y_clean = clean_test["target"].to_numpy(dtype=float)
    interval_metrics = {
        "pinball_p15": pinball_loss(y_clean, clean_test["p15"], 0.15),
        "pinball_p50": pinball_loss(y_clean, clean_test["p50"], 0.50),
        "pinball_p85": pinball_loss(y_clean, clean_test["p85"], 0.85),
        "picp_p15_p85": picp(y_clean, clean_test["p15"], clean_test["p85"]),
        "nominal_coverage": 0.70,
    }

    # RQ2: Paired block bootstrap (clustered by store_id and checked by target_day)
    boot_store = paired_block_bootstrap_rmse_diff(
        clean_test, y_col="target", pred_two_stage_col="pred_two_stage", pred_raw_col="pred_raw",
        cluster_col="store_id", n_bootstrap=1000, seed=SEED,
    )
    boot_day = paired_block_bootstrap_rmse_diff(
        clean_test, y_col="target", pred_two_stage_col="pred_two_stage", pred_raw_col="pred_raw",
        cluster_col="target_day", n_bootstrap=1000, seed=SEED,
    )

    # Wilcoxon per store & per horizon + Holm correction
    store_errs = clean_test.groupby("store_id").apply(
        lambda g: pd.Series(
            {
                "rmse_ts": rmse(g["target"], g["pred_two_stage"]),
                "rmse_raw": rmse(g["target"], g["pred_raw"]),
            }
        ),
        include_groups=False,
    )
    stat_store, p_store = wilcoxon(store_errs["rmse_ts"], store_errs["rmse_raw"], zero_method="wilcox")

    horizon_rows = []
    p_vals_h = []
    for h, g in clean_test.groupby("horizon_day"):
        s_g = g.groupby("series_id").apply(
            lambda s: pd.Series({"e_ts": rmse(s["target"], s["pred_two_stage"]), "e_raw": rmse(s["target"], s["pred_raw"])}),
            include_groups=False,
        )
        try:
            _, p_h = wilcoxon(s_g["e_ts"], s_g["e_raw"], zero_method="wilcox")
        except ValueError:
            p_h = 1.0
        p_vals_h.append(float(p_h))
        horizon_rows.append(
            {
                "horizon_day": int(h),
                "n_rows": int(len(g)),
                "rmse_champion": rmse(g["target"], g["pred_champion"]),
                "rmse_two_stage": rmse(g["target"], g["pred_two_stage"]),
                "rmse_raw": rmse(g["target"], g["pred_raw"]),
                "wape_champion": wape_pooled(g["target"], g["pred_champion"]),
                "picp_p15_p85": picp(g["target"], g["p15"], g["p85"]),
                "wilcoxon_p_raw": float(p_h),
            }
        )
    holm_p = _holm_bonferroni(p_vals_h)
    for r, hp in zip(horizon_rows, holm_p):
        r["wilcoxon_p_holm"] = hp
    pd.DataFrame(horizon_rows).to_csv(out_dir / "test_91_97_by_horizon.csv", index=False)

    # Breakdown by volume tier, category, and stockout tier
    for group_col in ("volume_tier", "first_category_id", "stockout_tier"):
        b_rows = []
        for val, g in clean_test.groupby(group_col):
            b_rows.append(
                {
                    group_col: val,
                    "n_rows": int(len(g)),
                    "rmse_champion": rmse(g["target"], g["pred_champion"]),
                    "rmse_two_stage": rmse(g["target"], g["pred_two_stage"]),
                    "rmse_raw": rmse(g["target"], g["pred_raw"]),
                    "wape_champion": wape_pooled(g["target"], g["pred_champion"]),
                    "wpe_champion": wpe(g["target"], g["pred_champion"]),
                    "picp_p15_p85": picp(g["target"], g["p15"], g["p85"]),
                }
            )
        pd.DataFrame(b_rows).to_csv(out_dir / f"test_91_97_by_{group_col}.csv", index=False)

    # Newsvendor / PO scenario simulation (explicit cost assumptions)
    # Example fresh retail scenario: margin Cu = Rp 15,000/unit, spoilage/holding Co = Rp 5,000/unit -> CR = 0.75 (approx P85 upper-safe)
    series_totals = merged.groupby("series_id", as_index=False).agg(
        actual_7d=("target", "sum"),
        pred_p50_7d=("p50", "sum"),
        pred_p85_7d=("p85", "sum"),
    )
    cu_idr, co_idr, moq = 15000.0, 5000.0, 6
    sim_rows = []
    for policy_name, col in (("Naive_P50", "pred_p50_7d"), ("Conformal_P85", "pred_p85_7d")):
        orders = np.array([compute_order_quantity(v, on_hand=0.0, in_transit=0.0, moq_pack_size=moq) for v in series_totals[col]])
        sold = np.minimum(orders, series_totals["actual_7d"].to_numpy())
        lost = np.maximum(0.0, series_totals["actual_7d"].to_numpy() - orders)
        leftover = np.maximum(0.0, orders - series_totals["actual_7d"].to_numpy())
        net_profit = float(np.sum(sold * cu_idr - leftover * co_idr - lost * cu_idr))
        sim_rows.append(
            {
                "policy": policy_name,
                "cu_idr": cu_idr,
                "co_idr": co_idr,
                "moq_pack_size": moq,
                "total_ordered_units": float(np.sum(orders)),
                "total_lost_sales_units": float(np.sum(lost)),
                "total_leftover_units": float(np.sum(leftover)),
                "scenario_net_value_idr": net_profit,
            }
        )
    pd.DataFrame(sim_rows).to_csv(out_dir / "business_simulation_91_97.csv", index=False)

    # Plot RQ2 test RMSE comparison
    fig, ax = plt.subplots(figsize=(8, 4.5))
    h_df = pd.DataFrame(horizon_rows)
    ax.plot(h_df["horizon_day"], h_df["rmse_raw"], marker="o", label=f"Raw ({champ_algo})")
    ax.plot(h_df["horizon_day"], h_df["rmse_two_stage"], marker="s", label=f"Two-Stage ({champ_algo})")
    if champ_mode != "two_stage":
        ax.plot(h_df["horizon_day"], h_df["rmse_champion"], marker="^", linestyle="--", label=f"Champion ({champ_name})")
    ax.set(xlabel="Horizon (T+h)", ylabel="RMSE (Clean Days 91-97)", title="Final Test 91-97: RMSE by Horizon")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "test_91_97_rmse_by_horizon.png", dpi=150)
    plt.close(fig)

    summary_payload.update(
        {
            "test_91_97_clean_rows": int(len(clean_test)),
            "test_91_97_champion_metrics": champ_metrics,
            "test_91_97_two_stage_same_algo_metrics": ts_metrics,
            "test_91_97_raw_same_algo_metrics": raw_metrics,
            "test_91_97_interval_metrics": interval_metrics,
            "rq2_block_bootstrap_store": boot_store,
            "rq2_block_bootstrap_day": boot_day,
            "rq2_wilcoxon_store": {"statistic": float(stat_store), "p_value": float(p_store), "n_stores": int(len(store_errs))},
            "business_simulation_scenario": sim_rows,
        }
    )
    (out_dir / "final_eval_summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    print(json.dumps(summary_payload, indent=2))


if __name__ == "__main__":
    main()
