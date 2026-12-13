"""Unit test kontrak EDA (<= 69) dan Baseline Pembanding (Owner: Bimas)."""

import unittest

import numpy as np
import pandas as pd

from src.baselines import (
    SSA_CLEAN_SCENARIO_COLS,
    build_eda_lag_frame,
    compute_lag_correlations,
    compute_vif_table,
    evaluate_baselines_on_folds,
    fit_residual_diagnostics,
    predict_ma7_for_origin,
    predict_seasonal_naive_for_origin,
    predict_simple_lr_for_origin,
    predict_ssa_for_origin,
)
from src.leakage_tests import test_no_future_leak


def _make_synthetic_panel(n_series: int = 4, n_days: int = 75, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for sid in range(1, n_series + 1):
        base = 2.0 + 0.5 * sid
        for d in range(1, n_days + 1):
            dow = d % 7
            holiday = int(dow == 6)
            activity = int(d % 10 == 0)
            discount = 0.85 if activity else 1.0
            precpt = float(rng.uniform(0.0, 5.0))
            temp = float(20.0 + 5.0 * np.sin(d / 7.0) + rng.normal(0, 0.5))
            humidity = float(rng.uniform(50.0, 90.0))
            wind = float(rng.uniform(1.0, 4.0))
            sale = max(0.0, base + 0.4 * holiday + 0.8 * activity - 0.1 * precpt + float(rng.normal(0, 0.3)))
            stock_cnt = int(rng.integers(0, 3)) if d % 4 == 0 else 0
            rows.append(
                {
                    "series_id": sid,
                    "day": d,
                    "day_of_week": dow,
                    "holiday_flag": holiday,
                    "activity_flag": activity,
                    "discount": discount,
                    "precpt": precpt,
                    "avg_temperature": temp,
                    "avg_humidity": humidity,
                    "avg_wind_level": wind,
                    "sale_amount": sale,
                    "stock_hour6_22_cnt": stock_cnt,
                    "is_clean_day": stock_cnt == 0,
                }
            )
    return pd.DataFrame(rows)


class TestStage1Baselines(unittest.TestCase):
    def test_eda_lag_frame_blocks_day_gt_69_and_computes_vif(self):
        df = _make_synthetic_panel(n_series=3, n_days=75)
        with self.assertRaises(AssertionError):
            build_eda_lag_frame(df, max_day=70)

        eda_df = build_eda_lag_frame(df, max_day=69)
        self.assertEqual(int(eda_df["day"].max()), 69)

        # Pastikan shift sebelum rolling (lag_1 di hari 1 harus NaN)
        day1_lags = eda_df.loc[eda_df["day"] == 1, ["lag_1", "roll_mean_7"]]
        self.assertTrue(day1_lags.isna().all().all())

        corr_tbl = compute_lag_correlations(eda_df, ["lag_1", "lag_7", "roll_mean_7"])
        self.assertEqual(len(corr_tbl), 3)

        vif_df, cond_num = compute_vif_table(eda_df, ["lag_1", "lag_2", "lag_3", "roll_mean_7"])
        self.assertEqual(len(vif_df), 4)
        self.assertGreater(cond_num, 1.0)

        diag = fit_residual_diagnostics(eda_df, feature_cols=["roll_mean_7"])
        self.assertIn("resid_skewness", diag)
        self.assertGreater(diag["n_obs"], 0)

    def test_baselines_pass_no_future_leak(self):
        df = _make_synthetic_panel(n_series=4, n_days=50)
        cutoff = 39
        future_known = list(SSA_CLEAN_SCENARIO_COLS)

        for fn in (
            predict_ma7_for_origin,
            predict_seasonal_naive_for_origin,
            lambda raw, c: predict_simple_lr_for_origin(raw, c, model=None),
            lambda raw, c: predict_ssa_for_origin(raw, c, use_future_weather=False),
        ):
            test_no_future_leak(df, cutoff=cutoff, build_features=fn, future_known_cols=future_known)

        # SSA perfect foresight memakai cuaca masa depan -> wajib terdeteksi bocor jika cuaca di-mask
        with self.assertRaises(AssertionError):
            test_no_future_leak(
                df,
                cutoff=cutoff,
                build_features=lambda raw, c: predict_ssa_for_origin(raw, c, use_future_weather=True),
                future_known_cols=future_known,
            )

    def test_evaluate_baselines_on_folds(self):
        df = _make_synthetic_panel(n_series=4, n_days=72)
        summary = evaluate_baselines_on_folds(df)
        expected_models = {"ma7", "seasonal_naive", "simple_lr_ma7", "ssa_clean", "ssa_perfect_foresight"}
        self.assertEqual(set(summary["model"]), expected_models)
        overall = summary.loc[summary["scope"] == "overall_folds_1_to_3"]
        self.assertEqual(len(overall), 5)
        self.assertTrue(np.all(np.isfinite(overall["rmse"])))
        self.assertTrue(np.all(np.isfinite(overall["wape_daily_mean"])))


if __name__ == "__main__":
    unittest.main()
