"""Unit test kontrak baseline & anti-leakage (Blueprint v4.3)."""

import unittest

import numpy as np
import pandas as pd

from src.calibration import (
    apply_conformal_intervals,
    compute_order_quantity,
    fit_conformal_quantiles,
    standardized_residuals,
)
from src.data_loader import compute_stock_availability, verify_stock_encoding
from src.evaluation import paired_block_bootstrap_rmse_diff
from src.leakage_tests import assert_target_within_cutoff, test_no_future_leak
from src.metrics import mape_positive_only, picp, pinball_loss, rmse, wape_pooled, wpe
from src.recovery import reconstruct_hourly_demand
from src.splits import assert_no_eval_leak, filter_fit_rows, get_rolling_origins


class TestBaselineContracts(unittest.TestCase):
    def test_fit_rows_and_no_eval_leak(self):
        df = pd.DataFrame(
            {
                "origin_day": [30, 35, 38],
                "horizon_day": [7, 5, 2],
                "day": [37, 40, 40],
            }
        )
        fit_39 = filter_fit_rows(df, cutoff_day=39)
        self.assertEqual(len(fit_39), 1)
        assert_target_within_cutoff(fit_39, cutoff=39)
        assert_no_eval_leak(df)

        with self.assertRaises(AssertionError):
            assert_no_eval_leak(pd.DataFrame({"day": [90, 91]}))

    def test_rolling_origins_count(self):
        # Jendela 40-49: origin 39 (target 40..46) s.d. 42 (target 43..49) -> 4 origin
        self.assertEqual(get_rolling_origins(40, 49, max_horizon=7), (39, 40, 41, 42))
        # Kalibrasi 80-90: origin 79..83 -> 5 origin
        self.assertEqual(get_rolling_origins(80, 90, max_horizon=7), (79, 80, 81, 82, 83))

    def test_no_future_leak_passes_for_clean_builder(self):
        raw = pd.DataFrame(
            {
                "series_id": [1, 1, 1, 1],
                "day": [1, 2, 3, 4],
                "sale_amount": [10.0, 12.0, 99.0, 100.0],
                "planned_discount": [0.0, 0.1, 0.2, 0.0],
            }
        )

        def clean_builder(df: pd.DataFrame, cutoff: int) -> pd.DataFrame:
            hist = df.loc[df["day"] <= cutoff]
            return hist.groupby("series_id", as_index=False)["sale_amount"].mean()

        test_no_future_leak(raw, cutoff=2, build_features=clean_builder, future_known_cols=["planned_discount"])

    def test_no_future_leak_catches_leak(self):
        raw = pd.DataFrame(
            {
                "series_id": [1, 1, 1],
                "day": [1, 2, 3],
                "sale_amount": [10.0, 12.0, 99.0],
            }
        )

        def leaky_builder(df: pd.DataFrame, cutoff: int) -> pd.DataFrame:
            # Sengaja bocor memakai seluruh hari termasuk > cutoff
            return df.groupby("series_id", as_index=False)["sale_amount"].mean()

        with self.assertRaises(AssertionError):
            test_no_future_leak(raw, cutoff=2, build_features=leaky_builder, future_known_cols=[])

    def test_stock_encoding_and_reconstruction(self):
        hours = [0] * 24
        hours[6] = 1
        hours[10] = 1
        df = pd.DataFrame({"hours_stock_status": [hours], "stock_hour6_22_cnt": [2]})
        verify_stock_encoding(df)

        avail = compute_stock_availability(hours)
        self.assertEqual(avail[6], 0)
        self.assertEqual(avail[7], 1)

        rec = reconstruct_hourly_demand(
            y_observed=np.array([2.0, 1.0, 0.5]),
            s_available=np.array([1, 0, 0]),
            d_hat=np.array([5.0, 4.0, 10.0]),
            cap=np.array([6.0, 6.0, 6.0]),
        )
        np.testing.assert_allclose(rec, [2.0, 4.0, 6.0])

    def test_metrics_and_conformal_order(self):
        y = np.array([10.0, 0.0, 20.0])
        p = np.array([12.0, 2.0, 18.0])
        self.assertAlmostEqual(wape_pooled(y, p), 6.0 / 30.0)
        self.assertAlmostEqual(wpe(y, p), 2.0 / 30.0)
        self.assertAlmostEqual(mape_positive_only(y, p), (0.2 + 0.1) / 2.0)
        self.assertGreaterEqual(rmse(y, p), 0.0)
        self.assertGreaterEqual(pinball_loss(y, p, 0.85), 0.0)
        self.assertAlmostEqual(picp(y, np.array([9.0, 0.0, 17.0]), np.array([13.0, 3.0, 21.0])), 1.0)

        res = standardized_residuals(y, p, c=1.0)
        q_map = fit_conformal_quantiles(res, quantiles=(0.15, 0.50, 0.85))
        intervals = apply_conformal_intervals(p, q_map, c=1.0)
        self.assertTrue(np.all(intervals[0.15] >= 0.0))
        self.assertEqual(compute_order_quantity(23.2, on_hand=5, in_transit=5, moq_pack_size=6), 18)

    def test_paired_block_bootstrap(self):
        df = pd.DataFrame(
            {
                "store_id": [1, 1, 2, 2, 3, 3],
                "y": [10.0, 12.0, 8.0, 9.0, 15.0, 14.0],
                "pred_ts": [10.1, 11.9, 8.1, 9.1, 14.9, 14.1],
                "pred_raw": [12.0, 14.0, 10.0, 11.0, 17.0, 16.0],
            }
        )
        res = paired_block_bootstrap_rmse_diff(df, "y", "pred_ts", "pred_raw", n_bootstrap=50)
        self.assertLess(res["rmse_diff_two_stage_minus_raw"], 0.0)
        self.assertTrue(res["significant_improvement"])


if __name__ == "__main__":
    unittest.main()
