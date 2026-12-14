"""Unit test kontrak Stage 2 menggunakan sampel riil FreshRetailNet-50K (artifacts/mini_sample_200.parquet)."""

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ARTIFACTS_DIR
from src.features import build_features, build_training_examples
from src.forecasting import Stage2Model, TuningSpec, run_fair_tuning, train_cumulative_leadtime_model
from src.leakage_tests import assert_target_within_cutoff, test_no_future_leak
from src.recovery import export_recovered_daily_handoff, fit_masked_imputer

MINI_SAMPLE_PATH = ARTIFACTS_DIR / "mini_sample_200.parquet"


def _load_real_sample(n_series: int = 3) -> pd.DataFrame:
    df = pd.read_parquet(MINI_SAMPLE_PATH)
    keep_ids = sorted(df["series_id"].unique())[:n_series]
    return df.loc[df["series_id"].isin(keep_ids)].sort_values(["series_id", "day"]).reset_index(drop=True)


@unittest.skipUnless(MINI_SAMPLE_PATH.exists(), "Membutuhkan artifacts/mini_sample_200.parquet (jalankan --prepare)")
class Stage2Tests(unittest.TestCase):
    def setUp(self):
        self.raw = _load_real_sample(n_series=3)

    def test_future_alteration(self):
        test_no_future_leak(
            self.raw,
            39,
            build_features,
            ("day_of_week", "is_holiday", "planned_discount", "planned_activity"),
        )
        orig = build_features(self.raw, 39)
        edited = self.raw.copy()
        edited.loc[edited["day"].eq(40), "sale_amount"] = 1000000
        pd.testing.assert_frame_equal(orig, build_features(edited, 39))
        self.assertNotIn("discount", orig.columns)
        self.assertNotIn("sale_amount", orig.columns)

    def test_training_cutoffs(self):
        train = build_training_examples(self.raw, 39)
        assert_target_within_cutoff(train, 39)
        self.assertEqual(train["target_day"].max(), 39)
        self.assertFalse(train["target"].isna().any())

    def test_missing_calendar_gap(self):
        first_sid = int(self.raw["series_id"].iloc[0])
        raw = self.raw.loc[~((self.raw["series_id"] == first_sid) & (self.raw["day"] == 38))]
        frame = build_features(raw, 39)
        self.assertTrue(np.isnan(frame.loc[frame["series_id"].eq(first_sid), "lag_2"].iloc[0]))

    def test_model_ridge(self):
        train = build_training_examples(self.raw, 39)
        mod = Stage2Model("ridge", {"alpha": 1.0}).fit(train)
        pred = mod.predict(build_features(self.raw, 39))
        self.assertTrue(np.isfinite(pred).all())
        self.assertTrue((pred >= 0).all())

    def test_small_tuning(self):
        report = run_fair_tuning(self.raw, TuningSpec("ridge", max_trials=1))
        self.assertEqual(len(report["trials"]), 3)
        self.assertEqual(report["n_trials"], 1)

    def test_lead_time(self):
        output = train_cumulative_leadtime_model(
            self.raw, 7, TuningSpec("ridge", max_trials=1), cutoff=39, params={"alpha": 1}
        )
        self.assertEqual(output["lead_time_days"], 7)
        self.assertGreater(output["n_training_rows"], 0)

    def test_test_locked(self):
        raw = self.raw.copy()
        raw.loc[0, "day"] = 91
        with self.assertRaises(ValueError):
            run_fair_tuning(raw, TuningSpec("ridge", max_trials=1))
        with self.assertRaises(ValueError):
            build_features(self.raw, 91)

    def test_stage1_handoff_to_stage2(self):
        recovered_by_cutoff = {}
        for cutoff in (39, 49, 59):
            sub = self.raw.loc[self.raw["day"] <= cutoff].copy()
            bundle = fit_masked_imputer(sub, cutoff_day=cutoff, algo="ridge", pseudo_rounds=0)
            handoff = export_recovered_daily_handoff(bundle, sub, cutoff_day=cutoff)
            self.assertTrue(
                {
                    "series_id",
                    "day",
                    "observed_sales",
                    "recovered_sales",
                    "stockout_hours",
                    "is_clean_day",
                    "recovery_algorithm",
                    "fit_cutoff_day",
                }.issubset(handoff.columns)
            )
            recovered_by_cutoff[cutoff] = handoff

        report = run_fair_tuning(
            self.raw,
            TuningSpec("ridge", max_trials=1),
            history_col="recovered_sales",
            target_col="recovered_sales",
            recovered_by_cutoff=recovered_by_cutoff,
        )
        self.assertEqual(report["n_trials"], 1)
        self.assertEqual(len(report["trials"]), 3)


if __name__ == "__main__":
    unittest.main()
