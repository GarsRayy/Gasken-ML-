"""Unit test kontrak Tahap 1: Synthetic censoring, LOO substitution, masked regression & handoff (Owner: Bimas)."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.recovery import (
    Stage1Result,
    _compute_loo_stockout_matrix,
    build_stage1_hourly_frame,
    build_synthetic_censoring_mask,
    evaluate_stage1_candidates_on_synthetic,
    export_recovered_daily_handoff,
    fit_masked_imputer,
    predict_and_reconstruct_dataset,
    run_stage1_candidate_step,
)


def _make_hourly_panel(n_series: int = 4, n_days: int = 30, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_series):
        store_id = 1 if i < 2 else 2
        prod_id = 10 + i
        cat_id = 5
        series_id = store_id * 10000 + prod_id
        for d in range(1, n_days + 1):
            dow = d % 7
            hs = np.zeros(24, dtype=float)
            hss = np.zeros(24, dtype=int)
            for hr in range(6, 22):
                hs[hr] = round(0.2 + 0.05 * (hr - 6) + 0.1 * i + float(rng.uniform(0.0, 0.15)), 4)
            if d % 5 == 0:
                hss[14:19] = 1
                hs[14:19] = 0.0
            cnt = int(hss[6:22].sum())
            rows.append(
                {
                    "series_id": series_id,
                    "store_id": store_id,
                    "product_id": prod_id,
                    "city_id": 0,
                    "management_group_id": 0,
                    "first_category_id": cat_id,
                    "second_category_id": 12,
                    "third_category_id": 30,
                    "day": d,
                    "day_of_week": dow,
                    "holiday_flag": int(dow == 6),
                    "activity_flag": int(d % 7 == 0),
                    "discount": 0.9 if d % 7 == 0 else 1.0,
                    "precpt": float(rng.uniform(0.0, 2.0)),
                    "avg_temperature": 22.0,
                    "avg_humidity": 70.0,
                    "avg_wind_level": 2.0,
                    "hours_sale": hs,
                    "hours_stock_status": hss,
                    "stock_hour6_22_cnt": cnt,
                    "sale_amount": float(hs.sum()),
                    "is_clean_day": cnt == 0,
                }
            )
    return pd.DataFrame(rows)


class TestStage1Recovery(unittest.TestCase):
    def test_synthetic_censoring_erases_masked_values_from_lags(self):
        df = _make_hourly_panel(n_series=4, n_days=30, seed=7)
        censored = build_synthetic_censoring_mask(df, seed=42, val_days=(21, 30), pattern_max_day=20)
        masked_rows = censored.loc[censored["has_synthetic_mask"]]
        self.assertGreater(len(masked_rows), 0)

        for row in masked_rows.itertuples(index=False):
            m = np.asarray(row.synthetic_mask_06_21) == 1
            hs_win = np.asarray(row.hours_sale)[6:22]
            hss_win = np.asarray(row.hours_stock_status)[6:22]
            self.assertTrue(np.all(hs_win[m] == 0.0))
            self.assertTrue(np.all(hss_win[m] == 1))
            self.assertFalse(row.is_clean_day)
            self.assertAlmostEqual(row.sale_amount, float(np.sum(row.hours_sale)), places=5)

        hr_frame = build_stage1_hourly_frame(censored, cutoff_day=30)
        sample_row = masked_rows.iloc[0]
        next_day_hr = hr_frame.loc[
            (hr_frame["series_id"] == sample_row["series_id"])
            & (hr_frame["day"] == sample_row["day"] + 1)
            & (hr_frame["hour"] == 6)
        ]
        if not next_day_hr.empty:
            self.assertAlmostEqual(float(next_day_hr["lag_1_daily_sale"].iloc[0]), float(sample_row["sale_amount"]), places=4)

    def test_loo_category_stockout_excludes_self_sku(self):
        df = _make_hourly_panel(n_series=4, n_days=10, seed=11)
        hr_orig = build_stage1_hourly_frame(df, cutoff_day=10)

        altered = df.copy()
        target_mask = (altered["series_id"] == 10010) & (altered["day"] == 3)
        hss_mod = np.asarray(altered.loc[target_mask, "hours_stock_status"].iloc[0]).copy()
        hss_mod[6] = 1 - hss_mod[6]
        idx_pos = altered.index[target_mask][0]
        altered.at[idx_pos, "hours_stock_status"] = hss_mod
        altered.at[idx_pos, "stock_hour6_22_cnt"] = int(hss_mod[6:22].sum())

        hr_alt = build_stage1_hourly_frame(altered, cutoff_day=10)

        self_orig = hr_orig.loc[(hr_orig["series_id"] == 10010) & (hr_orig["day"] == 3) & (hr_orig["hour"] == 6), "loo_cat_stockout_rate"].iloc[0]
        self_alt = hr_alt.loc[(hr_alt["series_id"] == 10010) & (hr_alt["day"] == 3) & (hr_alt["hour"] == 6), "loo_cat_stockout_rate"].iloc[0]
        self.assertAlmostEqual(float(self_orig), float(self_alt), places=6)

        peer_orig = hr_orig.loc[(hr_orig["series_id"] == 10011) & (hr_orig["day"] == 3) & (hr_orig["hour"] == 6), "loo_cat_stockout_rate"].iloc[0]
        peer_alt = hr_alt.loc[(hr_alt["series_id"] == 10011) & (hr_alt["day"] == 3) & (hr_alt["hour"] == 6), "loo_cat_stockout_rate"].iloc[0]
        self.assertNotAlmostEqual(float(peer_orig), float(peer_alt), places=4)

    def test_no_future_leak_in_stage1_fit_and_features(self):
        df = _make_hourly_panel(n_series=4, n_days=25, seed=21)
        cutoff = 18
        altered = df.copy()
        fut = altered["day"] > cutoff
        fut_idx = altered.index[fut]
        altered.loc[fut, "sale_amount"] = 9999.0
        altered.loc[fut, "hours_sale"] = pd.Series(
            [np.full(24, 999.0) for _ in range(int(fut.sum()))], index=fut_idx, dtype=object
        )
        altered.loc[fut, "hours_stock_status"] = pd.Series(
            [np.ones(24, dtype=int) for _ in range(int(fut.sum()))], index=fut_idx, dtype=object
        )
        altered.loc[fut, "stock_hour6_22_cnt"] = 16

        hr1 = build_stage1_hourly_frame(df, cutoff_day=cutoff)
        hr2 = build_stage1_hourly_frame(altered, cutoff_day=cutoff)
        pd.testing.assert_frame_equal(hr1, hr2)

        b1 = fit_masked_imputer(df, cutoff_day=cutoff, algo="ridge", pseudo_rounds=1)
        b2 = fit_masked_imputer(altered, cutoff_day=cutoff, algo="ridge", pseudo_rounds=1)
        rec1, _ = predict_and_reconstruct_dataset(b1, df, cutoff_day=cutoff, use_imputed_train_lags=True)
        rec2, _ = predict_and_reconstruct_dataset(b2, altered, cutoff_day=cutoff, use_imputed_train_lags=True)
        np.testing.assert_allclose(rec1["sale_amount_recovered"], rec2["sale_amount_recovered"])

    def test_all_three_algos_and_synthetic_eval(self):
        df = _make_hourly_panel(n_series=6, n_days=30, seed=33)
        table, best = evaluate_stage1_candidates_on_synthetic(
            df,
            fit_cutoff_day=20,
            val_range=(21, 30),
            algos=("ridge", "xgboost", "random_forest"),
            pseudo_rounds_list=(0, 1),
            cap_percentiles=(99.0,),
        )
        self.assertGreaterEqual(len(table), 3)
        self.assertIn("algo", best)
        self.assertTrue(np.all(np.isfinite(table["rmse"])))
        self.assertTrue(np.all(np.isfinite(table["wpe"])))

        r_ok = Stage1Result("xgboost", rmse=0.1, wpe=0.02)
        r_bad = Stage1Result("ridge", rmse=0.1, wpe=-0.05)
        self.assertTrue(r_ok.passes_wpe_guard)
        self.assertFalse(r_bad.passes_wpe_guard)

    def test_chunked_cache_and_candidate_step(self):
        df = _make_hourly_panel(n_series=4, n_days=30, seed=55)
        cens = build_synthetic_censoring_mask(df, seed=42, val_days=(21, 30), pattern_max_day=20)
        loo = _compute_loo_stockout_matrix(cens)

        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = Path(tmpdir) / "cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            cens.to_parquet(cache_dir / "censored_df.parquet", index=False)
            np.save(cache_dir / "loo_all.npy", loo.astype(np.float32))
            (cache_dir / "meta.json").write_text(
                json.dumps({"fit_cutoff_day": 20, "val_start": 21, "val_end": 30, "seed": 42}),
                encoding="utf-8",
            )
            results_csv = Path(tmpdir) / "results.csv"
            row = run_stage1_candidate_step("ridge", pseudo_rounds=0, cache_dir=cache_dir, results_csv=results_csv)
            self.assertEqual(row["algo"], "ridge")
            self.assertTrue(results_csv.exists())
            _ = run_stage1_candidate_step("ridge", pseudo_rounds=0, cache_dir=cache_dir, results_csv=results_csv)
            self.assertEqual(len(pd.read_csv(results_csv)), 1)

    def test_export_recovered_daily_handoff_contract(self):
        df = _make_hourly_panel(n_series=4, n_days=25, seed=61)
        bundle = fit_masked_imputer(df, cutoff_day=20, algo="ridge", pseudo_rounds=0)
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "recovered_daily_cutoff_20.parquet"
            handoff = export_recovered_daily_handoff(
                bundle, df, cutoff_day=20, output_path=out_path, use_imputed_train_lags=False
            )
            self.assertTrue(out_path.exists())
            expected_cols = [
                "series_id",
                "day",
                "observed_sales",
                "recovered_sales",
                "stockout_hours",
                "is_clean_day",
                "recovery_algorithm",
                "fit_cutoff_day",
            ]
            self.assertEqual(list(handoff.columns), expected_cols)
            self.assertEqual(int(handoff["day"].max()), 20)
            self.assertTrue(np.all(handoff["recovered_sales"] >= handoff["observed_sales"] - 1e-6))


if __name__ == "__main__":
    unittest.main()
