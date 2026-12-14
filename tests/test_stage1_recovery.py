"""Unit test kontrak Tahap 1 pada sampel riil FreshRetailNet-50K (Owner: Bimas)."""

import unittest

import numpy as np
import pandas as pd

from src.config import ARTIFACTS_DIR
from src.recovery import (
    Stage1Result,
    build_stage1_hourly_frame,
    build_synthetic_censoring_mask,
    evaluate_stage1_candidates_on_synthetic,
    fit_masked_imputer,
    predict_and_reconstruct_dataset,
)

MINI_SAMPLE_PATH = ARTIFACTS_DIR / "mini_sample_200.parquet"


def _load_real_hourly_sample(n_series: int = 6, max_day: int = 30) -> pd.DataFrame:
    df = pd.read_parquet(MINI_SAMPLE_PATH)
    sub = df.loc[df["day"] <= max_day].copy()
    # Pastikan menyertakan pasangan SKU yang berbagi (store_id, first_category_id) untuk uji LOO
    peer_groups = sub.groupby(["store_id", "first_category_id"])["series_id"].nunique()
    shared_pairs = peer_groups[peer_groups >= 2].index.tolist()
    chosen: list[int] = []
    if shared_pairs:
        st, cat = shared_pairs[0]
        pair_ids = sorted(
            sub.loc[(sub["store_id"] == st) & (sub["first_category_id"] == cat), "series_id"].unique()
        )
        chosen.extend(pair_ids[:2])
    for sid in sorted(sub["series_id"].unique()):
        if sid not in chosen:
            chosen.append(int(sid))
        if len(chosen) >= n_series:
            break
    return sub.loc[sub["series_id"].isin(chosen)].sort_values(["series_id", "day"]).reset_index(drop=True)


@unittest.skipUnless(MINI_SAMPLE_PATH.exists(), "Membutuhkan artifacts/mini_sample_200.parquet (jalankan --prepare)")
class TestStage1Recovery(unittest.TestCase):
    def test_synthetic_censoring_erases_masked_values_from_lags(self):
        df = _load_real_hourly_sample(n_series=6, max_day=30)
        censored = build_synthetic_censoring_mask(df, seed=42, val_days=(21, 30), pattern_max_day=20)
        masked_rows = censored.loc[censored["has_synthetic_mask"]]
        self.assertGreater(len(masked_rows), 0)

        # Pastikan nilai yang di-mask hilang dari hours_sale, sale_amount, dan stock_hour6_22_cnt
        for row in masked_rows.itertuples(index=False):
            m = np.asarray(row.synthetic_mask_06_21) == 1
            hs_win = np.asarray(row.hours_sale)[6:22]
            hss_win = np.asarray(row.hours_stock_status)[6:22]
            self.assertTrue(np.all(hs_win[m] == 0.0))
            self.assertTrue(np.all(hss_win[m] == 1))
            self.assertFalse(row.is_clean_day)
            self.assertAlmostEqual(row.sale_amount, float(np.sum(row.hours_sale)), places=5)

        # Pastikan lag pada hari berikutnya (d+1) membaca sale_amount tersensor, bukan ground truth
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
        df = _load_real_hourly_sample(n_series=6, max_day=10)
        peer_groups = df.groupby(["store_id", "first_category_id"])["series_id"].unique()
        pair = next(ids for ids in peer_groups if len(ids) >= 2)
        sku_self, sku_peer = int(pair[0]), int(pair[1])

        hr_orig = build_stage1_hourly_frame(df, cutoff_day=10)

        altered = df.copy()
        target_mask = (altered["series_id"] == sku_self) & (altered["day"] == 3)
        hss_mod = np.asarray(altered.loc[target_mask, "hours_stock_status"].iloc[0]).copy()
        hss_mod[6] = 1 - hss_mod[6]
        idx_pos = altered.index[target_mask][0]
        altered.at[idx_pos, "hours_stock_status"] = hss_mod
        altered.at[idx_pos, "stock_hour6_22_cnt"] = int(hss_mod[6:22].sum())

        hr_alt = build_stage1_hourly_frame(altered, cutoff_day=10)

        # LOO rate milik SKU itu sendiri di hari 3 jam 6 TIDAK boleh berubah
        self_orig = hr_orig.loc[(hr_orig["series_id"] == sku_self) & (hr_orig["day"] == 3) & (hr_orig["hour"] == 6), "loo_cat_stockout_rate"].iloc[0]
        self_alt = hr_alt.loc[(hr_alt["series_id"] == sku_self) & (hr_alt["day"] == 3) & (hr_alt["hour"] == 6), "loo_cat_stockout_rate"].iloc[0]
        self.assertAlmostEqual(float(self_orig), float(self_alt), places=6)

        # LOO rate milik SKU peer (toko & kategori sama) di hari 3 jam 6 HARUS berubah
        peer_orig = hr_orig.loc[(hr_orig["series_id"] == sku_peer) & (hr_orig["day"] == 3) & (hr_orig["hour"] == 6), "loo_cat_stockout_rate"].iloc[0]
        peer_alt = hr_alt.loc[(hr_alt["series_id"] == sku_peer) & (hr_alt["day"] == 3) & (hr_alt["hour"] == 6), "loo_cat_stockout_rate"].iloc[0]
        self.assertNotAlmostEqual(float(peer_orig), float(peer_alt), places=4)

    def test_no_future_leak_in_stage1_fit_and_features(self):
        df = _load_real_hourly_sample(n_series=4, max_day=25)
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
        df = _load_real_hourly_sample(n_series=8, max_day=30)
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


if __name__ == "__main__":
    unittest.main()
