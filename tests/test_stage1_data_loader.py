"""Unit test kontrak data loader & anti-leakage Tahap 1 (Owner: Bimas)."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

from src.data_loader import (
    add_standard_columns,
    load_locked_test_dataset,
    load_train_dataset,
    select_stratified_series_ids,
    verify_stock_encoding,
    verify_stock_encoding_arrow,
)


class TestStage1DataLoader(unittest.TestCase):
    def test_add_standard_columns_and_sorting(self):
        raw = pd.DataFrame(
            {
                "store_id": [2, 1, 1],
                "product_id": [5, 3, 3],
                "dt": ["2024-03-28", "2024-03-29", "2024-03-28"],
                "stock_hour6_22_cnt": [0, 3, 0],
            }
        )
        out = add_standard_columns(raw)
        self.assertEqual(list(out["series_id"]), [10003, 10003, 20005])
        self.assertEqual(list(out["day"]), [1, 2, 1])
        self.assertEqual(list(out["is_clean_day"]), [True, False, True])
        self.assertEqual(list(out["day_of_week"]), [3, 4, 3])  # 2024-03-28 = Kamis (3)

    def test_stratified_sampling_ignores_days_after_39(self):
        rows = []
        rng = np.random.default_rng(7)
        for sid in range(1, 31):
            cat = sid % 3
            for d in [1, 15, 39, 40, 70]:
                rows.append(
                    {
                        "series_id": sid,
                        "day": d,
                        "first_category_id": cat,
                        "sale_amount": float(rng.uniform(0.1, 5.0)) + cat,
                        "stock_hour6_22_cnt": int(rng.integers(0, 5)),
                    }
                )
        df = pd.DataFrame(rows)
        altered = df.copy()
        future_mask = altered["day"] > 39
        altered.loc[future_mask, "sale_amount"] = 9999.0
        altered.loc[future_mask, "stock_hour6_22_cnt"] = 16
        altered.loc[future_mask, "first_category_id"] = 99

        ids_raw = select_stratified_series_ids(df, n_series=12, max_day=39, seed=42)
        ids_alt = select_stratified_series_ids(altered, n_series=12, max_day=39, seed=42)

        self.assertEqual(len(ids_raw), 12)
        pd.testing.assert_series_equal(ids_raw, ids_alt)

    def test_verify_stock_encoding_arrow_and_pandas(self):
        good_hours = [0] * 24
        good_hours[6] = 1
        good_hours[21] = 1
        df = pd.DataFrame({"hours_stock_status": [good_hours], "stock_hour6_22_cnt": [2]})
        verify_stock_encoding(df)
        verify_stock_encoding_arrow(pa.Table.from_pandas(df))

        bad_df = pd.DataFrame({"hours_stock_status": [good_hours], "stock_hour6_22_cnt": [1]})
        with self.assertRaises(AssertionError):
            verify_stock_encoding(bad_df)
        with self.assertRaises(AssertionError):
            verify_stock_encoding_arrow(pa.Table.from_pandas(bad_df))

    def test_locked_test_guard_and_train_eval_leak_guard(self):
        with self.assertRaises(PermissionError):
            load_locked_test_dataset(allow_final_test=False)

        with tempfile.TemporaryDirectory() as tmpdir:
            bad_path = Path(tmpdir) / "bad_train.parquet"
            pd.DataFrame({"series_id": [1, 1], "day": [90, 91]}).to_parquet(bad_path, index=False)
            with self.assertRaises(AssertionError):
                load_train_dataset(path=bad_path)


if __name__ == "__main__":
    unittest.main()
