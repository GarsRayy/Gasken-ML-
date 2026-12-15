"""Unit test Stage 3 (daily censored model, store holdout fine-tuning, FastAPI, dan Streamlit UI)."""

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.daily_censored import (
    build_daily_censored_flag,
    fine_tune_store_with_holdout,
    train_daily_censored_model,
    validate_daily_model_vs_hourly_agg,
)


class TestStage3AndWeb(unittest.TestCase):
    def _make_hourly_df(self, n_days: int = 90) -> pd.DataFrame:
        rng = np.random.default_rng(42)
        rows = []
        for sid in (10001, 10002):
            for day in range(1, n_days + 1):
                hours_sale = rng.uniform(0.1, 1.0, size=24).tolist()
                hours_oos = [0] * 24
                if day % 5 == 0:
                    hours_oos[12] = 1
                rows.append(
                    {
                        "series_id": sid,
                        "store_id": 1,
                        "first_category_id": 2,
                        "day": day,
                        "day_of_week": (day - 1) % 7,
                        "sale_amount": float(sum(hours_sale)),
                        "hours_sale": hours_sale,
                        "hours_stock_status": hours_oos,
                        "stock_hour6_22_cnt": int(sum(hours_oos[6:22])),
                        "is_clean_day": sum(hours_oos[6:22]) == 0,
                        "stok_akhir": 0 if sum(hours_oos[6:22]) > 0 else 5,
                    }
                )
        return pd.DataFrame(rows)

    def test_daily_censored_model_and_validation(self):
        df = self._make_hourly_df(90)
        flags = build_daily_censored_flag(df)
        self.assertEqual(int(flags.sum()), int((df["day"] % 5 == 0).sum()))

        bundle = train_daily_censored_model(df, cutoff_day=79, algorithm="ridge", params={"alpha": 1.0})
        self.assertFalse(bundle["include_substitution"])
        val = validate_daily_model_vs_hourly_agg(bundle, hourly_df=df, eval_start=80, eval_end=90)
        self.assertGreater(val["n_rows"], 0)
        self.assertTrue(np.isfinite(val["rmse"]))

        ft = fine_tune_store_with_holdout(
            df.loc[df["day"] <= 40],
            global_model=bundle["model"],
            holdout_days=7,
            history_col="sale_amount",
            include_substitution=False,
        )
        self.assertIn(ft["selected_source"], ("local_finetuned", "global_champion"))
        self.assertTrue(np.isfinite(ft["rmse_global"]))
        self.assertTrue(np.isfinite(ft["rmse_local"]))

    def test_fastapi_health_and_summary(self):
        from fastapi.testclient import TestClient
        from app.backend_fastapi import app

        client = TestClient(app)
        r = client.get("/health")
        self.assertEqual(r.status_code, 200)
        payload = r.json()
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["blueprint"], "v4.3")

        r_sum = client.get("/summary")
        self.assertEqual(r_sum.status_code, 200)
        if Path("artifacts/final_eval/final_eval_summary.json").exists():
            self.assertTrue(payload["champion_ready"])
            self.assertIsNotNone(r_sum.json()["final_eval_summary"])

        ex_dir = Path(__file__).resolve().parent.parent / "examples"
        if payload["champion_ready"] and (ex_dir / "demo_hourly_2stage.parquet").exists():
            with open(ex_dir / "demo_hourly_2stage.parquet", "rb") as fh:
                rh = client.post("/upload/hourly", files={"file": ("demo_hourly_2stage.parquet", fh, "application/octet-stream")})
            self.assertEqual(rh.status_code, 200)
            self.assertEqual(rh.json()["mode"], "hourly_two_stage")

            with open(ex_dir / "demo_daily_censored.csv", "rb") as fd:
                rd = client.post("/upload/daily", files={"file": ("demo_daily_censored.csv", fd, "text/csv")})
            self.assertEqual(rd.status_code, 200)
            self.assertEqual(rd.json()["mode"], "daily_censored_standalone")

            with open(ex_dir / "demo_store_finetune.csv", "rb") as ff:
                rf = client.post("/finetune/store?holdout_days=7", files={"file": ("demo_store_finetune.csv", ff, "text/csv")})
            self.assertEqual(rf.status_code, 200)
            self.assertIn(rf.json()["selected_source"], ("local_finetuned", "global_champion"))

    def test_streamlit_app_renders_without_error(self):
        from streamlit.testing.v1 import AppTest

        app_path = Path(__file__).resolve().parent.parent / "app" / "frontend_streamlit.py"
        at = AppTest.from_file(app_path, default_timeout=60)
        at.run()
        self.assertFalse(at.exception, f"Streamlit exception: {at.exception}")


if __name__ == "__main__":
    unittest.main()
