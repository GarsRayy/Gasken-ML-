"""Owner: Bimas — Pemuatan data FreshRetailNet-50K, verifikasi stok, dan sampling.

Blueprint v4.3 Bagian 1, 3, 8, & 10.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from src.config import (
    ARTIFACTS_DIR,
    DATA_DIR,
    EVAL_END_DAY,
    EVAL_START_DAY,
    RECONSTRUCTION_HOURS,
    SAMPLE_SELECTION_MAX_DAY,
    SEED,
    TRAIN_END_DAY,
    TRAIN_START_DAY,
)
from src.splits import assert_no_eval_leak

HF_DATASET_REPO = "Dingdong-Inc/FreshRetailNet-50K"
TRAIN_BASE_DATE = "2024-03-28"
SERIES_ID_STRIDE = 10_000

TRAIN_PARQUET_PATH = DATA_DIR / "train_1_90.parquet"
LOCKED_TEST_PARQUET_PATH = DATA_DIR / "test_91_97_LOCKED.parquet"
SAMPLE_SERIES_IDS_PATH = ARTIFACTS_DIR / "sample_series_ids.parquet"
MINI_SAMPLE_PARQUET_PATH = ARTIFACTS_DIR / "mini_sample_200.parquet"


def _ensure_hf_hub_env() -> None:
    """Nonaktifkan Xet secara default agar unduhan HuggingFace stabil di Windows."""
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def _resolve_hf_dataset_file(filename: str) -> str:
    """Ambil path file lokal (`data/raw/` atau cache HF) dulu; unduh hanya jika belum ada."""
    local_raw = DATA_DIR / "raw" / Path(filename).name
    if local_raw.exists() and local_raw.stat().st_size > 0:
        return str(local_raw)

    _ensure_hf_hub_env()
    from huggingface_hub import hf_hub_download

    try:
        return hf_hub_download(
            repo_id=HF_DATASET_REPO,
            filename=filename,
            repo_type="dataset",
            local_files_only=True,
        )
    except FileNotFoundError:
        return hf_hub_download(
            repo_id=HF_DATASET_REPO,
            filename=filename,
            repo_type="dataset",
        )


def extract_hourly_matrix(df: pd.DataFrame, col: str) -> np.ndarray:
    """Konversi kolom list/array 24-jam menjadi matriks NumPy berukuran (N, 24)."""
    if df.empty:
        return np.empty((0, 24), dtype=float)
    return np.stack(df[col].to_numpy())


def verify_stock_encoding(df: pd.DataFrame) -> None:
    """Verifikasi wajib: sum(hours_stock_status[6:22]) == stock_hour6_22_cnt."""
    if df.empty:
        return
    start, end = RECONSTRUCTION_HOURS[0], RECONSTRUCTION_HOURS[-1] + 1
    try:
        mat = extract_hourly_matrix(df, "hours_stock_status")
        computed = mat[:, start:end].sum(axis=1).astype(np.int64)
        expected = df["stock_hour6_22_cnt"].to_numpy(dtype=np.int64)
        mismatches = int(np.sum(computed != expected))
    except (ValueError, TypeError):
        computed = df["hours_stock_status"].apply(lambda arr: int(np.sum(arr[start:end])))
        mismatches = int((computed != df["stock_hour6_22_cnt"]).sum())
    assert mismatches == 0, (
        f"Ditemukan {mismatches} baris tidak cocok antara hours_stock_status[6:22] "
        "dan stock_hour6_22_cnt. Periksa arti kode & indeks jam sebelum lanjut."
    )


def verify_stock_encoding_arrow(table: pa.Table) -> None:
    """Versi cepat verifikasi stock encoding langsung pada PyArrow Table (4.5M+ baris)."""
    if table.num_rows == 0:
        return
    start, end = RECONSTRUCTION_HOURS[0], RECONSTRUCTION_HOURS[-1] + 1
    hss_col = table["hours_stock_status"].combine_chunks()
    lengths = pc.list_value_length(hss_col).to_numpy()
    assert np.all(lengths == 24), "Terdapat baris dengan panjang hours_stock_status != 24."

    hss_2d = hss_col.values.to_numpy(zero_copy_only=False).reshape(table.num_rows, 24)
    expected = table["stock_hour6_22_cnt"].to_numpy()
    mismatches = int(np.sum(hss_2d[:, start:end].sum(axis=1) != expected))
    assert mismatches == 0, (
        f"Ditemukan {mismatches} baris tidak cocok antara hours_stock_status[6:22] "
        "dan stock_hour6_22_cnt. Periksa arti kode & indeks jam sebelum lanjut."
    )


def compute_stock_availability(hours_stock_status: Sequence[int]) -> np.ndarray:
    """Konversi out-of-stock (1 = habis) ke s_t (1 = tersedia, 0 = habis)."""
    arr = np.asarray(hours_stock_status, dtype=np.int8)
    return 1 - arr


def _compute_standard_arrays(
    store_id: np.ndarray,
    product_id: np.ndarray,
    dt_values: Sequence[str] | pd.Series,
    stock_cnt: np.ndarray,
    base_date: str = TRAIN_BASE_DATE,
) -> Dict[str, np.ndarray]:
    """Hitung array kolom kontrak standar tanpa menyalin kolom list per jam."""
    if len(product_id) > 0:
        max_prod = int(np.max(product_id))
        assert max_prod < SERIES_ID_STRIDE, (
            f"product_id={max_prod} melebihi stride={SERIES_ID_STRIDE}; sesuaikan SERIES_ID_STRIDE."
        )
    series_id = store_id.astype(np.int64) * SERIES_ID_STRIDE + product_id.astype(np.int64)
    dt_parsed = pd.to_datetime(pd.Series(dt_values))
    day = ((dt_parsed - pd.Timestamp(base_date)).dt.days + 1).to_numpy(dtype=np.int16)
    day_of_week = dt_parsed.dt.day_of_week.to_numpy(dtype=np.int8)
    is_clean_day = (np.asarray(stock_cnt) == 0).astype(bool)
    return {
        "series_id": series_id,
        "day": day,
        "day_of_week": day_of_week,
        "is_clean_day": is_clean_day,
    }


def add_standard_columns(
    df: pd.DataFrame,
    base_date: str = TRAIN_BASE_DATE,
) -> pd.DataFrame:
    """Tambahkan kolom kontrak standar (`series_id`, `day`, `day_of_week`, `is_clean_day`)."""
    out = df.copy()
    arrays = _compute_standard_arrays(
        store_id=out["store_id"].to_numpy(),
        product_id=out["product_id"].to_numpy(),
        dt_values=out["dt"],
        stock_cnt=out["stock_hour6_22_cnt"].to_numpy(),
        base_date=base_date,
    )
    if "series_id" not in out.columns:
        out["series_id"] = arrays["series_id"]
    out["day"] = arrays["day"]
    out["day_of_week"] = arrays["day_of_week"]
    out["is_clean_day"] = arrays["is_clean_day"]
    return out.sort_values(["series_id", "day"], kind="mergesort").reset_index(drop=True)


def _safe_qcut_labels(series: pd.Series, q: int) -> pd.Series:
    """Kelompokkan angka kontinu ke kuantil tanpa gagal jika banyak nilai kembar."""
    if series.nunique(dropna=True) <= 1:
        return pd.Series(0, index=series.index, dtype=np.int8)
    binned = pd.qcut(series.rank(method="first"), q=min(q, len(series)), labels=False)
    return binned.fillna(0).astype(np.int8)


def _allocate_proportional_counts(group_sizes: pd.Series, total_target: int) -> pd.Series:
    """Alokasikan kuota sampel secara proporsional (Hamilton/largest-remainder)."""
    total_pop = int(group_sizes.sum())
    if total_target >= total_pop:
        return group_sizes.copy()

    exact = group_sizes * (total_target / total_pop)
    floors = np.floor(exact).astype(int)
    remainder = total_target - int(floors.sum())
    if remainder > 0:
        frac = (exact - floors).sort_values(ascending=False)
        for idx in frac.index[:remainder]:
            floors.loc[idx] += 1
    return floors


def select_stratified_series_ids(
    df: pd.DataFrame,
    n_series: int = 5000,
    max_day: int = SAMPLE_SELECTION_MAX_DAY,
    seed: int = SEED,
) -> pd.Series:
    """Pilih series_id sampel terstratifikasi hanya dari data <= max_day (hari 39).

    Stratifikasi menggunakan kombinasi kategori (`first_category_id`), kuartil volume
    (`sale_amount`), dan tingkat stockout (`stock_hour6_22_cnt > 0`) pada <= max_day.
    """
    sub = df.loc[df["day"] <= max_day]
    if sub.empty:
        raise ValueError(f"Tidak ada data dengan day <= {max_day} untuk sampling.")

    agg_spec: Dict[str, tuple] = {}
    if "first_category_id" in sub.columns:
        agg_spec["category"] = ("first_category_id", "first")
    if "sale_amount" in sub.columns:
        agg_spec["mean_sale"] = ("sale_amount", "mean")
    if "stock_hour6_22_cnt" in sub.columns:
        agg_spec["stockout_rate"] = ("stock_hour6_22_cnt", lambda s: float(np.mean(s > 0)))

    if not agg_spec:
        unique_ids = sub["series_id"].drop_duplicates().sort_values()
        if len(unique_ids) <= n_series:
            return unique_ids.reset_index(drop=True)
        return unique_ids.sample(n=n_series, random_state=seed).sort_values().reset_index(drop=True)

    meta = sub.groupby("series_id", sort=True).agg(**agg_spec).reset_index()
    if len(meta) <= n_series:
        return meta["series_id"].sort_values().reset_index(drop=True)

    strata_parts = []
    if "category" in meta.columns:
        strata_parts.append(meta["category"].astype(str))
    if "mean_sale" in meta.columns:
        strata_parts.append(_safe_qcut_labels(meta["mean_sale"], q=4).astype(str))
    if "stockout_rate" in meta.columns:
        strata_parts.append(_safe_qcut_labels(meta["stockout_rate"], q=3).astype(str))

    meta["stratum"] = strata_parts[0]
    for part in strata_parts[1:]:
        meta["stratum"] = meta["stratum"] + "_" + part

    counts = meta["stratum"].value_counts().sort_index()
    quotas = _allocate_proportional_counts(counts, n_series)

    rng = np.random.default_rng(seed)
    chosen_ids = []
    for stratum, take_n in quotas.items():
        if take_n <= 0:
            continue
        pool = meta.loc[meta["stratum"] == stratum, "series_id"].to_numpy()
        if take_n >= len(pool):
            chosen_ids.append(pool)
        else:
            picked = rng.choice(pool, size=int(take_n), replace=False)
            chosen_ids.append(picked)

    result = np.sort(np.concatenate(chosen_ids))
    return pd.Series(result, name="series_id")


def inspect_train_data_quality(train_df: pd.DataFrame) -> Dict[str, object]:
    """Catat statistik verifikasi dataset pada data latih (tanpa menyentuh eval 91-97)."""
    assert_no_eval_leak(train_df, day_col="day")
    return {
        "n_rows": int(len(train_df)),
        "n_series": int(train_df["series_id"].nunique()),
        "n_stores": int(train_df["store_id"].nunique()),
        "n_unique_skus": int(train_df["product_id"].nunique()),
        "day_min": int(train_df["day"].min()),
        "day_max": int(train_df["day"].max()),
        "discount_min": float(train_df["discount"].min()),
        "discount_max": float(train_df["discount"].max()),
        "discount_gt_1_rows": int((train_df["discount"] > 1.0).sum()),
        "clean_days_pct": float(train_df["is_clean_day"].mean() * 100.0),
    }


def _standardize_arrow_table(
    parquet_path: str | Path,
    expected_days: Tuple[int, int],
    base_date: str = TRAIN_BASE_DATE,
) -> pa.Table:
    """Baca Parquet dengan PyArrow, verifikasi stok, dan urutkan berdasar (series_id, day)."""
    table = pq.read_table(parquet_path)
    verify_stock_encoding_arrow(table)

    arrays = _compute_standard_arrays(
        store_id=table["store_id"].to_numpy(),
        product_id=table["product_id"].to_numpy(),
        dt_values=table["dt"].to_pandas(),
        stock_cnt=table["stock_hour6_22_cnt"].to_numpy(),
        base_date=base_date,
    )
    min_d, max_d = int(arrays["day"].min()), int(arrays["day"].max())
    assert (min_d, max_d) == expected_days, (
        f"Rentang hari tidak sesuai: ditemukan ({min_d}, {max_d}), diharapkan {expected_days}."
    )

    for col_name, arr in arrays.items():
        if col_name in table.column_names:
            idx = table.column_names.index(col_name)
            table = table.set_column(idx, col_name, pa.array(arr))
        else:
            table = table.append_column(col_name, pa.array(arr))

    sort_idx = np.lexsort((arrays["day"], arrays["series_id"]))
    return table.take(sort_idx)


def prepare_and_lock_datasets(
    n_sample_series: int = 5000,
    n_mini_series: int = 200,
    seed: int = SEED,
    force_rebuild: bool = False,
) -> Dict[str, object]:
    """Unduh FreshRetailNet-50K, kunci hari 91-97, dan ekspor sampel <= hari 39."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    scalar_cols = [
        "series_id",
        "store_id",
        "product_id",
        "first_category_id",
        "day",
        "sale_amount",
        "stock_hour6_22_cnt",
        "discount",
        "is_clean_day",
    ]

    if (
        not force_rebuild
        and TRAIN_PARQUET_PATH.exists()
        and LOCKED_TEST_PARQUET_PATH.exists()
        and SAMPLE_SERIES_IDS_PATH.exists()
        and MINI_SAMPLE_PARQUET_PATH.exists()
    ):
        train_meta_df = pd.read_parquet(TRAIN_PARQUET_PATH, columns=scalar_cols)
        return {
            "summary": inspect_train_data_quality(train_meta_df),
            "train_path": str(TRAIN_PARQUET_PATH),
            "locked_test_path": str(LOCKED_TEST_PARQUET_PATH),
            "sample_ids_path": str(SAMPLE_SERIES_IDS_PATH),
            "mini_sample_path": str(MINI_SAMPLE_PARQUET_PATH),
            "reused_existing": True,
        }

    raw_train = _resolve_hf_dataset_file("data/train.parquet")
    raw_eval = _resolve_hf_dataset_file("data/eval.parquet")

    # Kunci test 91-97 langsung ke disk tanpa mengembalikan/membuka isinya ke pipeline
    eval_table = _standardize_arrow_table(raw_eval, expected_days=(EVAL_START_DAY, EVAL_END_DAY))
    pq.write_table(eval_table, LOCKED_TEST_PARQUET_PATH, compression="snappy")
    del eval_table

    train_table = _standardize_arrow_table(raw_train, expected_days=(TRAIN_START_DAY, TRAIN_END_DAY))
    pq.write_table(train_table, TRAIN_PARQUET_PATH, compression="snappy")

    train_scalar_df = train_table.select(scalar_cols).to_pandas()
    assert_no_eval_leak(train_scalar_df, day_col="day")

    # Buat sampel terstratifikasi (wajib <= hari 39)
    sample_ids = select_stratified_series_ids(
        train_scalar_df, n_series=n_sample_series, max_day=SAMPLE_SELECTION_MAX_DAY, seed=seed
    )
    sample_ids.to_frame().to_parquet(SAMPLE_SERIES_IDS_PATH, index=False)

    # Buat mini_sample (200 deret) sebagai subset terstratifikasi dari sample_ids
    sample_sub = train_scalar_df.loc[train_scalar_df["series_id"].isin(sample_ids)]
    mini_ids = select_stratified_series_ids(
        sample_sub, n_series=n_mini_series, max_day=SAMPLE_SELECTION_MAX_DAY, seed=seed
    )
    mini_mask = pc.is_in(train_table["series_id"], value_set=pa.array(mini_ids.to_numpy(dtype=np.int64)))
    mini_table = train_table.filter(mini_mask)
    pq.write_table(mini_table, MINI_SAMPLE_PARQUET_PATH, compression="snappy")

    return {
        "summary": inspect_train_data_quality(train_scalar_df),
        "n_sample_series": int(len(sample_ids)),
        "n_mini_series": int(len(mini_ids)),
        "n_mini_rows": int(mini_table.num_rows),
        "train_path": str(TRAIN_PARQUET_PATH),
        "locked_test_path": str(LOCKED_TEST_PARQUET_PATH),
        "sample_ids_path": str(SAMPLE_SERIES_IDS_PATH),
        "mini_sample_path": str(MINI_SAMPLE_PARQUET_PATH),
        "reused_existing": False,
    }


def load_train_dataset(
    path: Path = TRAIN_PARQUET_PATH,
    sample_ids_path: Optional[Path] = None,
    max_day: Optional[int] = None,
    columns: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Muat dataset latih (hari 1-90) dengan proteksi anti-leakage hari 91-97."""
    if max_day is not None:
        assert max_day < EVAL_START_DAY, f"max_day={max_day} tidak boleh menyentuh eval >= {EVAL_START_DAY}."

    day_table = pq.read_table(path, columns=["day"])
    if day_table.num_rows > 0:
        max_file_day = int(pc.max(day_table["day"]).as_py())
        assert max_file_day < EVAL_START_DAY, (
            f"Data bocor ke test final! Ditemukan day={max_file_day} >= {EVAL_START_DAY}."
        )

    read_cols = list(columns) if columns is not None else None
    if read_cols is not None:
        for req in ("day", "series_id"):
            if req not in read_cols:
                read_cols.append(req)

    filters = []
    if max_day is not None:
        filters.append(("day", "<=", int(max_day)))
    if sample_ids_path is not None:
        ids = pd.read_parquet(sample_ids_path)["series_id"].tolist()
        filters.append(("series_id", "in", ids))

    table = pq.read_table(path, columns=read_cols, filters=filters or None)
    df = table.to_pandas()
    assert_no_eval_leak(df, day_col="day")
    return df.reset_index(drop=True)


def load_locked_test_dataset(allow_final_test: bool = False) -> pd.DataFrame:
    """Muat data uji terkunci (91-97); dilarang keras sebelum fase Test Final."""
    if not allow_final_test:
        raise PermissionError(
            "test_91_97_LOCKED.parquet terkunci! Hanya boleh dibuka SATU KALI di Test Final "
            "dengan allow_final_test=True setelah model & kalibrasi terkunci."
        )
    return pd.read_parquet(LOCKED_TEST_PARQUET_PATH)
