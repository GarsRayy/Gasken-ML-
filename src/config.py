"""Konstanta dan konfigurasi global proyek (Blueprint v4.3).

Menjaga agar seluruh tim (Bimas, Awi, Garis) menggunakan seed, split waktu,
dan aturan fitur yang 100% identik.
"""

from pathlib import Path

# Root proyek & direktori standar
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

# Reproducibility
SEED = 42
FINALIST_SEEDS = (42, 101, 202, 303, 404)

# Definisi waktu dataset (FreshRetailNet-50K: train 1..90, eval 91..97)
TRAIN_START_DAY = 1
TRAIN_END_DAY = 90
EVAL_START_DAY = 91
EVAL_END_DAY = 97

# Sampling terstratifikasi untuk pengembangan (wajib <= hari 39)
SAMPLE_SELECTION_MAX_DAY = 39

# Protokol Split Waktu: (fit_cutoff_day, eval_start_day, eval_end_day)
TUNING_FOLDS = (
    (39, 40, 49),  # Fold 1
    (49, 50, 59),  # Fold 2
    (59, 60, 69),  # Fold 3
)
SELECTION_WINDOW = (69, 70, 79)     # Pilih champion
CALIBRATION_WINDOW = (79, 80, 90)   # Kalibrasi conformal
TEST_WINDOW = (79, 91, 97)          # Dibuka SATU kali; model dari fit <= 79

# Parameter Pemulihan (Tahap 1) & Forecasting (Tahap 2)
RECONSTRUCTION_HOURS = tuple(range(6, 22))  # Indeks jam 06 s.d. 21
HORIZONS = tuple(range(1, 8))             # h = 1..7
MAX_LAG_ROLLING_DAYS = 14                 # Maksimal 14 hari karena riwayat Fold 1 pendek
STAGE1_MAX_WPE_ABS = 0.03                 # Syarat |WPE| <= 3% pada synthetic censoring
MAX_TUNING_TRIALS = 50                    # Anggaran adil per algoritma
XGB_EARLY_STOPPING_DAYS = 7               # 7 hari terakhir di dalam window latih
XGB_MAX_ESTIMATORS = 5000
XGB_EARLY_STOPPING_ROUNDS = 100

# Kalibrasi Conformal
CONFORMAL_QUANTILES = (0.15, 0.50, 0.85)  # Nominal coverage P15-P85 = 70%
CONFORMAL_SCALE_EPS = 1.0                 # Konstanta kecil c pada sqrt(y_hat + c)

# Algoritma utama sesuai modul IF25-31020
MAIN_ALGORITHMS = ("ridge", "xgboost", "random_forest")
