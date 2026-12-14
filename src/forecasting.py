"""Leakage-safe Stage 2 fold tuning, candidate fitting, and lead-time forecasting."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from time import perf_counter
from typing import Any, Dict
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, PolynomialFeatures
from sklearn.metrics import mean_squared_error
from src.config import MAX_TUNING_TRIALS, SEED, TUNING_FOLDS
from src.features import build_features, build_training_examples
from src.leakage_tests import assert_target_within_cutoff

META = {"series_id", "origin_day", "target_day", "target", "is_clean_day"}


@dataclass
class TuningSpec:
    algorithm: str
    max_trials: int = MAX_TUNING_TRIALS
    seed: int = SEED
    use_log1p: bool = False


def _design_columns(frame: pd.DataFrame):
    cols = [c for c in frame if c not in META]
    cats = [c for c in cols if frame[c].dtype == object or isinstance(frame[c].dtype, pd.CategoricalDtype)]
    nums = [c for c in cols if c not in cats]
    return cols, nums, cats


def _prepare_xy(frame, columns):
    X = frame.reindex(columns=columns).copy()
    for c in columns:
        if X[c].dtype == object or isinstance(X[c].dtype, pd.CategoricalDtype):
            X[c] = X[c].astype("string").fillna("missing").astype(str)
        else:
            X[c] = pd.to_numeric(X[c], errors="coerce")
    return X


def _sk_model(algorithm, params, num, cat, seed):
    # Fit all imputers, encoders and scaling in training fold only.
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
        *(([("scale", StandardScaler())] if algorithm == "ridge" else [])),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
    ])
    pre = ColumnTransformer([("num", numeric, num), ("cat", categorical, cat)])
    if algorithm == "ridge":
        estimator = Ridge(alpha=float(params.get("alpha", 1.0)), solver="lsqr")
    elif algorithm == "random_forest":
        estimator = RandomForestRegressor(
            n_estimators=int(params.get("n_estimators", 100)),
            max_depth=int(params.get("max_depth", 12)),
            min_samples_leaf=int(params.get("min_samples_leaf", 5)),
            max_features=float(params.get("max_features", 0.7)),
            max_samples=float(params.get("max_samples", 0.5)),
            n_jobs=-1, random_state=seed,
        )
    else:
        raise ValueError(algorithm)
    return Pipeline([("preprocess", pre), ("model", estimator)])


class Stage2Model:
    """Serializable model with fold-only fitted preprocessing and category vocabulary."""
    def __init__(self, algorithm, params, seed=SEED, use_log1p=False):
        self.algorithm = algorithm
        self.params = dict(params)
        self.seed = seed
        self.use_log1p = use_log1p

    def fit(self, frame: pd.DataFrame):
        cols, nums, cats = _design_columns(frame)
        self.columns, self.numerical, self.categorical = cols, nums, cats
        X = _prepare_xy(frame, cols)
        y = pd.to_numeric(frame.target, errors="raise").to_numpy(dtype=float)
        if not np.isfinite(y).all() or (y < 0).any():
            raise ValueError("Targets must be nonnegative and finite")
        fit_target = np.log1p(y) if self.use_log1p else y
        if self.algorithm == "xgboost":
            from xgboost import XGBRegressor
            self.category_levels = {}
            for c in cats:
                self.category_levels[c] = sorted(X[c].unique().tolist())
                X[c] = pd.Categorical(X[c], categories=self.category_levels[c])
            # Early stopping uses the last 7 days inside the fit window;
            # finally refit the complete fit window with chosen n_estimators.
            base = dict(n_estimators=int(self.params.get("n_estimators", 300)),
                        learning_rate=float(self.params.get("learning_rate", .05)),
                        max_depth=int(self.params.get("max_depth", 5)),
                        min_child_weight=float(self.params.get("min_child_weight", 5)),
                        subsample=float(self.params.get("subsample", .8)),
                        colsample_bytree=float(self.params.get("colsample_bytree", .8)),
                        reg_alpha=float(self.params.get("reg_alpha", .01)),
                        reg_lambda=float(self.params.get("reg_lambda", 1)),
                        tree_method="hist", enable_categorical=True, n_jobs=2,
                        random_state=self.seed)
            target_days = frame.target_day.to_numpy(dtype=int)
            val_mask = target_days >= (target_days.max() - 6)
            if val_mask.any() and (~val_mask).sum() >= 20 and not self.params.get("skip_early_stopping"):
                trial = XGBRegressor(**base, early_stopping_rounds=100)
                trial.fit(X.loc[~val_mask], fit_target[~val_mask],
                          eval_set=[(X.loc[val_mask], fit_target[val_mask])], verbose=False)
                best = getattr(trial, "best_iteration", None)
                if best is not None:
                    base["n_estimators"] = min(int(best) + 1, 5000)
            self.model = XGBRegressor(**base)
            self.model.fit(X, fit_target, verbose=False)
        else:
            self.model = _sk_model(self.algorithm, self.params, nums, cats, self.seed)
            self.model.fit(X, fit_target)
        return self

    def predict(self, frame):
        X = _prepare_xy(frame, self.columns)
        if self.algorithm == "xgboost":
            for c, levels in self.category_levels.items():
                X[c] = pd.Categorical(X[c], categories=levels)
        prediction = np.asarray(self.model.predict(X), dtype=float)
        if self.use_log1p:
            prediction = np.expm1(np.clip(prediction, -30, 30))
        return np.clip(prediction, 0, None)
