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
    poly_degree = int(params.get("poly_degree", 1)) if algorithm == "ridge" else 1
    main_lags = [
        c for c in ("lag_1", "lag_2", "lag_3", "lag_7", "roll_mean_3", "roll_mean_7", "roll_mean_14")
        if c in num
    ]
    transformers = []
    if algorithm == "ridge" and poly_degree == 2 and main_lags:
        other_num = [c for c in num if c not in main_lags]
        poly_pipe = Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("scale", StandardScaler()),
        ])
        transformers.append(("num_poly", poly_pipe, main_lags))
        if other_num:
            other_pipe = Pipeline([
                ("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
                ("scale", StandardScaler()),
            ])
            transformers.append(("num_other", other_pipe, other_num))
    else:
        numeric = Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
            *(([("scale", StandardScaler())] if algorithm == "ridge" else [])),
        ])
        transformers.append(("num", numeric, num))

    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
    ])
    transformers.append(("cat", categorical, cat))
    pre = ColumnTransformer(transformers)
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
                        tree_method="hist", enable_categorical=True, n_jobs=-1,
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


def _search_space(algorithm, seed, count):
    rng = np.random.default_rng(seed)
    for i in range(count):
        if algorithm == "ridge":
            yield {
                "alpha": float(np.exp(rng.uniform(np.log(.001), np.log(1000)))),
                "poly_degree": int(rng.choice([1, 2])),
            }
        elif algorithm == "random_forest":
            yield {"n_estimators": int(rng.integers(100, 501)),
                   "max_depth": int(rng.integers(8, 25)),
                   "min_samples_leaf": int(rng.integers(5, 201)),
                   "max_features": float(rng.uniform(.3, 1)),
                   "max_samples": float(rng.uniform(.1, .7))}
        elif algorithm == "xgboost":
            yield {"learning_rate": float(rng.uniform(.01, .1)),
                   "max_depth": int(rng.integers(3, 11)),
                   "min_child_weight": int(rng.integers(1, 101)),
                   "subsample": float(rng.uniform(.6, 1)),
                   "colsample_bytree": float(rng.uniform(.6, 1)),
                   "reg_alpha": float(np.exp(rng.uniform(np.log(.001), np.log(10)))),
                   "reg_lambda": float(np.exp(rng.uniform(np.log(.001), np.log(10)))),
                   "n_estimators": 1000}
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")


def _truth_at_window(raw, prediction, start, end):
    truth = raw.loc[raw.day.between(start, end), ["series_id", "day", "sale_amount"]].rename(
        columns={"day": "target_day", "sale_amount": "target"})
    return prediction.merge(truth, on=["series_id", "target_day"], how="inner", validate="many_to_one")


def forecast_origin(model, raw, origin, history_col="sale_amount", include_substitution=True):
    f = build_features(raw, origin, history_col=history_col,
                       include_substitution=include_substitution)
    if f.empty:
        return f
    output = f[["series_id", "origin_day", "horizon_day", "target_day"]].copy()
    output["prediction"] = model.predict(f)
    return output


def _fold_eval(raw, cutoff, start, end, model, history_col, include_substitution, cached_fold_eval=None):
    # Only origins whose complete future target is in requested window;
    # target 40..49 may be evaluated with origins 39..42, etc.
    if cached_fold_eval is not None:
        eval_feats, truth_clean = cached_fold_eval
        pred_df = eval_feats[["series_id", "origin_day", "horizon_day", "target_day"]].copy()
        pred_df["prediction"] = model.predict(eval_feats)
        joined = pred_df.merge(truth_clean, on=["series_id", "target_day"], how="inner", validate="many_to_one")
        if joined.empty:
            raise ValueError("No clean-day evaluation labels available")
        return float(np.sqrt(mean_squared_error(joined.target, joined.prediction))), joined

    predictions = []
    for origin in range(start - 1, end - 6):
        if origin < cutoff:
            continue
        pred = forecast_origin(model, raw.loc[raw.day.le(origin)], origin,
                               history_col=history_col, include_substitution=include_substitution)
        if not pred.empty:
            predictions.append(pred.loc[pred.target_day.between(start, end)])
    if not predictions:
        raise ValueError(f"No scored origins for window {start}..{end}")
    joined = _truth_at_window(raw, pd.concat(predictions, ignore_index=True), start, end)
    if "is_clean_day" in raw:
        clean = raw[["series_id", "day", "is_clean_day"]].rename(columns={"day": "target_day"})
        joined = joined.merge(clean, on=["series_id", "target_day"], how="left")
        joined = joined.loc[joined.is_clean_day.eq(True)]
    if joined.empty:
        raise ValueError("No clean-day evaluation labels available")
    return float(np.sqrt(mean_squared_error(joined.target, joined.prediction))), joined


def run_fair_tuning(train_df: pd.DataFrame, spec: TuningSpec,
                    history_col="sale_amount", target_col="sale_amount",
                    clean_only=False, include_substitution=True,
                    recovered_by_cutoff=None) -> Dict[str, Any]:
    """Run up to 50 trials across three chronological folds; never read days >=91.

    Input must contain valid daily labels through 69, but no test days.
    The returned best parameters are selected via 1-SE simplicity rule.
    """
    if not 1 <= spec.max_trials <= MAX_TUNING_TRIALS:
        raise ValueError("max_trials must be between 1 and 50")
    if train_df.empty or train_df.day.max() > 90:
        raise ValueError("Tuning cannot receive final test or empty data")
    if not set(["series_id", "day", "sale_amount"]).issubset(train_df):
        raise ValueError("Need daily training data with sale_amount")
    if recovered_by_cutoff is not None:
        missing = {c for c, _, _ in TUNING_FOLDS} - set(recovered_by_cutoff)
        if missing:
            raise ValueError(f"Missing recovered handoff cutoffs: {sorted(missing)}")

    # Precompute deterministic per-fold training examples & eval features ONCE across all trials
    fold_cache = {}
    for fold, (cutoff, start, end) in enumerate(TUNING_FOLDS, 1):
        fold_data = train_df
        if recovered_by_cutoff is not None:
            rec = recovered_by_cutoff[cutoff]
            if rec.day.max() > cutoff:
                raise ValueError("Recovery handoff contains days after its fit cutoff")
            if not {"series_id", "day", "recovered_sales"}.issubset(rec):
                raise ValueError("Recovery handoff missing contract columns")
            fold_data = train_df.merge(rec[["series_id", "day", "recovered_sales"]],
                                       on=["series_id", "day"], how="left", validate="one_to_one")
            if fold_data.loc[fold_data.day.le(cutoff), "recovered_sales"].isna().any():
                raise ValueError("Incomplete recovered daily handoff")
            fold_data["recovered_sales"] = fold_data["recovered_sales"].fillna(fold_data.sale_amount)

        training = build_training_examples(fold_data, cutoff, history_col=history_col,
                                           target_col=target_col, clean_only=clean_only,
                                           include_substitution=include_substitution)
        if training.empty:
            raise ValueError("No training examples")
        assert_target_within_cutoff(training, cutoff)

        feat_parts = []
        for origin in range(start - 1, end - 6):
            if origin < cutoff:
                continue
            f_part = build_features(fold_data.loc[fold_data.day.le(origin)], origin,
                                    history_col=history_col, include_substitution=include_substitution)
            if not f_part.empty:
                feat_parts.append(f_part.loc[f_part.target_day.between(start, end)])
        if not feat_parts:
            raise ValueError(f"No scored origins for window {start}..{end}")
        eval_feats = pd.concat(feat_parts, ignore_index=True)

        truth_clean = fold_data.loc[fold_data.day.between(start, end), ["series_id", "day", "sale_amount"]].rename(
            columns={"day": "target_day", "sale_amount": "target"}
        )
        if "is_clean_day" in fold_data:
            clean_flags = fold_data[["series_id", "day", "is_clean_day"]].rename(columns={"day": "target_day"})
            truth_clean = truth_clean.merge(clean_flags, on=["series_id", "target_day"], how="left")
            truth_clean = truth_clean.loc[truth_clean.is_clean_day.eq(True)].copy()
        fold_cache[fold] = (cutoff, start, end, training, (eval_feats, truth_clean))

    logs, candidates = [], []
    for i, params in enumerate(_search_space(spec.algorithm, spec.seed, spec.max_trials)):
        scores = []
        for fold, (cutoff, start, end, training, cached_eval) in fold_cache.items():
            model = Stage2Model(spec.algorithm, params, spec.seed, spec.use_log1p).fit(training)
            score, _ = _fold_eval(None, cutoff, start, end, model,
                                  history_col, include_substitution, cached_fold_eval=cached_eval)
            scores.append(score)
            logs.append({"trial": i + 1, "fold": fold, "cutoff": cutoff,
                         "eval_start": start, "eval_end": end,
                         "rmse": score, "algorithm": spec.algorithm,
                         "log1p": spec.use_log1p, "parameters": str(params)})
        candidates.append((params, float(np.mean(scores)), float(np.std(scores, ddof=1) / np.sqrt(len(scores)))))
    best = min(candidates, key=lambda x: x[1])
    threshold = best[1] + best[2]
    # Complexity proxy: favor shallower / simpler models inside the 1-SE boundary.
    def complexity(p):
        if spec.algorithm == "ridge":
            return int(p.get("poly_degree", 1)) * 1000.0 - float(np.log10(max(p["alpha"], 1e-6)))
        if spec.algorithm == "random_forest":
            return p["max_depth"] * p["n_estimators"] / max(p["min_samples_leaf"], 1)
        return p["max_depth"] * p["n_estimators"]
    selected = min((c for c in candidates if c[1] <= threshold), key=lambda c: complexity(c[0]))
    return {"algorithm": spec.algorithm, "best_params": selected[0],
            "best_mean_rmse": best[1], "selected_mean_rmse": selected[1],
            "one_se_threshold": threshold, "trials": pd.DataFrame(logs),
            "n_trials": len(candidates), "seed": spec.seed}


def train_cumulative_leadtime_model(train_df: pd.DataFrame, lead_time_days: int,
                                    spec: TuningSpec, cutoff=79,
                                    history_col="sale_amount", target_col="sale_amount",
                                    params=None) -> Dict[str, Any]:
    """Fit separate lead-time total model; horizons/targets cannot exceed cutoff."""
    if not 1 <= lead_time_days <= 7 or cutoff > 90:
        raise ValueError("Invalid lead time or test-day cutoff")
    df = build_training_examples(train_df, cutoff, history_col=history_col,
                                 target_col=target_col, lead_time_days=lead_time_days)
    df = df.loc[df.horizon_day.le(lead_time_days)]
    full = df.groupby(["series_id", "origin_day"]).filter(lambda part: len(part) == lead_time_days)
    if full.empty:
        raise ValueError("No complete lead-time target windows")
    totals = full.groupby(["series_id", "origin_day"], as_index=False).target.sum()
    inputs = full.loc[full.horizon_day.eq(1)].drop(columns="target").merge(
        totals, on=["series_id", "origin_day"], validate="one_to_one")
    assert int((inputs.origin_day + lead_time_days).max()) <= cutoff
    model = Stage2Model(spec.algorithm, params or next(_search_space(spec.algorithm, spec.seed, 1)),
                        spec.seed, spec.use_log1p).fit(inputs)
    return {"model": model, "lead_time_days": lead_time_days, "fit_cutoff": cutoff,
            "n_training_rows": len(inputs)}
