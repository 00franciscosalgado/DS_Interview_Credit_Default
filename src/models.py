"""Model factory, Optuna search spaces and fit() with early stopping.

    lgbm   - LightGBM (main model), native categorical and NaN support.
    logreg - logistic regression baseline: impute, signed log1p, scale, one-hot (fitted on training folds only).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

MODELS = ("lgbm", "logreg")
LGBM_METRIC = {"roc_auc": "auc", "pr_auc": "average_precision"}
MAX_BOOST_ROUNDS = 3000
EARLY_STOPPING_ROUNDS = 100


def signed_log1p(x):
    x = np.asarray(x, dtype=float)
    return np.sign(x) * np.log1p(np.abs(x))


# Search spaces
def suggest_params(trial, model: str, pos_weight: float) -> dict:
    if model == "lgbm":
        return {
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 8, 128, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 12),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 300, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 1.0),
            # imbalance handled by the search: 1 = no weighting, pos_weight = neg/pos (balanced)
            "scale_pos_weight": trial.suggest_categorical("scale_pos_weight", [1.0, round(pos_weight, 3)]),
        }
    if model == "logreg":
        return {
            "C": trial.suggest_float("C", 1e-3, 10.0, log=True),
            "class_weight": trial.suggest_categorical("class_weight", ["none", "balanced"]),
        }
    raise ValueError(f"Unknown model {model!r}; choose from {MODELS}")


def default_params(model: str) -> dict:
    return {"lgbm": {"learning_rate": 0.05, "num_leaves": 31},
            "logreg": {"C": 1.0, "class_weight": "none"}}[model]


# Factory
def build_model(model: str, params: dict, categorical: list[str], random_state: int = 42,
                tune_metric: str = "roc_auc", n_estimators: int | None = None):
    params = dict(params)
    if "class_weight" in params and params["class_weight"] == "none":
        params["class_weight"] = None
    if model == "lgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(objective="binary", n_estimators=n_estimators or MAX_BOOST_ROUNDS,
                              metric=LGBM_METRIC[tune_metric], subsample_freq=1, random_state=random_state,
                              n_jobs=-1, verbose=-1, **params)
    if model == "logreg":
        numeric = make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                FunctionTransformer(signed_log1p, feature_names_out="one-to-one"),
                                StandardScaler())
        pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
                                 ("num", numeric, make_column_selector(dtype_exclude="category"))],
                                verbose_feature_names_out=False)
        return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=3000, **params))])
    raise ValueError(f"Unknown model {model!r}; choose from {MODELS}")


def fit(model: str, est, X_tr: pd.DataFrame, y_tr: pd.Series, X_va: pd.DataFrame | None = None,
        y_va: pd.Series | None = None) -> tuple[object, dict]:
    """Fit; for LightGBM with a validation fold, use early stopping and record the learning curves."""
    info: dict = {"best_iteration": None, "curve": None}
    if model == "lgbm" and X_va is not None:
        import lightgbm as lgb

        rec: dict = {}
        est.fit(X_tr, y_tr, eval_set=[(X_tr, y_tr), (X_va, y_va)], eval_names=["train", "valid"],
                callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, first_metric_only=True, verbose=False),
                           lgb.record_evaluation(rec)])
        metric = next(iter(rec["valid"]))
        info = {"best_iteration": int(est.best_iteration_),
                "curve": {"train": list(rec["train"][metric]), "valid": list(rec["valid"][metric])}}
    else:
        est.fit(X_tr, y_tr)
    return est, info


def feature_importance(model: str, est, feature_names: list[str]) -> pd.Series | None:
    """Gain importance for LightGBM, |coef| for logistic regression."""
    if model == "lgbm":
        return pd.Series(est.booster_.feature_importance(importance_type="gain"), index=feature_names)
    names = est.named_steps["pre"].get_feature_names_out()
    return pd.Series(np.abs(est.named_steps["clf"].coef_[0]), index=names)
