"""Cleaning + feature engineering for the UCI credit card default dataset.

Single source of truth used by preprocess.py (and importable from the notebooks).
Every function here is row-wise (no statistics learned from the data), so it is safe to apply
before or after the train/test split without leakage.

Feature versions:
    v1 - minimal: the 23 raw features, SEX/EDUCATION/MARRIAGE declared categorical.
    v2 - engineered: undocumented category codes merged, PAY_2..PAY_6 re-encoded as "higher = worse"
         (PAY_0 kept raw), month-offset payment/bill features, utilization / delay summaries.
    v3 - statistical / temporal: v2 + 6-month statistics, trends, momentum and streaks.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TARGET_RAW = "default payment next month"
TARGET = "default"
ID_COL = "ID"

CATEGORICAL = ["SEX", "EDUCATION", "MARRIAGE"]
PROTECTED = ["SEX", "MARRIAGE", "AGE"]  # restricted in credit decisions in many jurisdictions
PAY_STATUS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]  # Sep -> Apr
HIST_PAY = PAY_STATUS[1:]  # Aug -> Apr (PAY_0 is coded differently and kept raw)
BILL_AMT = [f"BILL_AMT{i}" for i in range(1, 7)]  # Sep -> Apr
PAY_AMT = [f"PAY_AMT{i}" for i in range(1, 7)]  # Sep -> Apr
RAW_FEATURES = ["LIMIT_BAL", *CATEGORICAL, "AGE", *PAY_STATUS, *BILL_AMT, *PAY_AMT]

VERSIONS = ("v1", "v2", "v3")


# Cleaning (shared by every version, applied before the split)
def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Rename target, drop ID, drop exact duplicate rows. Returns (clean_df, stats)."""
    df = df.rename(columns={TARGET_RAW: TARGET})
    missing = set(RAW_FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Input is missing expected columns: {sorted(missing)}")
    n_in = len(df)
    df = df.drop(columns=[ID_COL], errors="ignore")[RAW_FEATURES + [TARGET]]
    # Exact duplicates (features and target identical) are dropped; rows with identical features but a
    # different target are kept (real clients; label noise).
    df = df.drop_duplicates().reset_index(drop=True)
    stats = {"rows_in": n_in, "rows_out": len(df), "duplicates_dropped": n_in - len(df),
             "n_missing": int(df.isna().sum().sum()), "default_rate": float(df[TARGET].mean())}
    return df, stats


# Feature blocks
def merge_undocumented_codes(df: pd.DataFrame) -> pd.DataFrame:
    """EDUCATION 0/5/6 -> 4 (others); MARRIAGE 0 -> 3 (others)."""
    out = df.copy()
    out["EDUCATION"] = out["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    out["MARRIAGE"] = out["MARRIAGE"].replace({0: 3})
    return out


def pay_encoding(df: pd.DataFrame) -> pd.DataFrame:
    """PAY_2..PAY_6 -> DELAY_k = max(code, 0) (higher = worse) + flags for the two undocumented
    'not late' codes (-2 no consumption, 0 revolving) + history aggregates. PAY_0 is not touched."""
    f = pd.DataFrame(index=df.index)
    for c in HIST_PAY:
        k = c.split("_")[1]
        f[f"DELAY_{k}"] = df[c].clip(lower=0)
        f[f"NOCONS_{k}"] = (df[c] == -2).astype(int)
        f[f"REVOLV_{k}"] = (df[c] == 0).astype(int)
    delay = f[[f"DELAY_{c.split('_')[1]}" for c in HIST_PAY]].to_numpy()  # Aug -> Apr
    late = delay > 0
    f["n_late_hist"] = late.sum(axis=1)
    f["max_delay_hist"] = delay.max(axis=1)
    f["recency_late_hist"] = np.where(late.any(axis=1), late.argmax(axis=1) + 1, 0)  # 1 = Aug ... 5 = Apr, 0 = never
    f["n_nocons_hist"] = f[[c for c in f if c.startswith("NOCONS_")]].sum(axis=1)
    f["n_revolv_hist"] = f[[c for c in f if c.startswith("REVOLV_")]].sum(axis=1)
    f["sep_worse_than_hist"] = (df["PAY_0"].clip(lower=0) > f["max_delay_hist"]).astype(int)
    return f


def offset_features(df: pd.DataFrame) -> pd.DataFrame:
    """Assumption: the payment made in month k (PAY_AMT_k) settles the statement of month k+1 (BILL_AMT_{k+1}).
    Ratios are NaN when that bill is <= 0 (nothing to pay); LightGBM handles NaN natively."""
    f = pd.DataFrame(index=df.index)
    for k in range(1, 6):
        bill = df[f"BILL_AMT{k + 1}"]
        paid = df[f"PAY_AMT{k}"]
        f[f"pay_ratio_{k}"] = (paid / bill.where(bill > 0)).clip(0, 2)
        f[f"unpaid_{k}"] = bill - paid
    ratios = f[[f"pay_ratio_{k}" for k in range(1, 6)]]
    f["pay_ratio_mean"] = ratios.mean(axis=1)
    f["pay_ratio_min"] = ratios.min(axis=1)
    f["n_full_paid"] = (ratios >= 1).sum(axis=1)
    f["n_token_paid"] = (ratios < 0.1).sum(axis=1)
    f["n_no_bill"] = ratios.isna().sum(axis=1)
    f["unpaid_mean_over_limit"] = f[[f"unpaid_{k}" for k in range(1, 6)]].mean(axis=1) / df["LIMIT_BAL"]
    return f


def summary_features(df: pd.DataFrame) -> pd.DataFrame:
    """Simple risk summaries from the EDA (section 9)."""
    f = pd.DataFrame(index=df.index)
    f["utilization_sep"] = (df["BILL_AMT1"] / df["LIMIT_BAL"]).clip(-1, 3)
    f["months_delayed"] = (df[PAY_STATUS] > 0).sum(axis=1)
    f["max_delay"] = df[PAY_STATUS].max(axis=1).clip(lower=0)
    return f


def _slope(m: np.ndarray) -> np.ndarray:
    """Least-squares slope per row; columns must be in chronological order."""
    t = np.arange(m.shape[1]) - (m.shape[1] - 1) / 2
    return (m - m.mean(axis=1, keepdims=True)) @ t / (t**2).sum()


def _longest_run(mask: np.ndarray) -> np.ndarray:
    best = np.zeros(mask.shape[0], dtype=int)
    cur = np.zeros(mask.shape[0], dtype=int)
    for j in range(mask.shape[1]):
        cur = np.where(mask[:, j], cur + 1, 0)
        best = np.maximum(best, cur)
    return best


def _trailing_run(mask: np.ndarray) -> np.ndarray:
    """Length of the run that ends at the last (most recent) column."""
    run = np.zeros(mask.shape[0], dtype=int)
    alive = np.ones(mask.shape[0], dtype=bool)
    for j in range(mask.shape[1] - 1, -1, -1):
        alive &= mask[:, j]
        run += alive
    return run


def stat_features(df: pd.DataFrame) -> pd.DataFrame:
    """v3: 6-month statistics, trends, momentum and streaks (all chronological Apr -> Sep)."""
    f = pd.DataFrame(index=df.index)
    limit = df["LIMIT_BAL"].to_numpy(dtype=float)
    series = {
        "bill": df[BILL_AMT[::-1]].to_numpy(dtype=float),
        "payamt": df[PAY_AMT[::-1]].to_numpy(dtype=float),
        "delay": df[PAY_STATUS[::-1]].clip(lower=0).to_numpy(dtype=float),
        "util": df[BILL_AMT[::-1]].to_numpy(dtype=float) / limit[:, None],
    }
    for name, m in series.items():
        mean = m.mean(axis=1)
        std = m.std(axis=1)
        f[f"{name}_mean"] = mean
        f[f"{name}_std"] = std
        f[f"{name}_min"] = m.min(axis=1)
        f[f"{name}_max"] = m.max(axis=1)
        f[f"{name}_cv"] = np.where(np.abs(mean) > 1e-9, std / np.abs(mean), 0.0)  # volatility
        f[f"{name}_slope"] = _slope(m)                                            # trend
        f[f"{name}_recent_minus_old"] = m[:, 3:].mean(axis=1) - m[:, :3].mean(axis=1)  # Jul-Sep vs Apr-Jun
        f[f"{name}_last_minus_first"] = m[:, -1] - m[:, 0]                        # momentum Sep - Apr
    # money momentum relative to the credit limit (comparable across clients)
    for name in ("bill", "payamt"):
        for c in (f"{name}_slope", f"{name}_recent_minus_old", f"{name}_last_minus_first"):
            f[f"{c}_over_limit"] = f[c] / limit
    bill = series["bill"]
    f["n_bill_increases"] = (np.diff(bill, axis=1) > 0).sum(axis=1)
    f["n_util_over_90"] = (series["util"] > 0.9).sum(axis=1)
    late = series["delay"] > 0
    f["longest_late_streak"] = _longest_run(late)
    f["current_late_streak"] = _trailing_run(late)
    # token-payment streak over the 5 aligned (payment, bill) pairs, chronological
    ratios = offset_features(df)[[f"pay_ratio_{k}" for k in range(5, 0, -1)]].to_numpy()
    token = np.nan_to_num(ratios, nan=1.0) < 0.1
    f["longest_token_streak"] = _longest_run(token)
    f["current_token_streak"] = _trailing_run(token)
    return f


# Version assembly
def build_features(df: pd.DataFrame, version: str) -> pd.DataFrame:
    """Cleaned frame (RAW_FEATURES + TARGET) -> model frame for the given feature version (TARGET kept last)."""
    if version not in VERSIONS:
        raise ValueError(f"version must be one of {VERSIONS}, got {version!r}")
    y = df[TARGET]
    if version == "v1":
        X = df[RAW_FEATURES].copy()
    else:
        base = merge_undocumented_codes(df[RAW_FEATURES])
        # PAY_2..PAY_6 raw codes are fully represented by DELAY_k + NOCONS_k + REVOLV_k -> dropped
        base = base.drop(columns=HIST_PAY)
        blocks = [base, pay_encoding(df), offset_features(df), summary_features(df)]
        if version == "v3":
            blocks.append(stat_features(df))
        X = pd.concat(blocks, axis=1)
    X = X.replace([np.inf, -np.inf], np.nan)
    return pd.concat([X, y], axis=1)


def category_levels(train: pd.DataFrame) -> dict[str, list[int]]:
    """Category levels learned from the train split only (stored in feature_meta.json)."""
    return {c: sorted(int(v) for v in train[c].dropna().unique()) for c in CATEGORICAL if c in train}


def to_model_frame(df: pd.DataFrame, meta: dict) -> tuple[pd.DataFrame, pd.Series | None]:
    """Apply feature_meta.json: select feature columns in order and set categorical dtypes.
    Unseen category codes become NaN (handled by the models)."""
    X = df[meta["features"]].copy()
    for c, levels in meta["categories"].items():
        X[c] = pd.Categorical(X[c], categories=levels)
    y = df[TARGET].astype(int) if TARGET in df.columns else None
    return X, y
