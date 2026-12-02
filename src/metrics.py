"""Classification metrics and decision thresholds.

Thresholds are chosen on out-of-fold training predictions:
    f1     - max F1 of the default class
    cost   - min cost_fn * FN + cost_fp * FP (default 5:1)
    recall - highest threshold that still reaches target_recall (default 0.80)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

SCORERS = {"roc_auc": roc_auc_score, "pr_auc": average_precision_score}


def confusion_at(y: np.ndarray, p: np.ndarray, t: float) -> dict:
    pred = p >= t
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    tn = int(np.sum(~pred & (y == 0)))
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def threshold_metrics(y, p, t: float, cost_fn: float = 5.0, cost_fp: float = 1.0) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    c = confusion_at(y, p, t)
    precision = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0.0
    recall = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"threshold": float(t), "precision": precision, "recall": recall, "f1": f1,
            "specificity": c["tn"] / (c["tn"] + c["fp"]) if c["tn"] + c["fp"] else 0.0,
            "flagged_rate": float(np.mean(p >= t)),
            "cost_per_client": (cost_fn * c["fn"] + cost_fp * c["fp"]) / len(y), **c}


def ranking_metrics(y, p) -> dict:
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "brier": brier_score_loss(y, p), "log_loss": log_loss(y, np.clip(p, 1e-7, 1 - 1e-7))}


def threshold_curve(y, p, cost_fn: float = 5.0, cost_fp: float = 1.0,
                    grid: np.ndarray | None = None) -> pd.DataFrame:
    grid = np.round(np.linspace(0.01, 0.99, 197), 4) if grid is None else grid
    return pd.DataFrame([threshold_metrics(y, p, t, cost_fn, cost_fp) for t in grid])


def select_thresholds(y, p, cost_fn: float = 5.0, cost_fp: float = 1.0,
                      target_recall: float = 0.80) -> tuple[dict, pd.DataFrame]:
    curve = threshold_curve(y, p, cost_fn, cost_fp)
    t_f1 = curve.loc[curve["f1"].idxmax(), "threshold"]
    t_cost = curve.loc[curve["cost_per_client"].idxmin(), "threshold"]
    ok = curve[curve["recall"] >= target_recall]
    t_recall = ok["threshold"].max() if len(ok) else curve["threshold"].min()
    return {"f1": float(t_f1), "cost": float(t_cost), "recall": float(t_recall)}, curve
