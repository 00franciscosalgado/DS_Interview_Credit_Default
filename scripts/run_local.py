"""Run the full pipeline locally (same scripts as the Azure ML pipeline): preprocess -> train -> register -> evaluate.

Each (feature version, model, tune metric) combination gets its own folder under outputs/runs/<tag>/ and its
own MLflow runs in the local tracking store (./mlruns; browse with `mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db`).
A comparison of every finished run is written to outputs/runs/comparison.{csv,png} at the end.

Usage (from the project root):
    python scripts/run_local.py --versions v1 v2 v3 --n_trials 10          # quick smoke run
    python scripts/run_local.py --versions v2 --n_trials 50 --tune_metric pr_auc
    python scripts/run_local.py --versions v2 --model logreg                 # interpretable baseline
    python scripts/run_local.py --versions v2 --drop_protected               # fairness variant (no SEX/MARRIAGE/AGE)
    python scripts/run_local.py --versions v3 --drop_no_gain --n_trials 50   # prune features with no validation gain
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--raw_data", default=str(ROOT / "data" / "raw" / "credit_default.csv"))
    p.add_argument("--versions", nargs="+", default=["v1", "v2", "v3"], choices=["v1", "v2", "v3"])
    p.add_argument("--model", default="lgbm", choices=["lgbm", "logreg"])
    p.add_argument("--tune_metric", default="roc_auc", choices=["roc_auc", "pr_auc"])
    p.add_argument("--n_trials", type=int, default=10)
    p.add_argument("--cv_folds", type=int, default=5)
    p.add_argument("--feature_selection", default="auto", help="true | false | auto (= true for v2/v3)")
    p.add_argument("--operating_threshold", default="recall", choices=["recall", "cost", "f1"])
    p.add_argument("--target_recall", type=float, default=0.80)
    p.add_argument("--cost_fn", type=float, default=5.0)
    p.add_argument("--cost_fp", type=float, default=1.0)
    p.add_argument("--drop_protected", action="store_true", help="Fairness variant: remove SEX / MARRIAGE / AGE")
    p.add_argument("--drop_no_gain", action="store_true",
                   help="Drop features with no significant permutation gain on the CV validation folds")
    p.add_argument("--no_gain_se", type=float, default=1.0, help="drop if mean gain - no_gain_se * SE <= 0")
    p.add_argument("--model_name", default="credit-default")
    p.add_argument("--out", default=str(ROOT / "outputs" / "runs"))
    return p.parse_args()


def step(script: str, **kwargs) -> None:
    cmd = [sys.executable, str(SRC / script)] + [x for k, v in kwargs.items() for x in (f"--{k}", str(v))]
    print(f"\n$ {' '.join(Path(c).name if i < 2 else c for i, c in enumerate(cmd))}", flush=True)
    env = {**os.environ, "MLFLOW_DISABLE_AGENT_HINT": "1", "PYTHONWARNINGS": "ignore"}
    subprocess.run(cmd, check=True, cwd=ROOT, env=env)


def main():
    a = parse_args()
    for v in a.versions:
        tag = (f"{v}_{a.model}_{a.tune_metric}" + ("_noprot" if a.drop_protected else "")
               + ("_nogain" if a.drop_no_gain else ""))
        d = Path(a.out) / tag
        fs = a.feature_selection if a.feature_selection != "auto" else str(v != "v1").lower()
        t0 = time.time()
        print(f"\n{'=' * 90}\n {tag}\n{'=' * 90}")
        step("preprocess.py", raw_data=a.raw_data, train_data=d / "train", test_data=d / "test", feature_version=v,
             drop_protected=str(a.drop_protected).lower())
        step("train.py", train_data=d / "train", model_output=d / "model", report_output=d / "train_report",
             model=a.model, tune_metric=a.tune_metric, n_trials=a.n_trials, cv_folds=a.cv_folds,
             feature_selection=fs, operating_threshold=a.operating_threshold, target_recall=a.target_recall,
             cost_fn=a.cost_fn, cost_fp=a.cost_fp, drop_no_gain=str(a.drop_no_gain).lower(), no_gain_se=a.no_gain_se)
        step("register.py", model_input=d / "model", registered_output=d / "registered", model_name=a.model_name)
        step("evaluate.py", model_input=d / "registered", test_data=d / "test", evaluation_output=d / "evaluation",
             model_dir=d / "model")
        print(f"[{tag}] done in {time.time() - t0:.0f}s -> {d}")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "compare_runs.py"), "--runs", a.out], check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
