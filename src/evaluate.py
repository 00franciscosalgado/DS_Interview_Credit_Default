"""Step 4 - load the registered model + test data, evaluate once on the held-out test set, log metrics and plots.

Metrics are reported at four thresholds: 0.5 (naive) and the three chosen on out-of-fold training
predictions (f1 / cost / recall). The operating threshold gives the headline test_precision/recall/f1.
The registered model version is tagged with the headline test metrics.

Usage (local):
    python src/evaluate.py --model_input outputs/runs/v2/registered --test_data outputs/runs/v2/test \
        --evaluation_output outputs/runs/v2/evaluation --model_dir outputs/runs/v2/model
"""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

import plots
from features import to_model_frame
from metrics import ranking_metrics, threshold_metrics
from utils import mlflow_run, read_json, resolve_file, setup_tracking, write_json


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_input", type=str, required=True,
                   help="Folder with registered.json (preferred) or an MLflow model folder")
    p.add_argument("--test_data", type=str, required=True, help="Input folder containing test.csv")
    p.add_argument("--evaluation_output", type=str, required=True, help="Output folder for metrics/plots")
    p.add_argument("--model_dir", type=str, default=None,
                   help="Optional fallback: the MLflow model folder, used if the registry download fails")
    return p.parse_args()


def load_model_folder(args) -> tuple[Path, dict | None]:
    src = Path(args.model_input)
    if (src / "MLmodel").exists():
        return src, None
    reg = read_json(src / "registered.json")
    uri = f"models:/{reg['name']}/{reg['version']}"
    setup_tracking()
    try:
        local = Path(mlflow.artifacts.download_artifacts(artifact_uri=uri, dst_path=tempfile.mkdtemp()))
        print(f"Loaded registered model {uri}")
        return local, reg
    except Exception as e:  # registry unavailable -> fall back to the step input
        if not args.model_dir:
            raise
        print(f"WARNING: could not download {uri} ({e}); falling back to {args.model_dir}")
        return Path(args.model_dir), reg


def explain(model_name: str, est, X: pd.DataFrame, y: pd.Series, sink: plots.FigureSink) -> pd.Series:
    if model_name == "lgbm":  # exact TreeSHAP via LightGBM's native pred_contrib
        contrib = est.predict(X, pred_contrib=True)
        return plots.shap_plots(np.asarray(contrib)[:, :-1], X, sink)
    from sklearn.inspection import permutation_importance

    Xs = X.sample(min(len(X), 3000), random_state=0)
    ys = y.loc[Xs.index]
    r = permutation_importance(est, Xs, ys, scoring="roc_auc", n_repeats=5, random_state=0, n_jobs=-1)
    imp = pd.Series(r.importances_mean, index=X.columns)
    sink(plots.feature_importance(imp, "Permutation importance (drop in test ROC-AUC)",
                                  err=pd.Series(r.importances_std, index=X.columns)), "permutation_importance")
    return imp.sort_values(ascending=False)


def main():
    args = parse_args()
    out = Path(args.evaluation_output)
    out.mkdir(parents=True, exist_ok=True)
    model_dir, reg = load_model_folder(args)
    meta = read_json(model_dir / "feature_meta.json")
    th = read_json(model_dir / "thresholds.json")
    model_name = meta.get("model", "lgbm")
    tags = {"feature_version": meta["feature_version"], "model": model_name}

    with mlflow_run("evaluate", tags):
        est = mlflow.sklearn.load_model(str(model_dir))
        test_df = pd.read_csv(resolve_file(args.test_data, "test.csv"))
        X, y = to_model_frame(test_df, meta)
        p = est.predict_proba(X)[:, 1]

        thresholds = th["thresholds"]
        op = th["operating"]
        results = {f"test_{k}": v for k, v in ranking_metrics(y, p).items()}
        for name, t in {"0.5": 0.5, **thresholds}.items():
            for k, v in threshold_metrics(y, p, t, th["cost_fn"], th["cost_fp"]).items():
                results[f"test_t{name}_{k}"] = v
        for k in ("precision", "recall", "f1", "flagged_rate", "cost_per_client", "tp", "fp", "fn", "tn"):
            results[f"test_{k}"] = results[f"test_t{op}_{k}"]
        results["operating_threshold"] = th["operating_threshold"]
        mlflow.log_metrics({k.replace("t0.5", "t050"): float(v) for k, v in results.items()})

        print(f"[{meta['feature_version']}/{model_name}] TEST  ROC-AUC={results['test_roc_auc']:.4f}  "
              f"PR-AUC={results['test_pr_auc']:.4f}  Brier={results['test_brier']:.4f}")
        print(f"  operating threshold {op}={th['operating_threshold']:.2f}: recall={results['test_recall']:.3f} "
              f"precision={results['test_precision']:.3f} f1={results['test_f1']:.3f} "
              f"flagged={results['test_flagged_rate']:.1%}")
        table = pd.DataFrame({name: threshold_metrics(y, p, t, th["cost_fn"], th["cost_fp"])
                              for name, t in {"0.5": 0.5, **thresholds}.items()}).T
        cols = ["threshold", "recall", "precision", "f1", "flagged_rate", "tp", "fn", "fp"]
        print(table[cols].round(3).to_string())

        sink = plots.FigureSink(out)
        sink(plots.roc_pr(y, p, thresholds, op), "roc_pr_curves")
        sink(plots.confusion_matrices(y, p, thresholds, op), "confusion_matrices")
        sink(plots.calibration(y, p), "calibration")
        imp = explain(model_name, est, X, y, sink)

        write_json({**results, "feature_version": meta["feature_version"], "model": model_name,
                    "registered": reg, "thresholds": thresholds, "operating": op}, out / "metrics.json")
        table.to_csv(out / "threshold_table.csv")
        imp.to_frame("importance").to_csv(out / "feature_importance_test.csv")
        pd.DataFrame({"y": y, "proba": p, "pred_operating": (p >= th["operating_threshold"]).astype(int)}).to_csv(
            out / "test_predictions.csv", index=False)

        if reg:  # tag the registered model version with its test performance
            try:
                client = mlflow.MlflowClient()
                for k in ("test_roc_auc", "test_pr_auc", "test_recall", "test_precision", "test_f1"):
                    client.set_model_version_tag(reg["name"], reg["version"], k, f"{results[k]:.4f}")
            except Exception as e:
                print(f"WARNING: could not tag model version ({e})")


if __name__ == "__main__":
    main()
