"""Collect every finished run under outputs/runs/<tag>/ and write a comparison table + plot.

Works on local runs, and on Azure ML runs downloaded into the same layout
(`az ml job download` of the train_report / evaluation outputs).

Usage:  python scripts/compare_runs.py --runs outputs/runs
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import plots  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="outputs/runs")
    runs = Path(p.parse_args().runs)
    rows = []
    for d in sorted(x for x in runs.iterdir() if x.is_dir()):
        ev, cv = d / "evaluation" / "metrics.json", d / "train_report" / "cv_metrics.json"
        if not (ev.exists() and cv.exists()):
            continue
        e, c = json.loads(ev.read_text()), json.loads(cv.read_text())
        rows.append({"run": d.name, "operating": e["operating"], "operating_threshold": e["operating_threshold"],
                     **{k: c[k] for k in c if k.startswith("cv_") and k.endswith(("_mean", "_std"))},
                     **{k: e.get(k) for k in ("test_roc_auc", "test_pr_auc", "test_brier", "test_recall",
                                              "test_precision", "test_f1",
                                              "test_flagged_rate")},
                     "n_features": len(json.loads((d / "model" / "feature_meta.json").read_text())["features"])
                     if (d / "model" / "feature_meta.json").exists() else None})
    if not rows:
        print(f"No finished runs in {runs}")
        return
    df = pd.DataFrame(rows)
    df.to_csv(runs / "comparison.csv", index=False)
    # Selection rule: pick the winner on the CV mean (training data only); the test columns are a one-off check.
    df = df.sort_values("cv_roc_auc_mean", ascending=False)
    cols = ["run", "n_features", "cv_roc_auc_mean", "cv_roc_auc_std", "cv_pr_auc_mean", "test_roc_auc",
            "test_pr_auc", "test_recall", "test_precision", "test_flagged_rate",
            "operating_threshold"]
    print("\n" + df[[c for c in cols if c in df]].round(4).to_string(index=False))
    fig = plots.version_comparison(df)
    fig.savefig(runs / "comparison.png")
    print(f"\nWrote {runs / 'comparison.csv'} and {runs / 'comparison.png'}")


if __name__ == "__main__":
    main()
