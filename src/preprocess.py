"""Step 1 - load raw CSV, clean, stratified train/test split, build the feature version.

The split happens before feature engineering and uses a fixed seed, so every version is tested on the same clients.

Outputs:
    <train_data>/train.csv, <train_data>/feature_meta.json
    <test_data>/test.csv,   <test_data>/feature_meta.json

Usage (local):
    python src/preprocess.py --raw_data data/raw/credit_default.csv --train_data outputs/runs/v2/train \
        --test_data outputs/runs/v2/test --feature_version v2
"""
from __future__ import annotations

import argparse
from pathlib import Path

import mlflow
import pandas as pd
from sklearn.model_selection import train_test_split

from features import CATEGORICAL, PROTECTED, TARGET, VERSIONS, build_features, category_levels, clean
from utils import mlflow_run, resolve_file, write_json


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--raw_data", type=str, required=True, help="Input: raw CSV file (or folder containing it)")
    p.add_argument("--train_data", type=str, required=True, help="Output folder for train.csv")
    p.add_argument("--test_data", type=str, required=True, help="Output folder for test.csv")
    p.add_argument("--feature_version", type=str, default="v2", choices=VERSIONS)
    p.add_argument("--test_size", type=float, default=0.2)
    p.add_argument("--random_state", type=int, default=42)
    p.add_argument("--drop_protected", type=str, default="false",
                   help="true = remove SEX / MARRIAGE / AGE (attributes restricted in credit decisions)")
    return p.parse_args()


def main():
    args = parse_args()
    raw_path = resolve_file(args.raw_data)

    with mlflow_run("preprocess", {"feature_version": args.feature_version}):
        df, stats = clean(pd.read_csv(raw_path))
        print(f"Loaded {raw_path.name}: {stats}")

        train, test = train_test_split(df, test_size=args.test_size, stratify=df[TARGET],
                                       random_state=args.random_state)
        train = build_features(train.reset_index(drop=True), args.feature_version)
        test = build_features(test.reset_index(drop=True), args.feature_version)
        drop_protected = str(args.drop_protected).lower() in ("1", "true", "yes", "y")
        if drop_protected:  # fairness variant: same split / features, minus the protected attributes
            train, test = train.drop(columns=PROTECTED), test.drop(columns=PROTECTED)

        features = [c for c in train.columns if c != TARGET]
        meta = {
            "feature_version": args.feature_version,
            "protected_dropped": drop_protected,
            "target": TARGET,
            "features": features,
            "categories": {c: v for c, v in category_levels(train).items() if c in features and c in CATEGORICAL},
            "n_train": len(train), "n_test": len(test),
            "train_default_rate": float(train[TARGET].mean()), "test_default_rate": float(test[TARGET].mean()),
            "random_state": args.random_state, "test_size": args.test_size,
            **{f"clean_{k}": v for k, v in stats.items()},
        }
        for folder, frame, name in [(args.train_data, train, "train.csv"), (args.test_data, test, "test.csv")]:
            Path(folder).mkdir(parents=True, exist_ok=True)
            frame.to_csv(Path(folder) / name, index=False)
            write_json(meta, Path(folder) / "feature_meta.json")

        mlflow.log_params({"feature_version": args.feature_version, "test_size": args.test_size,
                           "random_state": args.random_state, "n_features": len(features)})
        mlflow.log_metrics({"rows_in": stats["rows_in"], "duplicates_dropped": stats["duplicates_dropped"],
                            "n_train": len(train), "n_test": len(test),
                            "train_default_rate": meta["train_default_rate"],
                            "test_default_rate": meta["test_default_rate"]})
        mlflow.log_dict(meta, "feature_meta.json")
        print(f"[{args.feature_version}] {len(features)} features | train {train.shape} | test {test.shape} | "
              f"default rate train {meta['train_default_rate']:.3%} / test {meta['test_default_rate']:.3%}")


if __name__ == "__main__":
    main()
