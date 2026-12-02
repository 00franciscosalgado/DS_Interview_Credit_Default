"""Step 3 - register the trained model (MLflow model folder + thresholds/feature metadata) in the model registry.

Azure ML: registers in the workspace model registry (MLflow tracking is pre-configured inside the job).
Local:    registers in the local SQLite MLflow registry under ./mlruns.

Writes <registered_output>/registered.json = {name, version, ...} which evaluate.py uses to load the
*registered* model. Evaluate then tags that model version with its test metrics.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import mlflow

from utils import mlflow_run, read_json, write_json


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_input", type=str, required=True, help="MLflow model folder produced by train.py")
    p.add_argument("--registered_output", type=str, required=True, help="Output folder for registered.json")
    p.add_argument("--model_name", type=str, default="credit-default")
    return p.parse_args()


def main():
    args = parse_args()
    model_dir = Path(args.model_input)
    meta = read_json(model_dir / "feature_meta.json")
    cv = read_json(model_dir / "cv_metrics.json")
    th = read_json(model_dir / "thresholds.json")
    tags = {"feature_version": meta["feature_version"], "model": meta.get("model", "lgbm")}

    with mlflow_run("register", tags) as run:
        mlflow.log_artifacts(str(model_dir), artifact_path="model")
        version_tags = {**tags, "tune_metric": cv["tune_metric"],
                        "cv_best_score": f"{cv['cv_best_score']:.4f}",
                        "operating_threshold": f"{th['operating']}={th['operating_threshold']:.3f}",
                        "n_features": str(len(meta["features"])),
                        "protected_dropped": str(meta.get("protected_dropped", False)).lower()}
        # Register by pointing at the uploaded artifact folder directly. mlflow.register_model("runs:/...") can fall
        # back to MLflow 3's "logged models" search API, which the Azure ML tracking server does not implement
        # (HTTP 404 on /logged-models/search). create_model_version works on both Azure ML and the local registry.
        client = mlflow.MlflowClient()
        try:
            client.create_registered_model(args.model_name)
        except mlflow.exceptions.MlflowException:
            pass  # already exists -> just add a new version
        mv = client.create_model_version(name=args.model_name, source=mlflow.get_artifact_uri("model"),
                                         run_id=run.info.run_id, tags=version_tags)
        info = {"name": mv.name, "version": str(mv.version), "run_id": run.info.run_id, **tags}
        write_json(info, Path(args.registered_output) / "registered.json")
        mlflow.log_dict(info, "registered.json")
        print(f"Registered model {mv.name} version {mv.version} ({tags})")


if __name__ == "__main__":
    main()
