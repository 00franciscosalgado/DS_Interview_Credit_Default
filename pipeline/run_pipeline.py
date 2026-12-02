"""Azure ML pipeline (SDK v2): preprocess -> train -> register -> evaluate.

Each step is a command component running the same script in src/ as the local runner (scripts/run_local.py).
The compute cluster scales to zero nodes when idle.

Prerequisites (once)
    az login
    python scripts/register_data.py      # registers data/raw/credit_default.csv as credit-default-raw:1

Usage (from the project root)
    python pipeline/run_pipeline.py                                     # v2, LightGBM, ROC-AUC, 50 trials
    python pipeline/run_pipeline.py --versions v1 v2 v3                 # one branch per feature version
    python pipeline/run_pipeline.py --tune_metric pr_auc --no_wait
    python pipeline/run_pipeline.py --versions v3 --drop_no_gain         # v3 minus features with no validation gain
"""
from __future__ import annotations

import argparse
from pathlib import Path

from azure.ai.ml import Input, MLClient, Output, command, dsl
from azure.ai.ml.constants import AssetTypes
from azure.ai.ml.entities import AmlCompute, Environment
from azure.core.exceptions import ResourceNotFoundError
from azure.identity import AzureCliCredential

ROOT = Path(__file__).resolve().parents[1]
ENV_NAME = "credit-default-env"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="azureml:credit-default-raw:1", help="Registered data asset (or a path/URL)")
    p.add_argument("--versions", nargs="+", default=["v2"], choices=["v1", "v2", "v3"])
    p.add_argument("--model", default="lgbm", choices=["lgbm", "logreg"])
    p.add_argument("--tune_metric", default="roc_auc", choices=["roc_auc", "pr_auc"])
    p.add_argument("--n_trials", type=int, default=50)
    p.add_argument("--operating_threshold", default="recall", choices=["recall", "cost", "f1"])
    p.add_argument("--target_recall", type=float, default=0.80)
    p.add_argument("--cost_fn", type=float, default=5.0)
    p.add_argument("--cost_fp", type=float, default=1.0)
    p.add_argument("--drop_protected", action="store_true", help="Remove SEX / MARRIAGE / AGE")
    p.add_argument("--drop_no_gain", action="store_true",
                   help="Drop features with no significant permutation gain on the CV validation folds")
    p.add_argument("--no_gain_se", type=float, default=1.0, help="drop if mean gain - no_gain_se * SE <= 0")
    p.add_argument("--model_name", default="credit-default")
    p.add_argument("--compute", default="cpu-cluster")
    p.add_argument("--vm_size", default="Standard_DS3_v2", help="4 vCPU / 14 GB - plenty for 30k rows")
    p.add_argument("--max_nodes", type=int, default=1, help="Raise to run feature versions in parallel")
    p.add_argument("--experiment", default="credit-default")
    p.add_argument("--no_wait", action="store_true", help="Submit and return without streaming the logs")
    return p.parse_args()


# Workspace, compute, environment
def get_client() -> MLClient:
    return MLClient.from_config(credential=AzureCliCredential(), path=str(ROOT))


def ensure_compute(ml: MLClient, name: str, size: str, max_nodes: int) -> None:
    try:
        ml.compute.get(name)
        print(f"Compute '{name}' exists")
    except ResourceNotFoundError:
        print(f"Creating compute cluster '{name}' ({size}, 0-{max_nodes} nodes)...")
        ml.compute.begin_create_or_update(AmlCompute(
            name=name, size=size, min_instances=0, max_instances=max_nodes,
            idle_time_before_scale_down=300, tier="dedicated")).result()


def environment() -> Environment:
    return Environment(name=ENV_NAME, conda_file=str(ROOT / "environments" / "conda.yaml"),
                       image="mcr.microsoft.com/azureml/openmpi4.1.0-ubuntu22.04:latest",
                       description="pandas / scikit-learn / LightGBM / Optuna / SHAP / MLflow (pinned)")


# Components (one per script in src/)
def components(env: Environment, a) -> dict:
    code = str(ROOT / "src")
    folder = lambda: Output(type=AssetTypes.URI_FOLDER)  # noqa: E731
    preprocess = command(
        name="preprocess", display_name="1. Preprocess", code=code, environment=env,
        command="python preprocess.py --raw_data ${{inputs.raw_data}} --feature_version ${{inputs.feature_version}} "
                "--drop_protected ${{inputs.drop_protected}} "
                "--train_data ${{outputs.train_data}} --test_data ${{outputs.test_data}}",
        inputs={"raw_data": Input(type=AssetTypes.URI_FILE), "feature_version": "v2",
                "drop_protected": str(a.drop_protected).lower()},
        outputs={"train_data": folder(), "test_data": folder()},
    )
    train = command(
        name="train", display_name="2. Tune + train (Optuna, 5-fold CV)", code=code, environment=env,
        command="python train.py --train_data ${{inputs.train_data}} --model_output ${{outputs.model_output}} "
                "--report_output ${{outputs.report_output}} --model ${{inputs.model}} "
                "--tune_metric ${{inputs.tune_metric}} --n_trials ${{inputs.n_trials}} "
                "--feature_selection ${{inputs.feature_selection}} "
                "--drop_no_gain ${{inputs.drop_no_gain}} --no_gain_se ${{inputs.no_gain_se}} "
                "--operating_threshold ${{inputs.operating_threshold}} --target_recall ${{inputs.target_recall}} "
                "--cost_fn ${{inputs.cost_fn}} --cost_fp ${{inputs.cost_fp}}",
        inputs={"train_data": Input(type=AssetTypes.URI_FOLDER), "model": a.model, "tune_metric": a.tune_metric,
                "n_trials": a.n_trials, "feature_selection": "true",
                "drop_no_gain": str(a.drop_no_gain).lower(), "no_gain_se": a.no_gain_se, "operating_threshold": a.operating_threshold,
                "target_recall": a.target_recall, "cost_fn": a.cost_fn, "cost_fp": a.cost_fp},
        outputs={"model_output": folder(), "report_output": folder()},
    )
    register = command(
        name="register", display_name="3. Register model", code=code, environment=env,
        command="python register.py --model_input ${{inputs.model_input}} "
                "--registered_output ${{outputs.registered_output}} --model_name ${{inputs.model_name}}",
        inputs={"model_input": Input(type=AssetTypes.URI_FOLDER), "model_name": a.model_name},
        outputs={"registered_output": folder()},
    )
    evaluate = command(
        name="evaluate", display_name="4. Evaluate on test set", code=code, environment=env,
        command="python evaluate.py --model_input ${{inputs.model_input}} --test_data ${{inputs.test_data}} "
                "--model_dir ${{inputs.model_dir}} --evaluation_output ${{outputs.evaluation_output}}",
        inputs={"model_input": Input(type=AssetTypes.URI_FOLDER), "test_data": Input(type=AssetTypes.URI_FOLDER),
                "model_dir": Input(type=AssetTypes.URI_FOLDER)},
        outputs={"evaluation_output": folder()},
    )
    return {"preprocess": preprocess, "train": train, "register": register, "evaluate": evaluate}


def build_pipeline(c: dict, a):
    @dsl.pipeline(name="credit_default_pipeline", description="preprocess -> train -> register -> evaluate")
    def credit_default_pipeline(raw_data):
        for v in a.versions:  # one independent branch per feature version
            pre = c["preprocess"](raw_data=raw_data, feature_version=v)
            tr = c["train"](train_data=pre.outputs.train_data,
                            feature_selection=str(v != "v1").lower())  # v1 = raw baseline, keep everything
            reg = c["register"](model_input=tr.outputs.model_output)
            ev = c["evaluate"](model_input=reg.outputs.registered_output, test_data=pre.outputs.test_data,
                               model_dir=tr.outputs.model_output)
            for node, label in [(pre, "preprocess"), (tr, "train"), (reg, "register"), (ev, "evaluate")]:
                node.name = f"{label}_{v}"
                node.display_name = f"{v} - {label}"

    return credit_default_pipeline(raw_data=Input(type=AssetTypes.URI_FILE, path=a.data))


def main():
    a = parse_args()
    ml = get_client()
    print(f"Workspace: {ml.workspace_name} (resource group {ml.resource_group_name})")
    ensure_compute(ml, a.compute, a.vm_size, a.max_nodes)

    job = build_pipeline(components(environment(), a), a)
    job.settings.default_compute = a.compute
    job.display_name = (f"{'+'.join(a.versions)} {a.model} {a.tune_metric} {a.n_trials}t"
                        + (" noprot" if a.drop_protected else "") + (" nogain" if a.drop_no_gain else ""))
    # environment variables seen by every step: MLflow experiment name + quiet warnings
    for node in job.jobs.values():
        node.environment_variables = {"MLFLOW_EXPERIMENT_NAME": a.experiment, "PYTHONWARNINGS": "ignore"}

    submitted = ml.jobs.create_or_update(job, experiment_name=a.experiment)
    print(f"Submitted: {submitted.name}\nStudio:    {submitted.studio_url}")
    if not a.no_wait:
        ml.jobs.stream(submitted.name)


if __name__ == "__main__":
    main()
