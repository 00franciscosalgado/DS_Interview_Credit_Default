"""Small helpers shared by the pipeline steps: MLflow setup (local vs Azure ML), path + JSON I/O."""
from __future__ import annotations

import json
import os
from contextlib import contextmanager
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")  # silences an MLflow 3 log message
import mlflow  # noqa: E402

EXPERIMENT = os.environ.get("MLFLOW_EXPERIMENT_NAME", "credit-default")


def on_azureml() -> bool:
    """True inside an Azure ML job (MLflow is then pre-configured to log to the workspace)."""
    return "AZUREML_RUN_ID" in os.environ


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]  # src/utils.py -> project root


def setup_tracking() -> None:
    """No-op on Azure ML (pre-configured); locally points MLflow at the project's SQLite store."""
    if not on_azureml():
        _setup_local_tracking()


def _setup_local_tracking() -> None:
    """Local runs: SQLite tracking store (supports the model registry) + file artifacts under ./mlruns."""
    if os.environ.get("MLFLOW_TRACKING_URI"):
        mlflow.set_experiment(EXPERIMENT)
        return
    root = project_root() / "mlruns"
    root.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(root / 'mlflow.db').as_posix()}")
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=(root / "artifacts").as_uri())
    mlflow.set_experiment(EXPERIMENT)


@contextmanager
def mlflow_run(step: str, tags: dict | None = None):
    """Azure ML: attaches to the job's own run. Local: one named run per step."""
    if on_azureml():
        run = mlflow.start_run()
    else:
        _setup_local_tracking()
        name = "-".join(str(v) for v in [(tags or {}).get("feature_version"), (tags or {}).get("model"), step] if v)
        run = mlflow.start_run(run_name=name)
    with run:
        mlflow.set_tags({"step": step, **(tags or {})})
        yield run


def resolve_file(path: str, name: str | None = None, pattern: str = "*.csv") -> Path:
    """Accept either a file or a folder (Azure ML mounts uri_folder inputs as folders)."""
    p = Path(path)
    if p.is_file():
        return p
    if name and (p / name).exists():
        return p / name
    matches = sorted(p.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No {name or pattern} found in {p}")
    return matches[0]


def write_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float), encoding="utf-8")


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
