"""Step 2 - train: Optuna search over stratified 5-fold CV, thresholds from out-of-fold predictions, final refit.

    1. optional feature selection (zero-importance features, or --drop_no_gain)
    2. Optuna search on the mean CV score, early stopping on each validation fold
    3. CV again with the best params -> out-of-fold predictions -> thresholds (see metrics.py)
    4. refit on the whole training set and save the MLflow model + thresholds + plots

Usage (local, quick):
    python src/train.py --train_data outputs/runs/v2/train --model_output outputs/runs/v2/model \
        --report_output outputs/runs/v2/train_report --n_trials 10
"""
from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import optuna
import pandas as pd
from sklearn.model_selection import StratifiedKFold

import plots
from features import to_model_frame
from metrics import SCORERS, ranking_metrics, select_thresholds, threshold_metrics
from models import MODELS, build_model, default_params, feature_importance, fit, suggest_params
from utils import mlflow_run, read_json, resolve_file, write_json


def str2bool(v) -> bool:
    return str(v).lower() in ("1", "true", "yes", "y")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--train_data", type=str, required=True, help="Input folder containing train.csv")
    p.add_argument("--model_output", type=str, required=True, help="Output folder for the MLflow model")
    p.add_argument("--report_output", type=str, default=None, help="Output folder for plots / CV tables")
    p.add_argument("--model", type=str, default="lgbm", choices=MODELS)
    p.add_argument("--tune_metric", type=str, default="roc_auc", choices=list(SCORERS))
    p.add_argument("--n_trials", type=int, default=50)
    p.add_argument("--timeout", type=int, default=0, help="Optional search time limit in seconds (0 = none)")
    p.add_argument("--cv_folds", type=int, default=5)
    p.add_argument("--feature_selection", type=str2bool, default=False)
    p.add_argument("--drop_no_gain", type=str2bool, default=False,
                   help="Drop features whose permutation gain on the validation folds is not significantly > 0")
    p.add_argument("--no_gain_se", type=float, default=1.0,
                   help="drop_no_gain rule: drop if mean gain - no_gain_se * SE <= 0 (0 = drop only gain <= 0)")
    p.add_argument("--cost_fn", type=float, default=5.0, help="Cost of a missed defaulter (false negative)")
    p.add_argument("--cost_fp", type=float, default=1.0, help="Cost of flagging a good client (false positive)")
    p.add_argument("--target_recall", type=float, default=0.80)
    p.add_argument("--operating_threshold", type=str, default="recall", choices=["recall", "cost", "f1"])
    p.add_argument("--random_state", type=int, default=42)
    return p.parse_args()


def run_cv(model, params, X, y, folds, cat_cols, args, collect=False):
    """One CV pass. Returns dict with fold scores, best iterations and (if collect) OOF preds / curves / importances."""
    scorer = SCORERS[args.tune_metric]
    out = {"scores": [], "best_iters": [], "oof": np.zeros(len(y)), "curves": [], "importances": []}
    for tr, va in folds:
        est = build_model(model, params, cat_cols, args.random_state, args.tune_metric)
        est, info = fit(model, est, X.iloc[tr], y.iloc[tr], X.iloc[va], y.iloc[va])
        p = est.predict_proba(X.iloc[va])[:, 1]
        out["scores"].append(scorer(y.iloc[va], p))
        out["best_iters"].append(info["best_iteration"])
        if collect:
            out["oof"][va] = p
            out["curves"].append(info["curve"])
            out["importances"].append(feature_importance(model, est, list(X.columns)))
    return out


PERM_SCORING = {"roc_auc": "roc_auc", "pr_auc": "average_precision"}


def no_gain_table(model, X, y, folds, cat_cols, args, n_repeats: int = 5) -> pd.DataFrame:
    """Permutation gain of every feature, measured on each CV *validation* fold (training data only).

    gain = drop in the tuning metric when that feature is shuffled in the validation fold. A feature whose mean
    gain is not above zero by more than `no_gain_se` standard errors adds nothing the model can't get elsewhere
    (pure noise or redundant with other features) and is marked for dropping.
    """
    from sklearn.inspection import permutation_importance

    gains = []
    for tr, va in folds:
        est = build_model(model, default_params(model), cat_cols, args.random_state, args.tune_metric)
        est, _ = fit(model, est, X.iloc[tr], y.iloc[tr], X.iloc[va], y.iloc[va])
        r = permutation_importance(est, X.iloc[va], y.iloc[va], scoring=PERM_SCORING[args.tune_metric],
                                   n_repeats=n_repeats, random_state=args.random_state, n_jobs=-1)
        gains.append(r.importances_mean)
    g = pd.DataFrame(np.column_stack(gains), index=X.columns, columns=[f"fold_{k}" for k in range(len(folds))])
    out = pd.DataFrame({"gain_mean": g.mean(axis=1), "gain_se": g.std(axis=1, ddof=1) / np.sqrt(g.shape[1])})
    out["drop"] = (out["gain_mean"] - args.no_gain_se * out["gain_se"]) <= 0
    return pd.concat([out, g], axis=1).sort_values("gain_mean", ascending=False)


def drop_columns(X: pd.DataFrame, meta: dict, drop: list[str], key: str) -> tuple[pd.DataFrame, dict]:
    X = X.drop(columns=drop)
    meta = {**meta, "features": list(X.columns),
            "categories": {c: v for c, v in meta["categories"].items() if c in X.columns}, key: drop}
    return X, meta


def main():
    args = parse_args()
    meta = read_json(resolve_file(args.train_data, "feature_meta.json", "*.json"))
    df = pd.read_csv(resolve_file(args.train_data, "train.csv"))
    tags = {"feature_version": meta["feature_version"], "model": args.model}

    with mlflow_run("train", tags):
        X, y = to_model_frame(df, meta)
        cat_cols = list(meta["categories"])
        pos_weight = float((y == 0).sum() / (y == 1).sum())
        skf = StratifiedKFold(n_splits=args.cv_folds, shuffle=True, random_state=args.random_state)
        folds = list(skf.split(X, y))
        sink = plots.FigureSink(args.report_output)
        mlflow.log_params({k: v for k, v in vars(args).items() if k not in ("train_data", "model_output",
                                                                              "report_output")})
        mlflow.log_params({"n_features_in": X.shape[1], "n_train": len(X), "pos_weight": round(pos_weight, 3)})
        print(f"[{meta['feature_version']}/{args.model}] X={X.shape}, default rate={y.mean():.3%}, "
              f"tune_metric={args.tune_metric}, trials={args.n_trials}")

        # 1. optional feature selection (train folds only)
        if args.feature_selection:
            sel = run_cv(args.model, default_params(args.model), X, y, folds, cat_cols, args, collect=True)
            imp = pd.concat(sel["importances"], axis=1).fillna(0)
            if args.model == "lgbm":
                drop = list(imp.index[(imp > 0).sum(axis=1) == 0])
                X, meta = drop_columns(X, meta, drop, "dropped_by_selection")
                cat_cols = list(meta["categories"])
                print(f"Feature selection dropped {len(drop)} zero-importance features: {drop}")
                mlflow.log_metric("n_features_dropped", len(drop))
            else:
                print("Feature selection only implemented for lgbm - skipped")

        # 1b. optional: drop features with no significant validation gain (train folds only)
        no_gain = None
        if args.drop_no_gain:
            no_gain = no_gain_table(args.model, X, y, folds, cat_cols, args)
            drop = list(no_gain.index[no_gain["drop"]])
            if len(drop) == X.shape[1]:
                print("drop_no_gain would remove every feature - skipped")
                drop = []
            X, meta = drop_columns(X, meta, drop, "dropped_no_gain")
            cat_cols = list(meta["categories"])
            print(f"drop_no_gain (mean - {args.no_gain_se} SE <= 0) dropped {len(drop)} features, "
                  f"{X.shape[1]} left: {drop}")
            mlflow.log_metrics({"n_features_dropped_no_gain": len(drop), "n_features_after_no_gain": X.shape[1]})
            mlflow.log_dict({"dropped_no_gain": drop, "kept": list(X.columns)}, "no_gain_selection.json")

        # 2. hyperparameter search
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(direction="maximize",
                                    sampler=optuna.samplers.TPESampler(seed=args.random_state),
                                    pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1))

        def objective(trial):
            params = suggest_params(trial, args.model, pos_weight)
            scores, iters = [], []
            for k, (tr, va) in enumerate(folds):
                est = build_model(args.model, params, cat_cols, args.random_state, args.tune_metric)
                est, info = fit(args.model, est, X.iloc[tr], y.iloc[tr], X.iloc[va], y.iloc[va])
                scores.append(SCORERS[args.tune_metric](y.iloc[va], est.predict_proba(X.iloc[va])[:, 1]))
                iters.append(info["best_iteration"])
                trial.report(float(np.mean(scores)), k)
                if trial.should_prune():
                    raise optuna.TrialPruned()
            trial.set_user_attr("fold_scores", scores)
            trial.set_user_attr("best_iters", iters)
            trial.set_user_attr("score_std", float(np.std(scores)))
            return float(np.mean(scores))

        t0 = time.time()

        def progress(study_, trial):
            if trial.state == optuna.trial.TrialState.COMPLETE:
                print(f"  trial {trial.number:3d}: {trial.value:.4f}  (best {study_.best_value:.4f}, "
                      f"{time.time() - t0:.0f}s)")

        study.optimize(objective, n_trials=args.n_trials, timeout=args.timeout or None, callbacks=[progress])
        best = study.best_trial
        n_pruned = sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials)
        print(f"Best CV {args.tune_metric}: {best.value:.4f} ± {best.user_attrs['score_std']:.4f} "
              f"(trial {best.number}; {n_pruned} pruned)\nBest params: {best.params}")
        mlflow.log_params({f"best_{k}": v for k, v in best.params.items()})
        mlflow.log_metrics({f"cv_best_{args.tune_metric}": best.value, "n_trials_pruned": n_pruned,
                            "search_seconds": time.time() - t0})
        trials_df = study.trials_dataframe()

        # 3. CV with best params -> OOF predictions
        cv = run_cv(args.model, best.params, X, y, folds, cat_cols, args, collect=True)
        oof = cv["oof"]

        # 4. thresholds from OOF
        thresholds, curve = select_thresholds(y, oof, args.cost_fn, args.cost_fp, args.target_recall)
        t_op = thresholds[args.operating_threshold]
        fold_rows = []
        for _, va in folds:
            fold_rows.append({**ranking_metrics(y.iloc[va], oof[va]),
                              **{k: v for k, v in threshold_metrics(y.iloc[va], oof[va], t_op, args.cost_fn,
                                                                    args.cost_fp).items()
                                 if k in ("precision", "recall", "f1", "flagged_rate")}})
        fold_df = pd.DataFrame(fold_rows)
        cv_summary = {f"cv_{k}_mean": float(fold_df[k].mean()) for k in fold_df} | \
                     {f"cv_{k}_std": float(fold_df[k].std(ddof=0)) for k in fold_df}
        oof_metrics = {**{f"oof_{k}": v for k, v in ranking_metrics(y, oof).items()},
                       **{f"oof_{name}_{k}": v for name, t in thresholds.items()
                          for k, v in threshold_metrics(y, oof, t, args.cost_fn, args.cost_fp).items()
                          if k in ("threshold", "precision", "recall", "f1", "flagged_rate")}}
        mlflow.log_metrics({**cv_summary, **oof_metrics})
        print("CV (best params): " + ", ".join(f"{k}={fold_df[k].mean():.4f}±{fold_df[k].std(ddof=0):.4f}"
                                                for k in ["roc_auc", "pr_auc", "recall", "precision", "f1"]))
        print(f"Thresholds (OOF): {thresholds}  -> operating = {args.operating_threshold} ({t_op:.2f})")

        # 5. refit on the full training set
        n_rounds = int(np.mean(cv["best_iters"])) if args.model == "lgbm" else None
        final = build_model(args.model, best.params, cat_cols, args.random_state, args.tune_metric,
                            n_estimators=n_rounds)
        final, _ = fit(args.model, final, X, y)
        if n_rounds:
            mlflow.log_metric("final_n_estimators", n_rounds)

        # 6. save model + artefacts
        model_dir = Path(args.model_output)
        if model_dir.exists() and any(model_dir.iterdir()):
            shutil.rmtree(model_dir)  # mlflow refuses to overwrite a non-empty folder (local re-runs)
        mlflow.sklearn.save_model(final, str(model_dir), serialization_format="cloudpickle")
        thresholds_doc = {"thresholds": thresholds, "operating": args.operating_threshold,
                          "operating_threshold": t_op, "cost_fn": args.cost_fn, "cost_fp": args.cost_fp,
                          "target_recall": args.target_recall}
        write_json(thresholds_doc, model_dir / "thresholds.json")
        write_json({**meta, "model": args.model}, model_dir / "feature_meta.json")
        write_json({"best_params": best.params, "tune_metric": args.tune_metric,
                    "cv_best_score": best.value, **cv_summary, **oof_metrics,
                    "final_n_estimators": n_rounds}, model_dir / "cv_metrics.json")
        mlflow.log_dict(thresholds_doc, "thresholds.json")

        if args.report_output:
            rep = Path(args.report_output)
            rep.mkdir(parents=True, exist_ok=True)
            trials_df.to_csv(rep / "optuna_trials.csv", index=False)
            fold_df.to_csv(rep / "cv_fold_metrics.csv", index=False)
            curve.to_csv(rep / "oof_threshold_curve.csv", index=False)
            pd.DataFrame({"y": y, "oof_proba": oof}).to_csv(rep / "oof_predictions.csv", index=False)
            write_json(read_json(model_dir / "cv_metrics.json"), rep / "cv_metrics.json")
            if no_gain is not None:
                no_gain.to_csv(rep / "no_gain_selection.csv", index_label="feature")

        # plots
        sink(plots.optuna_history(study, args.tune_metric), "optuna_history")
        for fn, name in [(plots.optuna_param_importance, "optuna_param_importance")]:
            fig = fn(study)
            if fig:
                sink(fig, name)
        fig = plots.optuna_slices(study, args.tune_metric)
        if fig:
            sink(fig, "optuna_slices")
        fig = plots.learning_curves(cv["curves"], [b for b in cv["best_iters"] if b], args.tune_metric)
        if fig:
            sink(fig, "learning_curves")
        sink(plots.cv_fold_metrics(fold_df), "cv_fold_metrics")
        sink(plots.threshold_tradeoff(curve, thresholds, args.operating_threshold), "threshold_tradeoff")
        if no_gain is not None:
            sink(plots.no_gain_selection(no_gain, args.tune_metric, args.no_gain_se), "no_gain_selection")
        print(f"Saved model to {model_dir}" + (f", report to {args.report_output}" if args.report_output else ""))


if __name__ == "__main__":
    main()
