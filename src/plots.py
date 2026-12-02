"""Figures for training, evaluation and run comparison (blue = no default, orange = default)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: works locally and on Azure ML compute
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
C_NO, C_YES = "#257de0", "#f47230"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]  # fixed categorical order
THRESH_COLORS = {"0.5": INK_2, "f1": SERIES[2], "cost": SERIES[3], "recall": SERIES[1]}
SEQ_CMAP = LinearSegmentedColormap.from_list("seq_blue", ["#eef5fe", "#84b9f3", "#257de0", "#0e3d7e"])
PCT = plt.FuncFormatter(lambda v, _: f"{v:.0%}")

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 130, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": INK_2, "axes.labelcolor": INK_2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": INK_2, "ytick.color": INK_2, "text.color": INK, "legend.frameon": False,
    "lines.linewidth": 2, "figure.facecolor": "white", "axes.facecolor": "white",
})


class FigureSink:
    """Saves each figure to a folder (numbered) and logs it to the active MLflow run."""

    def __init__(self, out_dir: str | Path | None, prefix: str = ""):
        self.out = Path(out_dir) if out_dir else None
        if self.out:
            self.out.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        self.n = 0

    def __call__(self, fig, name: str) -> None:
        import mlflow

        self.n += 1
        fname = f"{self.prefix}{self.n:02d}_{name}.png"
        if self.out:
            fig.savefig(self.out / fname)
        if mlflow.active_run():
            mlflow.log_figure(fig, f"plots/{fname}")
        plt.close(fig)


# Hyperparameter search (Optuna)
def _trials_frame(study) -> pd.DataFrame:
    import optuna

    rows = [{"number": t.number, "value": t.value, **t.params} for t in study.trials
            if t.state == optuna.trial.TrialState.COMPLETE]
    return pd.DataFrame(rows)


def optuna_history(study, metric: str):
    import optuna

    df = _trials_frame(study)
    pruned = [t.number for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.scatter(df["number"], df["value"], s=22, color=C_NO, alpha=0.55, label="completed trial (CV mean)")
    ax.plot(df["number"], df["value"].cummax(), color=C_YES, label="best so far")
    best = df.loc[df["value"].idxmax()]
    ax.annotate(f"best {best['value']:.4f} (trial {int(best['number'])})", (best["number"], best["value"]),
                xytext=(8, -14), textcoords="offset points", fontsize=8, color=INK)
    ax.set_xlabel(f"Trial  ({len(pruned)} pruned trials not shown)")
    ax.set_ylabel(f"CV {metric}")
    ax.set_title(f"Hyperparameter search - optimisation history ({metric})")
    ax.legend(loc="lower right")
    return fig


def optuna_param_importance(study):
    import optuna

    try:
        imp = pd.Series(optuna.importance.get_param_importances(study)).sort_values()
    except Exception:  # needs >= 2 completed trials with variation
        return None
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(imp) + 1.2))
    ax.barh(imp.index, imp.values, color=C_NO, height=0.6)
    for i, v in enumerate(imp.values):
        ax.text(v + imp.max() * 0.01, i, f"{v:.2f}", va="center", fontsize=8, color=INK)
    ax.set_xlabel("Relative importance (fANOVA)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Which hyperparameters drive the CV score")
    return fig


def optuna_slices(study, metric: str):
    df = _trials_frame(study)
    params = [c for c in df.columns if c not in ("number", "value")]
    if not params:
        return None
    dists = study.best_trial.distributions
    ncol = 3
    nrow = int(np.ceil(len(params) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(13, 3.0 * nrow), sharey=True, squeeze=False)
    best = study.best_trial.params
    for ax, p in zip(axes.ravel(), params):
        x = df[p]
        numeric = pd.api.types.is_numeric_dtype(x)
        xs = x if numeric else x.astype(str)
        sc = ax.scatter(xs, df["value"], c=df["number"], cmap=SEQ_CMAP, s=18, edgecolors="none")
        ax.scatter([best[p] if numeric else str(best[p])], [study.best_value], s=90, facecolors="none",
                   edgecolors=C_YES, linewidths=2, zorder=3)
        if numeric and getattr(dists.get(p), "log", False):
            ax.set_xscale("log")
        ax.set_title(p, fontsize=9)
    for ax in axes.ravel()[len(params):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel(f"CV {metric}")
    fig.colorbar(sc, ax=axes, fraction=0.02, pad=0.01, label="trial number")
    fig.suptitle("Slice plots - CV score vs each hyperparameter (orange ring = best trial)",
                 x=0.01, ha="left", fontweight="bold")
    return fig




# Training (cross-validation)
def learning_curves(curves: list[dict], best_iters: list[int], metric: str):
    curves = [c for c in curves if c]
    if not curves:
        return None
    fig, ax = plt.subplots(figsize=(9, 4))
    for i, c in enumerate(curves):
        ax.plot(np.arange(1, len(c["train"]) + 1), c["train"], color=INK_2, lw=1, alpha=0.5, ls="--",
                label="train folds" if i == 0 else None)
        ax.plot(np.arange(1, len(c["valid"]) + 1), c["valid"], color=C_NO, lw=1.4, alpha=0.8,
                label="validation folds" if i == 0 else None)
    for i, b in enumerate(best_iters):
        ax.axvline(b, color=C_YES, lw=1, alpha=0.6, label="early-stopping point" if i == 0 else None)
    ax.set_xlabel("Boosting round")
    ax.set_ylabel(metric)
    ax.set_title("Learning curves per CV fold - the gap between train and validation is overfitting")
    ax.legend(loc="lower right")
    return fig


def cv_fold_metrics(fold_df: pd.DataFrame):
    cols = [c for c in ["roc_auc", "pr_auc", "recall", "precision", "f1"] if c in fold_df]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for j, c in enumerate(cols):
        v = fold_df[c].to_numpy()
        ax.scatter(np.full(len(v), j) + np.linspace(-0.12, 0.12, len(v)), v, s=36, color=C_NO, zorder=3)
        ax.hlines(v.mean(), j - 0.28, j + 0.28, color=INK, lw=2)
        ax.text(j + 0.3, v.mean(), f"{v.mean():.3f}\n±{v.std():.3f}", va="center", fontsize=8, color=INK)
    ax.set_xticks(range(len(cols)), cols)
    ax.set_xlim(-0.5, len(cols) - 0.1)
    ax.set_ylim(0, 1)
    ax.grid(axis="x", visible=False)
    ax.set_title("Cross-validation metrics per fold (dots) and mean (bar) - recall etc. at operating threshold")
    return fig


def threshold_tradeoff(curve: pd.DataFrame, thresholds: dict, operating: str, title_suffix: str = "OOF train"):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    ax = axes[0]
    for col, color, lab in [("precision", C_NO, "precision"), ("recall", C_YES, "recall (defaulters caught)"),
                            ("f1", SERIES[2], "F1")]:
        ax.plot(curve["threshold"], curve[col], color=color, label=lab)
    for name, t in thresholds.items():
        ax.axvline(t, color=THRESH_COLORS.get(name, INK_2), ls="--", lw=1.2)
        ax.text(t, 1.02, f"{name}{'*' if name == operating else ''}", rotation=90, va="bottom", ha="center",
                fontsize=8, color=INK)
    ax.set_xlabel("Decision threshold")
    ax.set_ylim(0, 1.0)
    ax.set_title(f"Precision / recall / F1 vs threshold ({title_suffix})", pad=26)
    ax.legend(loc="center right")
    ax = axes[1]
    ax.plot(curve["threshold"], curve["cost_per_client"], color=INK)
    for name, t in thresholds.items():
        ax.axvline(t, color=THRESH_COLORS.get(name, INK_2), ls="--", lw=1.2)
        row = curve.iloc[(curve["threshold"] - t).abs().argmin()]
        ax.text(t, 1.02, f"{name}: flags {row['flagged_rate']:.0%}", rotation=90, va="bottom", ha="center",
                fontsize=8, color=INK, transform=ax.get_xaxis_transform())
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Cost per client")
    ax.set_title("Expected cost (cost_fn·FN + cost_fp·FP) vs threshold", pad=60)
    fig.tight_layout()
    return fig


def feature_importance(imp: pd.Series, title: str, top: int = 25, err: pd.Series | None = None):
    imp = imp.sort_values(ascending=False).head(top)[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.28 * len(imp) + 1.3))
    xerr = err.reindex(imp.index).to_numpy() if err is not None else None
    ax.barh(imp.index, imp.to_numpy(), xerr=xerr, color=C_NO, height=0.65, error_kw={"ecolor": INK_2, "lw": 1})
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="y", visible=False)
    ax.set_title(title)
    return fig


def no_gain_selection(table: pd.DataFrame, metric: str, k_se: float):
    """table: gain_mean, gain_se, drop (bool) per feature, sorted by gain_mean desc (from train.no_gain_table)."""
    t = table[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.17 * len(t) + 1.4))
    colors = [INK_2 if d else C_NO for d in t["drop"]]
    ax.barh(t.index, t["gain_mean"], xerr=k_se * t["gain_se"] if k_se else t["gain_se"], color=colors, height=0.7,
            error_kw={"ecolor": INK_2, "lw": 0.8})
    ax.axvline(0, color=INK, lw=1)
    ax.tick_params(axis="y", labelsize=6.5)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(f"Drop in validation {metric} when the feature is shuffled (mean over CV folds)")
    n = int(t["drop"].sum())
    ax.set_title(f"drop_no_gain - blue kept ({len(t) - n}), grey dropped ({n}): bar - {k_se:g}·SE <= 0")
    return fig


# Evaluation (test set)
def roc_pr(y, p, thresholds: dict, operating: str):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    fpr, tpr, roc_t = roc_curve(y, p)
    prec, rec, pr_t = precision_recall_curve(y, p)
    from sklearn.metrics import average_precision_score, roc_auc_score

    ax = axes[0]
    ax.plot(fpr, tpr, color=C_NO, label=f"model (AUC = {roc_auc_score(y, p):.3f})")
    ax.plot([0, 1], [0, 1], color=INK_2, ls="--", lw=1, label="random")
    for name, t in thresholds.items():
        i = np.argmin(np.abs(roc_t - t))
        ax.scatter(fpr[i], tpr[i], s=70, color=THRESH_COLORS.get(name, INK_2), edgecolors="white", zorder=3,
                   label=f"t_{name} = {t:.2f}{' (operating)' if name == operating else ''}")
    ax.set_xlabel("False positive rate (good clients flagged)")
    ax.set_ylabel("True positive rate (defaulters caught)")
    ax.set_title("ROC curve - test set")
    ax.legend(loc="lower right", fontsize=8)
    ax = axes[1]
    ax.plot(rec, prec, color=C_YES, label=f"model (AP = {average_precision_score(y, p):.3f})")
    ax.axhline(np.mean(y), color=INK_2, ls="--", lw=1, label=f"random (= prevalence {np.mean(y):.1%})")
    for name, t in thresholds.items():
        i = min(np.searchsorted(pr_t, t), len(pr_t) - 1)
        ax.scatter(rec[i], prec[i], s=70, color=THRESH_COLORS.get(name, INK_2), edgecolors="white", zorder=3)
    ax.set_xlabel("Recall (defaulters caught)")
    ax.set_ylabel("Precision (flagged that really default)")
    ax.set_ylim(0, 1.02)
    ax.set_title("Precision-recall curve - test set")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return fig


def confusion_matrices(y, p, thresholds: dict, operating: str):
    from metrics import confusion_at

    items = [("0.5", 0.5)] + list(thresholds.items())
    fig, axes = plt.subplots(1, len(items), figsize=(4.2 * len(items), 3.9))
    for ax, (name, t) in zip(axes, items):
        c = confusion_at(np.asarray(y), np.asarray(p), t)
        m = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]])
        row_pct = m / m.sum(axis=1, keepdims=True)
        ax.imshow(row_pct, cmap=SEQ_CMAP, vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{m[i, j]:,}\n{row_pct[i, j]:.0%}", ha="center", va="center", fontsize=10,
                        color="white" if row_pct[i, j] > 0.6 else INK)
        ax.set_xticks([0, 1], ["pred 0", "pred 1"])
        ax.set_yticks([0, 1], ["true 0", "true 1"])
        ax.grid(False)
        star = " - operating" if name == operating else ""
        ax.set_title(f"t_{name} = {t:.2f}{star}", fontsize=10)
    fig.suptitle("Confusion matrices on the test set (counts and row %; bottom-right = defaulters caught)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def calibration(y, p, n_bins: int = 10):
    frac_pos, mean_pred = calibration_curve(y, p, n_bins=n_bins, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.plot([0, 1], [0, 1], color=INK_2, ls="--", lw=1, label="perfect calibration")
    ax.plot(mean_pred, frac_pos, "-o", color=C_NO, ms=6, label="model (quantile bins)")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed default rate")
    ax.set_title("Calibration - test set")
    ax.legend(loc="upper left")
    return fig




def shap_plots(shap_values: np.ndarray, X: pd.DataFrame, sink: FigureSink) -> pd.Series:
    """Mean |SHAP| bar chart. Returns mean |SHAP| per feature."""
    mean_abs = pd.Series(np.abs(shap_values).mean(axis=0), index=X.columns).sort_values(ascending=False)
    sink(feature_importance(mean_abs, "Mean |SHAP| - average impact on the predicted default log-odds", top=20),
         "shap_bar")
    return mean_abs


# Version / model comparison
def version_comparison(df: pd.DataFrame):
    """df: one row per run with columns run, cv_<m>_mean, cv_<m>_std, test_<m> for m in roc_auc, pr_auc, recall."""
    metrics = [m for m in ["roc_auc", "pr_auc", "recall", "precision"] if f"test_{m}" in df]
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.4 * len(metrics), 3.6), sharey=True)
    y = np.arange(len(df))
    for ax, m in zip(np.atleast_1d(axes), metrics):
        if f"cv_{m}_mean" in df:
            ax.errorbar(df[f"cv_{m}_mean"], y - 0.12, xerr=df.get(f"cv_{m}_std"), fmt="o", ms=7, color=C_NO,
                        ecolor=C_NO, capsize=3, label="CV (mean ± std)")
        ax.scatter(df[f"test_{m}"], y + 0.12, marker="D", s=46, color=C_YES, label="test", zorder=3)
        for yi, v in zip(y, df[f"test_{m}"]):
            ax.text(v, yi + 0.32, f"{v:.3f}", ha="center", fontsize=8, color=INK)
        ax.set_title(m)
        ax.grid(axis="y", visible=False)
    ax0 = np.atleast_1d(axes)[0]
    ax0.set_yticks(y, df["run"])
    ax0.set_ylim(len(df) - 0.4, -0.6)
    ax0.legend(loc="lower left", fontsize=8)
    fig.suptitle("Feature version / model comparison (recall & precision at the operating threshold)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig
