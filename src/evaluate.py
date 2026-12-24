"""Regression metrics (log and dollar scale) and diagnostic plots."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score, root_mean_squared_error
from sklearn.model_selection import learning_curve

from mltoolkit.plotting import plot_importance, save_figure as _save  # noqa: F401  (plot_importance re-exported)


def regression_metrics(y_log_true, y_log_pred) -> dict[str, float]:
    """Metrics on log1p(price) (the training scale) and on dollars (the business scale)."""
    y_log_true, y_log_pred = np.asarray(y_log_true, float), np.asarray(y_log_pred, float)
    usd_true, usd_pred = np.expm1(y_log_true), np.expm1(y_log_pred)
    return {
        "rmse_log": root_mean_squared_error(y_log_true, y_log_pred),
        "r2_log": r2_score(y_log_true, y_log_pred),
        "rmse_usd": root_mean_squared_error(usd_true, usd_pred),
        "mae_usd": mean_absolute_error(usd_true, usd_pred),
        "mape": mean_absolute_percentage_error(usd_true, usd_pred),
        "r2_usd": r2_score(usd_true, usd_pred),
    }


def plot_residual_diagnostics(y_log_true, y_log_pred, path, title) -> Path:
    usd_true, usd_pred = np.expm1(y_log_true), np.expm1(y_log_pred)
    resid = np.asarray(y_log_true) - np.asarray(y_log_pred)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
    ax = axes[0, 0]
    ax.scatter(usd_pred / 1e3, usd_true / 1e3, s=10, alpha=0.6)
    lim = [0, max(usd_true.max(), usd_pred.max()) / 1e3 * 1.05]
    ax.plot(lim, lim, "k--", lw=0.8)
    ax.set(xlabel="predicted price ($k)", ylabel="actual price ($k)", title="Actual vs predicted")
    ax = axes[0, 1]
    ax.scatter(y_log_pred, resid, s=10, alpha=0.6)
    ax.axhline(0, color="k", lw=0.8)
    ax.set(xlabel="predicted log price", ylabel="residual (log)", title="Residuals vs predicted")
    ax = axes[1, 0]
    sns.histplot(resid, bins=40, kde=True, ax=ax)
    ax.set(xlabel="residual (log)", title=f"Residual distribution (sd {resid.std():.3f})")
    ax = axes[1, 1]
    stats.probplot(resid, dist="norm", plot=ax)
    ax.set_title("Normal Q-Q plot of residuals")
    fig.suptitle(title)
    fig.tight_layout()
    return _save(fig, path)


def plot_residuals_by_group(groups, y_log_true, y_log_pred, path, title, min_count: int = 5) -> Path:
    df = pd.DataFrame({"group": np.asarray(groups), "resid": np.asarray(y_log_true) - np.asarray(y_log_pred)})
    keep = df["group"].value_counts()
    df = df[df["group"].isin(keep[keep >= min_count].index)]
    order = df.groupby("group")["resid"].median().sort_values().index
    fig, ax = plt.subplots(figsize=(11, 4))
    sns.boxplot(data=df, x="group", y="resid", order=order, ax=ax, color="#8fb3d9", fliersize=2)
    ax.axhline(0, color="k", lw=0.8)
    ax.tick_params(axis="x", rotation=60)
    ax.set(xlabel="", ylabel="residual (log)", title=title)
    fig.tight_layout()
    return _save(fig, path)


def plot_model_comparison(table: pd.DataFrame, metric_mean: str, metric_std: str, path, title) -> Path:
    t = table.sort_values(metric_mean)
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(t) + 1.4))
    ax.barh(t["model"], t[metric_mean], xerr=t[metric_std], color="#8fb3d9", capsize=3)
    ax.invert_yaxis()
    ax.set(xlabel=metric_mean, title=title)
    fig.tight_layout()
    return _save(fig, path)


def plot_learning_curve(estimator, X, y, cv, scoring, path, title, n_jobs: int = 1):
    sizes, tr, va = learning_curve(estimator, X, y, cv=cv, scoring=scoring,
                                   train_sizes=np.linspace(0.15, 1.0, 6), n_jobs=n_jobs, error_score="raise")
    tr, va = -tr, -va  # scorer is a negated error
    table = pd.DataFrame({"train_size": sizes, "train_rmse": tr.mean(1), "train_std": tr.std(1),
                          "val_rmse": va.mean(1), "val_std": va.std(1)})
    fig, ax = plt.subplots(figsize=(6.2, 3.9))
    for col, lab in (("train", "training"), ("val", "cross-validation")):
        ax.plot(sizes, table[f"{col}_rmse"], "o-", label=lab)
        ax.fill_between(sizes, table[f"{col}_rmse"] - table[f"{col}_std"],
                        table[f"{col}_rmse"] + table[f"{col}_std"], alpha=0.15)
    ax.set(xlabel="training rows", ylabel="RMSE (log price)", title=title)
    ax.legend()
    fig.tight_layout()
    return _save(fig, path), table.round(4)
