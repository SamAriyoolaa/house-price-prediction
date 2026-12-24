"""Train, tune, cross-validate and compare regression models; export the selected pipeline.

Usage:
    python -m src.train            # full run (writes models/ and reports/)
    python -m src.train --quick    # fast smoke run into reports/quick/ (no model saved)
"""
from __future__ import annotations

import argparse
import platform
import re
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, train_test_split

from . import config, data, models
from .evaluate import (plot_importance, plot_learning_curve, plot_model_comparison, plot_residual_diagnostics,
                       plot_residuals_by_group, regression_metrics)
from mltoolkit.utils import ensure_dir, get_logger, save_artifact, save_json, set_seed

log = get_logger(config.PROJECT_NAME)


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def tune(spec, X, y, quick):
    pipe = spec.build()
    if not spec.param_grid:
        return pipe, {}, 0.0
    cv = KFold(n_splits=config.TUNE_FOLDS if not quick else 2, shuffle=True, random_state=config.RANDOM_STATE)
    common = dict(scoring=config.TUNING_SCORING, cv=cv, n_jobs=config.N_JOBS, refit=False, error_score="raise")
    if spec.search == "grid":
        search = GridSearchCV(pipe, spec.param_grid, **common)
    else:
        search = RandomizedSearchCV(pipe, spec.param_grid, n_iter=spec.n_iter if not quick else 2,
                                    random_state=config.RANDOM_STATE, **common)
    t0 = time.perf_counter()
    search.fit(X, y)
    log.info("  %s: best CV RMSE(log) %.4f with %s", spec.name, -search.best_score_, search.best_params_)
    return pipe.set_params(**search.best_params_), search.best_params_, time.perf_counter() - t0


def cross_validate_oof(pipe, X, y, quick):
    cv = KFold(n_splits=config.CV_FOLDS if not quick else 2, shuffle=True, random_state=config.RANDOM_STATE)
    oof = np.zeros(len(X))
    rows = []
    for k, (tr, va) in enumerate(cv.split(X)):
        est = clone(pipe).fit(X.iloc[tr], y.iloc[tr])
        oof[va] = est.predict(X.iloc[va])
        rows.append({"fold": k, **regression_metrics(y.iloc[va], oof[va])})
    return oof, pd.DataFrame(rows)


def select_model(table: pd.DataFrame) -> str:
    """One-standard-error rule on CV RMSE (lower is better): simplest model within 1 SE of the best."""
    m, s = f"cv_{config.PRIMARY_METRIC}_mean", f"cv_{config.PRIMARY_METRIC}_std"
    ranked = table.sort_values(m)
    top = ranked.iloc[0]
    if config.SELECTION_RULE != "one_se":
        return top["model"]
    se = top[s] / np.sqrt(config.CV_FOLDS)
    close = ranked[ranked[m] <= top[m] + se].copy()
    close["rank"] = close["model"].map(models.complexity_rank)
    return close.sort_values(["rank", m]).iloc[0]["model"]


def largest_errors(X_test: pd.DataFrame, y_log: pd.Series, pred_log: np.ndarray, n: int = 15) -> pd.DataFrame:
    """The n test houses with the largest percentage error, with the context needed to explain them."""
    out = pd.DataFrame({"actual": np.expm1(y_log), "predicted": np.expm1(pred_log)}, index=X_test.index)
    out["error"] = out["predicted"] - out["actual"]
    out["abs_pct_error"] = out["error"].abs() / out["actual"]
    out = out.join(X_test[["Neighborhood", "OverallQual", "GrLivArea", "YearBuilt", "SaleCondition"]])
    out = out.sort_values("abs_pct_error", ascending=False).head(n)
    return out.round({"actual": 0, "predicted": 0, "error": 0, "abs_pct_error": 3})


def raw_schema(X: pd.DataFrame) -> dict:
    schema = {"numeric": {}, "categorical": {}, "required": list(config.REQUIRED_FIELDS)}
    for c in config.NUMERIC_FEATURES:
        s = pd.to_numeric(X[c], errors="coerce")
        schema["numeric"][c] = {"min": float(s.min()), "max": float(s.max())}
    for c in config.CATEGORICAL_FEATURES:
        schema["categorical"][c] = sorted(map(str, X[c].dropna().unique().tolist()))
    return schema


def run(quick: bool = False) -> dict:
    set_seed(config.RANDOM_STATE)
    rep = ensure_dir(config.REPORTS_DIR / "quick" if quick else config.REPORTS_DIR)
    fig = ensure_dir(rep / "figures" if quick else config.FIGURES_DIR)

    X, y = data.load_dataset()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=config.TEST_SIZE,
                                                        random_state=config.RANDOM_STATE)
    log.info("train %d houses, test %d houses", len(X_train), len(X_test))

    fitted, results, folds_all, params_all, test_pred, oof_pred = {}, [], [], {}, {}, {}
    for spec in models.get_model_specs(fitted):
        if quick and spec.is_ensemble and spec.name.startswith("Stacking"):
            continue
        log.info("Model: %s", spec.name)
        pipe, params, tune_s = tune(spec, X_train, y_train, quick)
        params_all[spec.name] = params
        oof, folds = cross_validate_oof(pipe, X_train, y_train, quick)
        folds.insert(0, "model", spec.name)
        folds_all.append(folds)
        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        fit_s = time.perf_counter() - t0
        pred = pipe.predict(X_test)
        fitted[spec.name], test_pred[spec.name], oof_pred[spec.name] = pipe, pred, oof
        m = regression_metrics(y_test, pred)
        row = {"model": spec.name}
        for k in ("rmse_log", "rmse_usd", "mae_usd", "r2_log"):
            row[f"cv_{k}_mean"], row[f"cv_{k}_std"] = folds[k].mean(), folds[k].std()
        row.update({f"test_{k}": v for k, v in m.items()})
        row.update({"tune_seconds": tune_s, "fit_seconds": fit_s})
        results.append(row)
        log.info("  CV RMSE(log) %.4f +/- %.4f | test RMSE(log) %.4f | test RMSE $%.0f", row["cv_rmse_log_mean"],
                 row["cv_rmse_log_std"], m["rmse_log"], m["rmse_usd"])

    table = pd.DataFrame(results)
    best_name = select_model(table)
    table["selected"] = table["model"] == best_name
    best = fitted[best_name]
    table.round(5).to_csv(rep / "metrics_table.csv", index=False)
    pd.concat(folds_all).round(5).to_csv(rep / "cv_fold_metrics.csv", index=False)
    save_json(params_all, rep / "best_params.json")

    plot_model_comparison(table, "cv_rmse_log_mean", "cv_rmse_log_std", fig / "model_comparison_cv_rmse.png",
                          "5-fold CV RMSE on log price (lower is better)")
    plot_residual_diagnostics(y_test.to_numpy(), test_pred[best_name], fig / "residual_diagnostics.png",
                              f"{best_name}: test-set residual diagnostics")
    plot_residual_diagnostics(y_train.to_numpy(), oof_pred[best_name], fig / "residual_diagnostics_oof.png",
                              f"{best_name}: out-of-fold residuals on the training set")
    plot_residuals_by_group(X_train["Neighborhood"], y_train, oof_pred[best_name], fig / "residuals_by_neighborhood.png",
                            f"{best_name}: out-of-fold residuals by neighborhood (training set)")
    largest_errors(X_test, y_test, test_pred[best_name]).to_csv(rep / "largest_test_errors.csv")

    lc_tables = {}
    # Ensembles are omitted here (a stacking learning curve needs hundreds of nested fits);
    # their components and the plain linear baseline show the bias/variance picture.
    singles = [n for n in fitted if not n.startswith(("Average", "Stacking"))]
    best_single = table[table["model"].isin(singles)].sort_values("cv_rmse_log_mean").iloc[0]["model"]
    for name in dict.fromkeys([config.BASELINE_MODEL, "Ridge", "XGBoost", best_single]):
        if name not in fitted:
            continue
        cv = KFold(n_splits=5 if not quick else 2, shuffle=True, random_state=config.RANDOM_STATE)
        _, lc = plot_learning_curve(clone(fitted[name]), X_train, y_train, cv, config.LEARNING_CURVE_SCORING,
                                    fig / f"learning_curve_{slug(name)}.png", f"Learning curve: {name}",
                                    n_jobs=config.N_JOBS)
        lc_tables[name] = lc.to_dict(orient="list")

    perm = permutation_importance(best, X_test, y_test, scoring="neg_root_mean_squared_error",
                                  n_repeats=5 if not quick else 2, random_state=config.RANDOM_STATE)
    perm_imp = pd.Series(perm.importances_mean, index=X_test.columns).sort_values(ascending=False)
    perm_imp.round(5).to_csv(rep / "permutation_importance.csv", header=["rmse_increase"])
    plot_importance(perm_imp, fig / "permutation_importance.png",
                    f"{best_name}: permutation importance (increase in test RMSE, log scale)")
    for name in ("XGBoost", "Lasso"):
        if name in fitted:
            imp = models.native_importance(fitted[name])
            if imp is not None:
                imp.round(5).to_csv(rep / f"model_importance_{slug(name)}.csv", header=["importance"])
                plot_importance(imp, fig / f"model_importance_{slug(name)}.png",
                                f"{name}: {'gain' if name == 'XGBoost' else '|standardised coefficient|'}")

    metadata = {
        "project": config.PROJECT_NAME, "model_name": best_name, "target": "log1p(SalePrice)",
        "schema": raw_schema(X_train), "test_metrics": regression_metrics(y_test, test_pred[best_name]),
        "cv_rmse_log_mean": float(table.loc[table["selected"], "cv_rmse_log_mean"].iloc[0]),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "random_state": config.RANDOM_STATE,
        "n_train": len(X_train), "n_test": len(X_test), "quick_mode": quick,
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__},
    }
    if not quick:
        save_artifact({"pipeline": best, "metadata": metadata}, config.MODEL_PATH)
    save_json({"selected_model": best_name, "metadata": metadata, "learning_curves": lc_tables}, rep / "summary.json")
    log.info("Selected %s", best_name)
    return {"table": table, "best_name": best_name}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Train and evaluate house price models.")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args(argv)
    out = run(quick=args.quick)
    cols = ["model", "cv_rmse_log_mean", "cv_rmse_log_std", "test_rmse_log", "test_rmse_usd", "test_mae_usd",
            "test_r2_log", "selected"]
    print(out["table"][cols].round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
