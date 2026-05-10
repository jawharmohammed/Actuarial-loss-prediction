"""Optuna hyperparameter optimisation for LightGBM."""
from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from optuna.samplers import TPESampler
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold


def cross_validate_lgbm(
    X: pd.DataFrame,
    y_log: np.ndarray,
    y_raw: np.ndarray,
    params: dict,
    target_type: str = "log1p",
    n_folds: int = 5,
    early_stopping_rounds: int = 50,
    seed: int = 42,
    verbose: bool = False,
) -> dict[str, Any]:
    """K-fold CV for LightGBM; always scores RMSE/$ regardless of `target_type`."""
    y = y_log if target_type == "log1p" else y_raw
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)

    fold_rmses: list[float] = []
    best_iters: list[float] = []
    oof_preds: np.ndarray = np.zeros(len(y))

    for fold, (tr_idx, vl_idx) in enumerate(kf.split(X), start=1):
        X_tr, X_vl = X.iloc[tr_idx], X.iloc[vl_idx]
        y_tr, y_vl = y[tr_idx], y[vl_idx]
        y_vl_raw = y_raw[vl_idx]

        model = lgb.LGBMRegressor(**params)
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_vl, y_vl)],
            callbacks=[
                lgb.early_stopping(early_stopping_rounds, verbose=False),
                lgb.log_evaluation(-1),
            ],
        )
        preds = model.predict(X_vl)
        oof_preds[vl_idx] = preds

        preds_raw = (
            np.expm1(preds).clip(min=0) if target_type == "log1p" else preds.clip(min=0)
        )
        fold_rmse = float(np.sqrt(mean_squared_error(y_vl_raw, preds_raw)))
        fold_rmses.append(fold_rmse)
        best_iters.append(model.best_iteration_)

        if verbose:
            print(f"  Fold {fold}/{n_folds}  RMSE=${fold_rmse:>10,.0f}  best_iter={model.best_iteration_}")

    return {
        "mean_rmse": float(np.mean(fold_rmses)),
        "std_rmse": float(np.std(fold_rmses)),
        "fold_rmses": fold_rmses,
        "mean_best_iter": float(np.mean(best_iters)),
        "oof_preds": oof_preds,
    }


def make_lgbm_params(
    trial: optuna.Trial,
    search_space: dict,
    max_estimators: int,
    seed: int,
) -> tuple[dict, str]:
    """Sample LightGBM params + target_type from `trial`."""
    s = search_space
    target_type = trial.suggest_categorical("target_type", s["target_types"])

    params: dict = {
        "boosting_type":     "gbdt",
        "n_estimators":      max_estimators,
        "learning_rate":     trial.suggest_float("learning_rate",     s["learning_rate"]["low"], s["learning_rate"]["high"], log=s["learning_rate"]["log"]),
        "num_leaves":        trial.suggest_int(  "num_leaves",        s["num_leaves"]["low"],   s["num_leaves"]["high"]),
        "max_depth":         trial.suggest_int(  "max_depth",         s["max_depth"]["low"],    s["max_depth"]["high"]),
        "min_child_samples": trial.suggest_int(  "min_child_samples", s["min_child_samples"]["low"], s["min_child_samples"]["high"]),
        "subsample":         trial.suggest_float("subsample",         s["subsample"]["low"],    s["subsample"]["high"]),
        "subsample_freq":    1,
        "colsample_bytree":  trial.suggest_float("colsample_bytree",  s["colsample_bytree"]["low"], s["colsample_bytree"]["high"]),
        "reg_alpha":         trial.suggest_float("reg_alpha",         s["reg_alpha"]["low"],    s["reg_alpha"]["high"], log=s["reg_alpha"]["log"]),
        "reg_lambda":        trial.suggest_float("reg_lambda",        s["reg_lambda"]["low"],   s["reg_lambda"]["high"], log=s["reg_lambda"]["log"]),
        "min_split_gain":    trial.suggest_float("min_split_gain",    s["min_split_gain"]["low"], s["min_split_gain"]["high"]),
        "random_state":      seed,
        "n_jobs":            -1,
        "verbose":           -1,
    }

    if target_type == "raw":
        objective = trial.suggest_categorical("objective", s["raw_objectives"])
        params["objective"] = objective
        if objective == "tweedie":
            params["tweedie_variance_power"] = trial.suggest_float(
                "tweedie_variance_power",
                s["tweedie_variance_power"]["low"],
                s["tweedie_variance_power"]["high"],
            )
    else:
        params["objective"] = "regression"

    return params, target_type


def build_objective(
    X: pd.DataFrame,
    y_log: np.ndarray,
    y_raw: np.ndarray,
    cv_cfg: dict,
    optuna_cfg: dict,
    search_space: dict,
    seed: int,
):
    """Return an Optuna objective minimising mean RMSE/$ over K-fold CV."""
    def objective(trial: optuna.Trial) -> float:
        params, target_type = make_lgbm_params(
            trial, search_space, max_estimators=optuna_cfg["max_estimators"], seed=seed
        )
        result = cross_validate_lgbm(
            X, y_log, y_raw, params=params,
            target_type=target_type,
            n_folds=cv_cfg["n_folds"],
            early_stopping_rounds=cv_cfg["early_stopping_rounds"],
            seed=seed,
            verbose=False,
        )
        trial.set_user_attr("target_type",    target_type)
        trial.set_user_attr("mean_best_iter", result["mean_best_iter"])
        trial.set_user_attr("std_rmse",       result["std_rmse"])
        return result["mean_rmse"]

    return objective


def run_hpo(
    X: pd.DataFrame,
    y_log: np.ndarray,
    y_raw: np.ndarray,
    cv_cfg: dict,
    optuna_cfg: dict,
    search_space: dict,
    seed: int = 42,
) -> optuna.Study:
    """Run an Optuna TPE study; returns the completed Study."""
    sampler = TPESampler(seed=seed)
    study = optuna.create_study(
        direction=optuna_cfg.get("direction", "minimize"),
        sampler=sampler,
        study_name=optuna_cfg.get("study_name", "lgbm_actuarial"),
    )
    study.optimize(
        build_objective(X, y_log, y_raw, cv_cfg, optuna_cfg, search_space, seed),
        n_trials=optuna_cfg["n_trials"],
        show_progress_bar=True,
    )
    return study


def get_final_params(
    study: optuna.Study,
    final_train_cfg: dict,
    fallback_max_estimators: int,
    seed: int,
) -> tuple[dict, str]:
    """Extract best Optuna params; scale `n_estimators` from CV best iteration."""
    mean_best_iter = study.best_trial.user_attrs.get("mean_best_iter", fallback_max_estimators)
    n_est = int(mean_best_iter * final_train_cfg["n_estimators_multiplier"]) + final_train_cfg["n_estimators_buffer"]
    target_type = study.best_trial.user_attrs.get("target_type", "log1p")

    params: dict = {
        "boosting_type":  "gbdt",
        "n_estimators":   n_est,
        "random_state":   seed,
        "n_jobs":         -1,
        "verbose":        -1,
        "subsample_freq": 1,
    }
    params.update(study.best_params)
    params.pop("target_type", None)
    return params, target_type
