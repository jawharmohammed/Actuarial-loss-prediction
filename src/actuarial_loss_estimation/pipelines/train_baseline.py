"""Pipeline: train Dummy / Ridge / LightGBM baselines and write a submission.

Mirrors `notebooks/03_baseline.ipynb`. Loads processed features from
`data/processed/` (run `build_features` first).

Run:  python -m actuarial_loss_estimation.pipelines.train_baseline
"""
from __future__ import annotations

import argparse

import pandas as pd

from ..config import load_config
from ..data import loader
from ..models.baseline import build_dummy, build_ridge
from ..models.evaluate import compute_metrics, make_submission
from ..models.lightgbm_model import build_feature_matrix, train_lightgbm
from ..utils import get_logger

log = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Dummy / Ridge / LightGBM baselines")
    p.add_argument("--data-config", default="data")
    p.add_argument("--baseline-config", default="baseline")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    data_cfg = load_config(args.data_config)
    base_cfg = load_config(args.baseline_config)

    target_col = data_cfg["target"]

    log.info("Loading processed features …")
    train_features = loader.load_features("train")
    val_features = loader.load_features("val")
    test_features = loader.load_features("test")
    y_train_log, y_val_log, _, _ = loader.load_targets()
    test_ids = loader.load_test_ids(data_cfg["raw"]["test_filename"], id_col=data_cfg["id_col"])

    results: list[dict] = []
    val_preds: dict = {}
    fitted: dict = {}

    # ── Dummy ─────────────────────────────────────────────────────────────────
    log.info("Training Dummy …")
    dummy = build_dummy()
    dummy.fit(train_features, y_train_log)
    preds = dummy.predict(val_features)
    results.append(compute_metrics(y_val_log, preds, name="Dummy (mean)"))
    val_preds["Dummy (mean)"] = preds
    fitted["Dummy (mean)"] = (dummy, test_features)

    # ── Ridge ─────────────────────────────────────────────────────────────────
    log.info("Training Ridge …")
    ridge = build_ridge(alpha=base_cfg["ridge"]["alpha"], imputer_strategy=base_cfg["ridge"]["imputer_strategy"])
    ridge.fit(train_features, y_train_log)
    preds = ridge.predict(val_features)
    results.append(compute_metrics(y_val_log, preds, name="Ridge (tabular)"))
    val_preds["Ridge (tabular)"] = preds
    fitted["Ridge (tabular)"] = (ridge, test_features)

    # ── LightGBM tabular ──────────────────────────────────────────────────────
    log.info("Training LightGBM (tabular) …")
    lgb_tab = train_lightgbm(
        train_features, y_train_log, val_features, y_val_log,
        params=base_cfg["lightgbm"],
        early_stopping_rounds=base_cfg["early_stopping_rounds"],
        log_evaluation_period=base_cfg["log_evaluation_period"],
    )
    preds = lgb_tab.predict(val_features)
    results.append(compute_metrics(y_val_log, preds, name="LightGBM (tabular)"))
    val_preds["LightGBM (tabular)"] = preds
    fitted["LightGBM (tabular)"] = (lgb_tab, test_features)

    # ── LightGBM tabular + embeddings (optional) ──────────────────────────────
    if base_cfg["embeddings"]["use"]:
        log.info("Loading embeddings …")
        emb_tr = loader.load_embeddings("train")
        emb_va = loader.load_embeddings("val")
        emb_te = loader.load_embeddings("test")

        X_tr, pca = build_feature_matrix(
            train_features, emb_tr, fit_pca=True,
            n_components=base_cfg["embeddings"]["pca_components"],
        )
        X_va, _ = build_feature_matrix(val_features, emb_va, pca=pca,
                                       n_components=base_cfg["embeddings"]["pca_components"])
        X_te, _ = build_feature_matrix(test_features, emb_te, pca=pca,
                                       n_components=base_cfg["embeddings"]["pca_components"])

        log.info("Training LightGBM (tabular + embeddings) …")
        lgb_full = train_lightgbm(
            X_tr, y_train_log, X_va, y_val_log,
            params=base_cfg["lightgbm"],
            early_stopping_rounds=base_cfg["early_stopping_rounds"],
            log_evaluation_period=base_cfg["log_evaluation_period"],
        )
        preds = lgb_full.predict(X_va)
        results.append(compute_metrics(y_val_log, preds, name="LightGBM (tabular + embeddings)"))
        val_preds["LightGBM (tabular + embeddings)"] = preds
        fitted["LightGBM (tabular + embeddings)"] = (lgb_full, X_te)

    # ── Summary + submission ──────────────────────────────────────────────────
    results_df = pd.DataFrame(results).set_index("model").sort_values("rmse")
    print("\nVal-set performance (sorted by RMSE $):")
    print(results_df.to_string(float_format="{:.2f}".format))

    best_name = results_df.index[0]
    best_model, X_test_best = fitted[best_name]
    log.info("Best model: %s", best_name)

    preds_test = best_model.predict(X_test_best)
    submission = make_submission(preds_test, test_ids, target_col=target_col, target_type="log1p")
    out_path = loader.save_submission(submission, base_cfg["submission_filename"])
    log.info("Submission saved → %s", out_path)


if __name__ == "__main__":
    main()
