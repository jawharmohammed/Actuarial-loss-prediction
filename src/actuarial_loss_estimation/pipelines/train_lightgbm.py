"""Pipeline: LightGBM with Optuna HPO, final retrain, submission.

Mirrors `notebooks/04_lightgbm_optuna.ipynb`.

Run:  python -m actuarial_loss_estimation.pipelines.train_lightgbm
      python -m actuarial_loss_estimation.pipelines.train_lightgbm --use-embeddings
      python -m actuarial_loss_estimation.pipelines.train_lightgbm --n-trials 5    # quick smoke test
"""
from __future__ import annotations

import argparse

import optuna

from ..config import load_config
from ..data import loader
from ..models.evaluate import compute_metrics, make_submission
from ..models.lightgbm_model import build_feature_matrix, train_lightgbm
from ..models.tuning import get_final_params, run_hpo
from ..utils import get_logger, set_seed

log = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Tune LightGBM with Optuna and train the final model")
    p.add_argument("--data-config", default="data")
    p.add_argument("--model-config", default="lightgbm")
    p.add_argument("--n-trials", type=int, default=None, help="Override optuna.n_trials")
    p.add_argument("--use-embeddings", action="store_true", help="Override embeddings.use=true")
    p.add_argument("--no-embeddings", action="store_true", help="Override embeddings.use=false")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    data_cfg = load_config(args.data_config)
    cfg = load_config(args.model_config)

    if args.n_trials is not None:
        cfg["optuna"]["n_trials"] = args.n_trials
    if args.use_embeddings:
        cfg["embeddings"]["use"] = True
    if args.no_embeddings:
        cfg["embeddings"]["use"] = False

    seed = cfg["seed"]
    set_seed(seed)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    # ── Load data ─────────────────────────────────────────────────────────────
    log.info("Loading processed features …")
    train_features = loader.load_features("train")
    val_features = loader.load_features("val")
    test_features = loader.load_features("test")
    y_train_log, y_val_log, y_train_raw, y_val_raw = loader.load_targets()
    test_ids = loader.load_test_ids(data_cfg["raw"]["test_filename"], id_col=data_cfg["id_col"])

    use_emb = cfg["embeddings"]["use"]
    emb_tr = loader.load_embeddings("train") if use_emb else None
    emb_va = loader.load_embeddings("val") if use_emb else None
    emb_te = loader.load_embeddings("test") if use_emb else None

    X_train, pca = build_feature_matrix(
        train_features, emb_tr, fit_pca=True,
        n_components=cfg["embeddings"]["pca_components"],
        use_embeddings=use_emb, seed=seed,
    )
    X_val, _ = build_feature_matrix(
        val_features, emb_va, pca=pca,
        n_components=cfg["embeddings"]["pca_components"],
        use_embeddings=use_emb, seed=seed,
    )
    X_test, _ = build_feature_matrix(
        test_features, emb_te, pca=pca,
        n_components=cfg["embeddings"]["pca_components"],
        use_embeddings=use_emb, seed=seed,
    )
    log.info("X_train=%s  X_val=%s  X_test=%s  embeddings=%s", X_train.shape, X_val.shape, X_test.shape, use_emb)

    # ── Optuna HPO ────────────────────────────────────────────────────────────
    log.info("Starting Optuna HPO — %d trials × %d-fold CV", cfg["optuna"]["n_trials"], cfg["cv"]["n_folds"])
    study = run_hpo(
        X_train, y_train_log, y_train_raw,
        cv_cfg=cfg["cv"],
        optuna_cfg=cfg["optuna"],
        search_space=cfg["search_space"],
        seed=seed,
    )
    best_target_type = study.best_trial.user_attrs.get("target_type", "log1p")
    log.info("Best trial #%d  CV RMSE=$%s  target_type=%s",
             study.best_trial.number, f"{study.best_value:,.0f}", best_target_type)

    # ── Final retrain on train, eval on val ───────────────────────────────────
    final_params, target_type = get_final_params(
        study,
        final_train_cfg=cfg["final_train"],
        fallback_max_estimators=cfg["optuna"]["max_estimators"],
        seed=seed,
    )
    y_tr = y_train_log if target_type == "log1p" else y_train_raw
    y_va = y_val_log if target_type == "log1p" else y_val_raw

    log.info("Retraining final model — target_type=%s", target_type)
    final_model = train_lightgbm(
        X_train, y_tr, X_val, y_va,
        params=final_params,
        early_stopping_rounds=cfg["cv"]["early_stopping_rounds"],
        log_evaluation_period=100,
    )

    val_preds = final_model.predict(X_val)
    compute_metrics(y_val_log, val_preds, name="LightGBM (Optuna) val", target_type=target_type)

    # ── Submission ────────────────────────────────────────────────────────────
    test_preds = final_model.predict(X_test)
    submission = make_submission(test_preds, test_ids, target_col=data_cfg["target"], target_type=target_type)
    out_path = loader.save_submission(submission, cfg["submission_filename"])
    log.info("Submission saved → %s  (target_type=%s)", out_path, target_type)


if __name__ == "__main__":
    main()
