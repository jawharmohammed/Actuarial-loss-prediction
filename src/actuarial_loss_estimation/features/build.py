"""End-to-end feature engineering orchestrator.

Mirrors `notebooks/02_feature_engineering.ipynb`:
  raw → train/val split → date+kw+tfidf features → ColumnTransformer
  → optional OpenAI embeddings → save processed parquet/npy.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from ..data import loader, splits
from ..utils import get_logger
from .date_features import add_date_features
from .embeddings import embed_texts
from .keyword_flags import add_keyword_flags
from .preprocessor import build_preprocessor, clean_feature_names
from .tfidf import fit_tfidf_svd, transform_tfidf_svd

log = get_logger(__name__)


@dataclass
class ProcessedSplits:
    train_features: pd.DataFrame
    val_features: pd.DataFrame
    test_features: pd.DataFrame
    y_train_log: np.ndarray
    y_val_log: np.ndarray
    embeddings_train: np.ndarray | None = None
    embeddings_val: np.ndarray | None = None
    embeddings_test: np.ndarray | None = None


def _concat(base: pd.DataFrame, *parts: pd.DataFrame) -> pd.DataFrame:
    """Concatenate after `reset_index(drop=True)` to avoid train_test_split misalignment."""
    pieces = [base.reset_index(drop=True)] + [p.reset_index(drop=True) for p in parts]
    return pd.concat(pieces, axis=1)


def build_features(
    data_cfg: dict[str, Any],
    feat_cfg: dict[str, Any],
) -> ProcessedSplits:
    """Run the full feature pipeline and return everything needed by downstream models."""
    target = data_cfg["target"]
    initial = data_cfg["initial_cost_col"]

    log.info("Loading raw train/test …")
    train_raw = loader.load_raw_train(data_cfg["raw"]["train_filename"])
    test_raw = loader.load_raw_test(data_cfg["raw"]["test_filename"])

    log.info("Splitting train → train/val (test_size=%.2f, seed=%d)",
             data_cfg["split"]["test_size"], data_cfg["split"]["random_state"])
    train_split, val = splits.train_val_split(
        train_raw,
        test_size=data_cfg["split"]["test_size"],
        random_state=data_cfg["split"]["random_state"],
    )

    log.info("Adding date / wage / dependency features …")
    train_split = add_date_features(train_split, initial_cost_col=initial, clip=feat_cfg["clip"])
    val = add_date_features(val, initial_cost_col=initial, clip=feat_cfg["clip"])
    test = add_date_features(test_raw, initial_cost_col=initial, clip=feat_cfg["clip"])

    log.info("Extracting keyword flags …")
    train_kw = add_keyword_flags(train_split)
    val_kw = add_keyword_flags(val)
    test_kw = add_keyword_flags(test)

    extras_train: list[pd.DataFrame] = [train_kw]
    extras_val: list[pd.DataFrame] = [val_kw]
    extras_test: list[pd.DataFrame] = [test_kw]

    if feat_cfg["tfidf"]["enabled"]:
        log.info("Fitting TF-IDF + TruncatedSVD on train …")
        tfidf_train, vec, svd = fit_tfidf_svd(
            train_split["ClaimDescription"],
            n_components=feat_cfg["tfidf"]["n_components"],
            max_features=feat_cfg["tfidf"]["max_features"],
            ngram_range=tuple(feat_cfg["tfidf"]["ngram_range"]),
            stop_words=feat_cfg["tfidf"]["stop_words"],
            random_state=feat_cfg["tfidf"]["random_state"],
        )
        tfidf_val = transform_tfidf_svd(val["ClaimDescription"], vec, svd)
        tfidf_test = transform_tfidf_svd(test["ClaimDescription"], vec, svd)
        extras_train.append(tfidf_train)
        extras_val.append(tfidf_val)
        extras_test.append(tfidf_test)

    train_split = _concat(train_split, *extras_train)
    val = _concat(val, *extras_val)
    test = _concat(test, *extras_test)

    # ── Targets ────────────────────────────────────────────────────────────────
    cap = data_cfg["target_transform"]["cap"]
    y_train_log = np.log1p(train_split[target].clip(upper=cap)).to_numpy()
    y_val_log = np.log1p(val[target]).to_numpy()
    n_clipped = int((train_split[target] > cap).sum())
    log.info("Target clipped at %s on %d/%d train rows", f"{cap:,}", n_clipped, len(train_split))

    # ── ColumnTransformer ──────────────────────────────────────────────────────
    drop_cols = feat_cfg["drop_cols"]
    X_train = train_split.drop(columns=[c for c in drop_cols if c in train_split.columns])
    X_val = val.drop(columns=[c for c in drop_cols if c in val.columns])
    X_test = test.drop(columns=[c for c in drop_cols if c in test.columns])

    pipeline = Pipeline(steps=[("preprocessor", build_preprocessor())])
    pipeline.fit(X_train)

    names = clean_feature_names(list(pipeline.get_feature_names_out()))
    train_features = pd.DataFrame(pipeline.transform(X_train), columns=names)
    val_features = pd.DataFrame(pipeline.transform(X_val), columns=names)
    test_features = pd.DataFrame(pipeline.transform(X_test), columns=names)

    log.info("Tabular feature matrix shapes — train=%s val=%s test=%s",
             train_features.shape, val_features.shape, test_features.shape)

    # ── OpenAI embeddings (always regenerate per user choice) ──────────────────
    embeddings_train = embeddings_val = embeddings_test = None
    if feat_cfg["embeddings"]["enabled"]:
        text_col = feat_cfg["embeddings"]["text_column"]
        log.info("Generating OpenAI embeddings (model=%s) — this can be slow & costs $$$",
                 feat_cfg["embeddings"]["model"])
        embeddings_train = embed_texts(
            train_split[text_col].fillna("").astype(str).tolist(),
            model=feat_cfg["embeddings"]["model"],
            batch_size=feat_cfg["embeddings"]["batch_size"],
            max_concurrent=feat_cfg["embeddings"]["max_concurrent"],
            desc="train",
        )
        embeddings_val = embed_texts(
            val[text_col].fillna("").astype(str).tolist(),
            model=feat_cfg["embeddings"]["model"],
            batch_size=feat_cfg["embeddings"]["batch_size"],
            max_concurrent=feat_cfg["embeddings"]["max_concurrent"],
            desc="val",
        )
        embeddings_test = embed_texts(
            test[text_col].fillna("").astype(str).tolist(),
            model=feat_cfg["embeddings"]["model"],
            batch_size=feat_cfg["embeddings"]["batch_size"],
            max_concurrent=feat_cfg["embeddings"]["max_concurrent"],
            desc="test",
        )

    return ProcessedSplits(
        train_features=train_features,
        val_features=val_features,
        test_features=test_features,
        y_train_log=y_train_log,
        y_val_log=y_val_log,
        embeddings_train=embeddings_train,
        embeddings_val=embeddings_val,
        embeddings_test=embeddings_test,
    )


def save_processed(processed: ProcessedSplits) -> None:
    loader.save_features(processed.train_features, "train")
    loader.save_features(processed.val_features, "val")
    loader.save_features(processed.test_features, "test")
    loader.save_targets(processed.y_train_log, processed.y_val_log)
    if processed.embeddings_train is not None:
        loader.save_embeddings(processed.embeddings_train, "train")
        loader.save_embeddings(processed.embeddings_val, "val")
        loader.save_embeddings(processed.embeddings_test, "test")
