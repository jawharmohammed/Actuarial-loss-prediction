"""LightGBM training helpers and feature-matrix assembly with optional embeddings."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA


def build_feature_matrix(
    tabular: pd.DataFrame,
    embeddings: np.ndarray | None = None,
    pca: PCA | None = None,
    n_components: int = 50,
    fit_pca: bool = False,
    use_embeddings: bool = True,
    seed: int = 42,
) -> tuple[pd.DataFrame, PCA | None]:
    """Concatenate tabular features with PCA-reduced embeddings.

    When `use_embeddings=False` or `embeddings is None`, returns the tabular
    features unchanged and `pca=None`.
    """
    if not use_embeddings or embeddings is None:
        return tabular.reset_index(drop=True).copy(), None

    if fit_pca or pca is None:
        pca = PCA(n_components=n_components, random_state=seed)
        emb_reduced = pca.fit_transform(embeddings)
    else:
        emb_reduced = pca.transform(embeddings)

    cols = [f"emb_{i}" for i in range(pca.n_components_)]
    emb_df = pd.DataFrame(emb_reduced, columns=cols)
    return pd.concat([tabular.reset_index(drop=True), emb_df], axis=1), pca


def train_lightgbm(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    params: dict,
    early_stopping_rounds: int = 50,
    log_evaluation_period: int = 200,
) -> lgb.LGBMRegressor:
    """Fit a LightGBM regressor with early stopping on the validation set."""
    model = lgb.LGBMRegressor(**params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[
            lgb.early_stopping(early_stopping_rounds, verbose=False),
            lgb.log_evaluation(log_evaluation_period),
        ],
    )
    return model
