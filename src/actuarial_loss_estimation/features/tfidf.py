"""TF-IDF + TruncatedSVD reduction of ClaimDescription.

The vectoriser is fitted on training data only; val/test are transformed
with the fitted objects. We expose `fit_tfidf_svd` for the train pass and
`transform_tfidf_svd` for downstream splits.
"""
from __future__ import annotations

import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer


def _component_names(n: int) -> list[str]:
    return [f"claim_desc_tfidf_{i}" for i in range(n)]


def fit_tfidf_svd(
    train_text: pd.Series,
    n_components: int = 10,
    max_features: int = 150,
    ngram_range: tuple[int, int] = (1, 2),
    stop_words: str = "english",
    random_state: int = 42,
) -> tuple[pd.DataFrame, TfidfVectorizer, TruncatedSVD]:
    vec = TfidfVectorizer(max_features=max_features, stop_words=stop_words, ngram_range=ngram_range)
    svd = TruncatedSVD(n_components=n_components, random_state=random_state)

    text = train_text.fillna("").astype(str)
    matrix = vec.fit_transform(text)
    reduced = svd.fit_transform(matrix)
    return pd.DataFrame(reduced, columns=_component_names(n_components)), vec, svd


def transform_tfidf_svd(
    text: pd.Series,
    vec: TfidfVectorizer,
    svd: TruncatedSVD,
) -> pd.DataFrame:
    cleaned = text.fillna("").astype(str)
    reduced = svd.transform(vec.transform(cleaned))
    return pd.DataFrame(reduced, columns=_component_names(svd.n_components))
