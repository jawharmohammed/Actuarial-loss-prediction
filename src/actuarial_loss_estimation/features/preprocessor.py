"""ColumnTransformer for the tabular pipeline."""
from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder


def build_preprocessor() -> ColumnTransformer:
    """Build the ColumnTransformer: log-wages, ordinal/one-hot categoricals, passthrough remainder."""
    marital_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(drop="first", sparse_output=False)),
    ])

    return ColumnTransformer(
        transformers=[
            ("log_wages",   FunctionTransformer(lambda X: np.log1p(np.abs(X)), feature_names_out="one-to-one"),
                            ["WeeklyWages"]),
            ("ordinal_cat", OrdinalEncoder(),
                            ["PartTimeFullTime"]),
            ("gender",      OneHotEncoder(drop="first", sparse_output=False),
                            ["Gender"]),
            ("marital",     marital_pipe,
                            ["MaritalStatus"]),
        ],
        remainder="passthrough",
    )


def clean_feature_names(names: list[str]) -> list[str]:
    """Strip the `transformer__` prefix that ColumnTransformer adds to output names."""
    return [n.split("__", 1)[-1] for n in names]
