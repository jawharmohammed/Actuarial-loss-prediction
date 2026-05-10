"""Simple baseline regressors (Dummy, Ridge)."""
from __future__ import annotations

from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_dummy(strategy: str = "mean") -> DummyRegressor:
    return DummyRegressor(strategy=strategy)


def build_ridge(alpha: float = 10.0, imputer_strategy: str = "median") -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy=imputer_strategy)),
        ("scaler",  StandardScaler()),
        ("ridge",   Ridge(alpha=alpha)),
    ])
