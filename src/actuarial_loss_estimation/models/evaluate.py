"""Metrics, evaluation table, submission writer."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_metrics(
    y_log: np.ndarray,
    preds: np.ndarray,
    name: str = "",
    target_type: str = "log1p",
    verbose: bool = True,
) -> dict[str, float]:
    """RMSE / MAE / MedAE / MAPE / R² in raw-dollar space.

    `target_type='log1p'` means `preds` and `y_log` are in log1p space; we
    expm1 them for dollar-space scoring. `target_type='raw'` means `preds`
    are raw dollars (we still log1p them for R²).
    """
    y_raw = np.expm1(y_log)
    preds_raw = np.expm1(preds).clip(min=0) if target_type == "log1p" else preds.clip(min=0)

    rmse = float(np.sqrt(mean_squared_error(y_raw, preds_raw)))
    mae = float(mean_absolute_error(y_raw, preds_raw))
    medae = float(np.median(np.abs(y_raw - preds_raw)))
    mape = float(np.mean(np.abs((y_raw - preds_raw) / y_raw)) * 100)
    r2 = float(r2_score(y_log, np.log1p(preds_raw)))

    if verbose:
        print(f"{name:<42}  RMSE=${rmse:>12,.0f}  MAE=${mae:>10,.0f}  "
              f"MedAE=${medae:>8,.0f}  MAPE={mape:5.1f}%  R²={r2:.4f}")

    return {"model": name, "rmse": rmse, "mae": mae, "medae": medae, "mape": mape, "r2": r2}


def make_submission(
    preds: np.ndarray,
    test_ids: pd.Series,
    target_col: str = "UltimateIncurredClaimCost",
    target_type: str = "log1p",
) -> pd.DataFrame:
    """Build a Kaggle submission DataFrame from raw or log1p predictions."""
    preds_raw = np.expm1(preds).clip(min=0) if target_type == "log1p" else np.clip(preds, 0, None)
    return pd.DataFrame({"ClaimNumber": test_ids.values, target_col: preds_raw})
