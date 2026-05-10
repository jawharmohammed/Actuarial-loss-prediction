"""Date / wage / dependency feature engineering."""
from __future__ import annotations

import numpy as np
import pandas as pd


def add_date_features(
    df: pd.DataFrame,
    initial_cost_col: str = "InitialIncurredCalimsCost",
    clip: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Clip outlier wages/costs, then derive temporal, wage-ratio, and dependency features."""
    clip = clip or {"hours_worked_per_week": 80, "weekly_wages": 2_000, "initial_cost": 200_000}

    df = df.copy()
    df["DateTimeOfAccident"] = pd.to_datetime(df["DateTimeOfAccident"], errors="coerce")
    df["DateReported"] = pd.to_datetime(df["DateReported"], errors="coerce")

    df["HoursWorkedPerWeek"] = df["HoursWorkedPerWeek"].clip(upper=clip["hours_worked_per_week"])
    df["WeeklyWages"] = df["WeeklyWages"].clip(upper=clip["weekly_wages"])
    df[initial_cost_col] = df[initial_cost_col].clip(upper=clip["initial_cost"])

    df["AccidentYear"] = df["DateTimeOfAccident"].dt.year

    month = df["DateTimeOfAccident"].dt.month
    dow = df["DateTimeOfAccident"].dt.dayofweek
    df["AccidentMonth_sin"] = np.sin(2 * np.pi * month / 12)
    df["AccidentMonth_cos"] = np.cos(2 * np.pi * month / 12)
    df["AccidentDayOfWeek_sin"] = np.sin(2 * np.pi * dow / 7)
    df["AccidentDayOfWeek_cos"] = np.cos(2 * np.pi * dow / 7)

    delay = (df["DateReported"] - df["DateTimeOfAccident"]).dt.days.clip(lower=0)
    df["ReportingDelay_log1p"] = np.log1p(delay)

    hours = df["HoursWorkedPerWeek"].replace(0, np.nan)
    days = df["DaysWorkedPerWeek"].replace(0, np.nan)
    df["HourlyWage"] = (df["WeeklyWages"] / hours).replace([np.inf, -np.inf], np.nan)
    df["DailyWage"] = (df["WeeklyWages"] / days).replace([np.inf, -np.inf], np.nan)

    df["InitialCostToWageRatio"] = df[initial_cost_col] / (df["WeeklyWages"] + 1)
    df["InitialCost_log1p"] = np.log1p(df[initial_cost_col])

    df["TotalDependants"] = df["DependentChildren"] + df["DependentsOther"]
    return df
