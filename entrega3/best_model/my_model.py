"""Grading interface for Task 2: Pseudo-nitzschia concentration class (0, 1, 2, 3)."""

from __future__ import annotations

from pathlib import Path
import pickle
from typing import Any

import numpy as np
import pandas as pd

from utils import build_features


def load_model(model_path: str | Path) -> Any:
    """Return the fitted predictor and its plain numerical state (a dictionary)."""
    with Path(model_path).open("rb") as handle:
        return pickle.load(handle)


def predict(model: Any, day_and_lag_features_df: pd.DataFrame) -> np.ndarray:
    """Return the predicted PN class as an integer NumPy array with shape (1,).

    day_and_lag_features_df holds the prediction day's features and lags. If it
    has more than one row, the row with the latest Date is the one predicted.
    """
    # Explicit date sorting on a new object, so the input is preserved
    dates = pd.to_datetime(day_and_lag_features_df["Date"])
    order = np.argsort(dates.to_numpy(), kind="stable")
    current_day = day_and_lag_features_df.iloc[order[-1:]]

    X = build_features(current_day, model)
    label = model["classifier"].predict(X)[0]

    return np.asarray([label], dtype=int)
