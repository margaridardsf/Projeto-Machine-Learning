"""Auxiliary functions imported by my_model.py (and reused by train.py)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def build_features(df: pd.DataFrame, state: dict[str, Any]) -> np.ndarray:
    """Create the data matrix X using only the values stored in `state`.

    Column order: selected lag columns, YDOY, sin_doy, one-hot spatial clusters.
    The input DataFrame is not modified.

    Missing values in a lag column are filled with the training median of the
    same (spatial_cluster, Season), falling back to the Season median and then
    to the global median. The medians are computed after the log transform.
    """
    clusters = df["spatial_cluster"].astype(int).to_numpy()
    seasons = df["Season"].to_numpy()
    columns = []

    for col in state["lag_cols"]:
        values = df[col].to_numpy(dtype=float, copy=True)
        if col in state["log_cols"]:
            values = np.log1p(values)

        medians = state["medians"][col]
        for i in np.flatnonzero(np.isnan(values)):
            season_fill = medians["season"].get(seasons[i], medians["global"])
            values[i] = medians["cluster_season"].get((int(clusters[i]), seasons[i]), season_fill)
        columns.append(values)

    day_of_year = pd.to_datetime(df["Date"]).dt.dayofyear.to_numpy(dtype=float)
    columns.append(df["YDOY"].to_numpy(dtype=float))
    columns.append(np.sin(2 * np.pi * day_of_year / 365.25))

    for cluster in state["clusters"]:
        columns.append((clusters == cluster).astype(float))

    return np.column_stack(columns)
