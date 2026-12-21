"""Preprocessing for Task 2 (PN concentration class).

Everything here is written explicitly with NumPy/Pandas and plain
sklearn.preprocessing / sklearn.linear_model objects (no Pipeline,
ColumnTransformer or sklearn.impute objects, per the project rules in
Section 7 of the handout). All statistics (medians, regression
coefficients, scaler parameters) are fitted on the training+validation
years only and then applied, unchanged, to the test year.

Main entry point: prepare_data(...)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, Ridge
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

# ----------------------------------------------------------------------
# Dataset constants (from classification_task2_train.xlsx)
# ----------------------------------------------------------------------
DATA_PATH_DEFAULT = "classification_task2_train.xlsx"
N_LAGS = 46                       # lag0 ... lag45
ALL_LAGS = list(range(N_LAGS))

TIME_VARS = [
    "SST", "UI", "CHL", "CHL_uncertainty",
    "DIATO", "DIATO_uncertainty", "DINO", "DINO_uncertainty",
    "HAPTO", "HAPTO_uncertainty", "GREEN", "GREEN_uncertainty",
    "PROKAR", "PROKAR_uncertainty", "PROCHLO", "PROCHLO_uncertainty",
    "MICRO", "MICRO_uncertainty", "NANO", "NANO_uncertainty",
    "PICO", "PICO_uncertainty",
]
SEASONS = ["Winter", "Spring", "Summer", "Fall"]
CLUSTERS = [0, 1, 2, 3, 4, 5]

VALID_TEST_YEARS = {"2018", "2019", "2020"}
VALID_MISSING_STRATEGIES = {
    "global_median", "season_median", "cluster_season_median",
    "doy_window_median", "ridge_regression", "lasso_regression",
}
VALID_SCALES = {"standard", "minmax", "robust", "none"}

DOY_WINDOW = 15          # +/- days for "doy_window_median"
RIDGE_ALPHA = 1.0        # fixed regularization strength for the imputation models
LASSO_ALPHA = 0.01
MIN_ROWS_TO_FIT_REGRESSION = 10   # below this, fall back to the global median


# ----------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------
def _circular_doy_distance(doy_a, doy_b, period=365.0):
    """Shortest distance between two days-of-year on a circular calendar."""
    diff = np.abs(doy_a - doy_b)
    return np.minimum(diff, period - diff)


def _merge_clusters(series, merge_clusters_2_3):
    """Return spatial_cluster with cluster 3 folded into cluster 2 if asked."""
    series = series.copy()
    if merge_clusters_2_3:
        series = series.replace(3, 2)
    return series


def _cluster_dummies(cluster_series, merge_clusters_2_3):
    """One-hot columns for spatial_cluster, always in a fixed column order."""
    labels = [c for c in CLUSTERS if not (merge_clusters_2_3 and c == 3)]
    return pd.DataFrame(
        {f"cluster_{c}": (cluster_series == c).astype(float) for c in labels},
        index=cluster_series.index,
    )


def _make_scaler(scale):
    if scale == "standard":
        return StandardScaler()
    if scale == "minmax":
        return MinMaxScaler()
    if scale == "robust":
        return RobustScaler()
    if scale == "none":
        return None
    raise ValueError(f"Unknown scale '{scale}', must be one of {VALID_SCALES}")


# ----------------------------------------------------------------------
# Missing-value imputation, one kept column at a time
# ----------------------------------------------------------------------
def _impute_column(col, dev, test, raw_dev, raw_test, strategy, merge_clusters_2_3):
    """Fill NaNs of one column in `dev`/`test`, fitting only on `dev`.

    `dev`/`test` hold the (possibly log-transformed, lag-filtered) working
    columns. `raw_dev`/`raw_test` hold the untouched original columns and
    metadata (Date, Season, spatial_cluster, YDOY): they are only used to
    build predictors / grouping keys for the regression and window-median
    strategies, so a lag dropped from the final feature set can still be
    looked up here.
    """
    train_vals = dev[col].to_numpy(dtype=float)
    test_vals = test[col].to_numpy(dtype=float)
    if not (np.isnan(train_vals).any() or np.isnan(test_vals).any()):
        return train_vals, test_vals  # nothing to do (e.g. SST, UI)

    global_median = np.nanmedian(train_vals)
    if np.isnan(global_median):
        global_median = 0.0  # column entirely missing in training: last resort

    if strategy == "global_median":
        train_vals = np.where(np.isnan(train_vals), global_median, train_vals)
        test_vals = np.where(np.isnan(test_vals), global_median, test_vals)

    elif strategy == "season_median":
        season_med = (
            pd.Series(train_vals, index=dev.index).groupby(raw_dev["Season"]).median()
        )
        for season in SEASONS:
            fill = season_med.get(season, np.nan)
            fill = global_median if np.isnan(fill) else fill
            dmask = (raw_dev["Season"] == season).to_numpy() & np.isnan(train_vals)
            tmask = (raw_test["Season"] == season).to_numpy() & np.isnan(test_vals)
            train_vals[dmask] = fill
            test_vals[tmask] = fill

    elif strategy == "cluster_season_median":
        cluster_dev = _merge_clusters(raw_dev["spatial_cluster"], merge_clusters_2_3)
        cluster_test = _merge_clusters(raw_test["spatial_cluster"], merge_clusters_2_3)
        season_med = pd.Series(train_vals, index=dev.index).groupby(raw_dev["Season"]).median()
        group_med = (
            pd.Series(train_vals, index=dev.index)
            .groupby([cluster_dev, raw_dev["Season"]])
            .median()
        )
        for cluster in cluster_dev.unique():
            for season in SEASONS:
                fill = group_med.get((cluster, season), np.nan)
                if np.isnan(fill):
                    fill = season_med.get(season, np.nan)
                if np.isnan(fill):
                    fill = global_median
                dmask = (
                    (cluster_dev == cluster).to_numpy()
                    & (raw_dev["Season"] == season).to_numpy()
                    & np.isnan(train_vals)
                )
                tmask = (
                    (cluster_test == cluster).to_numpy()
                    & (raw_test["Season"] == season).to_numpy()
                    & np.isnan(test_vals)
                )
                train_vals[dmask] = fill
                test_vals[tmask] = fill

    elif strategy == "doy_window_median":
        doy_train = raw_dev["DayOfYear"].to_numpy(dtype=float)
        doy_test = raw_test["DayOfYear"].to_numpy(dtype=float)
        observed = ~np.isnan(train_vals)
        for target_vals, target_doy, mask in (
            (train_vals, doy_train, np.isnan(train_vals)),
            (test_vals, doy_test, np.isnan(test_vals)),
        ):
            idx = np.flatnonzero(mask)
            if idx.size == 0:
                continue
            # vectorized distance matrix: (n_missing, n_train_observed)
            dist = _circular_doy_distance(doy_train[observed][None, :], target_doy[idx][:, None])
            nearby_vals = train_vals[observed]
            within = dist <= DOY_WINDOW
            masked_vals = np.where(within, nearby_vals[None, :], np.nan)
            with np.errstate(all="ignore"):
                medians = np.nanmedian(masked_vals, axis=1)
            medians = np.where(np.isnan(medians), global_median, medians)
            target_vals[idx] = medians

    elif strategy in ("ridge_regression", "lasso_regression"):
        lag = int(col.rsplit("_lag", 1)[1]) if "_lag" in col else 0
        sst_col, ui_col = f"SST_lag{lag}", f"UI_lag{lag}"

        def predictors(raw):
            cluster = _merge_clusters(raw["spatial_cluster"], merge_clusters_2_3)
            return pd.concat(
                [
                    raw[[sst_col, ui_col, "YDOY"]].reset_index(drop=True),
                    np.sin(2 * np.pi * raw["DayOfYear"].reset_index(drop=True) / 365.25).rename("sin_doy"),
                    _cluster_dummies(cluster, merge_clusters_2_3).reset_index(drop=True),
                ],
                axis=1,
            )

        P_train, P_test = predictors(raw_dev).to_numpy(), predictors(raw_test).to_numpy()
        observed = ~np.isnan(train_vals)
        if observed.sum() < MIN_ROWS_TO_FIT_REGRESSION:
            train_vals = np.where(np.isnan(train_vals), global_median, train_vals)
            test_vals = np.where(np.isnan(test_vals), global_median, test_vals)
        else:
            feat_scaler = StandardScaler().fit(P_train[observed])
            model_cls, alpha = (Ridge, RIDGE_ALPHA) if strategy == "ridge_regression" else (Lasso, LASSO_ALPHA)
            model = model_cls(alpha=alpha).fit(feat_scaler.transform(P_train[observed]), train_vals[observed])
            dmask, tmask = np.isnan(train_vals), np.isnan(test_vals)
            if dmask.any():
                train_vals[dmask] = model.predict(feat_scaler.transform(P_train[dmask]))
            if tmask.any():
                test_vals[tmask] = model.predict(feat_scaler.transform(P_test[tmask]))
    else:
        raise ValueError(f"Unknown missing_strategy '{strategy}'")

    # safety net: should not trigger, but guarantees no NaN reaches the model
    train_vals = np.where(np.isnan(train_vals), global_median, train_vals)
    test_vals = np.where(np.isnan(test_vals), global_median, test_vals)
    return train_vals, test_vals


# ----------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------
def prepare_data(
    test_year,
    missing_strategy,
    lags=ALL_LAGS,
    delete_features=(),
    log=(),
    one_hot_cluster=True,
    sin_doy=True,
    scale="standard",
    merge_clusters_2_3=False,
    data_path=DATA_PATH_DEFAULT,
):
    """Build the train+val / test matrices for Task 2.

    Parameters
    ----------
    test_year : {"2018", "2019", "2020"}
        Full calendar year held out as the test set. Training+validation
        uses only the years strictly before it.
    missing_strategy : {"global_median", "season_median",
        "cluster_season_median", "doy_window_median",
        "ridge_regression", "lasso_regression"}
        How NaNs in each kept lag column are filled. All statistics /
        regression models are fitted on train+val only.
    lags : list of int, default all of 0..45
        Lags kept for every time-varying variable; the rest are dropped.
    delete_features : list of str
        Base variable names (e.g. "NANO", "PICO") removed entirely,
        across all their lag columns.
    log : list of str
        Base variable names to which log1p (natural log of 1+x, so that
        exact zeros in the biomass fractions stay defined) is applied,
        on every lag kept for that variable. Applied before imputation,
        so medians/regressions for logged variables are computed in log
        space.
    one_hot_cluster : bool
        If True, spatial_cluster becomes 5 (merge_clusters_2_3=True) or
        6 (False) binary columns; if False, it stays one numeric column.
    sin_doy : bool
        Adds sin(2*pi*DayOfYear/365.25) (YDOY already carries the cosine
        version and is kept regardless).
    scale : {"standard", "minmax", "robust", "none"}
        Scaler applied to every continuous output column (i.e. everything
        except the one-hot cluster dummies), fitted on train+val only.
    merge_clusters_2_3 : bool
        Fold spatial_cluster 3 into 2 before grouping / one-hot encoding.
    data_path : str
        Path to classification_task2_train.xlsx.

    Returns
    -------
    X_train_val, y_train_val, X_test, y_test
        X_* are pandas DataFrames, y_* are 1-D numpy arrays of PN labels.
    """
    # ---- validate -----------------------------------------------------
    test_year = str(test_year)
    if test_year not in VALID_TEST_YEARS:
        raise ValueError(f"test_year must be one of {VALID_TEST_YEARS}, got {test_year!r}")
    if missing_strategy not in VALID_MISSING_STRATEGIES:
        raise ValueError(f"missing_strategy must be one of {VALID_MISSING_STRATEGIES}")
    if scale not in VALID_SCALES:
        raise ValueError(f"scale must be one of {VALID_SCALES}")
    lags = sorted(set(lags))
    if not lags or any(l < 0 or l >= N_LAGS for l in lags):
        raise ValueError(f"lags must be a non-empty subset of 0..{N_LAGS - 1}")
    unknown = set(delete_features) | set(log)
    unknown -= set(TIME_VARS)
    if unknown:
        raise ValueError(f"Unknown feature name(s) {sorted(unknown)}; must be in {TIME_VARS}")
    kept_vars = [v for v in TIME_VARS if v not in set(delete_features)]
    test_year_int = int(test_year)

    # ---- load, sort, split ---------------------------------------------
    df = pd.read_excel(data_path)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["Date", "spatial_cluster"], kind="stable").reset_index(drop=True)
    df["DayOfYear"] = df["Date"].dt.dayofyear

    is_test = df["Year"] == test_year_int
    is_dev = df["Year"] < test_year_int
    raw_dev = df.loc[is_dev].reset_index(drop=True)      # full columns, used for predictors/grouping
    raw_test = df.loc[is_test].reset_index(drop=True)
    if raw_dev.empty or raw_test.empty:
        raise ValueError(f"Empty split for test_year={test_year}: check the data file / years available")

    y_train_val = raw_dev["PN"].to_numpy()
    y_test = raw_test["PN"].to_numpy()

    # ---- keep only the requested lags of the requested variables -------
    kept_cols = [f"{v}_lag{i}" for v in kept_vars for i in lags]
    dev = raw_dev[kept_cols].copy()
    test = raw_test[kept_cols].copy()

    # ---- log transform (before imputation, see docstring) ---------------
    for var in log:
        for i in lags:
            col = f"{var}_lag{i}"
            dev[col] = np.log1p(dev[col])
            test[col] = np.log1p(test[col])

    # ---- missing-value imputation, column by column ---------------------
    for col in kept_cols:
        dev[col], test[col] = _impute_column(
            col, dev, test, raw_dev, raw_test, missing_strategy, merge_clusters_2_3
        )

    # ---- extra engineered features ---------------------------------------
    extra_dev, extra_test = {}, {}
    if "YDOY" not in delete_features:
        extra_dev["YDOY"] = raw_dev["YDOY"].to_numpy()
        extra_test["YDOY"] = raw_test["YDOY"].to_numpy()
    if sin_doy:
        extra_dev["sin_doy"] = np.sin(2 * np.pi * raw_dev["DayOfYear"] / 365.25).to_numpy()
        extra_test["sin_doy"] = np.sin(2 * np.pi * raw_test["DayOfYear"] / 365.25).to_numpy()

    cluster_dev = _merge_clusters(raw_dev["spatial_cluster"], merge_clusters_2_3)
    cluster_test = _merge_clusters(raw_test["spatial_cluster"], merge_clusters_2_3)
    if one_hot_cluster:
        dummy_cols = _cluster_dummies(cluster_dev, merge_clusters_2_3).columns.tolist()
        dev = pd.concat([dev, pd.DataFrame(extra_dev, index=dev.index),
                         _cluster_dummies(cluster_dev, merge_clusters_2_3)], axis=1)
        test = pd.concat([test, pd.DataFrame(extra_test, index=test.index),
                          _cluster_dummies(cluster_test, merge_clusters_2_3)], axis=1)
    else:
        dummy_cols = []
        extra_dev["spatial_cluster"] = cluster_dev.to_numpy(dtype=float)
        extra_test["spatial_cluster"] = cluster_test.to_numpy(dtype=float)
        dev = pd.concat([dev, pd.DataFrame(extra_dev, index=dev.index)], axis=1)
        test = pd.concat([test, pd.DataFrame(extra_test, index=test.index)], axis=1)

    # ---- scaling: every column except the 0/1 cluster dummies -------------
    scaler = _make_scaler(scale)
    if scaler is not None:
        cont_cols = [c for c in dev.columns if c not in dummy_cols]
        scaler.fit(dev[cont_cols])
        dev[cont_cols] = scaler.transform(dev[cont_cols])
        test[cont_cols] = scaler.transform(test[cont_cols])

    return dev, y_train_val, test, y_test


if __name__ == "__main__":
    # Small smoke test; remove or ignore for the final submission.
    X_train_val, y_train_val, X_test, y_test = prepare_data(
        test_year="2020",
        missing_strategy="cluster_season_median",
        lags=[0, 1, 3, 7, 15, 30, 45],
        delete_features=["NANO", "PICO", "MICRO"],
        log=["CHL", "DIATO", "DINO", "HAPTO", "GREEN", "PROKAR", "PROCHLO"],
        one_hot_cluster=True,
        sin_doy=True,
        scale="standard",
        merge_clusters_2_3=True,
    )
    print("X_train_val:", X_train_val.shape, "| y_train_val:", y_train_val.shape)
    print("X_test     :", X_test.shape, "| y_test     :", y_test.shape)
    print("Any NaNs left?", X_train_val.isna().any().any(), X_test.isna().any().any())
    print(X_train_val.columns.tolist()[:12], "...")
