import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, Ridge
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

# ----------------------------------------------------------------------
# Dataset constants (from classification_task2_train.xlsx)
# ----------------------------------------------------------------------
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

# Recommended grouping (see the accompanying explanation): clusters 1 (n=11) and 3 (n=2)
# are too small to stand on their own, and sit closest -- geographically and in their
# (admittedly noisy) class-distribution profile -- to cluster 0. Clusters 2, 4 and 5 all
# have enough samples and different enough bloom rates (35%, 22%, 8%) to stay distinct.
RECOMMENDED_CLUSTER_GROUPS = [[0, 1, 3], [2], [4], [5]]

VALID_TEST_YEARS = {"2018", "2019", "2020"}
ODD_YEARS = (2014, 2015, 2017)
VALID_MISSING_STRATEGIES = {
    "none", "global_median", "season_median", "cluster_season_median",
    "doy_window_median", "ridge_regression", "lasso_regression",
}
VALID_SCALES = {"standard", "minmax", "robust", "none"}

def lag_columns(**per_variable_lags):
    """Build a flat list of '<variable>_lag<k>' column names, one variable at a time.

    Example: lag_columns(CHL=[0, 1], CHL_uncertainty=[0, 1], DIATO=[0, 1, 2, 3])
    returns ["CHL_lag0", "CHL_lag1", "CHL_uncertainty_lag0", "CHL_uncertainty_lag1",
    "DIATO_lag0", "DIATO_lag1", "DIATO_lag2", "DIATO_lag3"]. A variable not passed
    here simply has none of its lags kept (same as adding it to delete_features).
    This is just a convenience builder; prepare_data's own validation of `lags`
    still catches an unknown variable name or an out-of-range lag index.
    """
    return [f"{var}_lag{i}" for var, idxs in per_variable_lags.items() for i in idxs]


def _parse_lag_column(col):
    """Split 'VAR_lag5' into ('VAR', 5); raise ValueError if not a valid column name."""
    var, sep, lag_str = col.rpartition("_lag")
    if not sep or var not in TIME_VARS or not lag_str.isdigit() or not (0 <= int(lag_str) < N_LAGS):
        raise ValueError(
            f"'{col}' is not a valid '<variable>_lag<k>' column name "
            f"(variable must be one of {TIME_VARS}, k in 0..{N_LAGS - 1})"
        )
    return var, int(lag_str)

DOY_WINDOW = 15          # +/- days for "doy_window_median"
DEFAULT_ALPHAS = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 300, 1000)  # grid tried for ridge/lasso imputation
MIN_ROWS_TO_FIT_REGRESSION = 10   # below this, fall back to the global median
MIN_ROWS_PER_CV_FOLD = 5          # a left-out year needs at least this many observed rows to count

# ----------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------
def _circular_doy_distance(doy_a, doy_b, period=365.0):
    """Shortest distance between two days-of-year on a circular calendar."""
    diff = np.abs(doy_a - doy_b)
    return np.minimum(diff, period - diff)


def _normalize_cluster_groups(cluster_groups):
    """None -> each of the 6 clusters is its own group (no merging)."""
    if cluster_groups is None:
        return [[c] for c in CLUSTERS]
    return [sorted(set(g)) for g in cluster_groups]


def _validate_cluster_groups(cluster_groups):
    groups = _normalize_cluster_groups(cluster_groups)
    seen = [c for g in groups for c in g]
    if sorted(seen) != CLUSTERS or any(len(g) == 0 for g in groups):
        raise ValueError(
            f"cluster_groups must partition {CLUSTERS} into non-empty groups exactly once "
            f"each, got {cluster_groups!r}"
        )
    return groups


def _group_label(group):
    """Column-friendly label for a group, e.g. [0, 1, 3] -> '0_1_3'."""
    return "_".join(str(c) for c in group)


def _apply_cluster_groups(series, cluster_groups):
    """Map each original spatial_cluster value to its group's label (a string)."""
    groups = _normalize_cluster_groups(cluster_groups)
    mapping = {c: _group_label(g) for g in groups for c in g}
    return series.map(mapping)


def _cluster_dummies(cluster_series, cluster_groups):
    """One-hot columns for the (possibly merged) cluster groups, fixed column order."""
    groups = _normalize_cluster_groups(cluster_groups)
    labels = [_group_label(g) for g in groups]
    return pd.DataFrame(
        {f"cluster_{label}": (cluster_series == label).astype(float) for label in labels},
        index=cluster_series.index,
    )


def _select_alpha_loyo(model_cls, alphas, P, y, years, observed):
    """Leave-one-year-out CV: pick the alpha with the lowest pooled MSE.

    Each unique year in `years` is held out once; the model is fit (with
    a freshly-scaled design matrix) on the observed rows of every other
    year and scored on the observed rows of the held-out year. A year is
    skipped if it has too few observed training or validation rows. The
    squared errors are pooled across folds, so every held-out observation
    weighs the same regardless of its year's size.

    Returns (best_alpha, best_mse); best_alpha is None if no candidate
    could be scored on any fold (e.g. too little observed data overall).
    """
    sum_sq_err = {a: 0.0 for a in alphas}
    n_scored = {a: 0 for a in alphas}
    for year in np.unique(years):
        val_mask = observed & (years == year)
        train_mask = observed & (years != year)
        if val_mask.sum() < MIN_ROWS_PER_CV_FOLD or train_mask.sum() < MIN_ROWS_TO_FIT_REGRESSION:
            continue
        scaler = StandardScaler().fit(P[train_mask])
        X_train, X_val = scaler.transform(P[train_mask]), scaler.transform(P[val_mask])
        y_train, y_val = y[train_mask], y[val_mask]
        for a in alphas:
            pred = model_cls(alpha=a).fit(X_train, y_train).predict(X_val)
            sum_sq_err[a] += float(np.sum((pred - y_val) ** 2))
            n_scored[a] += val_mask.sum()

    scored = {a: sum_sq_err[a] / n_scored[a] for a in alphas if n_scored[a] > 0}
    if not scored:
        return None, None
    best_alpha = min(scored, key=scored.get)
    return best_alpha, scored[best_alpha]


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
def _impute_column(col, dev, test, raw_dev, raw_test, strategy, cluster_groups,
                    alphas=DEFAULT_ALPHAS, verbose=False):
    """Fill NaNs of one column in `dev`/`test`, fitting only on `dev`.

    `dev`/`test` hold the (possibly log-transformed, lag-filtered) working
    columns. `raw_dev`/`raw_test` hold the untouched original columns and
    metadata (Date, Season, spatial_cluster, YDOY): they are only used to
    build predictors / grouping keys for the regression and window-median
    strategies, so a lag dropped from the final feature set can still be
    looked up here.
    """
    train_vals = dev[col].to_numpy(dtype=float, copy=True)
    test_vals = test[col].to_numpy(dtype=float, copy=True)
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
        cluster_dev = _apply_cluster_groups(raw_dev["spatial_cluster"], cluster_groups)
        cluster_test = _apply_cluster_groups(raw_test["spatial_cluster"], cluster_groups)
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
            cluster = _apply_cluster_groups(raw["spatial_cluster"], cluster_groups)
            return pd.concat(
                [
                    raw[[sst_col, ui_col, "YDOY"]].reset_index(drop=True),
                    np.sin(2 * np.pi * raw["DayOfYear"].reset_index(drop=True) / 365.25).rename("sin_doy"),
                    _cluster_dummies(cluster, cluster_groups).reset_index(drop=True),
                ],
                axis=1,
            )

        P_train, P_test = predictors(raw_dev).to_numpy(), predictors(raw_test).to_numpy()
        observed = ~np.isnan(train_vals)
        model_cls = Ridge if strategy == "ridge_regression" else Lasso

        if observed.sum() < MIN_ROWS_TO_FIT_REGRESSION:
            train_vals = np.where(np.isnan(train_vals), global_median, train_vals)
            test_vals = np.where(np.isnan(test_vals), global_median, test_vals)
            if verbose:
                print(f"  [{col}] too few observed rows ({observed.sum()}) -> global median fallback")
        else:
            years_dev = raw_dev["Year"].to_numpy()
            best_alpha, best_mse = _select_alpha_loyo(model_cls, alphas, P_train, train_vals, years_dev, observed)
            if best_alpha is None:
                # no year could be left out with enough data on both sides: skip CV, use the
                # middle of the grid as a reasonable default rather than the smallest candidate
                best_alpha = sorted(alphas)[len(alphas) // 2]
                if verbose:
                    print(f"  [{col}] leave-one-year-out CV had no valid fold -> default alpha={best_alpha}")
            elif verbose:
                print(f"  [{col}] best alpha={best_alpha} (CV MSE={best_mse:.4g})")

            feat_scaler = StandardScaler().fit(P_train[observed])
            model = model_cls(alpha=best_alpha).fit(feat_scaler.transform(P_train[observed]), train_vals[observed])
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
    lags=None,
    delete_features=(),
    log=(),
    one_hot_cluster=True,
    sin_doy=True,
    scale="standard",
    cluster_groups=None,
    alphas=DEFAULT_ALPHAS,
    verbose=False,
    exclude_years=(),
    include_future_years=False,
):
    """Build the train+val / test matrices for Task 2.

    Parameters
    ----------
    test_year : {"2018", "2019", "2020"}
        Full calendar year held out as the test set. Training+validation
        uses only the years strictly before it.
    missing_strategy : {"none", "global_median", "season_median",
        "cluster_season_median", "doy_window_median",
        "ridge_regression", "lasso_regression"}
        How NaNs in each kept lag column are filled. All statistics /
        regression models are fitted on train+val only. "none" skips
        imputation entirely and leaves NaNs in place (e.g. to do your
        own imputation per fold, or to use a model that accepts NaN
        natively, such as HistGradientBoostingClassifier). "none" can
        only be combined with scale="none": sklearn's scalers cannot
        handle NaN, so scaling must then be done later, by you, after
        however you choose to fill or route around the missing values.
    lags : collection of str, or None
        Exactly which lag columns to keep, as full column names, e.g.
        ["CHL_lag0", "CHL_lag1", "CHL_uncertainty_lag0", "DIATO_lag0",
        "DIATO_lag1", "DIATO_lag2", "DIATO_lag3"] -- each variable can
        have a different number/choice of lags, or be left out entirely
        (same effect as adding it to delete_features). Use the lag_columns()
        helper to build this from per-variable lists instead of typing
        the flattened column names by hand, e.g.
        lag_columns(CHL=[0, 1], CHL_uncertainty=[0, 1], DIATO=[0, 1, 2, 3]).
        None (default) keeps every lag (0..45) of every variable.
    delete_features : list of str
        Base variable names (e.g. "NANO", "PICO") removed entirely,
        across all their lag columns, even if present in `lags`.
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
    cluster_groups : list of list of int, or None
        How to merge spatial_cluster {0,...,5} before grouping / one-hot
        encoding, e.g. [[0, 1, 3], [2], [4], [5]] merges clusters 0, 1
        and 3 into one group and keeps 2, 4, 5 distinct. Every cluster
        0-5 must appear in exactly one group. None (default) keeps all
        six clusters distinct. See RECOMMENDED_CLUSTER_GROUPS for the
        grouping suggested from the class-distribution analysis.
    alphas : list of float, default (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)
        Only used when missing_strategy is "ridge_regression" or
        "lasso_regression". For each imputed column separately, every
        year in train+val is held out once (leave-one-year-out CV, fit
        on the other years' observed rows, scored on the held-out year's
        observed rows); the alpha with the lowest pooled MSE is kept,
        then the model is refit on all of train+val with that alpha. A
        year is skipped if it has too few observed rows on either side;
        if no year can be scored for a column (very sparse columns),
        the middle value of the grid is used instead and a message is
        printed when verbose=True.
    verbose : bool
        If True, prints the alpha chosen for each imputed column (only
        relevant for the two regression strategies).
    exclude_years : collection of int, default ()
        Calendar years removed from the training+validation rows, e.g.
        exclude_years=ODD_YEARS drops 2014, 2015 and 2017. Applied before
        anything is fitted, so the imputation statistics, the leave-one-year-out
        alpha search and the scaler never see those rows. The test year is never
        affected. Note that the lag columns of the remaining rows are left as they
        are (a row from early 2016 still carries its own lag values from 2015).
    include_future_years : bool, default False
        If True, train+val uses every year except test_year (so testing on
        2019 can train on 2020 too; testing on 2018 can train on 2019 and
        2020). If False (default), train+val only uses years strictly
        before test_year, as before. exclude_years still applies on top of
        whichever of these two pools is selected. For test_year="2020"
        this has no effect, since there's no later year in the data.
        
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
    if missing_strategy == "none" and scale != "none":
        raise ValueError(
            "missing_strategy='none' leaves NaNs in the data, and sklearn scalers cannot "
            "handle NaN; pass scale='none' as well and scale the data yourself afterward."
        )
    cluster_groups = _validate_cluster_groups(cluster_groups)
    alphas = sorted(set(alphas))
    if not alphas or any(a <= 0 for a in alphas):
        raise ValueError("alphas must be a non-empty list of positive numbers")
    if lags is None:
        lags = [f"{v}_lag{i}" for v in TIME_VARS for i in ALL_LAGS]
    lags = sorted(set(lags))
    parsed = {col: _parse_lag_column(col) for col in lags}  # raises ValueError if any col is invalid
    if not lags:
        raise ValueError("lags must be a non-empty collection of '<variable>_lag<k>' column names")
    unknown = set(delete_features) | set(log)
    unknown -= set(TIME_VARS)
    if unknown:
        raise ValueError(f"Unknown feature name(s) {sorted(unknown)}; must be in {TIME_VARS}")
    test_year_int = int(test_year)

    exclude_years = {int(y) for y in exclude_years}

    # ---- load, sort, split ---------------------------------------------
    df = pd.read_excel("classification_task2_train.xlsx")
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["Date", "spatial_cluster"], kind="stable").reset_index(drop=True)
    df["DayOfYear"] = df["Date"].dt.dayofyear

    is_test = df["Year"] == test_year_int

    if include_future_years:
        is_dev = (df["Year"] != test_year_int) & ~df["Year"].isin(exclude_years)
    else:
        is_dev = (df["Year"] < test_year_int) & ~df["Year"].isin(exclude_years)
    
    raw_dev = df.loc[is_dev].reset_index(drop=True)      # full columns, used for predictors/grouping
    raw_test = df.loc[is_test].reset_index(drop=True)
    if raw_dev.empty or raw_test.empty:
        raise ValueError(f"Empty split for test_year={test_year}: check the data file / years available")

    y_train_val = raw_dev["PN"].to_numpy()
    y_test = raw_test["PN"].to_numpy()

    # ---- keep only the requested columns, minus anything in delete_features ----
    deleted = set(delete_features)
    kept_cols = [col for col in lags if parsed[col][0] not in deleted]
    if not kept_cols:
        raise ValueError("No columns left in `lags` after removing `delete_features`")
    dev = raw_dev[kept_cols].copy()
    test = raw_test[kept_cols].copy()

    # ---- log transform (before imputation, see docstring) ---------------
    log_vars = set(log)
    for col in kept_cols:
        if parsed[col][0] in log_vars:
            dev[col] = np.log1p(dev[col])
            test[col] = np.log1p(test[col])

    # ---- missing-value imputation, column by column ---------------------
    if missing_strategy != "none":
        for col in kept_cols:
            dev[col], test[col] = _impute_column(
                col, dev, test, raw_dev, raw_test, missing_strategy, cluster_groups,
                alphas=alphas, verbose=verbose,
            )

    # ---- extra engineered features ---------------------------------------
    extra_dev, extra_test = {}, {}
    if "YDOY" not in delete_features:
        extra_dev["YDOY"] = raw_dev["YDOY"].to_numpy()
        extra_test["YDOY"] = raw_test["YDOY"].to_numpy()
    if sin_doy:
        extra_dev["sin_doy"] = np.sin(2 * np.pi * raw_dev["DayOfYear"] / 365.25).to_numpy()
        extra_test["sin_doy"] = np.sin(2 * np.pi * raw_test["DayOfYear"] / 365.25).to_numpy()

    cluster_dev = _apply_cluster_groups(raw_dev["spatial_cluster"], cluster_groups)
    cluster_test = _apply_cluster_groups(raw_test["spatial_cluster"], cluster_groups)
    if one_hot_cluster:
        dummy_cols = _cluster_dummies(cluster_dev, cluster_groups).columns.tolist()
        dev = pd.concat([dev, pd.DataFrame(extra_dev, index=dev.index),
                         _cluster_dummies(cluster_dev, cluster_groups)], axis=1)
        test = pd.concat([test, pd.DataFrame(extra_test, index=test.index),
                          _cluster_dummies(cluster_test, cluster_groups)], axis=1)
    else:
        dummy_cols = []
        # group index (0, 1, 2, ...) in the order cluster_groups lists them;
        # the raw numbers 0-5 have no meaning once clusters are merged, so this
        # is just a consistent numeric code for each (possibly merged) group
        label_to_code = {_group_label(g): i for i, g in enumerate(_normalize_cluster_groups(cluster_groups))}
        extra_dev["spatial_cluster"] = cluster_dev.map(label_to_code).to_numpy(dtype=float)
        extra_test["spatial_cluster"] = cluster_test.map(label_to_code).to_numpy(dtype=float)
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
    # Different variables get a different number/choice of lags, as an example:
    # fewer, widely-spaced lags for the mostly-complete SST/UI, a few close-in lags
    # for CHL/its uncertainty, and a denser recent window for the sparser DIATO.
    demo_lags = lag_columns(
        SST=[0, 1, 3, 7, 15, 30, 45], UI=[0, 1, 3, 7, 15, 30, 45],
        CHL=[0, 1, 3], CHL_uncertainty=[0, 1, 3],
        DIATO=[0, 1, 2, 3, 7, 15], DIATO_uncertainty=[0, 1, 2, 3, 7, 15],
        DINO=[0, 7, 15], HAPTO=[0, 7, 15], GREEN=[0, 7, 15],
        PROKAR=[0, 7, 15], PROKAR_uncertainty=[0, 7, 15], PROCHLO=[0, 7, 15],
    )
    X_train_val, y_train_val, X_test, y_test = prepare_data(
        test_year="2020",
        missing_strategy="ridge_regression",
        lags=demo_lags,
        delete_features=["NANO", "PICO", "MICRO", "NANO_uncertainty", "PICO_uncertainty",
                         "MICRO_uncertainty", "GREEN_uncertainty", "PROCHLO_uncertainty"],
        log=["CHL", "DIATO", "DINO", "HAPTO", "GREEN", "PROKAR", "PROCHLO"],
        one_hot_cluster=True,
        sin_doy=True,
        scale="standard",
        cluster_groups=RECOMMENDED_CLUSTER_GROUPS,
        alphas=(0.01, 0.1, 1.0, 10.0, 100.0, 300, 1000),
        verbose=True,   # prints the alpha chosen (by leave-one-year-out CV) for each column
    )
    print("X_train_val:", X_train_val.shape, "| y_train_val:", y_train_val.shape)
    print("X_test     :", X_test.shape, "| y_test     :", y_test.shape)
    print("Any NaNs left?", X_train_val.isna().any().any(), X_test.isna().any().any())
    print(X_train_val.columns.tolist()[:12], "...")

    # missing_strategy="none": leaves NaN in place, must pair with scale="none"
    X_train_val2, y_train_val2, X_test2, y_test2 = prepare_data(
        test_year="2020", missing_strategy="none", scale="none",
        lags=lag_columns(SST=[0, 1, 7], UI=[0, 1, 7], CHL=[0, 1, 7]),
        cluster_groups=RECOMMENDED_CLUSTER_GROUPS,
    )
    print("\nmissing_strategy='none' -> NaNs left in X_train_val?", X_train_val2.isna().any().any())