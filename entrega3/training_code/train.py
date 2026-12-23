"""Train the final Task 2 model and save best_model/model.pkl.

Final configuration:
    model            : ExtraTreesClassifier (class_weight="balanced")
    missing values   : cluster + season median ("cluster_season_median")
    lags             : "filtered_lags2"
    group_clusters   : False (one pooled model)
    excluded years   : none
    scaling          : none (tree splits do not depend on feature scale)

Workflow:
    1. Chronological validation: train on years before 2020, validate on 2020.
    2. Final fit: repeat the same procedure on all available years and save it.

In both stages the medians and hyperparameters come from the training rows only.
Hyperparameters are chosen by leave-one-year-out CV inside those rows.

Usage (from the submission root):
    python training_code/train.py --data classification_task2_train.xlsx
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path
import pickle
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

# The feature construction is shared with prediction, so both are identical
BEST_MODEL_DIR = Path(__file__).resolve().parents[1] / "best_model"
sys.path.insert(0, str(BEST_MODEL_DIR))

from utils import build_features  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("classification_task2_train.xlsx"))
    parser.add_argument("--output", type=Path, default=BEST_MODEL_DIR / "model.pkl")
    args = parser.parse_args()

    # ---- Configuration -------------------------------------------------
    selected_lags = {                       # "filtered_lags2"
        "SST": [0, 1, 7, 14, 21, 30],
        "UI": [7, 12, 18, 28, 40],
        "CHL": [0, 1, 2, 4],
        "CHL_uncertainty": [2, 9, 12, 23, 34],
        "DIATO": [0, 3, 7, 14, 21],
        "HAPTO": [3, 11, 17],
    }
    log_variables = {"CHL", "DIATO", "HAPTO"}
    clusters = [0, 1, 2, 3, 4, 5]

    n_estimators = 300
    max_depth_grid = [None, 5, 10]
    min_samples_leaf_grid = [1, 5, 15]
    min_fold_rows = 5                       # smallest year used as a CV fold
    min_train_rows = 20
    seed = 0
    validation_year = 2020

    # Alphabetical order, as used in the model-selection experiments
    lag_cols = sorted(f"{var}_lag{k}" for var, lags in selected_lags.items() for k in lags)
    log_cols = {f"{var}_lag{k}" for var in log_variables for k in selected_lags[var]}

    # ---- Load and sort the raw data ------------------------------------
    df = pd.read_excel(args.data)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["Date", "spatial_cluster"], kind="stable").reset_index(drop=True)

    # ---- Stage 1: chronological validation. Stage 2: final model -------
    stages = [
        ("validation", df["Year"] < validation_year, df["Year"] == validation_year),
        ("final", df["Year"] <= df["Year"].max(), None),
    ]

    for stage, train_rows, val_rows in stages:
        train_df = df.loc[train_rows].reset_index(drop=True)
        y_train = train_df["PN"].to_numpy(dtype=int)
        years = train_df["Year"].to_numpy()

        # Imputation medians, computed on the training rows of this stage only
        medians = {}
        train_clusters = train_df["spatial_cluster"].astype(int)
        for col in lag_cols:
            values = train_df[col].astype(float)
            if col in log_cols:
                values = np.log1p(values)

            global_median = float(values.median())
            if np.isnan(global_median):
                global_median = 0.0

            season = values.groupby(train_df["Season"]).median().dropna()
            cluster_season = values.groupby([train_clusters, train_df["Season"]]).median().dropna()

            medians[col] = {
                "global": global_median,
                "season": {s: float(v) for s, v in season.items()},
                "cluster_season": {(int(c), s): float(v) for (c, s), v in cluster_season.items()},
            }

        state = {
            "lag_cols": lag_cols,
            "log_cols": log_cols,
            "clusters": clusters,
            "medians": medians,
        }
        X_train = build_features(train_df, state)

        # Leave-one-year-out CV; predictions are pooled before computing BAcc
        best_score, best_depth, best_leaf = -np.inf, None, None
        for max_depth, min_samples_leaf in itertools.product(max_depth_grid, min_samples_leaf_grid):
            y_true, y_pred = [], []
            for year in np.unique(years):
                fit_mask, held_out = years != year, years == year
                if held_out.sum() < min_fold_rows or fit_mask.sum() < min_train_rows:
                    continue
                model = ExtraTreesClassifier(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    class_weight="balanced",
                    random_state=seed,
                    n_jobs=-1,
                )
                model.fit(X_train[fit_mask], y_train[fit_mask])
                y_true.extend(y_train[held_out])
                y_pred.extend(model.predict(X_train[held_out]))

            score = balanced_accuracy_score(y_true, y_pred)
            if score > best_score:
                best_score, best_depth, best_leaf = score, max_depth, min_samples_leaf

        # Refit on all training rows of this stage with the chosen settings
        classifier = ExtraTreesClassifier(
            n_estimators=n_estimators,
            max_depth=best_depth,
            min_samples_leaf=best_leaf,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        )
        classifier.fit(X_train, y_train)

        print(f"\n[{stage}] rows={len(y_train)}, features={X_train.shape[1]}")
        print(f"max_depth={best_depth}, min_samples_leaf={best_leaf}, CV BAcc={best_score:.3f}")

        if val_rows is not None:
            val_df = df.loc[val_rows]
            y_val = val_df["PN"].to_numpy(dtype=int)
            val_pred = classifier.predict(build_features(val_df, state))
            print(f"Validation {validation_year} BAcc={balanced_accuracy_score(y_val, val_pred):.3f}")
            print("Confusion matrix (rows = true class, columns = predicted, 0..3):")
            print(confusion_matrix(y_val, val_pred, labels=[0, 1, 2, 3]))

    # ---- Save the final model (last stage) -----------------------------
    classifier.n_jobs = 1                   # prediction is one row at a time
    state["classifier"] = classifier

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as handle:
        pickle.dump(state, handle)
    print(f"\nSaved {args.output.name}")


if __name__ == "__main__":
    main()
