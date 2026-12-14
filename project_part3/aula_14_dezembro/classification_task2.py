"""Task 2: compare classifiers for the PN concentration class (0-3).

Run:  python classification_task2.py [path/to/classification_task2_train.xlsx]

Validation is by year (train on the past, validate on 2018, 2019 and 2020).
All preprocessing is written by hand and fitted on the training years only.
"""
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, recall_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


SEED = 0
VAL_YEARS = (2018, 2019, 2020)
# NANO, PICO and MICRO are left out: they duplicate other columns
VARS = ["SST", "UI", "CHL", "CHL_uncertainty", "DIATO", "DINO", "HAPTO",
        "GREEN", "PROKAR", "PROCHLO"]
LOG_VARS = {"CHL", "DIATO", "DINO", "HAPTO", "GREEN", "PROKAR", "PROCHLO"}
WINDOWS = (3, 15, 46)  # days, counting lag 0


def make_features(df):
    """Build the data matrix X from the raw columns (NaN is kept here)."""
    X = {}
    for var in VARS:
        values = df[[f"{var}_lag{i}" for i in range(46)]].astype(float)
        if var in LOG_VARS:
            values = np.log1p(values)
        for n in WINDOWS:
            X[f"{var}_mean{n}"] = values.iloc[:, :n].mean(axis=1)
        # most recent available value
        X[f"{var}_last"] = values.bfill(axis=1).iloc[:, 0]
    X["SST_trend7"] = df["SST_lag0"] - df["SST_lag7"]
    day = pd.to_datetime(df["Date"]).dt.dayofyear
    X["doy_cos"] = df["YDOY"]
    X["doy_sin"] = np.sin(2 * np.pi * day / 365)
    for c in range(6):
        X[f"cluster_{c}"] = (df["spatial_cluster"] == c).astype(float)
    return pd.DataFrame(X, index=df.index)


def preprocess(X_train, X_val):
    """Median imputation + missing flags + standardization, fitted on train."""
    medians = X_train.median().fillna(0)
    flag_cols = [c for c in X_train.columns if X_train[c].isna().any()]

    def fill(X):
        flags = X[flag_cols].isna().astype(float).to_numpy()
        return np.hstack([X.fillna(medians).to_numpy(), flags])

    A, B = fill(X_train), fill(X_val)
    scaler = StandardScaler().fit(A)
    return scaler.transform(A), scaler.transform(B)


def oversample(X, y):
    """Random oversampling up to the majority class (training data only)."""
    rng = np.random.default_rng(SEED)
    classes, counts = np.unique(y, return_counts=True)
    idx = []
    for c, n in zip(classes, counts):
        members = np.flatnonzero(y == c)
        idx.append(members)
        idx.append(rng.choice(members, counts.max() - n, replace=True))
    idx = np.concatenate(idx)
    return X[idx], y[idx]


def candidate_models():
    """Yield (family, settings, factory, needs_preprocessing, needs_oversampling)."""
    for C in (0.003, 0.01, 0.1, 1.0):
        yield ("Logistic regression", f"C={C}",
               lambda C=C: LogisticRegression(C=C, class_weight="balanced", max_iter=5000),
               True, False)
    for C in (0.1, 1.0, 10.0):
        yield ("SVM (RBF)", f"C={C}",
               lambda C=C: SVC(C=C, gamma="scale", class_weight="balanced"),
               True, False)
    for leaf in (5, 15, 40):
        yield ("Random forest", f"min_samples_leaf={leaf}",
               lambda leaf=leaf: RandomForestClassifier(
                   n_estimators=300, min_samples_leaf=leaf,
                   class_weight="balanced_subsample", random_state=SEED, n_jobs=-1),
               False, False)
        yield ("Extra trees", f"min_samples_leaf={leaf}",
               lambda leaf=leaf: ExtraTreesClassifier(
                   n_estimators=300, min_samples_leaf=leaf,
                   class_weight="balanced", random_state=SEED, n_jobs=-1),
               True, False)
    for depth in (2, 3):
        yield ("Hist gradient boosting", f"max_depth={depth}",
               lambda depth=depth: HistGradientBoostingClassifier(
                   max_depth=depth, learning_rate=0.03, max_iter=150,
                   class_weight="balanced", early_stopping=False, random_state=SEED),
               False, False)
    for alpha in (0.1, 1.0):
        # MLPClassifier has no class_weight, so oversample instead
        yield ("MLP", f"alpha={alpha}",
               lambda alpha=alpha: MLPClassifier(
                   hidden_layer_sizes=(16,), alpha=alpha, max_iter=600, random_state=SEED),
               True, True)


def evaluate(factory, X, y, years, scale, balance):
    """Pooled out-of-fold predictions over the chronological folds."""
    truth, pred = [], []
    for year in VAL_YEARS:
        train, val = years < year, years == year
        X_train, X_val = X[train], X[val]
        y_train = y[train]
        if scale:
            X_train, X_val = preprocess(X_train, X_val)
        if balance:
            X_train, y_train = oversample(X_train, y_train)
        model = factory().fit(X_train, y_train)
        truth.extend(y[val])
        pred.extend(model.predict(X_val))
    return np.array(truth), np.array(pred)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "classification_task2_train.xlsx"
    df = pd.read_excel(path)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["Date", "spatial_cluster"], kind="stable").reset_index(drop=True)

    X, y, years = make_features(df), df["PN"].to_numpy(), df["Date"].dt.year.to_numpy()
    print(f"X: {X.shape}, class counts: {np.bincount(y)}")

    rows, predictions = [], {}
    for family, settings, factory, scale, balance in candidate_models():
        truth, pred = evaluate(factory, X, y, years, scale, balance)
        recalls = recall_score(truth, pred, labels=[0, 1, 2, 3], average=None, zero_division=0)
        score = balanced_accuracy_score(truth, pred)
        rows.append({"model": family, "settings": settings, "BAcc": score,
                     **{f"recall_{c}": r for c, r in enumerate(recalls)}})
        predictions[(family, settings)] = (truth, pred)
        print(f"  {family:24s} {settings:22s} BAcc={score:.3f}")

    results = pd.DataFrame(rows).sort_values("BAcc", ascending=False)
    best_per_family = results.drop_duplicates("model")
    print("\nBest setting of each method (chronological validation):")
    print(best_per_family.to_string(index=False, float_format="%.3f"))

    best = best_per_family.iloc[0]
    truth, pred = predictions[(best["model"], best["settings"])]
    print(f"\nSelected: {best['model']} ({best['settings']})")
    print("Confusion matrix (rows = true, columns = predicted):")
    print(confusion_matrix(truth, pred, labels=[0, 1, 2, 3]))
    results.to_csv("results_task2.csv", index=False)


if __name__ == "__main__":
    main()
