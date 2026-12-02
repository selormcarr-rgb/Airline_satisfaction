"""Feature engineering and feature selection.

Owner: Harisson Tenu (Data & features).

Every new feature is computed from the values of one row only: nothing is
learned from the data and the target is never used, so building the features
before splitting into folds cannot leak.

All functions expect the output of `preprocess.clean()`.
"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler

from src.preprocess import (DELAY_COLS, RATING_COLS, feature_columns,
                            linear_preprocessor, tree_frame)

# The four ratings most correlated with satisfaction (notebook 01)
KEY_RATINGS = ["Online boarding", "Inflight entertainment", "Seat comfort",
               "Inflight wifi service"]
RATING_LEVELS = range(6)  # 0 = not applicable, 1-5 = worst to best

INDICATOR_COLS = [f"{c} = {v}" for c in RATING_COLS for v in RATING_LEVELS]
SUMMARY_COLS = ["rating_mean", "rating_min", "n_rated_5"]
INTERACTION_COLS = [f"{c} x {k}" for c in KEY_RATINGS
                    for k in ("business trip", "business class")]

# Candidates for removal
GENDER_COLS = ["Gender"]
DELAY_FEATURES = DELAY_COLS + ["arrival_delay_missing"]


def rating_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """One yes/no column for each rating and each level 0-5. This lets a linear
    model give every level its own weight instead of assuming a straight line."""
    return pd.DataFrame(
        {f"{c} = {v}": (df[c] == v).astype("int8")
         for c in RATING_COLS for v in RATING_LEVELS},
        index=df.index,
    )


def rating_summaries(df: pd.DataFrame) -> pd.DataFrame:
    """Overall impression across the 13 ratings. Mean and minimum ignore
    0 (not applicable)."""
    applicable = df[RATING_COLS].where(df[RATING_COLS] > 0)
    return pd.DataFrame(
        {
            "rating_mean": applicable.mean(axis=1).fillna(0),
            "rating_min": applicable.min(axis=1).fillna(0),
            "n_rated_5": (df[RATING_COLS] == 5).sum(axis=1),
        },
        index=df.index,
    )


def trip_interactions(df: pd.DataFrame) -> pd.DataFrame:
    """Key ratings multiplied by 'business trip' and by 'business class', so a
    rating can matter differently for different kinds of trip."""
    business_class = (df["Class"] == "Business").astype(int)
    out = {}
    for c in KEY_RATINGS:
        out[f"{c} x business trip"] = df[c] * df["Type of Travel"]
        out[f"{c} x business class"] = df[c] * business_class
    return pd.DataFrame(out, index=df.index)


GROUPS = {
    "indicators": (rating_indicators, INDICATOR_COLS),
    "summaries": (rating_summaries, SUMMARY_COLS),
    "interactions": (trip_interactions, INTERACTION_COLS),
}


def linear_frame(df: pd.DataFrame, add=(), drop=()) -> pd.DataFrame:
    """Input columns for a linear model: baseline columns, plus the groups in
    `add`, minus the columns in `drop`. Use with `linear_preprocessor_for`."""
    parts = [df[feature_columns()]] + [GROUPS[g][0](df) for g in add]
    return pd.concat(parts, axis=1).drop(columns=list(drop))


def linear_preprocessor_for(add=(), drop=()) -> ColumnTransformer:
    """The shared linear preprocessor, extended to the same `add` and `drop`.
    Scaling stays inside the pipeline, so it is fitted on the training fold."""
    transformers = []
    for name, step, cols in linear_preprocessor().transformers:
        kept = [c for c in cols if c not in drop]
        if kept:
            transformers.append((name, step, kept))
    if "indicators" in add:  # already 0/1, no scaling needed
        transformers.append(("indicators", "passthrough", INDICATOR_COLS))
    numeric = [c for g in add if g != "indicators" for c in GROUPS[g][1]]
    if numeric:
        transformers.append(("engineered", StandardScaler(), numeric))
    return ColumnTransformer(transformers)


def tree_features(df: pd.DataFrame, add=(), drop=()) -> pd.DataFrame:
    """Input matrix for tree models, with the same `add` and `drop`."""
    parts = [tree_frame(df)] + [GROUPS[g][0](df) for g in add]
    return pd.concat(parts, axis=1).drop(columns=list(drop))
