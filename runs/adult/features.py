"""Stateless, row-wise features for the Adult income dataset."""

import numpy as np
import pandas as pd


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add fixed, row-local features; learned preprocessing stays in the pipeline."""
    df = df.copy()

    # These fixed bands expose known nonlinearities without estimating cutoffs
    # from the data passed to this function.
    df["age_band"] = pd.cut(
        df["age"],
        bins=[-np.inf, 25, 35, 45, 55, 65, np.inf],
        labels=["17-25", "26-35", "36-45", "46-55", "56-65", "66+"],
    )
    df["work_hours_band"] = pd.cut(
        df["hours-per-week"],
        bins=[-np.inf, 29, 39, 40, 49, 59, np.inf],
        labels=["under_30", "30-39", "40", "41-49", "50-59", "60_plus"],
    )

    # Missing workclass and occupation largely co-occur and jointly identify
    # incomplete employment information.
    df["employment_info_missing"] = (
        df["workclass"].isna() | df["occupation"].isna()
    ).astype("int8")

    # Capital amounts are zero-inflated and strongly right-skewed. Log amounts
    # retain magnitude while the flags preserve the important zero/nonzero split.
    df["log1p_capital_gain"] = np.log1p(df["capital-gain"])
    df["log1p_capital_loss"] = np.log1p(df["capital-loss"])
    df["has_capital_gain"] = (df["capital-gain"] > 0).astype("int8")
    df["has_capital_loss"] = (df["capital-loss"] > 0).astype("int8")
    df["capital_gain_topcoded"] = (df["capital-gain"] >= 99_999).astype("int8")

    # Fixed domain thresholds help linear models represent sharp changes seen at
    # a bachelor's degree and when a spouse is present in the household.
    df["has_bachelors_plus"] = (df["education-num"] >= 13).astype("int8")
    df["is_married_spouse_present"] = df["marital-status"].isin(
        ["Married-civ-spouse", "Married-AF-spouse"]
    ).astype("int8")

    # The survey weight is post-collection and disallowed; the education label
    # duplicates education-num exactly in the training data.
    return df.drop(columns=["fnlwgt", "education"])
