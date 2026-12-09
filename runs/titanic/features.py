"""Stateless, row-wise feature engineering for the Titanic manifest."""

import numpy as np
import pandas as pd


_REQUIRED_COLUMNS = {
    "pclass",
    "name",
    "sex",
    "age",
    "sibsp",
    "parch",
    "ticket",
    "fare",
    "cabin",
    "home.dest",
}
_COMMON_TITLES = {"Mr", "Miss", "Mrs", "Master"}


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with deterministic features derived from each passenger row."""
    missing_columns = sorted(_REQUIRED_COLUMNS.difference(df.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    result = df.copy()

    # Family composition has a non-linear relationship with survival.
    family_size = result["sibsp"] + result["parch"] + 1
    result["family_size"] = family_size
    result["family_size_group"] = np.select(
        [family_size.eq(1), family_size.between(2, 4), family_size.ge(5)],
        ["solo", "small", "large"],
        default="Missing",
    )

    # Honorifics retain social/age information without exposing raw names.
    title = (
        result["name"]
        .astype("string")
        .str.extract(r",\s*([^\.]+)\.", expand=False)
        .str.strip()
        .replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
    )
    result["title"] = title.where(title.isin(_COMMON_TITLES), "Rare").fillna(
        "Missing"
    )

    # A fixed interaction exposes the large non-additive sex-by-class effect.
    sex = result["sex"].astype("string").str.strip().str.lower().fillna("missing")
    pclass = pd.to_numeric(result["pclass"], errors="coerce").astype("Int64")
    result["sex_pclass"] = sex + "_p" + pclass.astype("string").fillna("missing")

    # Fixed monotonic transforms reduce fare skew and account for party size.
    fare = pd.to_numeric(result["fare"], errors="coerce")
    result["log1p_fare"] = np.log1p(fare)
    result["log1p_fare_per_person"] = np.log1p(fare / family_size)

    # Fixed age cutoffs make the observed child and senior effects explicit.
    age = pd.to_numeric(result["age"], errors="coerce")
    result["is_child"] = age.lt(12).astype("int8")
    result["is_senior"] = age.ge(60).astype("int8")

    # Cabin deck is low-cardinality; missingness itself is informative.
    cabin = result["cabin"].astype("string").str.strip()
    has_cabin = cabin.notna() & cabin.ne("")
    result["has_cabin"] = has_cabin.astype("int8")
    result["cabin_deck"] = (
        cabin.str[0].str.upper().where(has_cabin, "Missing").fillna("Missing")
    )

    # Preserve only the useful missingness signal from high-cardinality home.dest.
    home_dest = result["home.dest"].astype("string").str.strip()
    result["has_home_dest"] = (
        home_dest.notna() & home_dest.ne("")
    ).astype("int8")

    # Normalize ticket structure without using cross-row ticket frequencies.
    ticket = result["ticket"].astype("string").str.upper().str.strip()
    ticket_prefix = (
        ticket.str.replace(r"\d", "", regex=True)
        .str.replace(r"[^A-Z]", "", regex=True)
        .replace("", "NUMERIC")
        .fillna("MISSING")
    )
    result["ticket_prefix"] = ticket_prefix

    return result
