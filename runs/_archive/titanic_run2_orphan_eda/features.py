"""Stateless, row-wise feature engineering for the Titanic manifest."""

import numpy as np
import pandas as pd


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add pre-disaster manifest features without learning across rows."""
    df = df.copy()

    family_size = df["sibsp"] + df["parch"] + 1
    df["family_size"] = family_size
    df["family_size_group"] = pd.cut(
        family_size,
        bins=[-np.inf, 1, 4, np.inf],
        labels=["solo", "small", "large"],
    ).astype("string")

    df["is_child"] = df["age"].le(12).fillna(False).astype("int8")
    df["log_fare"] = np.log1p(df["fare"].clip(lower=0))

    cabin = df["cabin"].astype("string").str.strip()
    df["has_cabin"] = cabin.notna().astype("int8")
    df["cabin_deck"] = cabin.str[0].str.upper().fillna("Missing")

    title = df["name"].str.extract(r",\s*([^\.]+)\.", expand=False).str.strip()
    df["title"] = title.replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})

    normalized_ticket = (
        df["ticket"]
        .astype("string")
        .str.upper()
        .str.replace(r"[\s\./]", "", regex=True)
    )
    df["ticket_prefix"] = normalized_ticket.str.extract(
        r"^([A-Z]+)", expand=False
    ).fillna("NUMERIC")

    df["sex_pclass"] = (
        df["sex"].astype("string") + "_" + df["pclass"].astype("string")
    )

    return df.drop(columns=["boat", "body", "name", "ticket", "cabin", "home.dest"], errors="ignore")
