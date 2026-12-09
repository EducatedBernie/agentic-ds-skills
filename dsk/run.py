"""Run context: one directory per experiment, shared by every agent (the blackboard)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .ledger import Ledger

REPO = Path(__file__).resolve().parent.parent
RAW_CACHE = REPO / "data" / "raw"


class GuardError(RuntimeError):
    """Raised when an action would break the honest-evaluation protocol."""


# Built-in datasets. Target / positive label are fixed here (not chosen by an
# agent) so no agent can quietly redefine the task to make it easier.
DATASETS = {
    "titanic": {
        "openml_name": "titanic",
        "openml_version": 1,
        "target": "survived",
        "positive_label": "1",
        "description": "Titanic passenger manifest (OpenML 40945, 1,309 rows). Predict whether a passenger survived.",
    },
    "adult": {
        "openml_name": "adult",
        "openml_version": 2,
        "target": "class",
        "positive_label": ">50K",
        "description": "Adult / Census Income (OpenML 1590, 48,842 rows). Predict whether income exceeds $50K/yr.",
    },
}


def load_raw(cfg: dict) -> pd.DataFrame:
    if cfg.get("source") == "csv":
        return pd.read_csv(cfg["csv_path"])
    name = cfg["dataset"]
    spec = DATASETS[name]
    path = RAW_CACHE / f"{name}.csv"
    if not path.exists():
        from sklearn.datasets import fetch_openml

        bunch = fetch_openml(spec["openml_name"], version=spec["openml_version"], as_frame=True, parser="liac-arff")
        frame = bunch.frame.copy()
        for c in frame.columns:
            if isinstance(frame[c].dtype, pd.CategoricalDtype):
                frame[c] = frame[c].astype(object)
        RAW_CACHE.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)
    return pd.read_csv(path)


def target_vector(df: pd.DataFrame, cfg: dict) -> pd.Series:
    y = df[cfg["target"]].astype(str).str.strip() == str(cfg["positive_label"])
    return y.astype(int).rename("y")


@dataclass
class Run:
    path: Path

    def __post_init__(self):
        self.path = Path(self.path)

    @property
    def ledger(self) -> Ledger:
        return Ledger(self.path / "ledger.jsonl")

    @property
    def cfg(self) -> dict:
        p = self.path / "run.json"
        if not p.exists():
            raise GuardError(f"{self.path} is not an initialised run (missing run.json). Run `dsk init` first.")
        return json.loads(p.read_text())

    def f(self, *parts) -> Path:
        return self.path.joinpath(*parts)

    def read_json(self, name: str) -> dict:
        p = self.f(name)
        if not p.exists():
            raise GuardError(f"missing {p}")
        try:
            return json.loads(p.read_text())
        except json.JSONDecodeError as e:
            raise GuardError(f"{p} is not valid JSON: {e}") from e

    def write_json(self, name: str, obj) -> Path:
        p = self.f(name)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(obj, indent=2, default=_json_default) + "\n")
        return p

    def require(self, event: str, hint: str):
        if not self.ledger.count(event):
            raise GuardError(f"'{event}' has not happened yet: {hint}")

    def load_train(self) -> tuple[pd.DataFrame, pd.Series]:
        self.require("split", "run `dsk split` first")
        df = pd.read_csv(self.f("data", "train.csv"))
        cfg = self.cfg
        y = target_vector(df, cfg)
        X = df.drop(columns=[cfg["target"]])
        return X, y


def _json_default(o):
    import numpy as np

    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)
