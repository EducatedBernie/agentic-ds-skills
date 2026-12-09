"""Train-only EDA figures and a machine-readable summary for the EDA agent."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .run import Run


def run_eda(run: Run) -> dict:
    X, y = run.load_train()
    out = run.f("eda")
    out.mkdir(exist_ok=True)
    num = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cat = [c for c in X.columns if c not in num]
    summary = {"computed_on": "training split only", "positive_rate": float(y.mean()), "numeric": {}, "categorical": {}}

    miss = X.isna().mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(9, 4))
    miss.plot.bar(ax=ax, color="#5eb1ff")
    ax.set(title="Missing fraction per column (train)", ylim=(0, 1))
    fig.tight_layout(); fig.savefig(out / "missingness.png", dpi=120); plt.close(fig)

    if num:
        cols = 3
        rows = int(np.ceil(len(num) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.2 * rows), squeeze=False)
        for ax, c in zip(axes.flat, num):
            for lab, col in [(0, "#999999"), (1, "#5eb1ff")]:
                v = X.loc[y == lab, c].dropna()
                if len(v):
                    ax.hist(v, bins=30, alpha=0.6, density=True, color=col, label=f"y={lab}")
            ax.set_title(c, fontsize=10)
            summary["numeric"][c] = {
                "mean_y0": float(X.loc[y == 0, c].mean()), "mean_y1": float(X.loc[y == 1, c].mean()),
                "corr_with_target": float(pd.concat([X[c], y], axis=1).corr().iloc[0, 1]) if X[c].nunique() > 1 else 0.0,
            }
        for ax in axes.flat[len(num):]:
            ax.axis("off")
        axes.flat[0].legend()
        fig.suptitle("Numeric features by class (train)")
        fig.tight_layout(); fig.savefig(out / "numeric_by_target.png", dpi=120); plt.close(fig)

    low_card = [c for c in cat if X[c].nunique() <= 20]
    if low_card:
        cols = 3
        rows = int(np.ceil(len(low_card) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(4.6 * cols, 3.4 * rows), squeeze=False)
        for ax, c in zip(axes.flat, low_card):
            rate = y.groupby(X[c].astype(str)).agg(["mean", "size"]).sort_values("mean")
            rate = rate[rate["size"] >= 10]
            ax.barh(rate.index.astype(str), rate["mean"], color="#5eb1ff")
            ax.axvline(y.mean(), color="k", ls="--", lw=1)
            ax.set_title(f"{c}: positive rate", fontsize=10)
            ax.tick_params(labelsize=7)
            summary["categorical"][c] = {str(k): {"rate": round(float(r["mean"]), 3), "n": int(r["size"])} for k, r in rate.iterrows()}
        for ax in axes.flat[len(low_card):]:
            ax.axis("off")
        fig.suptitle("Target rate by category (train; dashed = overall)")
        fig.tight_layout(); fig.savefig(out / "categorical_target_rates.png", dpi=120); plt.close(fig)
    for c in cat:
        if c not in low_card:
            summary["categorical"][c] = {"high_cardinality": int(X[c].nunique()), "examples": X[c].dropna().astype(str).head(5).tolist()}

    if len(num) > 1:
        corr = X[num].corr()
        fig, ax = plt.subplots(figsize=(1 + 0.7 * len(num), 0.8 + 0.6 * len(num)))
        im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(range(len(num)), num, rotation=60, ha="right", fontsize=8)
        ax.set_yticks(range(len(num)), num, fontsize=8)
        fig.colorbar(im)
        ax.set_title("Numeric correlations (train)")
        fig.tight_layout(); fig.savefig(out / "correlations.png", dpi=120); plt.close(fig)

    summary["missing_fraction"] = {k: round(float(v), 4) for k, v in miss.items()}
    run.write_json("eda/eda_summary.json", summary)
    run.ledger.append("eda", figures=sorted(p.name for p in out.glob("*.png")))
    return summary
