"""Render the static video/README assets: architecture diagram, guard demo terminal, results chart."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "video" / "assets"
OUT.mkdir(parents=True, exist_ok=True)
FAM = {"Gemini": "#4f8cff", "GPT": "#10a37f", "Claude": "#d97757", "tool": "#8a94a6"}


def architecture():
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.set_xlim(0, 16); ax.set_ylim(0, 9); ax.axis("off")
    fig.patch.set_facecolor("white")

    def box(x, y, w, h, text, color, fs=11, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.15", fc=color, ec="none", alpha=0.95))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color="white", weight="bold" if bold else "normal")

    ax.text(8, 8.55, "Multi-agent data-science team: gated, three model families, one guarded toolkit", ha="center", fontsize=17, weight="bold")
    stages = [
        ("1 Planner\ncontract.json", "Gemini"), ("2 Leakage auditor\nleakage_decision.json", "GPT"), ("Critic\ndata gate", "Claude"),
        ("3 EDA analyst\neda_notes.md", "Gemini"), ("4 Feature engineer\nfeatures.py + spec", "GPT"), ("5 Modeler\nplan + selection", "GPT"),
        ("Critic\nmodel gate", "Claude"), ("6 Freeze + holdout\n(tool, once)", "tool"), ("Critic\nrelease gate", "Claude"), ("7 Reporter\nREPORT.md", "Gemini"),
    ]
    pos = [(0.3 + i * 3.12, 6.55) for i in range(5)] + [(0.3 + i * 3.12, 4.75) for i in range(5)]
    for (x, y), (t, fam) in zip(pos, stages):
        box(x, y, 2.75, 1.25, t, FAM[fam], fs=11, bold=True)
        if fam == "Claude":
            ax.text(x + 1.375, y - 0.2, "go / fix-first / stop", ha="center", fontsize=9, color=FAM["Claude"], weight="bold")
    for i in range(9):
        (x1, y1), (x2, y2) = pos[i], pos[i + 1]
        if y1 == y2:
            ax.annotate("", (x2 - 0.02, y2 + 0.62), (x1 + 2.77, y1 + 0.62), arrowprops=dict(arrowstyle="->", lw=1.8, color="#333"))
        else:
            ax.annotate("", (x2 + 1.375, y2 + 1.27), (x1 + 1.375, y1 - 0.02), arrowprops=dict(arrowstyle="->", lw=1.8, color="#333",
                        connectionstyle="angle,angleA=-90,angleB=180,rad=0"))
    box(0.3, 2.35, 15.4, 1.6, "", "#1f2a40")
    ax.text(8, 3.55, "dsk: guarded toolkit (the only way agents touch data)", ha="center", color="white", fontsize=13, weight="bold")
    ax.text(8, 2.8, "split (once, stratified) · train-only profile / leakage probes / EDA · stateless-feature check · Pipeline + nested CV + dummy baselines + 9 metrics\n"
                     "search budget · freeze needs critic go · single-use holdout + bootstrap CIs · hash-chained ledger · 26-check audit",
            ha="center", color="#dfe6f3", fontsize=10.5)
    box(0.3, 0.45, 7.5, 1.5, "Blackboard: runs/<dataset>/\ncontracts · decisions · figures · CV · verdicts · transcripts", "#5b6b85", fs=11)
    box(8.2, 0.45, 7.5, 1.5, "vault/holdout.csv.gz: read only by `dsk holdout`, exactly once\nhashed at split; transcripts scanned for reads", "#9b2c2c", fs=11)
    handles = [plt.Line2D([], [], marker="s", ls="", ms=12, color=c, label=l) for l, c in
               [("Gemini 4 Neon (agy)", FAM["Gemini"]), ("GPT-5.6 (codex)", FAM["GPT"]), ("Claude Sonnet 5.5 (agy), critic", FAM["Claude"]), ("deterministic tool", FAM["tool"])]]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.96), ncol=4, frameon=False, fontsize=11)
    fig.savefig(OUT / "architecture.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def terminal(txt="guard_demo.txt", png="guard_demo.png"):
    lines = (OUT / txt).read_text().splitlines()
    font = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 26)
    W, lh = 1860, 36
    H = 70 + lh * len(lines) + 30
    img = Image.new("RGB", (W, H), (24, 26, 33))
    d = ImageDraw.Draw(img)
    for i, c in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
        d.ellipse([20 + i * 34, 18, 42 + i * 34, 40], fill=c)
    y = 64
    for ln in lines:
        col = (120, 220, 140) if ln.startswith("$") else (255, 120, 110) if ln.startswith("GUARD") or not ln.startswith(" ") and "GUARD" in ln else (230, 230, 230)
        if not ln.startswith("$") and not ln.startswith("GUARD") and ln and not ln.startswith(" "):
            col = (255, 150, 140)
        d.text((28, y), ln, font=font, fill=col)
        y += lh
    img.save(OUT / png)


def results():
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    for ax, ds in zip(axes, ["titanic", "adult"]):
        cv = json.loads((ROOT / "runs" / ds / "cv_results.json").read_text())
        ho = json.loads((ROOT / "runs" / ds / "holdout_report.json").read_text())
        names = cv["ranking"]
        means = [next(r for r in cv["results"] if r["model"] == n)["metrics"]["roc_auc"]["mean"] for n in names]
        stds = [next(r for r in cv["results"] if r["model"] == n)["metrics"]["roc_auc"]["std"] for n in names]
        colors = ["#8a94a6" if n.startswith("dummy") else "#4f8cff" for n in names]
        ax.barh(names[::-1], means[::-1], xerr=stds[::-1], color=colors[::-1], capsize=3, label="nested CV (train)")
        lo, hi = ho["bootstrap_95ci"]["roc_auc"]
        y = len(names) - 1 - names.index(ho["model"])
        ax.errorbar([ho["metrics_at_frozen_threshold"]["roc_auc"]], [y], xerr=[[ho["metrics_at_frozen_threshold"]["roc_auc"] - lo], [hi - ho["metrics_at_frozen_threshold"]["roc_auc"]]],
                    fmt="D", color="#d97757", ms=9, capsize=5, label="single holdout (95% CI)")
        ax.set_xlim(0.4, 1.0)
        ax.set_title(f"{ds.title()}: ROC-AUC", fontsize=13)
        ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "results_roc_auc.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    architecture()
    terminal()
    results()
    print("assets written to", OUT)
