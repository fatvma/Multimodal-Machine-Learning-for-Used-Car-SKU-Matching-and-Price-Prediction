"""Figures for report.pdf, built from artifacts/validation/*.csv (run `validate` first)."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

VAL = Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/validation")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "report/figures")
OUT.mkdir(parents=True, exist_ok=True)

S1, S2, S3 = "#257de0", "#f47230", "#00b894"      # categorical slots 1-3 (validated all-pairs)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.titlesize": 9, "axes.titleweight": "bold", "axes.titlecolor": INK, "legend.frameon": False,
    "lines.linewidth": 2, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def fig_threshold():
    sw = pd.read_csv(VAL / "mapping_V2_threshold_sweep.csv")
    s = sw[np.isclose(sw["thr_nomatch"], 0.667, atol=1e-3)].sort_values("thr_sku")
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.3))
    a.plot(s["thr_sku"], s["cost"], color=S1)
    a.axhline(1.0, color=INK2, lw=1, ls="--")
    a.text(0.505, 1.0, "review everything = 1.0", va="bottom", color=INK2, fontsize=7.5)
    a.axvline(0.9, color=INK, lw=1)
    a.text(0.895, 0.08, "break-even 0.90", ha="right", va="bottom", fontsize=7.5)
    a.set(title="Expected cost per listing (Aug-Sep hold-out)", xlabel="auto-accept threshold on SKU confidence",
          ylim=(0, max(1.1, s["cost"].max() * 1.05)))
    b.plot(s["thr_sku"], s["coverage"] * 100, color=S1)
    b.axvline(0.9, color=INK, lw=1)
    b.set(title="Share auto-accepted (%)", xlabel="auto-accept threshold on SKU confidence", ylim=(0, 100))
    fig.tight_layout()
    fig.savefig(OUT / "fig_threshold.png")


def fig_reliability():
    fig, ax = plt.subplots(figsize=(3.2, 2.6))
    ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--")
    for f, c, lab in (("mapping_V1_reliability.csv", S1, "grouped CV"), ("mapping_V2_reliability.csv", S2, "time split")):
        r = pd.read_csv(VAL / f)
        r = r[r["n"] >= 3]
        ax.plot(r["mean_conf"], r["accuracy"], color=c, marker="o", ms=5, label=lab)
    ax.set(title="Calibration of match_confidence", xlabel="predicted confidence", ylabel="observed accuracy",
           xlim=(0.4, 1.01), ylim=(0.4, 1.01))
    ax.legend(loc="upper left", fontsize=7.5)
    fig.savefig(OUT / "fig_reliability.png")


def fig_pricing_models():
    p = pd.read_csv(VAL / "pricing_P1_time_split.csv")
    order = ["hier_ridge", "no_pooling", "full_pooling", "lightgbm", "sku_year_median"]
    labels = {"hier_ridge": "Hierarchical (ours)", "no_pooling": "No pooling", "full_pooling": "Full pooling",
              "lightgbm": "LightGBM", "sku_year_median": "SKU x year median"}
    groups = [("high", S1), ("mid", S2), ("low", S3)]
    fig, ax = plt.subplots(figsize=(6.6, 2.4))
    x = np.arange(len(order))
    w = 0.26
    for i, (g, c) in enumerate(groups):
        v = [p[(p["model"] == m) & (p["group"] == g)]["mape"].iloc[0] * 100 for m in order]
        ax.bar(x + (i - 1) * w, v, width=w - 0.03, color=c, label=f"{g}-volume SKUs")
    allv = [p[(p["model"] == m) & (p["group"] == "all")]["mape"].iloc[0] * 100 for m in order]
    for xi, v in zip(x, allv):
        ax.text(xi, max(p[(p["model"] == order[xi])]["mape"]) * 100 + 0.6, f"all {v:.1f}%", ha="center",
                fontsize=7.5, color=INK)
    ax.set_xticks(x, [labels[m] for m in order])
    ax.set(title="Pricing MAPE on the Aug-Sep hold-out (true SKU), %", ylabel="MAPE %")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=3, loc="upper left", fontsize=7.5)
    ax.set_ylim(0, max(p["mape"]) * 100 * 1.35)
    fig.savefig(OUT / "fig_pricing_models.png")


def fig_thin():
    t = pd.read_csv(VAL / "pricing_P3_thin_simulation.csv").groupby("k")[["mape_hier", "mape_naive_median"]].mean()
    fig, ax = plt.subplots(figsize=(3.2, 2.6))
    ax.plot(t.index, t["mape_hier"] * 100, color=S1, marker="o", ms=5)
    ax.plot(t.index, t["mape_naive_median"] * 100, color=S2, marker="o", ms=5)
    ax.text(t.index[-1] + 0.15, t["mape_hier"].iloc[-1] * 100, "hierarchical", va="center", color=INK, fontsize=7.5)
    ax.text(t.index[-1] + 0.15, t["mape_naive_median"].iloc[-1] * 100, "median of\nk listings", va="center",
            color=INK, fontsize=7.5)
    ax.set(title="Simulated thin SKU", xlabel="listings kept for the SKU (k)", ylabel="MAPE on the rest, %",
           ylim=(0, None), xlim=(1.5, 8.2))
    ax.set_xticks(list(t.index))
    fig.savefig(OUT / "fig_thin.png")


if __name__ == "__main__":
    fig_threshold()
    fig_reliability()
    fig_pricing_models()
    fig_thin()
    print("figures ->", OUT)
