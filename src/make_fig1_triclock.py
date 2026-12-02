"""Generate Publication Figure 1: Tri-Clock Calibration across 981 OneK1K Healthy Human PBMC Donors."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scoring import CohortAnchoredTranscriptomicClock
from triclock import PastaAgeShiftClock

DATA_DIR = Path("/mnt/samsung/cellgemma-age/data")
RESULTS_DIR = Path("/mnt/samsung/cellgemma-age/results")


def main():
    z = np.load(DATA_DIR / "onek1k_pseudobulk_dong.npz", allow_pickle=False)
    genes = z["genes"].tolist()
    donors = z["donors"].tolist()
    expr_df = pd.DataFrame(z["expr"], index=genes, columns=donors)
    meta = pd.read_csv(DATA_DIR / "onek1k_donors_meta.csv")
    y = meta["age_years"].to_numpy(dtype=np.float64)

    # Clock 1: Peters
    peters = CohortAnchoredTranscriptomicClock()
    p1 = peters.fit_reference(expr_df).to_numpy()

    # Clock 2: Pasta
    pasta = PastaAgeShiftClock()
    p2 = pasta.predict_df(expr_df).to_numpy()

    # Clock 3: 5-fold OOF OneK1K-PBMC Ridge (honest out-of-fold predictions)
    X = z["expr"].T.astype(np.float64)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    p3 = np.zeros_like(y)
    for tr_i, va_i in kf.split(X):
        pipe = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(2, 5, 13)))
        pipe.fit(X[tr_i], y[tr_i])
        p3[va_i] = pipe.predict(X[va_i])

    plt.rcParams.update({
        "figure.facecolor": "#070B11",
        "axes.facecolor": "#0E141F",
        "axes.edgecolor": "#233042",
        "axes.labelcolor": "#D8E2EE",
        "text.color": "#EAF1F8",
        "xtick.color": "#9FB0C4",
        "ytick.color": "#9FB0C4",
        "grid.color": "#1A2433",
        "font.family": "DejaVu Sans",
    })

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), dpi=200)
    young_m = y < 30
    aged_m = y > 65
    mid_m = (~young_m) & (~aged_m)

    panels = [
        ("Clock 1: Biolearn Peters (2015)", "Bulk Whole-Blood Microarray (10,115 genes)", p1, "Predicted Age (yrs)", "#4CC9F0"),
        ("Clock 2: Pasta (Adv. Science)", "Multi-Tissue Age-Shift, Rank-Norm (7,636 genes)", p2, "Pasta Relative Age Score", "#B583FF"),
        ("Clock 3: OneK1K-PBMC Ridge (5-Fold OOF)", "Single-Cell Human PBMCs (14,985 genes)", p3, "Predicted Age (yrs, OOF)", "#00E5A0"),
    ]

    for ax, (title, sub, preds, ylabel, line_col) in zip(axes, panels):
        ax.scatter(y[mid_m], preds[mid_m], s=14, alpha=0.40, color="#5A718A", edgecolors="none", label="30–65y")
        ax.scatter(y[young_m], preds[young_m], s=24, alpha=0.90, color="#00E5A0", edgecolors="#06291E", linewidths=0.3, label="<30y (n=49)")
        ax.scatter(y[aged_m], preds[aged_m], s=24, alpha=0.85, color="#FF5C77", edgecolors="#2B0B0B", linewidths=0.3, label=">65y (n=542)")

        slope, intercept = np.polyfit(y, preds, 1)
        xs = np.linspace(y.min(), y.max(), 100)
        ax.plot(xs, slope * xs + intercept, color=line_col, linewidth=2.0, linestyle="--")

        r, p = stats.pearsonr(y, preds)
        _, wp = stats.ttest_ind(preds[aged_m], preds[young_m], equal_var=False)
        ax.set_title(f"{title}\n{sub}", fontsize=10.2, fontweight="bold", loc="left", pad=10)
        ax.set_xlabel("Chronological Donor Age (years)", fontsize=9.5)
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.grid(True, alpha=0.45, linestyle=":")

        ax.text(
            0.96, 0.05,
            f"Pearson r = {r:.3f}\np = {p:.1e}\nYoung vs Aged p = {wp:.1e}",
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=8.3, fontweight="bold", color="#EAF1F8",
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#070B11", edgecolor=line_col, alpha=0.94),
        )

    axes[0].legend(frameon=True, facecolor="#070B11", edgecolor="#233042", fontsize=8.0, loc="upper left")
    fig.suptitle(
        "FIGURE 1  |  TRI-CLOCK ORTHOGONAL CALIBRATION ON 981 HEALTHY HUMAN PBMC DONORS (ONEK1K)",
        fontsize=12.8, fontweight="bold", color="#FFFFFF", y=0.98,
    )
    fig.subplots_adjust(top=0.83, bottom=0.13, left=0.055, right=0.985, wspace=0.25)
    out = RESULTS_DIR / "fig1_triclock_calibration.png"
    fig.savefig(out, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
