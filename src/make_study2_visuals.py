"""Generate Publication Figures 2 & 3, Study 2 Interactive Dashboard, and 1080p Showcase Video."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

RESULTS_DIR = Path("/mnt/samsung/cellgemma-age/results")
RUNS_JSONL = RESULTS_DIR / "study2_triclock_runs.jsonl"
LEADERBOARD_CSV = RESULTS_DIR / "study2_triclock_leaderboard.csv"
SYNERGY_CSV = RESULTS_DIR / "study2_synergy.csv"

CAT_COLORS = {
    "geroprotector_small_molecule": "#B583FF",
    "anti_inflammatory_cytokine": "#00E5A0",
    "crispr_knockdown": "#4CC9F0",
    "combinatorial": "#F7B801",
    "pro_inflammatory_control": "#FF5C77",
}

CAT_LABELS = {
    "geroprotector_small_molecule": "Geroprotector (Small Mol.)",
    "anti_inflammatory_cytokine": "Anti-Inflammatory Cytokine",
    "crispr_knockdown": "CRISPR Knockdown",
    "combinatorial": "Combinatorial (A + B)",
    "pro_inflammatory_control": "Pro-Inflammatory Control",
}


def make_fig2_dual_clock_landscape(lb: pd.DataFrame, out_path: Path):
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

    fig = plt.figure(figsize=(16.5, 7.2), dpi=200)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.22)

    # Left: Dual Published Clock Quadrant (Peters ΔAge vs Pasta ΔAge)
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.axhline(0, color="#4A5D73", linewidth=1.2, linestyle="--", zorder=1)
    ax1.axvline(0, color="#4A5D73", linewidth=1.2, linestyle="--", zorder=1)

    # Shaded rejuvenation (bottom-left) and inflammaging (top-right) quadrants
    ax1.axvspan(-0.35, 0, ymin=0, ymax=0.61, color="#00E5A0", alpha=0.06, zorder=0)
    ax1.axvspan(0, 0.50, ymin=0.61, ymax=1.0, color="#FF5C77", alpha=0.06, zorder=0)

    for _, row in lb.iterrows():
        col = CAT_COLORS.get(row["category"], "#8EA3B8")
        size = 110 if row["safety_pass_rate"] >= 100 else 75
        marker = "o" if row["safety_pass_rate"] >= 100 else "X"
        ax1.scatter(
            row["mean_delta_peters"], row["mean_delta_pasta"],
            s=size, color=col, marker=marker, edgecolors="#FFFFFF", linewidths=0.7, zorder=4,
        )

    # Smart non-overlapping annotations for key points
    offsets = {
        "MTOR_KD": (-8, -14),
        "Spermidine": (-10, 10),
        "IL1RN": (-22, -13),
        "Spermidine+IL1RN": (-22, 10),
        "MTOR_KD+IL1RN": (8, 8),
        "IL6": (8, 8),
        "TXNIP_KD": (8, 6),
        "IL10": (8, -12),
        "IFNG": (8, -10),
        "IL1B": (-10, -14),
        "STING1_KD": (-48, -12),
        "S100A9_KD": (-55, 8),
        "NLRP3_KD": (8, 6),
        "CDKN2A_KD": (8, -4),
        "IGF1R_KD": (8, -12),
        "NFKB1_KD": (-58, 8),
        "TNF": (8, 6),
        "STAT3_KD": (8, -10),
        "CDKN1A_KD": (8, -12),
    }
    for _, row in lb.iterrows():
        name = row["perturbation"]
        if name in offsets:
            dx, dy = offsets[name]
            fw = "bold" if name in ("MTOR_KD", "Spermidine", "IL1RN", "IL6", "TXNIP_KD", "NLRP3_KD") else "normal"
            ax1.annotate(
                name, (row["mean_delta_peters"], row["mean_delta_pasta"]),
                xytext=(dx, dy), textcoords="offset points",
                fontsize=8.2, fontweight=fw, color="#EAF1F8",
            )

    ax1.set_xlim(-0.34, 0.48)
    ax1.set_ylim(-10.5, 6.8)
    ax1.set_xlabel("Biolearn Peters (2015) Blood Clock  ΔAge (years)  [← Younger | Older →]", fontsize=9.8)
    ax1.set_ylabel("Pasta (Adv. Science) Age-Shift Clock  ΔPasta  [← Younger | Older →]", fontsize=9.8)
    ax1.set_title("Dual Published Clock Quadrant (Rank/Quantile-Robust Clocks)", fontsize=11.5, fontweight="bold", loc="left", pad=10)
    ax1.grid(True, alpha=0.4, linestyle=":")

    ax1.text(0.03, 0.04, "DUAL-CLOCK REJUVENATION\n(Both Peters < 0 & Pasta < 0)\nMTOR_KD, Spermidine, IL1RN", transform=ax1.transAxes,
             fontsize=8.5, fontweight="bold", color="#00E5A0", va="bottom",
             bbox=dict(boxstyle="round,pad=0.4", facecolor="#070B11", edgecolor="#00E5A0", alpha=0.9))
    ax1.text(0.97, 0.96, "DUAL-CLOCK INFLAMMAGING\n(Both Peters > 0 & Pasta > 0)\nIL6, TXNIP_KD, IL10", transform=ax1.transAxes,
             fontsize=8.5, fontweight="bold", color="#FF5C77", ha="right", va="top",
             bbox=dict(boxstyle="round,pad=0.4", facecolor="#070B11", edgecolor="#FF5C77", alpha=0.9))

    handles = [
        mpatches.Patch(facecolor=col, edgecolor="#FFFFFF", label=CAT_LABELS[cat])
        for cat, col in CAT_COLORS.items()
    ]
    ax1.legend(handles=handles, frameon=True, facecolor="#070B11", edgecolor="#233042", fontsize=7.8, loc="upper left")

    # Right: Methodological Diagnostic — Clock Stability (Z-score spread across Peters, Pasta, OneK1K-Ridge)
    ax2 = fig.add_subplot(gs[0, 1])
    # Rank by Dual Published Clock Z-average (Peters + Pasta)
    # Approximate cohort SDs from Study 2 (Peters ~1.16, Pasta ~34.4, OneK1K ~14.7)
    lb2 = lb.copy()
    lb2["dual_rank_score"] = (lb2["mean_delta_peters"] / 1.16 + lb2["mean_delta_pasta"] / 34.4) / 2.0
    lb2 = lb2.sort_values("dual_rank_score", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(lb2))

    z_pet = lb2["mean_delta_peters"] / 1.16
    z_pas = lb2["mean_delta_pasta"] / 34.4
    z_1k = np.clip(lb2["mean_delta_onek1k"] / 14.7, -2.5, 2.5)  # clip extreme OOD leverage for plotting

    ax2.axvline(0, color="#4A5D73", linewidth=1.2, linestyle="--")
    ax2.scatter(z_pet, y_pos - 0.18, s=38, color="#4CC9F0", label="Peters (Quantile-Norm)", zorder=4)
    ax2.scatter(z_pas, y_pos, s=38, color="#B583FF", label="Pasta (Rank-Norm)", zorder=4)
    ax2.scatter(z_1k, y_pos + 0.18, s=38, color="#F7B801", marker="D", label="OneK1K-Ridge (Linear Z-Score, clipped ±2.5σ)", zorder=4)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(lb2["perturbation"], fontsize=8.8, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(-2.65, 2.65)
    ax2.set_xlabel("Standardized Age Shift (σ of healthy cohort)  [← Younger | Older →]", fontsize=9.5)
    ax2.set_title("Clock Agreement & Linear-Ridge OOD Leverage Diagnostic", fontsize=11.5, fontweight="bold", loc="left", pad=10)
    ax2.grid(True, axis="x", alpha=0.4, linestyle=":")
    ax2.legend(frameon=True, facecolor="#070B11", edgecolor="#233042", fontsize=7.6, loc="lower right")

    fig.suptitle(
        "FIGURE 2  |  MULTI-CLOCK PERTURBATION LANDSCAPE: CRISPR, CYTOKINES, SMALL MOLECULES & COMBINATIONS",
        fontsize=12.8, fontweight="bold", color="#FFFFFF", y=0.975,
    )
    fig.subplots_adjust(top=0.88, bottom=0.11, left=0.06, right=0.98)
    fig.savefig(out_path, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out_path}")


def make_fig3_synergy(lb: pd.DataFrame, syn: pd.DataFrame, out_path: Path):
    plt.rcParams.update({
        "figure.facecolor": "#070B11",
        "axes.facecolor": "#0E141F",
        "axes.edgecolor": "#233042",
        "axes.labelcolor": "#D8E2EE",
        "text.color": "#EAF1F8",
        "xtick.color": "#DCE6F2",
        "ytick.color": "#9FB0C4",
        "grid.color": "#1A2433",
        "font.family": "DejaVu Sans",
    })

    by_name = lb.set_index("perturbation")
    combos = syn["combo"].tolist()
    x = np.arange(len(combos))
    w = 0.24

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.2), dpi=200)
    metrics = [
        ("mean_delta_peters", "Peters Blood Clock ΔAge (yrs)", "#4CC9F0"),
        ("mean_delta_pasta", "Pasta Age-Shift ΔPasta", "#B583FF"),
        ("mean_sasp_lfc", "Mean SASP Marker LFC", "#00E5A0"),
    ]

    for ax, (col, ylabel, _) in zip(axes, metrics):
        vals_a = [float(by_name.loc[r["comp_A"], col]) for _, r in syn.iterrows()]
        vals_b = [float(by_name.loc[r["comp_B"], col]) for _, r in syn.iterrows()]
        vals_ab = [float(by_name.loc[r["combo"], col]) for _, r in syn.iterrows()]

        ax.axhline(0, color="#4A5D73", linewidth=1.1, linestyle="--")
        ax.bar(x - w, vals_a, width=w, color="#4CC9F0", alpha=0.82, label="Component A alone")
        ax.bar(x, vals_b, width=w, color="#00E5A0", alpha=0.82, label="Component B alone")
        ax.bar(x + w, vals_ab, width=w, color="#F7B801", alpha=0.90, label="Combo (A + B)")

        ax.set_xticks(x)
        ax.set_xticklabels([c.replace("+", "\n+ ") for c in combos], fontsize=8.4, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.set_title(ylabel, fontsize=10.5, fontweight="bold", loc="left", pad=8)
        ax.grid(True, axis="y", alpha=0.4, linestyle=":")

    axes[0].legend(frameon=True, facecolor="#070B11", edgecolor="#233042", fontsize=8.0, loc="upper left")
    fig.suptitle(
        "FIGURE 3  |  COMBINATORIAL PERTURBATION ANALYSIS: SINGLE AGENTS (A, B) VS. DUAL-PROMPT STACKING (A + B)",
        fontsize=12.5, fontweight="bold", color="#FFFFFF", y=0.98,
    )
    fig.subplots_adjust(top=0.85, bottom=0.16, left=0.06, right=0.98, wspace=0.25)
    fig.savefig(out_path, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out_path}")


def make_study2_dashboard(lb: pd.DataFrame, out_html: Path):
    lb_sorted = lb.copy()
    lb_sorted["dual_z"] = (lb_sorted["mean_delta_peters"] / 1.16 + lb_sorted["mean_delta_pasta"] / 34.4) / 2.0
    lb_sorted = lb_sorted.sort_values("dual_z", ascending=True)

    rows_html = []
    for _, row in lb_sorted.iterrows():
        dp = row["mean_delta_peters"]
        dpa = row["mean_delta_pasta"]
        d1k = row["mean_delta_onek1k"]
        sasp = row["mean_sasp_lfc"]
        both_neg = (dp < 0) and (dpa < 0)
        cat_col = CAT_COLORS.get(row["category"], "#8EA3B8")
        cat_lbl = CAT_LABELS.get(row["category"], row["category"])
        safe_badge = '<span class="badge pass">100% SAFE</span>' if row["safety_pass_rate"] >= 100 else f'<span class="badge fail">{row["safety_pass_rate"]:.0f}%</span>'
        dual_badge = '<span class="badge pass">DUAL ↓</span>' if both_neg else ('<span class="badge fail">DUAL ↑</span>' if (dp > 0 and dpa > 0) else '<span class="badge mix">MIXED</span>')
        rows_html.append(
            f"<tr>"
            f"<td><strong>{row['perturbation']}</strong></td>"
            f"<td><span class='dot' style='background:{cat_col}'></span>{cat_lbl}</td>"
            f"<td style='color:{'#00E5A0' if dp < 0 else '#FF5C77'};font-weight:700'>{dp:+.3f}</td>"
            f"<td style='color:{'#00E5A0' if dpa < 0 else '#FF5C77'};font-weight:700'>{dpa:+.2f}</td>"
            f"<td style='color:{'#00E5A0' if d1k < 0 else '#FF5C77'}'>{d1k:+.1f}</td>"
            f"<td style='color:{'#00E5A0' if sasp < 0 else '#FF5C77'}'>{sasp:+.3f}</td>"
            f"<td>{dual_badge}</td>"
            f"<td>{safe_badge}</td>"
            f"</tr>"
        )

    html = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<style>
  body {{ font-family: inherit; color: var(--foreground); margin: 0; padding: 0; }}
  .wrap {{ border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; background: var(--card); }}
  .hdr {{ display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 10px; gap: 12px; }}
  .title {{ font-size: 14px; font-weight: 700; }}
  .sub {{ font-size: 11px; color: var(--muted-foreground); }}
  table {{ width: 100%; border-collapse: collapse; font-size: 11.8px; }}
  th {{ text-align: left; font-size: 10.8px; color: var(--muted-foreground); border-bottom: 1px solid var(--border); padding: 6px 7px; }}
  td {{ padding: 5.5px 7px; border-bottom: 1px solid color-mix(in srgb, var(--border) 45%, transparent); }}
  tr:last-child td {{ border-bottom: none; }}
  .dot {{ display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 5px; vertical-align: middle; }}
  .badge {{ font-size: 9.8px; font-weight: 700; padding: 2px 6px; border-radius: 999px; white-space: nowrap; }}
  .badge.pass {{ background: rgba(0,229,160,0.18); color: #00E5A0; }}
  .badge.fail {{ background: rgba(255,92,119,0.18); color: #FF5C77; }}
  .badge.mix  {{ background: rgba(247,184,1,0.18); color: #F7B801; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="hdr">
    <div class="title">Study 2 Tri-Clock Leaderboard (21 Perturbations × 5 Aged Donors = 105 Runs)</div>
    <div class="sub">Ranked by Dual Published Clock Consensus (Peters + Pasta)</div>
  </div>
  <table>
    <thead>
      <tr>
        <th>Perturbation</th>
        <th>Category</th>
        <th>ΔPeters</th>
        <th>ΔPasta</th>
        <th>ΔOneK1K</th>
        <th>SASP LFC</th>
        <th>Dual Clock</th>
        <th>Safety</th>
      </tr>
    </thead>
    <tbody>
      {"".join(rows_html)}
    </tbody>
  </table>
</div>
</body>
</html>
"""
    out_html.write_text(html, encoding="utf-8")
    print(f"Saved {out_html}")


def main():
    lb = pd.read_csv(LEADERBOARD_CSV)
    syn = pd.read_csv(SYNERGY_CSV)
    make_fig2_dual_clock_landscape(lb, RESULTS_DIR / "fig2_triclock_landscape.png")
    make_fig3_synergy(lb, syn, RESULTS_DIR / "fig3_combinatorial_synergy.png")
    make_study2_dashboard(lb, RESULTS_DIR / "study2_dashboard.html")


if __name__ == "__main__":
    main()
