"""Tier 2 Baseline Validation on CZ CELLxGENE OneK1K Healthy Human PBMCs.

1. Streams/reads /mnt/samsung/cellgemma-age/data/onek1k.h5ad in chunked backed mode.
2. Pseudobulks raw counts per donor across dong's 14,985 protein-coding genes,
   library-size normalizes (target_sum=1e4), and log1p-transforms.
3. Saves compact donor pseudobulk matrix + metadata to data/onek1k_pseudobulk_dong.parquet.
4. Evaluates Biolearn's Peters (2015) Transcriptomic Aging Clock across all donors and
   tests young (<30 yrs) vs. aged (>65 yrs) separation (Welch t-test & Mann-Whitney U).
5. Produces a DeepMind-inspired dark-lab figure (results/tier2_clock_validation.png)
   and interactive HTML summary widget (results/tier2_dashboard.html).
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from scipy import sparse, stats

from scoring import CohortAnchoredTranscriptomicClock

DATA_DIR = Path("/mnt/samsung/cellgemma-age/data")
RESULTS_DIR = Path("/mnt/samsung/cellgemma-age/results")
H5AD_PATH = DATA_DIR / "onek1k.h5ad"
PSEUDOBULK_PATH = DATA_DIR / "onek1k_pseudobulk_dong.npz"
META_PATH = DATA_DIR / "onek1k_donors_meta.csv"


def parse_age_years(stage_str: str) -> float:
    if not isinstance(stage_str, str):
        return np.nan
    m = re.search(r"(\d+)-year-old", stage_str)
    if m:
        return float(m.group(1))
    m2 = re.search(r"(\d+)", stage_str)
    return float(m2.group(1)) if m2 else np.nan


def build_or_load_pseudobulk(dong_genes: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    if PSEUDOBULK_PATH.exists() and META_PATH.exists():
        print(f"Loading cached donor pseudobulk from {PSEUDOBULK_PATH}...")
        z = np.load(PSEUDOBULK_PATH, allow_pickle=False)
        expr_df = pd.DataFrame(z["expr"], index=z["genes"].tolist(), columns=z["donors"].tolist())
        meta_df = pd.read_csv(META_PATH)
        return expr_df, meta_df

    t0 = time.time()
    print(f"Opening {H5AD_PATH} in backed='r' mode...")
    adata = ad.read_h5ad(H5AD_PATH, backed="r")
    print(f"Loaded backed AnnData: {adata.n_obs:,} cells x {adata.n_vars:,} genes")

    obs = adata.obs.copy()
    print("obs columns:", list(obs.columns))

    # Determine gene symbol column in var
    var = adata.var.copy()
    print("var columns:", list(var.columns))
    if "feature_name" in var.columns:
        var_symbols = var["feature_name"].astype(str).str.upper().to_numpy()
    elif "gene_symbols" in var.columns:
        var_symbols = var["gene_symbols"].astype(str).str.upper().to_numpy()
    else:
        var_symbols = var.index.astype(str).str.upper().to_numpy()

    # Map dong genes to indices in adata
    sym_to_col = {}
    for idx, sym in enumerate(var_symbols):
        if sym not in sym_to_col:
            sym_to_col[sym] = idx

    matched_dong_idx = []
    matched_var_idx = []
    for d_i, g in enumerate(dong_genes):
        if g in sym_to_col:
            matched_dong_idx.append(d_i)
            matched_var_idx.append(sym_to_col[g])
    matched_dong_idx = np.array(matched_dong_idx, dtype=np.int64)
    matched_var_idx = np.array(matched_var_idx, dtype=np.int64)
    print(f"Matched {len(matched_dong_idx):,} / {len(dong_genes):,} dong protein-coding genes")

    # Determine donor_id and age
    donor_col = "donor_id" if "donor_id" in obs.columns else obs.columns[0]
    if "age" in obs.columns and pd.api.types.is_numeric_dtype(obs["age"]):
        obs["age_years"] = obs["age"].astype(float)
    elif "development_stage" in obs.columns:
        obs["age_years"] = obs["development_stage"].astype(str).map(parse_age_years)
    else:
        raise ValueError(f"Could not find age column in obs: {list(obs.columns)}")

    sex_col = "sex" if "sex" in obs.columns else None

    donors = obs[donor_col].astype(str).unique().tolist()
    donor_to_row = {d: i for i, d in enumerate(donors)}
    donor_codes = obs[donor_col].astype(str).map(donor_to_row).to_numpy()
    n_donors = len(donors)
    print(f"Found {n_donors} unique donors; age range: {obs['age_years'].min():.0f}–{obs['age_years'].max():.0f} yrs")

    # Check if raw counts live in adata.raw.X or adata.X
    use_raw = adata.raw is not None
    print(f"Using {'adata.raw.X' if use_raw else 'adata.X'} for raw count pseudobulking...")

    counts_by_donor = np.zeros((n_donors, len(dong_genes)), dtype=np.float64)
    cells_per_donor = np.bincount(donor_codes, minlength=n_donors)

    chunk_size = 50_000
    n_obs = adata.n_obs
    for start in range(0, n_obs, chunk_size):
        end = min(start + chunk_size, n_obs)
        if use_raw:
            X_chunk = adata.raw.X[start:end]
        else:
            X_chunk = adata.X[start:end]
        if sparse.issparse(X_chunk):
            X_sub = X_chunk[:, matched_var_idx].tocsr()
        else:
            X_sub = sparse.csr_matrix(np.asarray(X_chunk)[:, matched_var_idx])

        chunk_donors = donor_codes[start:end]
        # Fast sparse indicator matrix multiplication: (n_donors_present x chunk) @ (chunk x n_matched_genes)
        uniq_d, inv = np.unique(chunk_donors, return_inverse=True)
        indicator = sparse.csr_matrix(
            (np.ones(end - start, dtype=np.float64), (inv, np.arange(end - start))),
            shape=(len(uniq_d), end - start),
        )
        summed = np.asarray((indicator @ X_sub).todense())
        counts_by_donor[np.ix_(uniq_d, matched_dong_idx)] += summed
        if (start // chunk_size) % 5 == 0 or end == n_obs:
            print(f"  Pseudobulked {end:,}/{n_obs:,} cells ({time.time() - t0:.1f}s)")

    adata.file.close()

    # Library-size normalize (target_sum=1e4) + log1p
    totals = counts_by_donor.sum(axis=1, keepdims=True)
    valid_mask = (totals.ravel() > 0) & (cells_per_donor >= 100)
    print(f"Keeping {valid_mask.sum()} / {n_donors} donors with >= 100 cells and > 0 counts")

    norm = np.log1p(counts_by_donor[valid_mask] / totals[valid_mask] * 1e4).astype(np.float32)
    valid_donors = [d for d, keep in zip(donors, valid_mask) if keep]

    expr_df = pd.DataFrame(norm.T, index=dong_genes, columns=valid_donors)

    # Build donor metadata table
    meta_rows = []
    grouped = obs.groupby(donor_col, observed=True)
    for d in valid_donors:
        g = grouped.get_group(d)
        meta_rows.append({
            "donor_id": d,
            "age_years": float(g["age_years"].iloc[0]),
            "sex": str(g[sex_col].iloc[0]) if sex_col else "unknown",
            "n_cells": int(len(g)),
        })
    meta_df = pd.DataFrame(meta_rows)

    np.savez_compressed(
        PSEUDOBULK_PATH,
        expr=expr_df.to_numpy(dtype=np.float32),
        genes=np.array(dong_genes, dtype=str),
        donors=np.array(valid_donors, dtype=str),
    )
    meta_df.to_csv(META_PATH, index=False)
    print(f"Saved pseudobulk ({expr_df.shape}) to {PSEUDOBULK_PATH} in {time.time() - t0:.1f}s")
    return expr_df, meta_df


def make_dark_figure(meta_df: pd.DataFrame, expr_df: pd.DataFrame, stats_dict: dict, out_path: Path):
    plt.rcParams.update({
        "figure.facecolor": "#0B0F14",
        "axes.facecolor": "#111822",
        "axes.edgecolor": "#263241",
        "axes.labelcolor": "#D8E2EE",
        "text.color": "#E6EDF5",
        "xtick.color": "#9FB0C4",
        "ytick.color": "#9FB0C4",
        "grid.color": "#1E2936",
        "font.family": "DejaVu Sans",
    })

    fig = plt.figure(figsize=(14, 6.2), dpi=200)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1.0], wspace=0.26)

    # Left Panel: Scatter of Predicted Transcriptomic Age vs Chronological Age
    ax1 = fig.add_subplot(gs[0, 0])
    young = meta_df[meta_df["age_years"] < 30]
    mid = meta_df[(meta_df["age_years"] >= 30) & (meta_df["age_years"] <= 65)]
    aged = meta_df[meta_df["age_years"] > 65]

    ax1.scatter(mid["age_years"], mid["predicted_age"], s=18, alpha=0.45, color="#5A718A", label=f"Middle 30–65y (n={len(mid)})", edgecolors="none")
    ax1.scatter(young["age_years"], young["predicted_age"], s=28, alpha=0.88, color="#00E5A0", label=f"Young <30y (n={len(young)})", edgecolors="#06291E", linewidths=0.4)
    ax1.scatter(aged["age_years"], aged["predicted_age"], s=28, alpha=0.88, color="#FF6B6B", label=f"Aged >65y (n={len(aged)})", edgecolors="#2B0B0B", linewidths=0.4)

    # Regression line
    x = meta_df["age_years"].to_numpy()
    y = meta_df["predicted_age"].to_numpy()
    slope, intercept = np.polyfit(x, y, 1)
    xs = np.linspace(x.min(), x.max(), 100)
    ax1.plot(xs, slope * xs + intercept, color="#4CC9F0", linewidth=2.0, linestyle="--", alpha=0.9)

    ax1.set_title("OneK1K Healthy Human PBMCs: Transcriptomic Age vs. Chronological Age", fontsize=11.5, fontweight="bold", pad=12, loc="left")
    ax1.set_xlabel("Chronological Donor Age (years)", fontsize=10)
    ax1.set_ylabel("Predicted Transcriptomic Age (Biolearn Peters Clock)", fontsize=10)
    ax1.grid(True, alpha=0.45, linestyle=":")
    ax1.legend(frameon=True, facecolor="#0E141D", edgecolor="#263241", fontsize=8.5, loc="upper left")

    badge = (
        f"Pearson r = {stats_dict['pearson_r']:.3f}  (p = {stats_dict['pearson_p']:.1e})\n"
        f"Spearman ρ = {stats_dict['spearman_r']:.3f}  |  n = {stats_dict['n_donors']} donors"
    )
    ax1.text(
        0.97, 0.05, badge, transform=ax1.transAxes, ha="right", va="bottom",
        fontsize=8.8, color="#E6EDF5",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#0B0F14", edgecolor="#4CC9F0", alpha=0.92),
    )

    # Right Panel: Young vs Aged separation (violin + jittered dots)
    ax2 = fig.add_subplot(gs[0, 1])
    groups = [young["predicted_age"].to_numpy(), aged["predicted_age"].to_numpy()]
    colors = ["#00E5A0", "#FF6B6B"]
    parts = ax2.violinplot(groups, positions=[0, 1], widths=0.55, showmeans=False, showmedians=True, showextrema=False)
    for body, col in zip(parts["bodies"], colors):
        body.set_facecolor(col)
        body.set_edgecolor(col)
        body.set_alpha(0.28)
    parts["cmedians"].set_color("#FFFFFF")
    parts["cmedians"].set_linewidth(2.0)

    rng = np.random.default_rng(42)
    for pos, vals, col in zip([0, 1], groups, colors):
        jitter = rng.normal(0, 0.06, size=len(vals))
        ax2.scatter(pos + jitter, vals, s=18, alpha=0.72, color=col, edgecolors="none")

    ax2.set_xticks([0, 1])
    ax2.set_xticklabels([f"Young (<30y)\nn={len(young)}", f"Aged (>65y)\nn={len(aged)}"], fontsize=10)
    ax2.set_ylabel("Predicted Transcriptomic Age", fontsize=10)
    ax2.set_title("Tier 2 Baseline Gate: Young vs. Aged Separation", fontsize=11.5, fontweight="bold", pad=12, loc="left")
    ax2.grid(True, axis="y", alpha=0.45, linestyle=":")

    delta_mean = stats_dict["aged_mean_pred"] - stats_dict["young_mean_pred"]
    gate_label = "PASS (p < 0.01)" if stats_dict["welch_p"] < 0.01 else "FAIL"
    gate_color = "#00E5A0" if stats_dict["welch_p"] < 0.01 else "#FF6B6B"
    ax2.text(
        0.5, 0.94,
        f"TIER 2 GATE: {gate_label}\nΔMean = +{delta_mean:.2f} yrs  |  Welch p = {stats_dict['welch_p']:.1e}\nCohen's d = {stats_dict['cohens_d']:.2f}",
        transform=ax2.transAxes, ha="center", va="top",
        fontsize=9, fontweight="bold", color="#E6EDF5",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#0B0F14", edgecolor=gate_color, alpha=0.95),
    )

    fig.suptitle("PROJECT CELLGEMMA-AGE  |  PHASE 1 TIER 2 CLOCK CALIBRATION (ONEK1K PBMC COHORT)", fontsize=12.5, fontweight="bold", color="#FFFFFF", y=0.98)
    fig.subplots_adjust(top=0.86, bottom=0.12, left=0.06, right=0.97)
    fig.savefig(out_path, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved dark-lab figure to {out_path}")


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    md_path = hf_hub_download("google/cellgemma-e4b", "decoders/dong/mean_delta_global.json")
    mean_deltas = json.loads(Path(md_path).read_text(encoding="utf-8"))
    dong_genes = sorted({k.upper() for k in mean_deltas})

    expr_df, meta_df = build_or_load_pseudobulk(dong_genes)
    meta_df = meta_df.dropna(subset=["age_years"]).reset_index(drop=True)
    expr_df = expr_df[meta_df["donor_id"].tolist()]

    clock = CohortAnchoredTranscriptomicClock()
    preds = clock.fit_reference(expr_df)
    meta_df["predicted_age"] = meta_df["donor_id"].map(preds)

    # Verify cohort-anchored single-profile prediction matches batch fit identically
    sample_id = meta_df["donor_id"].iloc[0]
    single_pred = clock.predict_one(expr_df[sample_id].to_numpy(), dong_genes)
    batch_pred = float(meta_df["predicted_age"].iloc[0])
    assert abs(single_pred - batch_pred) < 1e-6, f"Single vs batch mismatch: {single_pred} vs {batch_pred}"

    young = meta_df[meta_df["age_years"] < 30]
    aged = meta_df[meta_df["age_years"] > 65]

    r_val, r_p = stats.pearsonr(meta_df["age_years"], meta_df["predicted_age"])
    rho_val, rho_p = stats.spearmanr(meta_df["age_years"], meta_df["predicted_age"])
    t_stat, welch_p = stats.ttest_ind(aged["predicted_age"], young["predicted_age"], equal_var=False)
    u_stat, mw_p = stats.mannwhitneyu(aged["predicted_age"], young["predicted_age"], alternative="greater")

    pooled_sd = np.sqrt(0.5 * (aged["predicted_age"].var(ddof=1) + young["predicted_age"].var(ddof=1)))
    cohens_d = float((aged["predicted_age"].mean() - young["predicted_age"].mean()) / pooled_sd)

    stats_dict = {
        "n_donors": int(len(meta_df)),
        "n_young_lt30": int(len(young)),
        "n_aged_gt65": int(len(aged)),
        "overlapping_clock_genes": int(len(clock.ref_genes)),
        "pearson_r": float(r_val),
        "pearson_p": float(r_p),
        "spearman_r": float(rho_val),
        "spearman_p": float(rho_p),
        "young_mean_pred": float(young["predicted_age"].mean()),
        "aged_mean_pred": float(aged["predicted_age"].mean()),
        "welch_t": float(t_stat),
        "welch_p": float(welch_p),
        "mannwhitney_p": float(mw_p),
        "cohens_d": cohens_d,
        "tier2_pass": bool(welch_p < 0.01 and aged["predicted_age"].mean() > young["predicted_age"].mean()),
    }

    print("\n=== TIER 2 BASELINE CLOCK VALIDATION (OneK1K PBMCs) ===")
    for k, v in stats_dict.items():
        print(f"  {k}: {v}")

    # Pick 5 diverse aged donors (>70 yrs, balanced sex) for Phase 1 perturbation screening
    aged_candidates = meta_df[meta_df["age_years"] >= 70].sort_values("predicted_age", ascending=False)
    selected = []
    for sex_val in aged_candidates["sex"].unique():
        sub = aged_candidates[aged_candidates["sex"] == sex_val]
        selected.append(sub.head(3))
    selected_df = pd.concat(selected).drop_duplicates("donor_id").head(5)
    selected_df.to_csv(RESULTS_DIR / "selected_aged_donors.csv", index=False)
    print("\nSelected 5 aged donors for Phase 1 screening:")
    print(selected_df.to_string(index=False))

    meta_df.to_csv(RESULTS_DIR / "tier2_donor_predictions.csv", index=False)
    (RESULTS_DIR / "tier2_stats.json").write_text(json.dumps(stats_dict, indent=2))

    make_dark_figure(meta_df, expr_df, stats_dict, RESULTS_DIR / "tier2_clock_validation.png")


if __name__ == "__main__":
    main()
