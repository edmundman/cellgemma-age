"""Overnight Statistical Power & 4-Clock OOD Audit for CellGemma-Age (250 Runs).

10 diverse aged OneK1K donors (5M / 5F, ages >= 70y, strictly held out from Ridge training)
x 5 flagship perturbations (MTOR_KD, Spermidine, IL1RN, IL6, TXNIP_KD)
x 5 stochastic replicates (N=5, temperature=0.7) = 250 runs.

Scores EVERY run simultaneously on 4 clocks:
  1. Biolearn Peters (2015) Blood Clock
  2. Pasta (Adv. Science) Rank Age-Shift Clock
  3. OneK1K Linear StandardScaler + Ridge (unclipped baseline)
  4. OneK1K Per-Sample Rank + Ridge (our perturbation-robust fix)

Checkpointed live to results/overnight_250_runs.jsonl.
Outputs:
  - results/overnight_250_summary.csv
  - results/fig5_overnight_250_audit.png
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer

from phase1_screen import MODEL_ID, build_prompt, load_decoder, load_hf_json, reconstruct
from scoring import (
    CohortAnchoredTranscriptomicClock,
    compute_identity_preservation,
    compute_safety_audit,
    compute_sasp_metrics,
)
from study2_triclock_screen import SPERMIDINE_BLOCK, format_spec
from triclock import PastaAgeShiftClock

DATA_DIR = Path("/mnt/samsung/cellgemma-age/data")
RESULTS_DIR = Path("/mnt/samsung/cellgemma-age/results")
RUNS_JSONL = RESULTS_DIR / "overnight_250_runs.jsonl"
SUMMARY_CSV = RESULTS_DIR / "overnight_250_summary.csv"
FIG5_PATH = RESULTS_DIR / "fig5_overnight_250_audit.png"

FLAGSHIP_PERTS = [
    ("MTOR_KD", "rejuvenator_crispr", ("crispr", "MTOR")),
    ("Spermidine", "rejuvenator_drug", ("drug", SPERMIDINE_BLOCK)),
    ("IL1RN", "rejuvenator_cytokine", ("cytokine", "IL1RN")),
    ("IL6", "pro_aging_control", ("cytokine", "IL6")),
    ("TXNIP_KD", "pro_aging_crispr", ("crispr", "TXNIP")),
]
N_REPS = 5


def rank_norm_row(vec: np.ndarray) -> np.ndarray:
    return stats.rankdata(vec, method="average") / len(vec)


def select_10_aged_donors(meta_df: pd.DataFrame) -> pd.DataFrame:
    aged = meta_df[meta_df["age_years"] >= 70].sort_values("age_years", ascending=False)
    males = aged[aged["sex"].astype(str).str.lower() == "male"].head(5)
    females = aged[aged["sex"].astype(str).str.lower() == "female"].head(5)
    return pd.concat([males, females]).reset_index(drop=True)


def make_fig5(df: pd.DataFrame, summary: pd.DataFrame, out_path: Path):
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

    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.8), dpi=200)
    order = ["MTOR_KD", "Spermidine", "IL1RN", "IL6", "TXNIP_KD"]
    colors = ["#00E5A0", "#B583FF", "#4CC9F0", "#FF5C77", "#FF9F1C"]
    x = np.arange(len(order))

    # Panel 1: OOD Explosion Audit (Linear Ridge vs Rank Ridge distributions across all 250 runs)
    ax1 = axes[0]
    lin_abs = [df[df["perturbation"] == p]["delta_linear_ridge"].abs().to_numpy() for p in order]
    rnk_abs = [df[df["perturbation"] == p]["delta_rank_ridge"].abs().to_numpy() for p in order]
    w = 0.35
    ax1.bar(x - w / 2, [float(np.mean(v)) for v in lin_abs], width=w, color="#FF5C77", alpha=0.88, label="Linear Ridge (Mean |ΔAge|)")
    ax1.bar(x + w / 2, [float(np.mean(v)) for v in rnk_abs], width=w, color="#00E5A0", alpha=0.92, label="Rank Ridge (Mean |ΔAge|)")
    ax1.axhline(10.0, color="#F7B801", linewidth=1.2, linestyle="--", label="10-yr OOD Explosion Threshold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(order, fontsize=8.5, fontweight="bold")
    ax1.set_ylabel("Mean Absolute Shift |ΔAge| (years)", fontsize=9.5)
    ax1.set_title("250-Run OOD Explosion Audit (Linear vs Rank)", fontsize=10.6, fontweight="bold", loc="left", pad=9)
    ax1.grid(True, axis="y", alpha=0.4, linestyle=":")
    ax1.legend(frameon=True, facecolor="#070B11", edgecolor="#233042", fontsize=7.6, loc="upper left")

    # Panel 2: Donor-level Means + 95% CI on Biolearn Peters Clock
    ax2 = axes[1]
    ax2.axhline(0, color="#4A5D73", linewidth=1.1, linestyle="--")
    donor_means_pet = df.groupby(["perturbation", "donor_id"])["delta_peters"].mean().reset_index()
    means_p, ci_p = [], []
    for i, p in enumerate(order):
        vals = donor_means_pet[donor_means_pet["perturbation"] == p]["delta_peters"].to_numpy()
        m = float(np.mean(vals))
        se = float(np.std(vals, ddof=1) / np.sqrt(len(vals)))
        means_p.append(m)
        ci_p.append(1.96 * se)
        ax2.scatter(np.full(len(vals), i) + np.random.default_rng(i).normal(0, 0.06, len(vals)), vals, s=24, color=colors[i], alpha=0.65, zorder=3)
    ax2.errorbar(x, means_p, yerr=ci_p, fmt="o", color="#FFFFFF", ecolor="#FFFFFF", elinewidth=2.0, capsize=5, markersize=6, zorder=5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(order, fontsize=8.5, fontweight="bold")
    ax2.set_ylabel("Peters Blood Clock ΔAge (yrs, 10-donor 95% CI)", fontsize=9.5)
    ax2.set_title("Biolearn Peters Clock (10 Donors × N=5 Reps)", fontsize=10.6, fontweight="bold", loc="left", pad=9)
    ax2.grid(True, axis="y", alpha=0.4, linestyle=":")

    # Panel 3: Donor-level Means + 95% CI on Pasta Age-Shift Clock
    ax3 = axes[2]
    ax3.axhline(0, color="#4A5D73", linewidth=1.1, linestyle="--")
    donor_means_pas = df.groupby(["perturbation", "donor_id"])["delta_pasta"].mean().reset_index()
    means_pa, ci_pa = [], []
    for i, p in enumerate(order):
        vals = donor_means_pas[donor_means_pas["perturbation"] == p]["delta_pasta"].to_numpy()
        m = float(np.mean(vals))
        se = float(np.std(vals, ddof=1) / np.sqrt(len(vals)))
        means_pa.append(m)
        ci_pa.append(1.96 * se)
        ax3.scatter(np.full(len(vals), i) + np.random.default_rng(i + 10).normal(0, 0.06, len(vals)), vals, s=24, color=colors[i], alpha=0.65, zorder=3)
    ax3.errorbar(x, means_pa, yerr=ci_pa, fmt="o", color="#FFFFFF", ecolor="#FFFFFF", elinewidth=2.0, capsize=5, markersize=6, zorder=5)
    ax3.set_xticks(x)
    ax3.set_xticklabels(order, fontsize=8.5, fontweight="bold")
    ax3.set_ylabel("Pasta Age-Shift ΔPasta (10-donor 95% CI)", fontsize=9.5)
    ax3.set_title("Pasta Clock (10 Donors × N=5 Reps)", fontsize=10.6, fontweight="bold", loc="left", pad=9)
    ax3.grid(True, axis="y", alpha=0.4, linestyle=":")

    lin_exp_rate = float((df["delta_linear_ridge"].abs() > 10.0).mean() * 100.0)
    rnk_exp_rate = float((df["delta_rank_ridge"].abs() > 10.0).mean() * 100.0)
    fig.suptitle(
        f"FIGURE 5  |  250-RUN OVERNIGHT POWER & OOD AUDIT  |  Linear Ridge >10y Explosions: {lin_exp_rate:.1f}% vs. Rank Ridge: {rnk_exp_rate:.1f}%",
        fontsize=12.4, fontweight="bold", color="#FFFFFF", y=0.98,
    )
    fig.subplots_adjust(top=0.86, bottom=0.13, left=0.055, right=0.985, wspace=0.25)
    fig.savefig(out_path, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    z = np.load(DATA_DIR / "onek1k_pseudobulk_dong.npz", allow_pickle=False)
    genes = z["genes"].tolist()
    donors_all = z["donors"].tolist()
    expr_df = pd.DataFrame(z["expr"], index=genes, columns=donors_all)
    meta_df = pd.read_csv(DATA_DIR / "onek1k_donors_meta.csv").dropna(subset=["age_years"])
    gene_to_idx = {g: i for i, g in enumerate(genes)}

    sel10 = select_10_aged_donors(meta_df)
    test_ids = set(sel10["donor_id"].astype(str))
    print(f"Selected 10 diverse aged donors (5M/5F, ages {int(sel10['age_years'].min())}-{int(sel10['age_years'].max())})")

    # Fit Linear Ridge & Rank Ridge strictly on the 971 non-test OneK1K donors (zero leakage!)
    tr_meta = meta_df[~meta_df["donor_id"].astype(str).isin(test_ids)]
    tr_ids = tr_meta["donor_id"].astype(str).tolist()
    X_tr = expr_df[tr_ids].to_numpy(dtype=np.float64).T
    y_tr = tr_meta["age_years"].to_numpy(dtype=np.float64)

    lin_pipe = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(2, 5, 13))).fit(X_tr, y_tr)
    X_tr_rank = np.apply_along_axis(rank_norm_row, 1, X_tr)
    rank_pipe = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(2, 5, 13))).fit(X_tr_rank, y_tr)

    peters = CohortAnchoredTranscriptomicClock()
    peters.fit_reference(expr_df)
    pasta = PastaAgeShiftClock()

    # Load checkpointed runs
    completed = set()
    if RUNS_JSONL.exists():
        for line in RUNS_JSONL.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                completed.add((str(r["donor_id"]), str(r["perturbation"]), int(r["rep"])))

    total_jobs = len(sel10) * len(FLAGSHIP_PERTS) * N_REPS
    print(f"Already completed: {len(completed)} / {total_jobs}")

    if len(completed) < total_jobs:
        decoder, mean_deltas = load_decoder("dong")
        mean_vec = np.array([mean_deltas[g] for g in genes], dtype=np.float32)
        kg = load_hf_json("kg_sentences.json")

        t0 = time.time()
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, device_map="auto", dtype=torch.bfloat16).eval()
        print(f"Loaded {MODEL_ID} in {time.time() - t0:.1f}s")
        eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
        bos_id = tokenizer.bos_token_id

        done = len(completed)
        for p_name, role, spec in FLAGSHIP_PERTS:
            pert_text = format_spec(spec, kg)
            for _, drow in sel10.iterrows():
                donor_id = str(drow["donor_id"])
                ctrl_expr = expr_df[donor_id].to_numpy(dtype=np.float32)
                baseline = np.maximum(0.0, ctrl_expr + mean_vec)

                base_pet = peters.predict_one(ctrl_expr, genes)
                base_pas = pasta.predict_one(ctrl_expr, genes)
                base_lin = float(lin_pipe.predict(ctrl_expr.astype(np.float64).reshape(1, -1))[0])
                base_rnk = float(rank_pipe.predict(rank_norm_row(ctrl_expr.astype(np.float64)).reshape(1, -1))[0])

                prompt = build_prompt(pert_text, genes, ctrl_expr, baseline)
                wrapped = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"
                inputs = tokenizer(wrapped, return_tensors="pt", add_special_tokens=False).to(model.device)
                assert int((inputs["input_ids"] == bos_id).sum().item()) == 1

                for rep in range(N_REPS):
                    if (donor_id, p_name, rep) in completed:
                        continue
                    t_g = time.time()
                    with torch.no_grad():
                        out = model.generate(
                            **inputs, max_new_tokens=1024, do_sample=True, temperature=0.7,
                            pad_token_id=tokenizer.pad_token_id, eos_token_id=[tokenizer.eos_token_id, eot_id],
                        )
                    text = tokenizer.decode(out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
                    pred_expr, pred_lfc, up, down, dropped = reconstruct(text, genes, ctrl_expr, baseline, decoder)

                    d_pet = peters.predict_one(pred_expr, genes) - base_pet
                    d_pas = pasta.predict_one(pred_expr, genes) - base_pas
                    d_lin = float(lin_pipe.predict(pred_expr.astype(np.float64).reshape(1, -1))[0]) - base_lin
                    d_rnk = float(rank_pipe.predict(rank_norm_row(pred_expr.astype(np.float64)).reshape(1, -1))[0]) - base_rnk

                    sasp = compute_sasp_metrics(pred_lfc, gene_to_idx)
                    safety = compute_safety_audit(pred_lfc, gene_to_idx)
                    id_cos = compute_identity_preservation(ctrl_expr, pred_expr, gene_to_idx)

                    rec = {
                        "donor_id": donor_id,
                        "donor_age": float(drow["age_years"]),
                        "donor_sex": str(drow["sex"]),
                        "perturbation": p_name,
                        "role": role,
                        "rep": rep,
                        "delta_peters": round(d_pet, 4),
                        "delta_pasta": round(d_pas, 4),
                        "delta_linear_ridge": round(d_lin, 4),
                        "delta_rank_ridge": round(d_rnk, 4),
                        "mean_sasp_lfc": round(sasp["mean_sasp_lfc"], 4),
                        "safety_passed": bool(safety["passed"]),
                        "identity_cosine": round(id_cos, 5),
                        "gen_seconds": round(time.time() - t_g, 1),
                    }
                    with open(RUNS_JSONL, "a", encoding="utf-8") as f:
                        f.write(json.dumps(rec) + "\n")
                    done += 1
                    if done % 10 == 0 or done == total_jobs:
                        print(f"[AGE {done:3d}/{total_jobs}] {p_name:10s} | {donor_id} r{rep} | Pet={d_pet:+.2f} Pas={d_pas:+.1f} Lin={d_lin:+.1f} Rnk={d_rnk:+.2f}")

        del model
        torch.cuda.empty_cache()

    rows = [json.loads(l) for l in RUNS_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    df = pd.DataFrame(rows)

    # Aggregate donor-level paired stats vs IL6 control
    dmeans = df.groupby(["perturbation", "donor_id"], as_index=False)[["delta_peters", "delta_pasta", "delta_linear_ridge", "delta_rank_ridge", "mean_sasp_lfc"]].mean()
    il6_pet = dmeans[dmeans["perturbation"] == "IL6"].set_index("donor_id")["delta_peters"]
    il6_pas = dmeans[dmeans["perturbation"] == "IL6"].set_index("donor_id")["delta_pasta"]

    sum_rows = []
    for p_name, role, _ in FLAGSHIP_PERTS:
        sub = df[df["perturbation"] == p_name]
        dsub = dmeans[dmeans["perturbation"] == p_name].set_index("donor_id")
        common = dsub.index.intersection(il6_pet.index)
        p_pet = float(stats.ttest_rel(dsub.loc[common, "delta_peters"], il6_pet.loc[common]).pvalue) if p_name != "IL6" else 1.0
        p_pas = float(stats.ttest_rel(dsub.loc[common, "delta_pasta"], il6_pas.loc[common]).pvalue) if p_name != "IL6" else 1.0
        sum_rows.append({
            "perturbation": p_name,
            "role": role,
            "n_runs": len(sub),
            "mean_peters": round(float(sub["delta_peters"].mean()), 4),
            "p_vs_IL6_peters": round(p_pet, 5),
            "mean_pasta": round(float(sub["delta_pasta"].mean()), 3),
            "p_vs_IL6_pasta": round(p_pas, 5),
            "mean_rank_ridge": round(float(sub["delta_rank_ridge"].mean()), 3),
            "linear_gt10y_explosion_pct": round(float((sub["delta_linear_ridge"].abs() > 10.0).mean() * 100.0), 1),
            "rank_gt10y_explosion_pct": round(float((sub["delta_rank_ridge"].abs() > 10.0).mean() * 100.0), 1),
            "max_abs_linear_ridge": round(float(sub["delta_linear_ridge"].abs().max()), 1),
            "max_abs_rank_ridge": round(float(sub["delta_rank_ridge"].abs().max()), 2),
            "mean_sasp_lfc": round(float(sub["mean_sasp_lfc"].mean()), 4),
            "safety_pass_pct": round(float(sub["safety_passed"].mean() * 100.0), 1),
        })
    sum_df = pd.DataFrame(sum_rows)
    sum_df.to_csv(SUMMARY_CSV, index=False)
    print("\n=== OVERNIGHT 250-RUN CELLGEMMA-AGE SUMMARY ===")
    print(sum_df.to_string(index=False))
    make_fig5(df, sum_df, FIG5_PATH)


if __name__ == "__main__":
    main()
