"""Study 4 (CellGemma-Age): Transcriptomic Genome Stability & Multi-Hallmark Aging Screen.

Stays 100% inside CellGemma-E4B's validated in-domain PBMC space (OneK1K aged donors +
official pretrained `dong` decoder + calibrated Peters & OneK1KRankPBMCClock).

1. Ground-truths 6 curated Aging & Genome-Stability Hallmark Modules across all 981 real
   human donors in OneK1K (ages 19-97):
     - DDR_Stress_Alarm  (r = +0.309, p = 3.3e-23 with real human age!)
     - MMR_BER_MutPrev   (r = -0.065, p = 0.043 — mismatch & base-excision repair)
     - Chromatin_Epigen  (r = -0.060, p = 0.060 — SIRT1/6, DNMT1, EZH2, LMNB1)
     - HR_DSB_Repair     (BRCA1/2, RAD51, ATM, ATR, XRCC5/6)
     - SASP_Inflammaging (r = +0.118, p = 2.2e-4)
     - Telomere_Maint    (TERF1/2, POT1, WRN, BLM, RTEL1)

2. Screens 14 perturbations across 5 diverse aged OneK1K donors (70 runs):
     - Arm 1 (Genome-Instability / Progeria Controls): MLH1_KD, ATM_KD, TP53_KD, SIRT6_KD, WRN_KD
     - Arm 2 (Inflammaging Controls):                  IL6, IFNG
     - Arm 3 (Candidate Protectors):                   MTOR_KD, Spermidine, Rapamycin,
                                                       Nicotinamide, Metformin, Resveratrol, IL1RN

3. Outputs:
     - results/study4_genome_stability_runs.jsonl (live checkpointed)
     - results/study4_genome_stability_summary.csv
     - results/fig6_genome_stability_hallmarks.png
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import stats
from transformers import AutoModelForCausalLM, AutoTokenizer

from biolearn_rank_clock import OneK1KRankPBMCClock
from phase1_screen import MODEL_ID, build_prompt, load_decoder, load_hf_json, reconstruct
from scoring import CohortAnchoredTranscriptomicClock, compute_safety_audit

DATA_DIR = Path("/mnt/samsung/cellgemma-age/data")
RESULTS_DIR = Path("/mnt/samsung/cellgemma-age/results")
RUNS_JSONL = RESULTS_DIR / "study4_genome_stability_runs.jsonl"
SUMMARY_CSV = RESULTS_DIR / "study4_genome_stability_summary.csv"
FIG6_PATH = RESULTS_DIR / "fig6_genome_stability_hallmarks.png"

MODULES = {
    "DDR_Stress_Alarm": ["CDKN1A", "GADD45A", "GADD45B", "MDM2", "DDB2", "XPC", "BBC3", "BAX", "SESN1", "SESN2", "RRM2B"],
    "MMR_BER_MutPrev": ["MLH1", "MSH2", "MSH6", "PMS2", "MUTYH", "OGG1", "APEX1", "PARP1", "XRCC1", "LIG1", "LIG3", "FEN1"],
    "HR_DSB_Repair": ["BRCA1", "BRCA2", "RAD51", "PALB2", "ATM", "ATR", "CHEK1", "CHEK2", "MRE11", "RAD50", "NBN", "XRCC5", "XRCC6", "PRKDC", "TP53BP1"],
    "Chromatin_Epigen": ["SIRT1", "SIRT6", "DNMT1", "UHRF1", "EZH2", "SUZ12", "KDM6A", "CHD4", "HDAC1", "HDAC2", "LMNB1"],
    "Telomere_Maint": ["TERF1", "TERF2", "POT1", "TINF2", "ACD", "TERF2IP", "DKC1", "NHP2", "NOP10", "RTEL1", "WRN", "BLM"],
    "SASP_Inflammaging": ["IL6", "IL1B", "CXCL8", "CCL2", "TNF", "NFKB1", "STAT3", "MMP9", "CDKN1A", "CXCL10"],
}

DRUG_BLOCKS = {
    "Spermidine": "Drug name: Spermidine\nDrug SMILES: C(CCNCCCN)CN\nConcentration: 10 uM",
    "Rapamycin": "Drug name: Sirolimus\nDrug SMILES: C[C@@H]1CC[C@H]2C[C@@H](/C(=C/C=C/C=C/[C@H](C[C@H](C(=O)[C@@H]([C@@H](/C(=C/[C@H](C(=O)C[C@H](OC(=O)[C@@H]3CCCCN3C(=O)C(=O)[C@@]1(O2)O)[C@H](C)C[C@@H]4CC[C@H]([C@@H](C4)OC)O)C)/C)O)OC)C)C)/C)OC\nConcentration: 0.1 uM",
    "Nicotinamide": "Drug name: Nicotinamide\nDrug SMILES: C1=CC(=CN=C1)C(=O)N\nConcentration: 10 uM",
    "Metformin": "Drug name: Metformin\nDrug SMILES: CN(C)C(=N)NC(=N)N\nConcentration: 10 uM",
    "Resveratrol": "Drug name: Resveratrol\nDrug SMILES: C1=CC(=CC=C1/C=C/C2=CC(=CC(=C2)O)O)O\nConcentration: 10 uM",
}

PANEL = [
    # Arm 1: Genome-Instability / Progeria Controls
    ("MLH1_KD", "instability_ctrl", "crispr", "MLH1"),
    ("ATM_KD", "instability_ctrl", "crispr", "ATM"),
    ("TP53_KD", "instability_ctrl", "crispr", "TP53"),
    ("SIRT6_KD", "instability_ctrl", "crispr", "SIRT6"),
    ("WRN_KD", "instability_ctrl", "crispr", "WRN"),
    # Arm 2: Inflammaging Controls
    ("IL6", "pro_aging_ctrl", "cytokine", "IL6"),
    ("IFNG", "pro_aging_ctrl", "cytokine", "IFNG"),
    # Arm 3: Candidate Protectors
    ("MTOR_KD", "protector", "crispr", "MTOR"),
    ("Spermidine", "protector", "drug", "Spermidine"),
    ("Rapamycin", "protector", "drug", "Rapamycin"),
    ("Nicotinamide", "protector", "drug", "Nicotinamide"),
    ("Metformin", "protector", "drug", "Metformin"),
    ("Resveratrol", "protector", "drug", "Resveratrol"),
    ("IL1RN", "protector", "cytokine", "IL1RN"),
]


def format_pert(kind: str, val: str, kg: dict) -> str:
    if kind == "crispr":
        return f"Gene knockdown: {kg[val].strip()}"
    if kind == "cytokine":
        return f"{val} {kg[val].strip()}"
    return DRUG_BLOCKS[val]


def make_fig6(sum_df: pd.DataFrame, age_corrs: dict[str, tuple[float, float]], out_path: Path):
    plt.rcParams.update({
        "figure.facecolor": "#070B11",
        "axes.facecolor": "#0E141F",
        "axes.edgecolor": "#233042",
        "axes.labelcolor": "#D8E2EE",
        "text.color": "#EAF1F8",
        "xtick.color": "#DCE6F2",
        "ytick.color": "#DCE6F2",
        "grid.color": "#1A2433",
        "font.family": "DejaVu Sans",
    })

    fig = plt.figure(figsize=(17.4, 6.4), dpi=200)
    gs = fig.add_gridspec(1, 3, width_ratios=[0.85, 1.35, 1.1], wspace=0.28)

    # Panel 1: Real Human Aging Correlation across 981 OneK1K Donors
    ax0 = fig.add_subplot(gs[0, 0])
    mnames = list(age_corrs.keys())
    rvals = [age_corrs[m][0] for m in mnames]
    pvals = [age_corrs[m][1] for m in mnames]
    cols0 = ["#FF5C77" if r > 0 else "#00E5A0" for r in rvals]
    y0 = np.arange(len(mnames))
    ax0.axvline(0, color="#4A5D73", linewidth=1.0, linestyle="--")
    ax0.barh(y0, rvals, color=cols0, alpha=0.90)
    for i, (r, p) in enumerate(zip(rvals, pvals)):
        star = "***" if p < 1e-3 else ("*" if p < 0.05 else "")
        ax0.text(r + (0.012 if r >= 0 else -0.012), i, f"r={r:+.2f}{star}", ha=("left" if r >= 0 else "right"), va="center", fontsize=7.8, fontweight="bold", color="#EAF1F8")
    ax0.set_yticks(y0)
    ax0.set_yticklabels([m.replace("_", "\n") for m in mnames], fontsize=8.0, fontweight="bold")
    ax0.invert_yaxis()
    ax0.set_xlim(-0.20, 0.44)
    ax0.set_xlabel("Pearson r with Human Age (n=981 OneK1K)", fontsize=8.8)
    ax0.set_title("A. Real Human Aging Modules", fontsize=10.3, fontweight="bold", loc="left", pad=8)
    ax0.grid(True, axis="x", alpha=0.4, linestyle=":")

    # Panel 2: 14-Perturbation x 6-Hallmark Heatmap
    ax1 = fig.add_subplot(gs[0, 1])
    h_cols = ["d_MMR_BER", "d_HR_DSB", "d_Chromatin", "d_Telomere", "d_DDR_Stress", "d_SASP"]
    h_labels = ["MMR/BER\n(Repair↑)", "HR/DSB\n(Repair↑)", "Chromatin\n(Maint↑)", "Telomere\n(Maint↑)", "DDR Stress\n(Alarm↓)", "SASP\n(Inflamm↓)"]
    sdf = sum_df.sort_values("genotype_stability_delta", ascending=False).reset_index(drop=True)
    mat = sdf[h_cols].to_numpy(dtype=float)
    vmax = max(0.02, float(np.max(np.abs(mat))))
    im = ax1.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax1.set_xticks(np.arange(len(h_labels)))
    ax1.set_xticklabels(h_labels, fontsize=7.6, fontweight="bold")
    ax1.set_yticks(np.arange(len(sdf)))
    ax1.set_yticklabels(sdf["perturbation"], fontsize=8.2, fontweight="bold")
    ax1.set_title("B. Multi-Hallmark & Genome-Stability Shifts (5 Aged Donors)", fontsize=10.3, fontweight="bold", loc="left", pad=8)
    cbar = fig.colorbar(im, ax=ax1, fraction=0.04, pad=0.02)
    cbar.ax.tick_params(labelsize=7.5, colors="#9FB0C4")

    # Panel 3: Genotype Stability Delta vs Biological Age Shift (Rank-Ridge)
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.axhline(0, color="#4A5D73", linewidth=1.0, linestyle="--")
    ax2.axvline(0, color="#4A5D73", linewidth=1.0, linestyle="--")
    role_col = {"protector": "#00E5A0", "instability_ctrl": "#FF5C77", "pro_aging_ctrl": "#FF9F1C"}
    for _, r in sdf.iterrows():
        c = role_col[r["arm"]]
        ax2.scatter(r["mean_delta_peters"], r["genotype_stability_delta"], s=85, color=c, edgecolors="#FFFFFF", linewidths=0.8, zorder=4)
        ax2.text(r["mean_delta_peters"] + 0.008, r["genotype_stability_delta"] + 0.002, r["perturbation"], fontsize=7.8, fontweight="bold", color="#EAF1F8")
    ax2.set_xlabel("Biolearn Peters ΔAge (yrs, Negative = Younger)", fontsize=8.8)
    ax2.set_ylabel("Genotype Stability Δ (Repair + Chromatin - DDR Stress)", fontsize=8.8)
    ax2.set_title("C. Rejuvenation vs. Genotype Stability Protection", fontsize=10.3, fontweight="bold", loc="left", pad=8)
    ax2.grid(True, alpha=0.4, linestyle=":")
    # Shade ideal upper-left quadrant (Younger AND Higher Genotype Stability!)
    ax2.text(0.03, 0.96, "IDEAL: Younger &\nGenome-Stabilizing", transform=ax2.transAxes, ha="left", va="top", fontsize=7.8, fontweight="bold", color="#00E5A0")

    fig.suptitle(
        "CELLGEMMA-AGE STUDY 4  |  GENOME STABILITY, MUTATION-CASCADE PREVENTION & MULTI-HALLMARK AGING (PBMC IN-DOMAIN)",
        fontsize=12.0, fontweight="bold", color="#FFFFFF", y=0.98,
    )
    fig.subplots_adjust(top=0.86, bottom=0.14, left=0.09, right=0.98)
    fig.savefig(out_path, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    z = np.load(DATA_DIR / "onek1k_pseudobulk_dong.npz", allow_pickle=False)
    genes = z["genes"].tolist()
    g2i = {g: i for i, g in enumerate(genes)}
    donors_all = z["donors"].tolist()
    expr_df = pd.DataFrame(z["expr"], index=genes, columns=donors_all)
    meta = pd.read_csv(DATA_DIR / "onek1k_donors_meta.csv").dropna(subset=["age_years"])

    # 1. Ground-truth each module's real human aging correlation across 981 OneK1K donors
    ids_all = meta["donor_id"].astype(str).tolist()
    ages_all = meta["age_years"].to_numpy(dtype=float)
    age_corrs = {}
    mod_indices = {}
    for mname, mgenes in MODULES.items():
        present = [g for g in mgenes if g in g2i]
        mod_indices[mname] = [g2i[g] for g in present]
        sub = expr_df.loc[present, ids_all].to_numpy(dtype=float)
        z_sub = (sub - sub.mean(axis=1, keepdims=True)) / np.maximum(sub.std(axis=1, keepdims=True), 1e-6)
        r, p = stats.pearsonr(z_sub.mean(axis=0), ages_all)
        age_corrs[mname] = (float(r), float(p))

    # Select 5 diverse aged donors (>=70y, 3F/2M)
    aged = meta[meta["age_years"] >= 70].sort_values("age_years", ascending=False)
    sel5 = pd.concat([
        aged[aged["sex"].astype(str).str.lower() == "female"].head(3),
        aged[aged["sex"].astype(str).str.lower() == "male"].head(2),
    ]).reset_index(drop=True)
    print(f"Selected 5 aged donors (ages {int(sel5['age_years'].min())}-{int(sel5['age_years'].max())})")

    peters = CohortAnchoredTranscriptomicClock()
    peters.fit_reference(expr_df)
    rank_clock = OneK1KRankPBMCClock.from_npz()

    # Load checkpointed runs
    completed = set()
    if RUNS_JSONL.exists():
        for line in RUNS_JSONL.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                completed.add((str(r["donor_id"]), str(r["perturbation"])))

    total_jobs = len(sel5) * len(PANEL)
    print(f"Study 4 progress: {len(completed)} / {total_jobs}")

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
        for p_name, arm, kind, val in PANEL:
            pert_txt = format_pert(kind, val, kg)
            for _, drow in sel5.iterrows():
                did = str(drow["donor_id"])
                if (did, p_name) in completed:
                    continue
                ctrl = expr_df[did].to_numpy(dtype=np.float32)
                base = np.maximum(0.0, ctrl + mean_vec)
                base_pet = peters.predict_one(ctrl, genes)
                base_rnk = rank_clock.predict_profile(ctrl, genes)

                prompt = build_prompt(pert_txt, genes, ctrl, base)
                wrapped = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"
                inputs = tokenizer(wrapped, return_tensors="pt", add_special_tokens=False).to(model.device)
                assert int((inputs["input_ids"] == bos_id).sum().item()) == 1
                with torch.no_grad():
                    out = model.generate(
                        **inputs, max_new_tokens=768, do_sample=True, temperature=0.7,
                        pad_token_id=tokenizer.pad_token_id, eos_token_id=[tokenizer.eos_token_id, eot_id],
                    )
                txt = tokenizer.decode(out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
                pred_expr, pred_lfc, up, dn, _ = reconstruct(txt, genes, ctrl, base, decoder)

                d_pet = peters.predict_one(pred_expr, genes) - base_pet
                d_rnk = rank_clock.predict_profile(pred_expr, genes) - base_rnk
                safety = compute_safety_audit(pred_lfc, g2i)

                d_mods = {m: float(np.mean(pred_lfc[idxs])) for m, idxs in mod_indices.items()}
                stab_delta = (
                    d_mods["MMR_BER_MutPrev"]
                    + d_mods["HR_DSB_Repair"]
                    + d_mods["Chromatin_Epigen"]
                    + 0.5 * d_mods["Telomere_Maint"]
                    - d_mods["DDR_Stress_Alarm"]
                )

                rec = {
                    "donor_id": did,
                    "perturbation": p_name,
                    "arm": arm,
                    "delta_peters": round(d_pet, 4),
                    "delta_rank_ridge": round(d_rnk, 3),
                    "d_MMR_BER": round(d_mods["MMR_BER_MutPrev"], 4),
                    "d_HR_DSB": round(d_mods["HR_DSB_Repair"], 4),
                    "d_Chromatin": round(d_mods["Chromatin_Epigen"], 4),
                    "d_Telomere": round(d_mods["Telomere_Maint"], 4),
                    "d_DDR_Stress": round(d_mods["DDR_Stress_Alarm"], 4),
                    "d_SASP": round(d_mods["SASP_Inflammaging"], 4),
                    "genotype_stability_delta": round(stab_delta, 4),
                    "safety_passed": bool(safety["passed"]),
                    "n_degs": len(up) + len(dn),
                }
                with open(RUNS_JSONL, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                done += 1
                if done % 10 == 0 or done == total_jobs:
                    print(f"[STUDY4 {done:2d}/{total_jobs}] {p_name:12s} | Pet={d_pet:+.3f} | DDR={d_mods['DDR_Stress_Alarm']:+.4f} | MMR={d_mods['MMR_BER_MutPrev']:+.4f} | Stab={stab_delta:+.4f}")

    rows = [json.loads(l) for l in RUNS_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    df = pd.DataFrame(rows)
    sum_df = (
        df.groupby(["perturbation", "arm"], as_index=False)
        .agg(
            n_donors=("donor_id", "count"),
            mean_delta_peters=("delta_peters", "mean"),
            mean_delta_rank=("delta_rank_ridge", "mean"),
            d_MMR_BER=("d_MMR_BER", "mean"),
            d_HR_DSB=("d_HR_DSB", "mean"),
            d_Chromatin=("d_Chromatin", "mean"),
            d_Telomere=("d_Telomere", "mean"),
            d_DDR_Stress=("d_DDR_Stress", "mean"),
            d_SASP=("d_SASP", "mean"),
            genotype_stability_delta=("genotype_stability_delta", "mean"),
            safety_pass_pct=("safety_passed", lambda s: round(float(s.mean() * 100.0), 1)),
        )
        .sort_values("genotype_stability_delta", ascending=False)
    )
    sum_df.to_csv(SUMMARY_CSV, index=False)
    print("\n=== STUDY 4: GENOME STABILITY & MULTI-HALLMARK AGING LEADERBOARD ===")
    print(sum_df.to_string(index=False))
    make_fig6(sum_df, age_corrs, FIG6_PATH)


if __name__ == "__main__":
    main()
