"""Study 5 (Overnight, CellGemma-Age): Dividing Cell-Line Genome-Stability & Small-Molecule Screen (200 Runs).

Tests 20 perturbations specifically selected for Genotype Stability, DNA Repair, Oxidative
Mutagenesis Prevention, and Replication-Fork Maintenance across TWO official pretrained
dividing human cell-line domains from google/cellgemma-e4b:
  1. Tahoe A549 (controls_sample.json['tahoe'] + official decoders/tahoe/)
  2. K562       (controls_sample.json['k562']  + official decoders/k562/)

20 perturbations x 2 dividing cell lines x N=5 stochastic replicates = 200 runs (~3.5-4 hrs).
Checkpointed live to results/study5_dividing_cellline_runs.jsonl.

Outputs:
  - results/study5_dividing_summary.csv
  - results/fig7_study5_dividing_genome_stability.png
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
import safetensors.torch
import torch
from huggingface_hub import hf_hub_download
from scipy import stats
from transformers import AutoModelForCausalLM, AutoTokenizer

from phase1_screen import ExpressionDecoder, MODEL_ID, build_prompt, load_hf_json, reconstruct

RESULTS_DIR = Path("/mnt/samsung/cellgemma-age/results")
RUNS_JSONL = RESULTS_DIR / "study5_dividing_cellline_runs.jsonl"
SUMMARY_CSV = RESULTS_DIR / "study5_dividing_summary.csv"
FIG7_PATH = RESULTS_DIR / "fig7_study5_dividing_genome_stability.png"

N_REPS = 5

MODULES = {
    "HR_DSB_Repair": ["BRCA1", "BRCA2", "RAD51", "PALB2", "ATM", "ATR", "CHEK1", "CHEK2", "MRE11", "RAD50", "NBN", "XRCC5", "XRCC6", "PRKDC", "TP53BP1"],
    "MMR_BER_MutPrev": ["MLH1", "MSH2", "MSH6", "PMS2", "MUTYH", "OGG1", "APEX1", "PARP1", "XRCC1", "LIG1", "LIG3", "FEN1"],
    "RepFork_Maint": ["PCNA", "RFC1", "POLE", "POLD1", "MCM2", "MCM6", "TIMELESS", "TIPIN", "CLSPN", "TOPBP1"],
    "DDR_Stress_Alarm": ["CDKN1A", "GADD45A", "GADD45B", "MDM2", "DDB2", "XPC", "BBC3", "BAX", "SESN1", "SESN2", "RRM2B"],
    "Chromatin_Epigen": ["SIRT1", "SIRT6", "DNMT1", "UHRF1", "EZH2", "SUZ12", "KDM6A", "CHD4", "HDAC1", "HDAC2", "LMNB1"],
    "Oxidative_NRF2": ["NQO1", "HMOX1", "GCLM", "GCLC", "TXNRD1", "SOD2", "GPX1", "PRDX1", "NFE2L2"],
}

# 20-Perturbation Genome-Stability & Replication-Stress Panel
PANEL = [
    # Arm 1: Positive Genotoxic / Replication-Stress Controls (MUST trigger DDR_Stress & lower stability)
    ("Etoposide", "genotoxic_ctrl", "drug", "CC1OCC2C(O1)C(C(C(O2)OC3C4COC(=O)C4C(C5=CC6=C(C=C35)OCO6)C7=CC(=C(C(=C7)OC)O)OC)O)O", 1.0),
    ("Camptothecin", "genotoxic_ctrl", "drug", "CCC1(C2=C(COC1=O)C(=O)N3CC4=CC5=CC=CC=C5N=C4C3=C2)O", 0.5),
    ("Hydroxyurea", "genotoxic_ctrl", "drug", "C(=O)(N)NO", 50.0),
    ("Olaparib", "genotoxic_ctrl", "drug", "C1CC1C(=O)N2CCN(CC2)C(=O)C3=C(C=CC(=C3)CC4=NNC(=O)C5=CC=CC=C54)F", 5.0),
    # Arm 2: Genetic Genome-Instability Controls (CRISPR KDs in dividing cells)
    ("TP53_KD", "crispr_instab", "crispr", "TP53", 0.0),
    ("ATM_KD", "crispr_instab", "crispr", "ATM", 0.0),
    ("BRCA1_KD", "crispr_instab", "crispr", "BRCA1", 0.0),
    ("MLH1_KD", "crispr_instab", "crispr", "MLH1", 0.0),
    # Arm 3: Curated External Small-Molecule Genome-Stability Protectors
    ("Nicotinamide", "protector_nad", "drug", "C1=CC(=CN=C1)C(=O)N", 10.0),
    ("Nicotinamide_Riboside", "protector_nad", "drug", "C1=CC(=C[N+](=C1)C2C(C(C(O2)CO)O)O)C(=O)N", 10.0),
    ("N_Acetylcysteine", "protector_ros", "drug", "CC(=O)NC(CS)C(=O)O", 50.0),
    ("Sulforaphane", "protector_nrf2", "drug", "CS(=O)CCCCN=C=S", 5.0),
    ("Resveratrol", "protector_sirt", "drug", "C1=CC(=CC=C1/C=C/C2=CC(=CC(=C2)O)O)O", 10.0),
    ("Rapamycin", "protector_mtor", "drug", "C[C@@H]1CC[C@H]2C[C@@H](/C(=C/C=C/C=C/[C@H](C[C@H](C(=O)[C@@H]([C@@H](/C(=C/[C@H](C(=O)C[C@H](OC(=O)[C@@H]3CCCCN3C(=O)C(=O)[C@@]1(O2)O)[C@H](C)C[C@@H]4CC[C@H]([C@@H](C4)OC)O)C)/C)O)OC)C)C)/C)OC", 0.1),
    ("Spermidine", "protector_auto", "drug", "C(CCNCCCN)CN", 10.0),
    ("Metformin", "protector_metab", "drug", "CN(C)C(=N)NC(=N)N", 10.0),
    ("Curcumin", "protector_ros", "drug", "COC1=C(C=CC(=C1)/C=C/C(=O)CC(=O)/C=C/C2=CC(=C(C=C2)O)OC)O", 5.0),
    ("Quercetin", "protector_ros", "drug", "C1=CC(=C(C=C1C2=C(C(=O)C3=C(C=C(C=C3O2)O)O)O)O)O", 10.0),
    ("Sodium_Butyrate", "protector_epigen", "drug", "CCCC(=O)O", 100.0),
    ("Taurine", "protector_cyto", "drug", "C(CS(=O)(=O)O)N", 30.0),
]


def load_domain(domain: str) -> tuple[ExpressionDecoder, list[str], np.ndarray, np.ndarray]:
    """Load official pretrained decoder + pseudobulked control cell line from controls_sample.json."""
    p_cfg = hf_hub_download(MODEL_ID, f"decoders/{domain}/config.json")
    p_md = hf_hub_download(MODEL_ID, f"decoders/{domain}/mean_delta_global.json")
    p_wt = hf_hub_download(MODEL_ID, f"decoders/{domain}/model.safetensors")

    cfg = json.loads(Path(p_cfg).read_text())
    md = {k.upper(): float(v) for k, v in json.loads(Path(p_md).read_text()).items()}
    genes = sorted(md.keys())
    mean_vec = np.array([md[g] for g in genes], dtype=np.float32)

    dec = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
    safetensors.torch.load_model(dec, p_wt, strict=False)
    dec.eval()

    p_ctrl = hf_hub_download(MODEL_ID, "controls_sample.json")
    raw = json.loads(Path(p_ctrl).read_text())[domain]
    c_genes = [str(g).upper() for g in raw["genes"]]
    mat = np.asarray([c["expression"] for c in raw["cells"]], dtype=np.float64)
    pb_log = np.log1p(np.expm1(mat).mean(axis=0))
    g_map = {g: float(v) for g, v in zip(c_genes, pb_log)}
    ctrl_vec = np.array([g_map.get(g, 0.0) for g in genes], dtype=np.float32)
    return dec, genes, mean_vec, ctrl_vec


def format_panel_pert(name: str, kind: str, val: str, dose: float, kg: dict) -> str:
    if kind == "crispr":
        return f"Gene knockdown: {kg[val].strip()}"
    return f"Drug name: {name.replace('_', ' ')}\nDrug SMILES: {val}\nConcentration: {dose:g} uM"


def make_fig7(df: pd.DataFrame, sum_df: pd.DataFrame, out_path: Path):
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

    fig = plt.figure(figsize=(17.6, 6.8), dpi=200)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.15, 1.0], wspace=0.28)

    # Panel 1: 20-Perturbation x 6-Axis Heatmap (Averaged across A549 & K562, N=10 runs each)
    ax1 = fig.add_subplot(gs[0, 0])
    agg = (
        df.groupby(["perturbation", "arm"], as_index=False)[
            ["d_HR_DSB", "d_MMR_BER", "d_RepFork", "d_Chromatin", "d_NRF2", "d_DDR_Stress", "stability_score"]
        ]
        .mean()
        .sort_values("stability_score", ascending=False)
        .reset_index(drop=True)
    )
    h_cols = ["d_HR_DSB", "d_MMR_BER", "d_RepFork", "d_Chromatin", "d_NRF2", "d_DDR_Stress"]
    h_lbls = ["HR/DSB", "MMR/BER", "RepFork", "Chromat", "NRF2", "DDR_Alarm"]
    mat = agg[h_cols].to_numpy(dtype=float)
    vmax = max(0.015, float(np.percentile(np.abs(mat), 98)))
    im = ax1.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax1.set_xticks(np.arange(len(h_lbls)))
    ax1.set_xticklabels(h_lbls, fontsize=7.6, fontweight="bold")
    ax1.set_yticks(np.arange(len(agg)))
    ax1.set_yticklabels(agg["perturbation"], fontsize=7.8, fontweight="bold")
    ax1.set_title("A. 20-Perturbation Genome-Stability Heatmap (A549+K562)", fontsize=10.2, fontweight="bold", loc="left", pad=8)
    cbar = fig.colorbar(im, ax=ax1, fraction=0.04, pad=0.02)
    cbar.ax.tick_params(labelsize=7.5, colors="#9FB0C4")

    # Panel 2: Cross-Cell-Line Concordance (A549 vs K562 Stability Score)
    ax2 = fig.add_subplot(gs[0, 1])
    piv = sum_df.pivot(index="perturbation", columns="domain", values="mean_stability").dropna()
    arms = agg.set_index("perturbation")["arm"].to_dict()
    ax2.axhline(0, color="#4A5D73", linewidth=1.0, linestyle="--")
    ax2.axvline(0, color="#4A5D73", linewidth=1.0, linestyle="--")
    for p, row in piv.iterrows():
        a = arms.get(p, "protector")
        c = "#FF5C77" if "genotoxic" in a else ("#FF9F1C" if "crispr" in a else "#00E5A0")
        ax2.scatter(row["tahoe"], row["k562"], s=75, color=c, edgecolors="#FFFFFF", linewidths=0.7, zorder=4)
        ax2.text(row["tahoe"] + 0.001, row["k562"] + 0.001, str(p), fontsize=7.2, fontweight="bold", color="#EAF1F8")
    r_cc, p_cc = stats.pearsonr(piv["tahoe"], piv["k562"])
    ax2.set_xlabel("Tahoe A549 Genotype Stability Score (N=5)", fontsize=8.8)
    ax2.set_ylabel("K562 Genotype Stability Score (N=5)", fontsize=8.8)
    ax2.set_title(f"B. Cross-Line Concordance (r = {r_cc:+.2f}, p = {p_cc:.3g})", fontsize=10.2, fontweight="bold", loc="left", pad=8)
    ax2.grid(True, alpha=0.4, linestyle=":")

    # Panel 3: DDR Stress Alarm (Genotoxic Controls vs Top Protectors, Mean +/- 95% CI)
    ax3 = fig.add_subplot(gs[0, 2])
    top_show = pd.concat([agg.head(5), agg.tail(5)]).drop_duplicates("perturbation")
    y3 = np.arange(len(top_show))
    means, cis, cols3 = [], [], []
    for _, r in top_show.iterrows():
        vals = df[df["perturbation"] == r["perturbation"]]["d_DDR_Stress"].to_numpy()
        means.append(float(np.mean(vals)))
        cis.append(1.96 * float(np.std(vals, ddof=1) / np.sqrt(len(vals))))
        cols3.append("#FF5C77" if ("genotoxic" in r["arm"] or "crispr" in r["arm"]) else "#00E5A0")
    ax3.axvline(0, color="#4A5D73", linewidth=1.0, linestyle="--")
    ax3.barh(y3, means, xerr=cis, color=cols3, alpha=0.88, capsize=3, ecolor="#DCE6F2")
    ax3.set_yticks(y3)
    ax3.set_yticklabels(top_show["perturbation"], fontsize=8.0, fontweight="bold")
    ax3.invert_yaxis()
    ax3.set_xlabel("DDR Stress Alarm LFC (Mean ± 95% CI, N=10)", fontsize=8.8)
    ax3.set_title("C. DNA-Damage Stress: Protectors vs Genotoxins", fontsize=10.2, fontweight="bold", loc="left", pad=8)
    ax3.grid(True, axis="x", alpha=0.4, linestyle=":")

    fig.suptitle(
        "CELLGEMMA-AGE STUDY 5  |  OVERNIGHT DIVIDING CELL-LINE GENOME-STABILITY SCREEN (A549 + K562, 200 RUNS)",
        fontsize=12.2, fontweight="bold", color="#FFFFFF", y=0.98,
    )
    fig.subplots_adjust(top=0.86, bottom=0.13, left=0.095, right=0.98)
    fig.savefig(out_path, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    kg = load_hf_json("kg_sentences.json")

    completed = set()
    if RUNS_JSONL.exists():
        for line in RUNS_JSONL.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                completed.add((str(r["domain"]), str(r["perturbation"]), int(r["rep"])))

    total_jobs = 2 * len(PANEL) * N_REPS
    print(f"Study 5 Overnight Dividing Cell-Line Screen: {len(completed)} / {total_jobs} already completed")

    if len(completed) < total_jobs:
        t0 = time.time()
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, device_map="auto", dtype=torch.bfloat16).eval()
        print(f"Loaded {MODEL_ID} in {time.time() - t0:.1f}s")
        eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
        bos_id = tokenizer.bos_token_id

        done = len(completed)
        for domain in ("tahoe", "k562"):
            decoder, genes, mean_vec, ctrl_vec = load_domain(domain)
            g2i = {g: i for i, g in enumerate(genes)}
            base = np.maximum(0.0, ctrl_vec + mean_vec)
            mod_idx = {m: [g2i[g] for g in gs if g in g2i] for m, gs in MODULES.items()}
            print(f"--- Domain: {domain} ({len(genes):,} genes) ---")

            for p_name, arm, kind, val, dose in PANEL:
                pert_txt = format_panel_pert(p_name, kind, val, dose, kg)
                prompt = build_prompt(pert_txt, genes, ctrl_vec, base)
                wrapped = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"
                inputs = tokenizer(wrapped, return_tensors="pt", add_special_tokens=False).to(model.device)
                assert int((inputs["input_ids"] == bos_id).sum().item()) == 1

                for rep in range(N_REPS):
                    if (domain, p_name, rep) in completed:
                        continue
                    t_g = time.time()
                    with torch.no_grad():
                        out = model.generate(
                            **inputs, max_new_tokens=640, do_sample=True, temperature=0.7,
                            pad_token_id=tokenizer.pad_token_id, eos_token_id=[tokenizer.eos_token_id, eot_id],
                        )
                    txt = tokenizer.decode(out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
                    _, pred_lfc, up, dn, _ = reconstruct(txt, genes, ctrl_vec, base, decoder)
                    d_mods = {m: float(np.mean(pred_lfc[idxs])) if idxs else 0.0 for m, idxs in mod_idx.items()}
                    stab = (
                        d_mods["HR_DSB_Repair"]
                        + d_mods["MMR_BER_MutPrev"]
                        + d_mods["RepFork_Maint"]
                        + d_mods["Chromatin_Epigen"]
                        + 0.5 * d_mods["Oxidative_NRF2"]
                        - 1.5 * d_mods["DDR_Stress_Alarm"]
                    )
                    rec = {
                        "domain": domain,
                        "perturbation": p_name,
                        "arm": arm,
                        "rep": rep,
                        "n_degs": len(up) + len(dn),
                        "d_HR_DSB": round(d_mods["HR_DSB_Repair"], 4),
                        "d_MMR_BER": round(d_mods["MMR_BER_MutPrev"], 4),
                        "d_RepFork": round(d_mods["RepFork_Maint"], 4),
                        "d_Chromatin": round(d_mods["Chromatin_Epigen"], 4),
                        "d_NRF2": round(d_mods["Oxidative_NRF2"], 4),
                        "d_DDR_Stress": round(d_mods["DDR_Stress_Alarm"], 4),
                        "stability_score": round(stab, 4),
                        "top_up_5": ",".join(up[:5]),
                        "gen_seconds": round(time.time() - t_g, 1),
                    }
                    with open(RUNS_JSONL, "a", encoding="utf-8") as f:
                        f.write(json.dumps(rec) + "\n")
                    done += 1
                    if done % 10 == 0 or done == total_jobs:
                        print(f"[STUDY5 {done:3d}/{total_jobs}] {domain:5s} | {p_name:21s} r{rep} | DDR={d_mods['DDR_Stress_Alarm']:+.4f} | Stab={stab:+.4f} | {rec['gen_seconds']}s")

    rows = [json.loads(l) for l in RUNS_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    df = pd.DataFrame(rows)
    sum_df = (
        df.groupby(["domain", "perturbation", "arm"], as_index=False)
        .agg(
            n_reps=("rep", "count"),
            mean_HR_DSB=("d_HR_DSB", "mean"),
            mean_MMR_BER=("d_MMR_BER", "mean"),
            mean_RepFork=("d_RepFork", "mean"),
            mean_Chromatin=("d_Chromatin", "mean"),
            mean_NRF2=("d_NRF2", "mean"),
            mean_DDR_Stress=("d_DDR_Stress", "mean"),
            mean_stability=("stability_score", "mean"),
            sd_stability=("stability_score", "std"),
        )
        .sort_values(["domain", "mean_stability"], ascending=[True, False])
    )
    sum_df.to_csv(SUMMARY_CSV, index=False)
    print("\n=== STUDY 5 OVERNIGHT DIVIDING CELL-LINE LEADERBOARD (TOP & BOTTOM PER LINE) ===")
    for dom in ("tahoe", "k562"):
        sub = sum_df[sum_df["domain"] == dom]
        print(f"\n--- {dom.upper()} (Top 5 Protectors vs Bottom 5) ---")
        print(pd.concat([sub.head(5), sub.tail(5)])[["perturbation", "arm", "mean_DDR_Stress", "mean_HR_DSB", "mean_MMR_BER", "mean_NRF2", "mean_stability"]].to_string(index=False))
    make_fig7(df, sum_df, FIG7_PATH)


if __name__ == "__main__":
    main()
