"""Study 2: Tri-Clock Consensus Discovery of CRISPR, Cytokine & Combinatorial Immune Rejuvenators.

Screens 21 perturbations across 5 diverse aged OneK1K donors (70-86y) = 105 runs:
  - 4 pro-inflammatory controls:       IFNG, TNF, IL1B, IL6
  - 3 top Phase 1 hits:                Spermidine, IL1RN, IL10
  - 10 CRISPR inflammaging knockdowns: MTOR_KD, NLRP3_KD, NFKB1_KD, CDKN1A_KD, CDKN2A_KD,
                                       S100A9_KD, TXNIP_KD, STAT3_KD, STING1_KD, IGF1R_KD
  - 4 mechanistic combinations:        Spermidine+IL1RN, MTOR_KD+IL1RN, NLRP3_KD+IL1RN, STING1_KD+Spermidine

Every single run is scored simultaneously on THREE independent transcriptomic clocks:
  1. Biolearn Peters (2015) Whole-Blood Clock
  2. Pasta (Salignon et al., Adv. Science) Multi-Tissue Age-Shift Clock
  3. OneK1K-PBMC Ridge Clock (trained strictly on 976 non-test OneK1K donors)

Checkpointed after every run to results/study2_triclock_runs.jsonl.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from phase1_screen import (
    MODEL_ID,
    build_prompt,
    load_decoder,
    load_hf_json,
    reconstruct,
)
from scoring import (
    compute_identity_preservation,
    compute_safety_audit,
    compute_sasp_metrics,
)
from triclock import TriClockEngine

DATA_DIR = Path("/mnt/samsung/cellgemma-age/data")
RESULTS_DIR = Path("/mnt/samsung/cellgemma-age/results")
PSEUDOBULK_PATH = DATA_DIR / "onek1k_pseudobulk_dong.npz"
META_PATH = DATA_DIR / "onek1k_donors_meta.csv"
SELECTED_DONORS_PATH = RESULTS_DIR / "selected_aged_donors.csv"
RUNS_JSONL = RESULTS_DIR / "study2_triclock_runs.jsonl"
LEADERBOARD_CSV = RESULTS_DIR / "study2_triclock_leaderboard.csv"
SYNERGY_CSV = RESULTS_DIR / "study2_synergy.csv"

SPERMIDINE_BLOCK = (
    "Drug name: Spermidine\n"
    "Drug SMILES: NCCCCNCCCN\n"
    "Concentration: 10 uM"
)

STUDY2_LIBRARY = [
    # --- Pro-inflammatory controls ---
    {"name": "IFNG", "category": "pro_inflammatory_control", "modality": "cytokine", "spec": ("cytokine", "IFNG")},
    {"name": "TNF", "category": "pro_inflammatory_control", "modality": "cytokine", "spec": ("cytokine", "TNF")},
    {"name": "IL1B", "category": "pro_inflammatory_control", "modality": "cytokine", "spec": ("cytokine", "IL1B")},
    {"name": "IL6", "category": "pro_inflammatory_control", "modality": "cytokine", "spec": ("cytokine", "IL6")},
    # --- Top Phase 1 single-agent hits ---
    {"name": "Spermidine", "category": "geroprotector_small_molecule", "modality": "small_molecule", "spec": ("drug", SPERMIDINE_BLOCK)},
    {"name": "IL1RN", "category": "anti_inflammatory_cytokine", "modality": "cytokine", "spec": ("cytokine", "IL1RN")},
    {"name": "IL10", "category": "anti_inflammatory_cytokine", "modality": "cytokine", "spec": ("cytokine", "IL10")},
    # --- 10 Canonical Inflammaging / Senescence CRISPR Knockdowns ---
    {"name": "MTOR_KD", "category": "crispr_knockdown", "modality": "crispr", "spec": ("crispr", "MTOR")},
    {"name": "NLRP3_KD", "category": "crispr_knockdown", "modality": "crispr", "spec": ("crispr", "NLRP3")},
    {"name": "NFKB1_KD", "category": "crispr_knockdown", "modality": "crispr", "spec": ("crispr", "NFKB1")},
    {"name": "CDKN1A_KD", "category": "crispr_knockdown", "modality": "crispr", "spec": ("crispr", "CDKN1A")},
    {"name": "CDKN2A_KD", "category": "crispr_knockdown", "modality": "crispr", "spec": ("crispr", "CDKN2A")},
    {"name": "S100A9_KD", "category": "crispr_knockdown", "modality": "crispr", "spec": ("crispr", "S100A9")},
    {"name": "TXNIP_KD", "category": "crispr_knockdown", "modality": "crispr", "spec": ("crispr", "TXNIP")},
    {"name": "STAT3_KD", "category": "crispr_knockdown", "modality": "crispr", "spec": ("crispr", "STAT3")},
    {"name": "STING1_KD", "category": "crispr_knockdown", "modality": "crispr", "spec": ("crispr", "STING1")},
    {"name": "IGF1R_KD", "category": "crispr_knockdown", "modality": "crispr", "spec": ("crispr", "IGF1R")},
    # --- 4 Mechanistic Combinatorial Interventions (stacked full entries per model card) ---
    {
        "name": "Spermidine+IL1RN",
        "category": "combinatorial",
        "modality": "combo",
        "components": ("Spermidine", "IL1RN"),
        "spec": ("combo", [("drug", SPERMIDINE_BLOCK), ("cytokine", "IL1RN")]),
    },
    {
        "name": "MTOR_KD+IL1RN",
        "category": "combinatorial",
        "modality": "combo",
        "components": ("MTOR_KD", "IL1RN"),
        "spec": ("combo", [("crispr", "MTOR"), ("cytokine", "IL1RN")]),
    },
    {
        "name": "NLRP3_KD+IL1RN",
        "category": "combinatorial",
        "modality": "combo",
        "components": ("NLRP3_KD", "IL1RN"),
        "spec": ("combo", [("crispr", "NLRP3"), ("cytokine", "IL1RN")]),
    },
    {
        "name": "STING1_KD+Spermidine",
        "category": "combinatorial",
        "modality": "combo",
        "components": ("STING1_KD", "Spermidine"),
        "spec": ("combo", [("crispr", "STING1"), ("drug", SPERMIDINE_BLOCK)]),
    },
]


def format_spec(spec: tuple, kg: dict[str, str]) -> str:
    kind, val = spec
    if kind == "cytokine":
        return f"{val} {kg[val].strip()}"
    if kind == "crispr":
        return f"Gene knockdown: {kg[val].strip()}"
    if kind == "drug":
        return val
    if kind == "combo":
        return "\n".join(format_spec(sub, kg) for sub in val)
    raise ValueError(f"Unknown spec kind: {kind}")


def aggregate_study2(runs_path: Path, out_csv: Path, synergy_csv: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = [json.loads(line) for line in runs_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    df = pd.DataFrame(rows)
    if df.empty:
        return df, pd.DataFrame()

    agg = (
        df.groupby(["perturbation", "category", "modality"], as_index=False)
        .agg(
            n_donors=("donor_id", "nunique"),
            mean_consensus_z=("consensus_z", "mean"),
            sd_consensus_z=("consensus_z", "std"),
            mean_delta_peters=("delta_peters", "mean"),
            mean_delta_pasta=("delta_pasta", "mean"),
            mean_delta_onek1k=("delta_onek1k", "mean"),
            mean_clocks_younger=("clocks_agree_younger", "mean"),
            pct_all3_younger=("clocks_agree_younger", lambda s: float((s == 3).mean() * 100.0)),
            mean_sasp_lfc=("mean_sasp_lfc", "mean"),
            mean_cdkn1a_lfc=("cdkn1a_lfc", "mean"),
            mean_identity_cos=("identity_cosine", "mean"),
            safety_pass_rate=("safety_passed", lambda s: float(s.mean() * 100.0)),
        )
        .sort_values("mean_consensus_z", ascending=True)
        .reset_index(drop=True)
    )
    agg.to_csv(out_csv, index=False)

    # Compute Bliss/Additive synergy for combinations: Δ(A+B) - (Δ(A) + Δ(B)) (negative = supra-additive rejuvenation!)
    by_name = agg.set_index("perturbation")
    syn_rows = []
    for item in STUDY2_LIBRARY:
        if item["modality"] != "combo":
            continue
        cname = item["name"]
        a_name, b_name = item["components"]
        if cname in by_name.index and a_name in by_name.index and b_name in by_name.index:
            c_row, a_row, b_row = by_name.loc[cname], by_name.loc[a_name], by_name.loc[b_name]
            syn_rows.append({
                "combo": cname,
                "comp_A": a_name,
                "comp_B": b_name,
                "A_consensus_z": round(float(a_row["mean_consensus_z"]), 4),
                "B_consensus_z": round(float(b_row["mean_consensus_z"]), 4),
                "expected_additive_z": round(float(a_row["mean_consensus_z"] + b_row["mean_consensus_z"]), 4),
                "observed_combo_z": round(float(c_row["mean_consensus_z"]), 4),
                "synergy_excess_z": round(float(c_row["mean_consensus_z"] - (a_row["mean_consensus_z"] + b_row["mean_consensus_z"])), 4),
                "combo_pasta_delta": round(float(c_row["mean_delta_pasta"]), 3),
                "combo_onek1k_delta": round(float(c_row["mean_delta_onek1k"]), 3),
                "combo_peters_delta": round(float(c_row["mean_delta_peters"]), 3),
                "combo_safety_pct": round(float(c_row["safety_pass_rate"]), 1),
            })
    syn_df = pd.DataFrame(syn_rows)
    syn_df.to_csv(synergy_csv, index=False)
    return agg, syn_df


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Starting Study 2 Tri-Clock Screen | HF_HOME={os.environ.get('HF_HOME')}")

    z = np.load(PSEUDOBULK_PATH, allow_pickle=False)
    genes = z["genes"].tolist()
    donors_all = z["donors"].tolist()
    expr_df = pd.DataFrame(z["expr"], index=genes, columns=donors_all)
    meta_df = pd.read_csv(META_PATH)
    selected_df = pd.read_csv(SELECTED_DONORS_PATH)
    test_donors = set(selected_df["donor_id"].astype(str))
    gene_to_idx = {g: i for i, g in enumerate(genes)}

    print("Initializing TriClockEngine (Peters + Pasta + OneK1K-Ridge held-out)...")
    t_clk = time.time()
    triclock = TriClockEngine(expr_df, meta_df, test_donors=test_donors)
    print(
        f"TriClockEngine ready in {time.time() - t_clk:.1f}s | "
        f"SDs: Peters={triclock.sd_peters:.3f}, Pasta={triclock.sd_pasta:.2f}, OneK1K={triclock.sd_onek1k:.2f}"
    )

    completed = set()
    if RUNS_JSONL.exists():
        for line in RUNS_JSONL.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                completed.add((str(rec["donor_id"]), str(rec["perturbation"])))
    total_jobs = len(STUDY2_LIBRARY) * len(selected_df)
    print(f"Already completed: {len(completed)} / {total_jobs} runs")

    decoder, mean_deltas = load_decoder("dong")
    mean_vec = np.array([mean_deltas[g] for g in genes], dtype=np.float32)
    kg = load_hf_json("kg_sentences.json")

    if len(completed) < total_jobs:
        t0 = time.time()
        print("Loading google/cellgemma-e4b (BF16)...")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, device_map="auto", dtype=torch.bfloat16
        ).eval()
        print(f"Loaded in {time.time() - t0:.1f}s | VRAM: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

        eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
        bos_id = tokenizer.bos_token_id
        done_now = len(completed)

        for pert in STUDY2_LIBRARY:
            pert_name = pert["name"]
            pert_text = format_spec(pert["spec"], kg)

            for _, drow in selected_df.iterrows():
                donor_id = str(drow["donor_id"])
                if (donor_id, pert_name) in completed:
                    continue

                ctrl_expr = expr_df[donor_id].to_numpy(dtype=np.float32)
                baseline = np.maximum(0.0, ctrl_expr + mean_vec)
                base_scores = triclock.score(ctrl_expr, genes)

                prompt = build_prompt(pert_text, genes, ctrl_expr, baseline)
                wrapped = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"
                inputs = tokenizer(wrapped, return_tensors="pt", add_special_tokens=False).to(model.device)
                assert int((inputs["input_ids"] == bos_id).sum().item()) == 1

                t_gen = time.time()
                with torch.no_grad():
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=1024,
                        do_sample=True,
                        temperature=0.7,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=[tokenizer.eos_token_id, eot_id],
                    )
                gen_s = time.time() - t_gen
                gen_tokens = int(outputs.shape[1] - inputs["input_ids"].shape[1])
                text = tokenizer.decode(outputs[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()

                pred_expr, pred_lfc, up, down, dropped = reconstruct(text, genes, ctrl_expr, baseline, decoder)
                pred_scores = triclock.score(pred_expr, genes)
                deltas = triclock.delta(base_scores, pred_scores)

                sasp = compute_sasp_metrics(pred_lfc, gene_to_idx)
                safety = compute_safety_audit(pred_lfc, gene_to_idx)
                identity_cos = compute_identity_preservation(ctrl_expr, pred_expr, gene_to_idx)

                rec = {
                    "donor_id": donor_id,
                    "donor_age": float(drow["age_years"]),
                    "donor_sex": str(drow["sex"]),
                    "perturbation": pert_name,
                    "category": pert["category"],
                    "modality": pert["modality"],
                    **{f"base_{k}": round(v, 4) for k, v in base_scores.items()},
                    **{f"pred_{k}": round(v, 4) for k, v in pred_scores.items()},
                    **{k: round(v, 4) if isinstance(v, float) else v for k, v in deltas.items()},
                    "mean_sasp_lfc": round(sasp["mean_sasp_lfc"], 4),
                    "cdkn1a_lfc": round(sasp["per_gene"].get("CDKN1A", 0.0), 4),
                    "sasp_per_gene": {k: round(v, 4) for k, v in sasp["per_gene"].items()},
                    "safety_passed": bool(safety["passed"]),
                    "safety_violations": safety["violations"],
                    "safety_penalty": round(safety["penalty"], 4),
                    "identity_cosine": round(identity_cos, 5),
                    "n_up": len(up),
                    "n_down": len(down),
                    "dropped_oov": dropped,
                    "top_up": up[:15],
                    "top_down": down[:15],
                    "gen_tokens": gen_tokens,
                    "gen_seconds": round(gen_s, 2),
                }

                with open(RUNS_JSONL, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")

                done_now += 1
                print(
                    f"[{done_now:3d}/{total_jobs}] {pert_name:20s} | {donor_id:7s} | "
                    f"Z={deltas['consensus_z']:+.3f} (Pet={deltas['delta_peters']:+.2f}, Pas={deltas['delta_pasta']:+.1f}, 1K={deltas['delta_onek1k']:+.2f}, {deltas['clocks_agree_younger']}/3↓) | "
                    f"SASP={sasp['mean_sasp_lfc']:+.3f} | Safe={safety['passed']} | {gen_s:.1f}s"
                )

    agg, syn = aggregate_study2(RUNS_JSONL, LEADERBOARD_CSV, SYNERGY_CSV)
    print("\n=== STUDY 2 TRI-CLOCK LEADERBOARD ===")
    print(agg.to_string(index=False))
    if not syn.empty:
        print("\n=== COMBINATORIAL SYNERGY ANALYSIS ===")
        print(syn.to_string(index=False))


if __name__ == "__main__":
    main()
