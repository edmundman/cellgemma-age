"""Phase 1 PBMC Inflammaging & Senomorphic Perturbation Screen.

Runs google/cellgemma-e4b + pretrained `dong` PBMC ExpressionDecoder across
5 diverse aged OneK1K donors (>70 yrs) and 16 curated perturbations:
  - 4 pro-inflammatory / pro-aging controls (IFNG, TNF, IL1B, IL6)
  - 6 anti-inflammatory / immune-rejuvenating cytokines (IL10, IL4, TGFB1, IL7, IL1RN, IL15)
  - 6 candidate geroprotective / anti-inflammatory small molecules (Rapamycin, Metformin,
    Dasatinib, Quercetin, Spermidine, Dexamethasone)

Checkpoints every completed (donor_id, perturbation) to results/phase1_screen_runs.jsonl
so runs are fully resumable and zero progress is lost on interruption.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import safetensors.torch
import torch
from huggingface_hub import hf_hub_download
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from scoring import (
    CohortAnchoredTranscriptomicClock,
    PBMC_IDENTITY_GENES,
    SAFETY_GENES,
    SASP_GENES,
    compute_identity_preservation,
    compute_safety_audit,
    compute_sasp_metrics,
)

MODEL_ID = "google/cellgemma-e4b"
DATA_DIR = Path("/mnt/samsung/cellgemma-age/data")
RESULTS_DIR = Path("/mnt/samsung/cellgemma-age/results")
PSEUDOBULK_PATH = DATA_DIR / "onek1k_pseudobulk_dong.npz"
META_PATH = DATA_DIR / "onek1k_donors_meta.csv"
SELECTED_DONORS_PATH = RESULTS_DIR / "selected_aged_donors.csv"
RUNS_JSONL = RESULTS_DIR / "phase1_screen_runs.jsonl"
LEADERBOARD_CSV = RESULTS_DIR / "phase1_leaderboard.csv"

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

# Canonical SMILES verified from PubChem
PERTURBATION_LIBRARY = [
    # --- Pro-inflammatory / pro-aging controls (in-distribution cytokines) ---
    {"name": "IFNG", "category": "pro_inflammatory_control", "modality": "cytokine", "gene": "IFNG"},
    {"name": "TNF", "category": "pro_inflammatory_control", "modality": "cytokine", "gene": "TNF"},
    {"name": "IL1B", "category": "pro_inflammatory_control", "modality": "cytokine", "gene": "IL1B"},
    {"name": "IL6", "category": "pro_inflammatory_control", "modality": "cytokine", "gene": "IL6"},
    # --- Anti-inflammatory / immune-rejuvenating cytokines (in-distribution) ---
    {"name": "IL10", "category": "anti_inflammatory_cytokine", "modality": "cytokine", "gene": "IL10"},
    {"name": "IL4", "category": "anti_inflammatory_cytokine", "modality": "cytokine", "gene": "IL4"},
    {"name": "TGFB1", "category": "anti_inflammatory_cytokine", "modality": "cytokine", "gene": "TGFB1"},
    {"name": "IL7", "category": "immune_rejuvenating_cytokine", "modality": "cytokine", "gene": "IL7"},
    {"name": "IL1RN", "category": "anti_inflammatory_cytokine", "modality": "cytokine", "gene": "IL1RN"},
    {"name": "IL15", "category": "immune_rejuvenating_cytokine", "modality": "cytokine", "gene": "IL15"},
    # --- Geroprotective / anti-inflammatory small molecules (cross-context experimental) ---
    {
        "name": "Rapamycin",
        "category": "geroprotector_small_molecule",
        "modality": "small_molecule",
        "smiles": "CO[C@@H]1C[C@@H](C[C@@H](C)[C@@H]2CC(=O)[C@H](C)/C=C(\\C)[C@@H](O)[C@@H](OC)C(=O)[C@H](C)C[C@H](C)/C=C/C=C/C=C(\\C)[C@H](C)C[C@@H]3CC[C@@H](C)[C@@](O)(O3)C(=O)C(=O)N3CCCC[C@H]3C(=O)O2)CC[C@H]1O",
        "concentration": "0.1 uM",
    },
    {
        "name": "Metformin",
        "category": "geroprotector_small_molecule",
        "modality": "small_molecule",
        "smiles": "CN(C)C(=N)NC(=N)N",
        "concentration": "10 uM",
    },
    {
        "name": "Dasatinib",
        "category": "senolytic_small_molecule",
        "modality": "small_molecule",
        "smiles": "Cc1cccc(Cl)c1NC(=O)c1cnc(Nc2cc(N3CCN(CCO)CC3)nc(C)n2)s1",
        "concentration": "0.1 uM",
    },
    {
        "name": "Quercetin",
        "category": "senolytic_small_molecule",
        "modality": "small_molecule",
        "smiles": "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
        "concentration": "10 uM",
    },
    {
        "name": "Spermidine",
        "category": "geroprotector_small_molecule",
        "modality": "small_molecule",
        "smiles": "NCCCCNCCCN",
        "concentration": "10 uM",
    },
    {
        "name": "Dexamethasone",
        "category": "anti_inflammatory_small_molecule",
        "modality": "small_molecule",
        "smiles": "C[C@@H]1C[C@H]2[C@@H]3CCC4=CC(=O)C=C[C@]4(C)[C@@]3(F)[C@@H](O)C[C@]2(C)[C@@]1(O)C(=O)CO",
        "concentration": "1.0 uM",
    },
]

# Key aging clock driver genes to log per perturbation for visualization
AGING_MARKER_GENES = ["LRRN3", "CCR7", "LEF1", "CD248", "NELL2", "GZMH", "NKG7", "GNLY", "CCL5", "CST7"]


def load_hf_json(filename: str):
    path = hf_hub_download(MODEL_ID, filename)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


class ExpressionDecoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: list[int], max_exp_arg: float = 88.0):
        super().__init__()
        self.input_dim = input_dim
        self.max_exp_arg = max_exp_arg
        self.bn0 = nn.BatchNorm1d(input_dim + 1)
        layers, d = [self.bn0], input_dim + 1
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(self, features: torch.Tensor, control_expression: torch.Tensor) -> torch.Tensor:
        eps, ctrl = 1e-6, control_expression.view(-1, 1)
        x = self.mlp(torch.cat([features, ctrl], dim=1))
        ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
        exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
        neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
        return torch.where(x > 0, x, neg_delta) + eps


def load_decoder(name: str = "dong"):
    cfg = load_hf_json(f"decoders/{name}/config.json")
    decoder = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
    weights = hf_hub_download(MODEL_ID, f"decoders/{name}/model.safetensors")
    decoder.load_state_dict(safetensors.torch.load_file(weights))
    mean_deltas = load_hf_json(f"decoders/{name}/mean_delta_global.json")
    return decoder.eval(), {k.upper(): float(v) for k, v in mean_deltas.items()}


def format_perturbation(entry: dict, kg: dict[str, str]) -> str:
    if entry["modality"] == "cytokine":
        g = entry["gene"]
        return f"{g} {kg[g].strip()}"
    elif entry["modality"] == "small_molecule":
        return (
            f"Drug name: {entry['name']}\n"
            f"Drug SMILES: {entry['smiles']}\n"
            f"Concentration: {entry['concentration']}"
        )
    raise ValueError(f"Unknown modality: {entry['modality']}")


def top_genes(v: np.ndarray, genes: list[str], k: int = 1000) -> str:
    ranked = [genes[i] for i in np.argsort(v)[::-1] if v[i] > 0]
    return " ".join(ranked[:k])


def build_prompt(perturbation_text: str, genes: list[str], ctrl_expr: np.ndarray, baseline: np.ndarray) -> str:
    return (
        f"{PREAMBLE}\n\n{perturbation_text}\n\n"
        f"Source: {top_genes(ctrl_expr, genes)}\n\n"
        f"Mean Global prediction: {top_genes(baseline, genes)}\n"
        "Target: "
    )


def parse_genes(text: str, gene_to_idx: dict[str, int]) -> tuple[list[str], list[str], int]:
    tokens = text.split()
    raw_up = [t[1:].upper() for t in tokens if t.startswith("+")]
    raw_down = [t[1:].upper() for t in tokens if t.startswith("-")]
    up = [g for g in raw_up if g in gene_to_idx]
    down = [g for g in raw_down if g in gene_to_idx]
    dropped = (len(raw_up) - len(up)) + (len(raw_down) - len(down))
    return up, down, dropped


def reconstruct(
    text: str,
    genes: list[str],
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
    decoder: ExpressionDecoder,
):
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    up, down, dropped = parse_genes(text, gene_to_idx)
    residual_vec = np.zeros_like(baseline)
    if up or down:
        task_oh = [0.0] * 7 + [1.0]
        feats, ctrl_vals, idxs = [], [], []
        for is_up, g_list in ((1.0, up), (0.0, down)):
            for rank, g in enumerate(g_list):
                idx = gene_to_idx[g]
                feats.append([is_up, float(rank), float(len(up)), float(len(down))] + task_oh)
                ctrl_vals.append(float(baseline[idx]))
                idxs.append(idx)
        with torch.no_grad():
            deltas = decoder(
                torch.tensor(feats, dtype=torch.float32),
                torch.tensor(ctrl_vals, dtype=torch.float32),
            )
        residual_vec[idxs] = deltas.cpu().numpy().flatten()
    raw_pred = baseline + residual_vec
    assert float(raw_pred.min()) >= -1e-4, f"Unexpected negative expr: {raw_pred.min()}"
    predicted_expr = np.maximum(0.0, raw_pred)
    predicted_lfc = predicted_expr - ctrl_expr
    return predicted_expr, predicted_lfc, up, down, dropped


def aggregate_leaderboard(runs_path: Path, out_csv: Path) -> pd.DataFrame:
    rows = [json.loads(line) for line in runs_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    df = pd.DataFrame(rows)
    if df.empty:
        return df

    # Composite score: w1 * (-delta_age) + w2 * (-mean_sasp_lfc * 5.0) - w3 * safety_penalty
    # Scaled so 1 year of rejuvenation (~1.0) and strong SASP reduction (~0.2 LFC -> 1.0) are balanced
    df["composite_score"] = (
        1.0 * (-df["delta_age"])
        + 2.5 * (-df["mean_sasp_lfc"])
        - 5.0 * df["safety_penalty"]
    )

    agg = (
        df.groupby(["perturbation", "category", "modality"], as_index=False)
        .agg(
            n_donors=("donor_id", "nunique"),
            mean_delta_age=("delta_age", "mean"),
            sd_delta_age=("delta_age", "std"),
            pct_donors_rejuvenated=("delta_age", lambda s: float((s < 0).mean() * 100.0)),
            mean_sasp_lfc=("mean_sasp_lfc", "mean"),
            mean_cdkn1a_lfc=("cdkn1a_lfc", "mean"),
            mean_identity_cos=("identity_cosine", "mean"),
            safety_pass_rate=("safety_passed", lambda s: float(s.mean() * 100.0)),
            mean_composite_score=("composite_score", "mean"),
        )
        .sort_values("mean_composite_score", ascending=False)
        .reset_index(drop=True)
    )
    agg.to_csv(out_csv, index=False)
    return agg


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Starting Phase 1 Screen | HF_HOME={os.environ.get('HF_HOME')}")

    # Load pseudobulked OneK1K reference cohort and fit cohort-anchored clock
    z = np.load(PSEUDOBULK_PATH, allow_pickle=False)
    genes = z["genes"].tolist()
    donors_all = z["donors"].tolist()
    expr_df = pd.DataFrame(z["expr"], index=genes, columns=donors_all)
    gene_to_idx = {g: i for i, g in enumerate(genes)}

    clock = CohortAnchoredTranscriptomicClock()
    clock.fit_reference(expr_df)
    print(f"Clock fitted on {expr_df.shape[1]} OneK1K donors ({len(clock.ref_genes)} clock genes)")

    selected_df = pd.read_csv(SELECTED_DONORS_PATH)
    selected_donors = selected_df["donor_id"].astype(str).tolist()
    print(f"Screening {len(PERTURBATION_LIBRARY)} perturbations x {len(selected_donors)} aged donors = {len(PERTURBATION_LIBRARY) * len(selected_donors)} runs")

    # Resume support: load already completed (donor_id, perturbation) pairs
    completed = set()
    if RUNS_JSONL.exists():
        for line in RUNS_JSONL.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                completed.add((str(rec["donor_id"]), str(rec["perturbation"])))
    print(f"Already completed: {len(completed)} runs")

    decoder, mean_deltas = load_decoder("dong")
    mean_vec = np.array([mean_deltas[g] for g in genes], dtype=np.float32)
    kg = load_hf_json("kg_sentences.json")

    total_jobs = len(selected_donors) * len(PERTURBATION_LIBRARY)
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
        for pert in PERTURBATION_LIBRARY:
            pert_name = pert["name"]
            pert_text = format_perturbation(pert, kg)

            for _, drow in selected_df.iterrows():
                donor_id = str(drow["donor_id"])
                if (donor_id, pert_name) in completed:
                    continue

                ctrl_expr = expr_df[donor_id].to_numpy(dtype=np.float32)
                baseline = np.maximum(0.0, ctrl_expr + mean_vec)
                baseline_age = clock.predict_one(ctrl_expr, genes)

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
                pred_age = clock.predict_one(pred_expr, genes)
                delta_age = pred_age - baseline_age

                sasp = compute_sasp_metrics(pred_lfc, gene_to_idx)
                safety = compute_safety_audit(pred_lfc, gene_to_idx)
                identity_cos = compute_identity_preservation(ctrl_expr, pred_expr, gene_to_idx)

                aging_markers = {
                    g: round(float(pred_lfc[gene_to_idx[g]]), 4)
                    for g in AGING_MARKER_GENES
                    if g in gene_to_idx
                }

                rec = {
                    "donor_id": donor_id,
                    "donor_age": float(drow["age_years"]),
                    "donor_sex": str(drow["sex"]),
                    "perturbation": pert_name,
                    "category": pert["category"],
                    "modality": pert["modality"],
                    "baseline_age": round(baseline_age, 4),
                    "predicted_age": round(pred_age, 4),
                    "delta_age": round(delta_age, 4),
                    "mean_sasp_lfc": round(sasp["mean_sasp_lfc"], 4),
                    "cdkn1a_lfc": round(sasp["per_gene"].get("CDKN1A", 0.0), 4),
                    "sasp_per_gene": {k: round(v, 4) for k, v in sasp["per_gene"].items()},
                    "safety_passed": bool(safety["passed"]),
                    "safety_violations": safety["violations"],
                    "safety_penalty": round(safety["penalty"], 4),
                    "safety_per_gene": {k: round(v, 4) for k, v in safety["per_gene"].items()},
                    "identity_cosine": round(identity_cos, 5),
                    "aging_marker_lfcs": aging_markers,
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
                    f"[{done_now:2d}/{total_jobs}] {pert_name:14s} | donor {donor_id:7s} ({int(drow['age_years'])}y) | "
                    f"ΔAge={delta_age:+.3f}y | SASP={sasp['mean_sasp_lfc']:+.3f} | "
                    f"ID={identity_cos:.4f} | Safe={safety['passed']} | {gen_s:.1f}s"
                )

    agg = aggregate_leaderboard(RUNS_JSONL, LEADERBOARD_CSV)
    print("\n=== PHASE 1 LEADERBOARD ===")
    print(agg.to_string(index=False))
    print(f"\nSaved leaderboard to {LEADERBOARD_CSV}")


if __name__ == "__main__":
    main()
