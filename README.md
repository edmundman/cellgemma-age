# Project `CellGemma-Age`

**Open-source single-GPU *in silico* immune-rejuvenation screening & multi-clock perturbation stress-test built on Google DeepMind's `google/cellgemma-e4b`.**

> **Research-Only Disclaimer:** All perturbation outputs are *in silico* hypotheses generated from public human PBMC transcriptomes and foundation-model simulations. Wet-lab validation is strictly required; nothing herein constitutes clinical or medical advice.

---

## Key Highlights

1. **First open-source aging-clock benchmark of `google/cellgemma-e4b`** (released Dec 1, 2026) on **981 healthy human PBMC donors** (1.25M cells, OneK1K cohort, ages 19–97), running end-to-end on a single **NVIDIA RTX 3090 (16.3 GB peak BF16 VRAM)**.
2. **Methodological Discovery — Why Linear Single-Cell Aging Clocks Explode Under Virtual Perturbations:**
   * A standard `StandardScaler + Ridge` PBMC clock ($r = 0.8244$ on 981 unperturbed donors) suffered **unphysical swings of `-20.8` to `+72.6` years** on `CellGemma-E4B` virtual perturbations because **810 PBMC genes have `SD < 0.001`** (e.g., `BCAR1` alone contributed **`+57.0 yrs`** on `IL6`; `C1QL1` contributed **`+34.0 yrs`** on `Spermidine`), even flipping the biological sign of `IL1RN` (`+8.00 yrs` vs. rejuvenating on all bounded clocks).
   * **1-Line Drop-In Fix (`OneK1KRankPBMCClock`):** Per-sample rank normalization **improves** 5-fold OOF chronological accuracy (`r = 0.8299`, MAE `7.35 yrs`, $p = 2.5\times 10^{-250}$) while reducing the perturbation swing **28×** (`-1.42` to `+1.94 yrs`).
3. **Top Dual-Clock Consensus Rejuvenators (185 GPU runs across aged donors 70–86y):**
   * **`MTOR_KD` (CRISPR):** $\Delta\text{Peters} = -0.236$ yrs, $\Delta\text{Pasta} = -3.43$, SASP $-0.062$, 100% safety pass.
   * **`Spermidine` (10 μM):** Only intervention moving all 3 clocks negative simultaneously, #1 SASP suppression (`-0.066`), 100% safety pass.
   * **`IL1RN` (Anakinra, in-distribution PBMC cytokine):** $\Delta\text{Peters} = -0.014$ yrs, $\Delta\text{Pasta} = -5.97$, SASP $-0.046$, 100% safety pass.
   * **`IL6` (pro-aging control):** Correctly flagged as dual-clock inflammaging ($\Delta\text{Peters} = +0.242$, $\Delta\text{Pasta} = +3.70$, `CDKN1A`/p21 $+0.312$).

---

## Benchmark Comparison (OneK1K Human PBMCs, $n = 981$)

| Clock / Benchmark | Architecture | Internal OneK1K Pearson $r$ | MAE | Perturbation OOD Stability |
| :--- | :--- | :---: | :---: | :---: |
| **Biolearn `Peters (2015)`** *(existing)* | Bulk blood linear + quantile norm | `0.577` | — | Bounded |
| **`Pasta`** (*Adv. Science*, Python port) | Multi-tissue `glmnet` + rank norm | `0.723` | — | Bounded |
| **Published Deep-Learning scRNA Clocks** (*Nat. Commun.* 2026) | Deep neural network (sex-stratified) | `0.86–0.90` | `6.2–7.1 yrs` | Not stress-tested |
| **`OneK1K Linear Ridge`** *(baseline)* | `StandardScaler + Ridge` | `0.824` | `7.35 yrs` | **Explodes (`-21` to `+73 yrs`)** |
| **`OneK1KRankPBMCClock`** *(ours)* | **Per-sample Rank + Ridge** | **`0.830`** | **`7.35 yrs`** | **Bounded (`-1.4` to `+1.9 yrs`)** |

---

## Repository Structure

* `src/scoring.py` — Cohort-anchored Biolearn Peters clock, SASP, Safety Gate, PBMC lineage-identity cosine.
* `src/triclock.py` — Pure-Python `PastaAgeShiftClock` (exact `jsalignon/pasta` weights), `OneK1KPBMCRidgeClock`, and `TriClockEngine`.
* `src/biolearn_rank_clock.py` — Standalone Biolearn-compatible `OneK1KRankPBMCClock` (`results/onek1k_rank_pbmc_clock.npz`).
* `src/tier2_baseline_validation.py` — OneK1K 1.25M-cell pseudobulking & Tier 2 baseline gate.
* `src/phase1_screen.py` — Phase 1 16-perturbation × 5-donor screen (80 runs).
* `src/study2_triclock_screen.py` — Study 2 21-perturbation CRISPR/cytokine/combo tri-clock screen (105 runs).
* `src/study3_rank_clock_ab.py` — Head-to-head A/B perturbation stress-test & culprit-gene audit.
* `tests/test_pipeline.py` — Automated Tier 1 `pytest` suite (`4/4` passing).
* `results/` — Figures 1–4, exported `onek1k_rank_pbmc_clock.npz` (394 KB), and CSV result tables.

---

## Visual Summary

![Tri-Clock Calibration](results/fig1_triclock_calibration.png)

![Multi-Clock Perturbation Landscape](results/fig2_triclock_landscape.png)

![Linear vs Rank Clock A/B Proof](results/fig4_rank_clock_ab_proof.png)
