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

---

## Overnight 250-Run Statistical Power & OOD Audit (10 Aged Donors × $N=5$ Replicates)

| Perturbation | $N$ Runs | Mean ΔPeters ($p$ vs `IL6`) | Mean ΔRank-Ridge | Linear Ridge `>10y` Explosions | **Rank Ridge `>10y` Explosions** | Max `|Linear|` vs `|Rank|` | Safety Pass |
| :--- | :-: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`MTOR_KD`** | 50 | **`-0.116 y`** ($p = \mathbf{0.0011}$) | **`-0.145 y`** | 38.0% | **0.0%** | `120.0 y` vs `6.8 y` | **100.0%** |
| **`Spermidine`** | 50 | **`-0.059 y`** ($p = \mathbf{0.0288}$) | **`-0.974 y`** | 60.0% | **0.0%** | `183.6 y` vs `9.5 y` | 92.0% |
| **`IL1RN`** | 50 | `+0.053 y` ($p = 0.303$) | **`-0.441 y`** | 58.0% | **0.0%** | `133.0 y` vs `8.1 y` | 98.0% |
| **`IL6`** *(ctrl)* | 50 | **`+0.116 y`** (ref) | `-1.051 y` | 62.0% | **0.0%** | **`238.3 y`** vs `7.5 y` | 94.0% |
| **`TXNIP_KD`** | 50 | `+0.076 y` ($p = 0.546$) | `-0.073 y` | 52.0% | **2.0%** | `124.1 y` vs `13.9 y` | 92.0% |

* **Overall across 250 real CellGemma perturbations:** `Linear Ridge` exploded $> 10\text{ yrs}$ on **54.0% (135 / 250)** of runs (peak **238.3 yrs**); `OneK1KRankPBMCClock` cut that **135×** to **0.4% (1 / 250)** while maintaining higher 5-fold OOF accuracy (`r = 0.830` vs `0.824`).

![Overnight 250-Run Statistical Power and OOD Audit](results/fig5_overnight_250_audit.png)

---

## Study 4: Genome Stability, Mutation-Cascade Prevention & Multi-Hallmark Aging (`n = 5` Aged Donors, Ages 91–97)

Ground-truthing 6 curated genome-stability modules across all **981 real `OneK1K` donors** confirmed that **`DDR_Stress_Alarm`** (`CDKN1A`, `GADD45A/B`, `MDM2`, `DDB2`, `XPC`, `BAX`, `SESN1/2`) rises strongly with real human age (**$r = +0.309, p = 3.3 \times 10^{-23}$** — nearly 3× stronger than SASP), while **Mismatch & Base-Excision Repair (`MMR_BER_MutPrev`)** declines ($r = -0.065, p = 0.043$).

Screening **14 perturbations** (genome-instability knockdowns, inflammaging controls, and longevity protectors) on aged PBMCs revealed clear biological separation:

* **Worst Genome-Stability / Stress Drivers:** **`IFNG`** (`Stability -0.058`, `DDR_Stress +0.073`), **`TP53_KD`** (`Stability -0.049`, `DDR_Stress +0.071`), **`IL6`** (`Stability -0.020`, the only perturbation suppressing `HR_DSB` repair `-0.0023`), and **`SIRT6_KD`** (worst Peters clock acceleration **`+0.251 yrs`** & worst SASP `+0.017`).
* **Top Small-Molecule Genome-Stability Protectors:** **`Nicotinamide` (10 μM)** drove an **8× boost in `MMR_BER_MutPrev` (`+0.033` vs baseline `+0.004`)** (#1 small-molecule stability score `+0.012`), followed by **`Resveratrol`** (`+0.003`, 100% safety pass).
* **Top Biological-Age Rejuvenators (Orthogonal Axis!):** **`Rapamycin` (0.1 μM)** achieved the strongest dual-clock rejuvenation (**`ΔPeters = -0.124 yrs`**, **`ΔRank-Ridge = -5.00 yrs`**), alongside **`MTOR_KD`** (`-0.020 yrs` / `-0.21 yrs`). Clock rejuvenation (`mTOR` inhibition) and mismatch-repair boosting (`Nicotinamide`) act on **orthogonal transcriptomic axes**.

![Study 4 Genome Stability and Multi-Hallmark Aging](results/fig6_genome_stability_hallmarks.png)

---

## Study 5: Overnight Dividing Cell-Line Genome-Stability Screen (`A549` + `K562`, 200 Runs)

Extending Study 4 from quiescent PBMCs to **two official pretrained dividing human cell-line domains** (`Tahoe A549` & `K562`, 20 perturbations × $N=5$ stochastic replicates = **200 runs**):

* **`K562` (Textbook Genotoxin vs. Protector Separation):**
  * **Bottom 5 (Worst Genome Stability):** Literally **all 4 positive genotoxic controls + `ATM_KD`**: **`ATM_KD`** (`-0.173`, crushed `HR_DSB` `-0.030`), **`Olaparib`** (`-0.170`, `DDR_Stress +0.027`), **`Camptothecin`** (`-0.157`), **`Etoposide`** (`-0.156`, highest `DDR_Stress +0.032`), and **`Hydroxyurea`** (`-0.153`).
  * **Top 4 Small-Molecule Protectors:** **`Sulforaphane`** (`-0.142`, only compound rescuing `RepFork_Maint` + top `HR_DSB`), **`Rapamycin`** (`-0.143`, lowest `DDR_Stress`), **`Metformin`** (`-0.145`, top `Chromatin_Epigen`), and **`Taurine`** (`-0.145`, top `Oxidative_NRF2`); **`Nicotinamide_Riboside`** & **`Nicotinamide`** led `MMR_BER` and `HR_DSB`.
* **`Tahoe A549` (CRISPR Instability & Safety Catches):**
  * **Bottom 4:** **`BRCA1_KD`** (`-0.155`, massive `DDR_Stress +0.120` = 14× baseline!), **`Quercetin`** (`-0.066`, pro-oxidant `DDR_Stress +0.057` safety flag!), **`TP53_KD`** (`-0.019`), and **`MLH1_KD`** (`+0.0025`).
  * **Top Small-Molecule Protectors:** **`Spermidine`** (`+0.0093`, top `MMR_BER`), **`Nicotinamide`** (`+0.0073`), and **`Resveratrol`** (`+0.0073`).

![Study 5 Overnight Dividing Cell-Line Genome Stability Screen](results/fig7_study5_dividing_genome_stability.png)

---

## Study 6: Zero-Retraining External Cross-Cohort (`GSE193141`, $n=159$) & Real Wet-Lab Perturbation (`GSE72502`) Validation

Upgrading `OneK1KRankPBMCClock` to **Pure Per-Sample Rank Ridge** (removing `StandardScaler` so no low-variance gene can ever divide by a tiny `scale_`!) improved in-cohort `OneK1K` 5-fold OOF accuracy to **$r = \mathbf{0.8330}$, $\text{MAE} = \mathbf{7.23\text{ yrs}}$** — and delivered **SOTA zero-shot transfer** from single-cell `OneK1K` to a completely independent **bulk RNA-seq** human PBMC aging cohort (**`GSE193141`, $n=159$ donors, zero retraining!**):

| Clock (Zero Retraining on `GSE193141`) | Pearson $r$ ($p$-value) | **MAE (years)** | Predicted Age Range |
| :--- | :---: | :---: | :---: |
| **`OneK1KRankPBMCClock` (Pure-Rank, Ours)** | **`+0.7769`** ($p = \mathbf{2.36 \times 10^{-33}}$) | **`10.45 yrs`** | **`[28.1, 75.9]` yrs** |
| `Pasta` (Adv. Science) | `+0.7456` ($p = 1.79 \times 10^{-29}$) | `90.06 yrs` *(relative)* | `[-122.1, 5.8]` |
| `Biolearn Peters` (2015) | `+0.5275` ($p = 9.10 \times 10^{-13}$) | `17.07 yrs` | `[58.1, 64.7]` yrs |
| `Linear StandardScaler + Ridge` | `+0.3980` ($p = 2.04 \times 10^{-7}$) | **`117.34 yrs`** *(collapsed!)* | **`[-39.0, 434.8]` yrs** |

* **Real Wet-Lab Cytokine Perturbation (`GSE72502`, healthy human PBMCs ± `IFN-α`, verified by `ISG15` `0.67 → 4.11`):** `Linear Ridge` exploded to **`-268.0` to `-60.9` yrs**, whereas `OneK1KRankPBMCClock` stayed completely calibrated in physiological human range (**`53.2`–`76.4` yrs**).

![Study 6 Zero-Retraining External Cohort and Real Wet-Lab Validation](results/fig8_study6_external_validation.png)
