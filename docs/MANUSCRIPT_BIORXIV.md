# Pure Per-Sample Rank Normalization Eliminates Out-of-Distribution Aging-Clock Explosions in Virtual-Cell Perturbation Screening and Achieves Zero-Shot Cross-Platform Transfer

**Project:** `CellGemma-Age` (`https://github.com/edmundman/cellgemma-age`)  
**Status:** Open-Source Research Preprint Draft (Non-Clinical / In Silico)

---

## Abstract

Foundation virtual-cell models such as Google DeepMind’s `google/cellgemma-e4b` enable high-throughput *in silico* perturbation screening directly in single-cell transcriptomic space. Pairing these generative models with transcriptomic aging clocks offers a scalable route to prioritize geroprotective and genome-stabilizing interventions prior to wet-lab validation. However, we uncover a critical failure mode when standard z-scored linear single-cell aging clocks are coupled to virtual-cell perturbations or transferred across sequencing platforms. Across **250 real `CellGemma-E4B` perturbation runs** (10 aged human OneK1K PBMC donors × 5 replicates × 5 interventions), a standard `StandardScaler + Ridge` PBMC clock ($r = 0.824$ in-cohort) explodes by **$>10$ years on 54.0% (135/250)** of perturbations—peaking at **238.3 years**—driven by extreme leverage on low-variance genes (`BCAR1`, `C1QL1`, `GPNMB`). Removing gene-wise `StandardScaler` division and training **Pure Per-Sample Rank Ridge (`OneK1KRankPBMCClock`)** directly on bounded $[0, 1]$ per-sample gene ranks cuts $>10$-year perturbation explosions **135×** (to **0.4%**, `0.0%` on 4 of 5 treatments) while **improving** 5-fold out-of-fold chronological accuracy on 981 OneK1K donors (**$r = 0.8330$, $\text{MAE} = 7.23\text{ yrs}$**). Critically, evaluated **zero-shot without retraining** on an independent external **bulk RNA-seq** human PBMC aging cohort (**`GSE193141`, $n = 159$**), `OneK1KRankPBMCClock` achieves **$r = 0.7769$ ($p = 2.36 \times 10^{-33}$), $\text{MAE} = 10.45\text{ yrs}$** (predicted range `[28.1, 75.9]` yrs)—outperforming `Pasta` ($r = 0.7456$), `Biolearn Peters` ($r = 0.5275$, $\text{MAE} = 17.07\text{ yrs}$), and `Linear Ridge` ($r = 0.3980$, collapsed $\text{MAE} = 117.34\text{ yrs}$, range `[-39.0, 434.8]`), and remaining fully calibrated on real wet-lab `IFN-α`-stimulated human PBMCs (`GSE72502`). Applying our calibrated multi-clock and genome-stability framework across quiescent aged PBMCs (`dong`) and dividing human cell lines (`A549`, `K562`; 520+ total GPU runs) identifies **orthogonal rejuvenation and genome-maintenance axes**: mTOR inhibition (`MTOR_KD` $p = 0.0011$, `Rapamycin` $-0.124\text{ yrs}$ Peters / $-5.00\text{ yrs}$ Rank-Ridge) reverses biological age, whereas `Nicotinamide`, `Spermidine`, and `Sulforaphane` preserve mismatch-repair (`MMR/BER`), homologous recombination (`HR/DSB`), and replication-fork maintenance against genotoxic controls (`Etoposide`, `Olaparib`, `Camptothecin`, `ATM_KD`, `BRCA1_KD`, `TP53_KD`).

---

## 1. Introduction

Transcriptomic aging clocks predict chronological and biological age from gene expression profiles, enabling rapid *in silico* evaluation of candidate longevity interventions. With the release of `google/cellgemma-e4b` (an 8B-parameter / 4.5B-active Gemma 4 virtual-cell model paired with dataset-specific `ExpressionDecoder` MLPs, including primary human PBMC decoders `dong` and `parse`), it is now possible to simulate continuous single-cell gene expression shifts (`predicted_expr`, `predicted_lfc`) for small molecules, cytokines, and CRISPR knockdowns on a single 24 GB GPU.

Yet coupling generative virtual-cell models to downstream linear aging clocks introduces a subtle statistical hazard: linear clocks standardized across unperturbed donor cohorts (`StandardScaler + Ridge`) assign large inverse-variance weights (`1 / σ_g`) to low-expression, low-variance genes. When a generative decoder nudges even a handful of these genes by $0.05$–$0.20$ log1p units—or when the clock is applied to bulk RNA-seq with lower dropout—the resulting z-scores explode by tens to hundreds of standard deviations.

Here we:
1. Quantify this out-of-distribution (OOD) explosion across **250 real `CellGemma-E4B` PBMC perturbations** and **real wet-lab bulk RNA-seq**.
2. Introduce **`OneK1KRankPBMCClock`**, a drop-in Biolearn-compatible **Pure Per-Sample Rank Ridge** clock requiring zero cohort-level variance scaling.
3. Demonstrate **zero-retraining SOTA cross-platform transfer** from single-cell `OneK1K` ($n = 981$) to external bulk PBMC RNA-seq (`GSE193141`, $n = 159$) and wet-lab cytokine-perturbed PBMCs (`GSE72502`).
4. Extend virtual longevity screening beyond aging clocks to **6 curated genome-stability and mutation-cascade prevention modules** across quiescent aged PBMCs (Study 4) and dividing human cell lines (`A549` and `K562`, Study 5, 200 runs).

---

## 2. Methods

### 2.1 Data & Preprocessing
* **Training Cohort (`OneK1K`):** 981 healthy human donors (1.25M PBMCs, ages 19–97) pseudobulked per donor, subsetted to 14,985 protein-coding HGNC symbols matching `CellGemma`'s `dong` decoder, library-size normalized (`1e4`), and `log1p`-transformed.
* **External Validation Cohorts (Zero Retraining):**
  * **`GSE193141` ($n = 159$):** Independent bulk RNA-seq human PBMC aging cohort (14,933 / 14,985 genes matched).
  * **`GSE72502` ($n = 6$):** Real wet-lab healthy human PBMCs ± `IFN-α` stimulation (verified by canonical interferon marker `ISG15`: `0.67–0.97` Control vs `3.83–4.11` `IFN-α`).

### 2.2 Virtual-Cell Inference (`google/cellgemma-e4b`)
All inference followed strict model-card rules: exact turn wrapper (`<bos><|turn>user\n...<turn|>\n<|turn>model\n`, `add_special_tokens=False`), `temperature=0.7`, official `kg_sentences.json` for CRISPR/cytokines, canonical SMILES + $\mu$M concentrations for small molecules, and domain-matched official pretrained `ExpressionDecoder` weights (`dong` for PBMCs, `tahoe` for `A549`, `k562` for `K562`).

### 2.3 Pure Per-Sample Rank Aging Clock (`OneK1KRankPBMCClock`)
For any expression profile $x \in \mathbb{R}^G$, we compute fractional average ranks $r_g = \text{rank}(x_g) / G \in [0, 1]$ and fit regularized Ridge regression (`RidgeCV`, $\alpha \in [10^{-1}, 10^3]$) **directly on $r$ without `StandardScaler`**. Because $r_g$ is strictly bounded in $[0, 1]$ and invariant to any monotonic library-size or sequencing-depth scaling, single-gene OOD spikes and scRNA→bulk dropout shifts cannot trigger inverse-variance explosions.

---

## 3. Results

### 3.1 Study 1–3: 250-Run Statistical Power & 4-Clock OOD Explosion Audit (Figures 1–5)
Across 10 held-out aged OneK1K donors (5M/5F, ages $\ge 70$) × 5 stochastic replicates × 5 perturbations (`MTOR_KD`, `Spermidine`, `IL1RN`, `IL6`, `TXNIP_KD`):
* **`Linear StandardScaler + Ridge`** ($r = 0.824$ in-cohort) exploded by $>10\text{ yrs}$ on **54.0% (135/250)** of runs, with peak hallucinations of **238.3 yrs** (`IL6`) and **183.6 yrs** (`Spermidine`).
* **Rank-normalized Ridge** reduced $>10\text{ yr}$ explosions **135×** to **0.4% (1/250; 0.0% on 4/5 treatments)**.
* **`MTOR_KD`** significantly reduced biological age vs. `IL6` across calibrated clocks (**$-0.116\text{ yrs}$** vs $+0.116\text{ yrs}$ on Peters, paired donor **$p = 0.0011$**; Pasta $p = 0.0072$; **100% safety pass**). **`Spermidine`** also reached significance on Peters (**$p = 0.0288$** vs `IL6`).

### 3.2 Study 6: Zero-Retraining External Cross-Cohort (`GSE193141`) & Wet-Lab (`GSE72502`) Validation (Figure 8)
Removing `StandardScaler` from `OneK1KRankPBMCClock` improved 5-fold OOF `OneK1K` accuracy to **$r = 0.8330$, $\text{MAE} = 7.23\text{ yrs}$** and achieved **SOTA zero-shot scRNA → bulk RNA-seq transfer** on `GSE193141` ($n = 159$):
* **`OneK1KRankPBMCClock` (Ours):** **$r = 0.7769$ ($p = 2.36 \times 10^{-33}$), $\text{MAE} = 10.45\text{ yrs}$**, range `[28.1, 75.9]` yrs.
* **`Pasta`:** $r = 0.7456$ ($p = 1.79 \times 10^{-29}$), relative scale `[-122.1, 5.8]`.
* **`Biolearn Peters`:** $r = 0.5275$ ($p = 9.10 \times 10^{-13}$), $\text{MAE} = 17.07\text{ yrs}$.
* **`Linear Ridge`:** $r = 0.3980$, collapsed $\text{MAE} = 117.34\text{ yrs}$, range `[-39.0, 434.8]` yrs.

On real wet-lab `IFN-α`-stimulated human PBMCs (`GSE72502`), `Linear Ridge` exploded to **`-268.0` to `-60.9` yrs**, whereas `OneK1KRankPBMCClock` remained strictly calibrated (`53.2`–`76.4` yrs).

### 3.3 Studies 4 & 5: Genome Stability, Mutation-Cascade Prevention & Dividing Cell-Line Screen (Figures 6–7)
Across all 981 real OneK1K donors, **`DDR_Stress_Alarm`** (`CDKN1A`, `GADD45A/B`, `MDM2`, `DDB2`, `XPC`, `BAX`, `SESN1/2`) rose sharply with chronological age (**$r = +0.309, p = 3.3 \times 10^{-23}$**), while **`MMR_BER_MutPrev`** declined ($r = -0.065, p = 0.043$).
* **Aged PBMCs (Study 4, 14 perturbations × 5 donors):** `IFNG` (`-0.058`), `TP53_KD` (`-0.049`), `IL6` (`-0.020`), and `SIRT6_KD` (`+0.251 yrs` Peters) drove severe instability/stress; **`Nicotinamide` (10 μM)** boosted `MMR_BER` **8×**, while **`Rapamycin` (0.1 μM)** delivered the strongest dual-clock rejuvenation (`-0.124 yrs` Peters / `-5.00 yrs` Rank-Ridge)—revealing **orthogonal rejuvenation and DNA-repair axes**.
* **Dividing Human Cell Lines (Study 5, `A549` + `K562`, 200 runs):** On `K562`, all 4 positive genotoxins (`Olaparib`, `Camptothecin`, `Etoposide`, `Hydroxyurea`) plus `ATM_KD` ranked at the very bottom, while **`Sulforaphane`** (replication-fork rescue), **`Rapamycin`**, **`Metformin`**, **`Taurine`**, and **`Nicotinamide`** ranked at the top. On `A549`, `BRCA1_KD` spiked `DDR_Stress` **14×**, `Quercetin` triggered a pro-oxidant safety flag, and `Spermidine` / `Nicotinamide` led small-molecule stability.

---

## 4. Limitations & Research-Only Scope

1. All perturbation rankings are *in silico* hypotheses requiring wet-lab validation (e.g., $\gamma$H2AX foci, comet assay, bulk RNA-seq in primary aged human PBMCs).
2. `CellGemma-E4B` is a generative model with stochastic sampling variance (`temperature=0.7`); single-step perturbation outputs do not model multi-week clonal evolution or 3D tissue mechanics.
3. `OneK1KRankPBMCClock` is validated for human PBMCs/blood and should be re-benchmarked before applying to solid tissues.

---

## 5. Code & Reproducibility

All code, trained weights (`results/onek1k_rank_pbmc_clock.npz`), CSV tables, automated `pytest` tests (`tests/`), and Figures 1–8 are publicly available under Apache 2.0 at **https://github.com/edmundman/cellgemma-age**.
