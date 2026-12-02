"""Scoring engine for CellGemma-Age:
- Cohort-anchored Biolearn Peters (2015) Transcriptomic Aging Clock
- Senomorphic (SASP) & senescence marker shifts
- Safety / oncogene / apoptosis gate
- PBMC lineage-identity preservation
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from biolearn.model_gallery import ModelGallery

SASP_GENES = ["IL6", "IL1B", "CXCL8", "MMP3", "CCL2", "TNF", "CDKN1A", "CDKN2A"]
SAFETY_GENES = ["MYC", "POU5F1", "NANOG", "SOX2", "KLF4", "TP53", "CASP3", "BAX"]
PBMC_IDENTITY_GENES = [
    "CD3D", "CD3E", "CD4", "CD8A",       # T cells
    "CD14", "LYZ", "S100A8", "FCGR3A",   # Monocytes
    "MS4A1", "CD79A", "CD79B",           # B cells
    "NKG7", "GNLY", "KLRD1",             # NK cells
]


class CohortAnchoredTranscriptomicClock:
    """Wraps Biolearn's TranscriptomicPredictionModel (Peters et al. 2015, Blood)
    with deterministic cohort-anchored quantile normalization and probe centering.

    Why cohort-anchored?
    Biolearn's `preprocess_rna` quantile-normalizes across columns and centers each
    gene across the passed matrix. Fitting the quantile reference and gene means on
    the unperturbed healthy PBMC cohort (OneK1K) allows scoring individual perturbed
    profiles without single-sample centering collapse.
    """

    def __init__(self):
        gallery = ModelGallery()
        model = gallery.get("TranscriptomicPredictionModel", imputation_method="none")
        coef_df = model.coefficients.copy()
        coef_col = "CoefficientTraining" if "CoefficientTraining" in coef_df.columns else "Weight"
        coef_df.index = coef_df.index.astype(str).str.upper()
        # Deduplicate uppercase gene symbols if any exist (keep first)
        coef_df = coef_df[~coef_df.index.duplicated(keep="first")]
        self.weights: pd.Series = coef_df[coef_col].astype(np.float64)
        self.intercept: float = 55.808884324
        self.ref_genes: list[str] | None = None
        self.ref_quantiles: np.ndarray | None = None
        self.ref_gene_means: np.ndarray | None = None

    def fit_reference(self, expr_log1p_df: pd.DataFrame) -> pd.Series:
        """Fit quantile target & probe means on unperturbed donor profiles.

        Args:
            expr_log1p_df: DataFrame of shape (n_genes, n_donors) with uppercase HGNC
                gene symbols as index and log1p-normalized expression values.

        Returns:
            Series of predicted transcriptomic ages (indexed by donor_id).
        """
        df = expr_log1p_df.copy()
        df.index = df.index.astype(str).str.upper()
        common_genes = [g for g in df.index if g in self.weights.index]
        sub = df.loc[common_genes]
        # Convert log1p back to linear counts-per-10k scale before quantile norm + log2(x+1)
        linear = np.expm1(np.maximum(sub.to_numpy(dtype=np.float64), 0.0))

        # Exact quantile normalization across reference donors
        sort_idx = np.argsort(linear, axis=0)
        sorted_vals = np.take_along_axis(linear, sort_idx, axis=0)
        ref_quantiles = sorted_vals.mean(axis=1)

        qnorm = np.empty_like(linear)
        for col in range(linear.shape[1]):
            qnorm[sort_idx[:, col], col] = ref_quantiles

        log2_mat = np.log2(qnorm + 1.0)
        gene_means = log2_mat.mean(axis=1, keepdims=True)
        probe_centered = log2_mat - gene_means
        sample_centered = probe_centered - probe_centered.mean(axis=0, keepdims=True)

        self.ref_genes = common_genes
        self.ref_quantiles = ref_quantiles
        self.ref_gene_means = gene_means.ravel()

        w = self.weights.loc[common_genes].to_numpy(dtype=np.float64)
        preds = (sample_centered.T @ w) + self.intercept
        return pd.Series(preds, index=df.columns, name="predicted_age")

    def predict_one(self, expr_log1p: np.ndarray, genes: list[str]) -> float:
        """Score a single profile (baseline or perturbed) against the fitted cohort reference."""
        assert self.ref_genes is not None, "Call fit_reference() first."
        gene_to_idx = {g.upper(): i for i, g in enumerate(genes)}
        vec = np.array([expr_log1p[gene_to_idx[g]] if g in gene_to_idx else 0.0 for g in self.ref_genes], dtype=np.float64)
        linear = np.expm1(np.maximum(vec, 0.0))

        order = np.argsort(linear)
        qnorm = np.empty_like(linear)
        qnorm[order] = self.ref_quantiles

        log2_vec = np.log2(qnorm + 1.0)
        probe_centered = log2_vec - self.ref_gene_means
        sample_centered = probe_centered - probe_centered.mean()

        w = self.weights.loc[self.ref_genes].to_numpy(dtype=np.float64)
        return float(np.dot(sample_centered, w) + self.intercept)


def compute_sasp_metrics(lfc: np.ndarray, gene_to_idx: dict[str, int]) -> dict:
    per_gene = {g: float(lfc[gene_to_idx[g]]) for g in SASP_GENES if g in gene_to_idx}
    mean_sasp = float(np.mean(list(per_gene.values()))) if per_gene else 0.0
    return {"mean_sasp_lfc": mean_sasp, "per_gene": per_gene}


def compute_safety_audit(lfc: np.ndarray, gene_to_idx: dict[str, int], lfc_threshold: float = 0.5) -> dict:
    per_gene = {g: float(lfc[gene_to_idx[g]]) for g in SAFETY_GENES if g in gene_to_idx}
    violations = [g for g, v in per_gene.items() if v > lfc_threshold]
    penalty = float(sum(max(0.0, v - lfc_threshold) for v in per_gene.values()))
    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "penalty": penalty,
        "per_gene": per_gene,
    }


def compute_identity_preservation(
    baseline_expr: np.ndarray,
    predicted_expr: np.ndarray,
    gene_to_idx: dict[str, int],
) -> float:
    idxs = [gene_to_idx[g] for g in PBMC_IDENTITY_GENES if g in gene_to_idx]
    if not idxs:
        return 1.0
    a = baseline_expr[idxs].astype(np.float64)
    b = predicted_expr[idxs].astype(np.float64)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 1.0
    return float(np.dot(a, b) / denom)
