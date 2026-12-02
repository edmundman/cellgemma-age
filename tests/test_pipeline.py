"""Tier 1 Engineering & Pipeline Integrity Tests for CellGemma-Age."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path("/mnt/samsung/cellgemma-age/src")))

from phase1_screen import PREAMBLE, build_prompt, parse_genes, top_genes
from scoring import (
    CohortAnchoredTranscriptomicClock,
    compute_identity_preservation,
    compute_safety_audit,
    compute_sasp_metrics,
)


def test_parse_genes_preserves_order_and_drops_oov():
    gene_to_idx = {"IFNG": 0, "CD74": 1, "S100A9": 2, "IL10": 3}
    text = "+CD74 +FAKEGENE +IFNG -S100A9 -BOGUS -IL10 random_tok"
    up, down, dropped = parse_genes(text, gene_to_idx)
    assert up == ["CD74", "IFNG"]
    assert down == ["S100A9", "IL10"]
    assert dropped == 2


def test_prompt_section_order_and_top_genes():
    genes = ["A", "B", "C", "D"]
    ctrl = np.array([0.0, 3.2, 1.1, 5.0], dtype=np.float32)
    base = np.array([2.0, 0.0, 4.5, 1.0], dtype=np.float32)
    prompt = build_prompt("IFNG test sentence", genes, ctrl, base)
    assert prompt.startswith(PREAMBLE)
    assert prompt.index("IFNG test sentence") < prompt.index("\n\nSource:")
    assert prompt.index("\n\nSource:") < prompt.index("\n\nMean Global prediction:")
    assert prompt.index("\n\nMean Global prediction:") < prompt.index("\nTarget:")
    assert top_genes(ctrl, genes) == "D B C"
    assert top_genes(base, genes) == "C A D"


def test_safety_and_identity_gates():
    genes = ["MYC", "TP53", "CD3D", "CD14", "IL6", "CXCL8"]
    g2i = {g: i for i, g in enumerate(genes)}
    lfc_safe = np.array([0.1, 0.05, 0.0, 0.0, -0.3, -0.4], dtype=np.float32)
    audit = compute_safety_audit(lfc_safe, g2i)
    assert audit["passed"] is True
    assert audit["violations"] == []

    lfc_bad = np.array([0.85, 0.05, 0.0, 0.0, -0.3, -0.4], dtype=np.float32)
    audit_bad = compute_safety_audit(lfc_bad, g2i)
    assert audit_bad["passed"] is False
    assert audit_bad["violations"] == ["MYC"]
    assert audit_bad["penalty"] == pytest.approx(0.35, abs=1e-5)

    sasp = compute_sasp_metrics(lfc_safe, g2i)
    assert sasp["mean_sasp_lfc"] == pytest.approx(-0.35, abs=1e-5)

    base = np.array([1.0, 1.0, 3.0, 2.0, 1.0, 1.0], dtype=np.float32)
    same = compute_identity_preservation(base, base, g2i)
    assert same == pytest.approx(1.0, abs=1e-6)


def test_cohort_anchored_clock_determinism_on_onek1k():
    npz_path = Path("/mnt/samsung/cellgemma-age/data/onek1k_pseudobulk_dong.npz")
    if not npz_path.exists():
        pytest.skip("OneK1K pseudobulk not built yet")
    z = np.load(npz_path, allow_pickle=False)
    genes = z["genes"].tolist()
    donors = z["donors"].tolist()
    expr_df = pd.DataFrame(z["expr"], index=genes, columns=donors)
    clock = CohortAnchoredTranscriptomicClock()
    batch_preds = clock.fit_reference(expr_df)
    for d in donors[:5]:
        single = clock.predict_one(expr_df[d].to_numpy(), genes)
        assert single == pytest.approx(float(batch_preds[d]), abs=1e-5)
