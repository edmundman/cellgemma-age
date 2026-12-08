"""Automated pytest suite verifying Biolearn-compatible OneK1KRankPBMCClock."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import stats

from biolearn_rank_clock import OneK1KRankPBMCClock


def test_biolearn_geodata_interface_and_scale_invariance():
    clock = OneK1KRankPBMCClock.from_npz()
    rng = np.random.default_rng(7)
    raw = pd.DataFrame(
        rng.exponential(scale=1.5, size=(len(clock.genes), 4)),
        index=clock.genes,
        columns=["S1", "S2", "S3", "S4"],
    )
    geo = SimpleNamespace(rna=raw)
    out1 = clock.predict(geo)
    assert list(out1.columns) == ["Predicted"]
    assert list(out1.index) == ["S1", "S2", "S3", "S4"]

    # Strict monotonic scale invariance: multiplying counts by 1000x must produce IDENTICAL ages!
    out_scaled = clock.predict(SimpleNamespace(rna=raw * 1000.0))
    np.testing.assert_allclose(out1["Predicted"].to_numpy(), out_scaled["Predicted"].to_numpy(), atol=1e-9)


def test_single_gene_spike_cannot_explode_clock():
    clock = OneK1KRankPBMCClock.from_npz()
    rng = np.random.default_rng(42)
    base = pd.DataFrame(rng.exponential(scale=1.0, size=(len(clock.genes), 1)), index=clock.genes, columns=["D1"])
    age_base = float(clock.predict(base).iloc[0, 0])

    # Inject a 1,000,000x OOD spike into known linear-clock leverage bombs (BCAR1, C1QL1, GPNMB)
    spiked = base.copy()
    for bomb in ("BCAR1", "C1QL1", "GPNMB"):
        if bomb in spiked.index:
            spiked.loc[bomb, "D1"] = 1e6
    age_spiked = float(clock.predict(spiked).iloc[0, 0])
    assert abs(age_spiked - age_base) < 2.0, f"Rank clock exploded by {age_spiked - age_base:.2f} yrs!"


def test_external_gse193141_sota_regression_gate():
    preds_csv = Path("/mnt/samsung/cellgemma-age/results/study6_external_gse193141_preds.csv")
    if not preds_csv.exists():
        return
    df = pd.read_csv(preds_csv)
    r, p = stats.pearsonr(df["age_years"], df["pred_rank_ridge"])
    mae = float(np.mean(np.abs(df["age_years"] - df["pred_rank_ridge"])))
    assert r > 0.75, f"External GSE193141 r dropped to {r:.4f}"
    assert mae < 12.0, f"External GSE193141 MAE rose to {mae:.2f}"
