"""Tri-Clock Consensus Aging Engine for CellGemma-Age Study 2.

Combines three orthogonal transcriptomic aging clocks in pure Python:
1. Biolearn Peters (2015) Whole-Blood Clock (cohort-anchored, 10,115 genes)
2. Pasta (Salignon et al., Adv. Science) Multi-Tissue Age-Shift Clock (per-sample rank-norm, 7,636 matched genes)
3. OneK1K-PBMC Ridge Single-Cell Clock (trained strictly on 976 non-test OneK1K donors, zero leakage)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scoring import CohortAnchoredTranscriptomicClock

PASTA_WEIGHTS_PATH = Path("/mnt/samsung/cellgemma-age/data/pasta/pasta_weights.npz")


class PastaAgeShiftClock:
    """Exact pure-Python implementation of Pasta (Salignon et al., Adv. Science)."""

    def __init__(self, weights_path: Path = PASTA_WEIGHTS_PATH):
        z = np.load(weights_path, allow_pickle=False)
        self.hgnc_symbols: list[str] = [str(x).upper() for x in z["hgnc_symbols"]]
        self.weights: np.ndarray = z["weights"].astype(np.float64)
        self.a0: float = float(z["a0"][0])
        self.beta_pasta: float = float(z["beta_pasta"][0])
        self._cached_map_genes: tuple[str, ...] | None = None
        self._cached_idx: np.ndarray | None = None

    def _get_mapping(self, genes: list[str]) -> np.ndarray:
        key = tuple(genes)
        if self._cached_map_genes != key:
            g2i = {g.upper(): i for i, g in enumerate(genes)}
            self._cached_idx = np.array([g2i.get(h, -1) for h in self.hgnc_symbols], dtype=np.int64)
            self._cached_map_genes = key
        return self._cached_idx

    def predict_one(self, expr_log1p: np.ndarray, genes: list[str]) -> float:
        idx = self._get_mapping(genes)
        vec = np.full(len(self.hgnc_symbols), np.nan, dtype=np.float64)
        valid = idx >= 0
        vec[valid] = expr_log1p[idx[valid]]
        med = float(np.nanmedian(vec))
        vec[np.isnan(vec)] = med
        ranks = stats.rankdata(vec, method="average")
        return float((np.dot(ranks, self.weights) + self.a0) * self.beta_pasta)

    def predict_df(self, expr_df: pd.DataFrame) -> pd.Series:
        genes = [str(g).upper() for g in expr_df.index]
        mat = expr_df.to_numpy(dtype=np.float64)
        preds = [self.predict_one(mat[:, j], genes) for j in range(mat.shape[1])]
        return pd.Series(preds, index=expr_df.columns, name="pasta_age")


class OneK1KPBMCRidgeClock:
    """Single-cell PBMC chronological age clock trained strictly on held-out OneK1K donors."""

    def __init__(self):
        self.model = None
        self.genes: list[str] | None = None

    def fit(self, expr_df: pd.DataFrame, meta_df: pd.DataFrame, exclude_donors: set[str] | None = None):
        exclude = exclude_donors or set()
        self.genes = [str(g).upper() for g in expr_df.index]
        keep_meta = meta_df[~meta_df["donor_id"].astype(str).isin(exclude)].dropna(subset=["age_years"])
        train_donors = keep_meta["donor_id"].astype(str).tolist()
        X = expr_df[train_donors].to_numpy(dtype=np.float64).T
        y = keep_meta["age_years"].to_numpy(dtype=np.float64)
        self.model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(2, 5, 13)))
        self.model.fit(X, y)
        return self

    def predict_one(self, expr_log1p: np.ndarray, genes: list[str]) -> float:
        assert self.model is not None and self.genes is not None
        if genes == self.genes:
            vec = expr_log1p.astype(np.float64)
        else:
            g2i = {g.upper(): i for i, g in enumerate(genes)}
            vec = np.array([expr_log1p[g2i[g]] if g in g2i else 0.0 for g in self.genes], dtype=np.float64)
        return float(self.model.predict(vec.reshape(1, -1))[0])


class TriClockEngine:
    """Unified wrapper scoring every cell on all 3 orthogonal aging clocks."""

    def __init__(self, expr_df: pd.DataFrame, meta_df: pd.DataFrame, test_donors: set[str]):
        self.peters = CohortAnchoredTranscriptomicClock()
        peters_all = self.peters.fit_reference(expr_df)
        self.pasta = PastaAgeShiftClock()
        pasta_all = self.pasta.predict_df(expr_df)
        self.onek1k = OneK1KPBMCRidgeClock().fit(expr_df, meta_df, exclude_donors=test_donors)
        genes = list(expr_df.index)
        onek1k_all = pd.Series(
            [self.onek1k.predict_one(expr_df[c].to_numpy(), genes) for c in expr_df.columns],
            index=expr_df.columns,
        )
        self.sd_peters = float(peters_all.std(ddof=1))
        self.sd_pasta = float(pasta_all.std(ddof=1))
        self.sd_onek1k = float(onek1k_all.std(ddof=1))

    def score(self, expr_log1p: np.ndarray, genes: list[str]) -> dict[str, float]:
        return {
            "peters": self.peters.predict_one(expr_log1p, genes),
            "pasta": self.pasta.predict_one(expr_log1p, genes),
            "onek1k": self.onek1k.predict_one(expr_log1p, genes),
        }

    def delta(self, base_scores: dict[str, float], pred_scores: dict[str, float]) -> dict[str, float]:
        d_peters = pred_scores["peters"] - base_scores["peters"]
        d_pasta = pred_scores["pasta"] - base_scores["pasta"]
        d_onek1k = pred_scores["onek1k"] - base_scores["onek1k"]
        z_peters = d_peters / self.sd_peters
        z_pasta = d_pasta / self.sd_pasta
        z_onek1k = d_onek1k / self.sd_onek1k
        consensus_z = float((z_peters + z_pasta + z_onek1k) / 3.0)
        clocks_agree_younger = int((d_peters < 0) + (d_pasta < 0) + (d_onek1k < 0))
        return {
            "delta_peters": float(d_peters),
            "delta_pasta": float(d_pasta),
            "delta_onek1k": float(d_onek1k),
            "z_peters": float(z_peters),
            "z_pasta": float(z_pasta),
            "z_onek1k": float(z_onek1k),
            "consensus_z": consensus_z,
            "clocks_agree_younger": clocks_agree_younger,
        }
