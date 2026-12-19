"""Helpers estatísticos compartilhados pelos merges do pipeline PRL 132, 041901."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Dict, Optional, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np

from analysis.common.statistics.bootstrap import bootstrap_r152
from analysis.common.statistics.uncertainties import effective_sample_size

PT_MIN_ARR = np.logspace(np.log10(2.0), np.log10(60.0), 100)


def compute_profile_stats(merged: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calcula perfil <pT_lead> vs pT_Z usando N_eff = (sum w)^2 / sum w^2 quando disponível."""
    sumw = np.asarray(merged["fig2_sumw"], dtype=float)
    sumw2 = np.asarray(merged["fig2_sumw2"], dtype=float) if "fig2_sumw2" in merged else None
    sumwpt = np.asarray(merged["fig2_sumwpT"], dtype=float)
    sumwpt2 = np.asarray(merged["fig2_sumwpT2"], dtype=float)
    bins = np.asarray(merged["bins_ptz"], dtype=float)

    centers = 0.5 * (bins[:-1] + bins[1:])
    means = np.full_like(centers, np.nan)
    errs = np.full_like(centers, np.nan)

    mask = sumw > 0
    means[mask] = sumwpt[mask] / sumw[mask]
    var = (sumwpt2[mask] / sumw[mask]) - means[mask] ** 2

    if sumw2 is not None and np.any(sumw2[mask] > 0):
        neff = np.array([effective_sample_size(sw, sw2) for sw, sw2 in zip(sumw[mask], sumw2[mask])])
        valid = neff > 0
        e_vals = np.full_like(neff, np.nan)
        e_vals[valid] = np.sqrt(np.maximum(var[valid], 0.0) / neff[valid])
        errs[mask] = e_vals
    else:
        print("[AVISO] fig2_sumw2 ausente (parcial legado): usando sumw em vez de N_eff no perfil.")
        errs[mask] = np.sqrt(np.maximum(var, 0.0) / sumw[mask])

    return centers, means, errs


def compute_cumulative_stats(
    bins_ptj: np.ndarray,
    sumw: np.ndarray,
    sumw2: np.ndarray,
    norm: float,
    cum_sumw: Optional[np.ndarray] = None,
    cum_sumw2: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calcula espectro cumulativo <n(pT > pt_min)>.

    Usa `cum_sumw` / `cum_sumw2` por evento (sum (w*n)^2) quando disponíveis;
    caso contrário faz fallback para os histogramas binados.
    """
    y_vals = np.zeros_like(PT_MIN_ARR)
    y_errs = np.zeros_like(PT_MIN_ARR)
    if norm <= 0:
        return PT_MIN_ARR, y_vals, y_errs

    if cum_sumw is not None and cum_sumw2 is not None and np.any(cum_sumw > 0):
        y_vals = np.asarray(cum_sumw, dtype=float) / norm
        y_errs = np.sqrt(np.maximum(np.asarray(cum_sumw2, dtype=float), 0.0)) / norm
        return PT_MIN_ARR, y_vals, y_errs

    for i, pt_min in enumerate(PT_MIN_ARR):
        idx = int(np.searchsorted(bins_ptj, pt_min, side="left"))
        if idx < len(sumw):
            y_vals[i] = float(np.sum(sumw[idx:])) / norm
            y_errs[i] = float(np.sqrt(np.sum(sumw2[idx:]))) / norm
    return PT_MIN_ARR, y_vals, y_errs


def compute_r152_with_cov(
    m_on: Dict[str, Any],
    m_off: Dict[str, Any],
    pure_2: np.ndarray,
    err_pure_2: np.ndarray,
    pure_15: np.ndarray,
    err_pure_15: np.ndarray,
    nboot: int = 500,
    seed: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Calcula r_15/2 protegendo pure_15==0 e usando bootstrap correlacionado por job quando disponível."""
    r15_2 = np.full_like(pure_2, np.nan, dtype=float)
    err_r15_2 = np.full_like(pure_2, np.nan, dtype=float)

    has_jobs = (
        "jobs_n3" in m_on
        and "jobs_n4" in m_on
        and "jobs_n3" in m_off
        and "jobs_n4" in m_off
        and len(m_on["jobs_norm3"]) >= 3
        and len(m_off["jobs_norm3"]) >= 3
    )
    if has_jobs:
        on_dict = {
            "S2": np.asarray(m_on["jobs_n3"], dtype=float),
            "N2": np.asarray(m_on["jobs_norm3"], dtype=float),
            "S15": np.asarray(m_on["jobs_n4"], dtype=float),
            "N15": np.asarray(m_on["jobs_norm4"], dtype=float),
        }
        off_dict = {
            "S2": np.asarray(m_off["jobs_n3"], dtype=float),
            "N2": np.asarray(m_off["jobs_norm3"], dtype=float),
            "S15": np.asarray(m_off["jobs_n4"], dtype=float),
            "N15": np.asarray(m_off["jobs_norm4"], dtype=float),
        }
        r0, _n2, _n15, R_boot, _a2, _a15 = bootstrap_r152(on_dict, off_dict, B=nboot, seed=seed)
        err_boot = np.nanstd(R_boot, axis=0, ddof=1)
        valid = np.isfinite(r0) & (pure_2 > 0) & (pure_15 > 0)
        r15_2[valid] = r0[valid]
        err_r15_2[valid] = err_boot[valid]
        return r15_2, err_r15_2

    mask_r = (pure_2 > 0) & (pure_15 > 0)
    r15_2[mask_r] = pure_15[mask_r] / pure_2[mask_r]
    err_r15_2[mask_r] = np.abs(r15_2[mask_r]) * np.sqrt(
        (err_pure_15[mask_r] / pure_15[mask_r]) ** 2 + (err_pure_2[mask_r] / pure_2[mask_r]) ** 2
    )
    return r15_2, err_r15_2
