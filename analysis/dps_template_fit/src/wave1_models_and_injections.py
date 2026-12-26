#!/usr/bin/env python3
"""
wave1_models_and_injections.py

Onda 1 — Comparacao rigorosa dos Modelos 0, A, B, C (Secao 5),
protocolo anti-diluicao de chi2 + IRLS, Injection Tipo 1 com pseudo_on
corrigido + toys independentes (Secao 6), e Injection Tipo 2 com 3 proxies
de `rest` + separacao Camada I/II (Secao 7).

Uso:
  python3 -m analysis.dps_template_fit.src.wave1_models_and_injections \
      --npz <merged_v2.npz> \
      [--truth-dir <dir_cat_txt>] \
      --outdir results/campaigns/campaign_009_model_validation/models_injections \
      --seed 20260402 --n-splits 25 --n-toys 500
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.stats import chi2 as chi2dist, kstest

from analysis.common.io.onoff_common import EDGES, NB, NJMAX
from analysis.dps_template_fit.src.closure_test import StackJobs
from analysis.dps_template_fit.src.fit_fdps import Jobs, nsel, pval, rate_fit_joint, shape_fit, solve_chi2

OBS_SETS = [
    ("dptrel",),
    ("ds",),
    ("dphijj",),
    ("dptrel", "ds"),
    ("dptrel", "ds", "dphijj"),
]


def _rebin2(arr: np.ndarray) -> np.ndarray:
    """Rebinning exato 2-a-2 sobre o eixo final (NB=10 -> NB=5)."""
    if arr.shape[-1] % 2 != 0:
        return arr
    return arr[..., 0::2] + arr[..., 1::2]


def _extract_shape_jk(jb: Any, obs: Sequence[str], sel: str, cut: str, rebin2: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Retorna (p_full, p_jk_matrix (J, dim), cov_jk)."""
    tot_parts = []
    jk_parts = []
    for o in obs:
        h_stk = jb.stk[f"h_{o}_{sel}_{cut}"][:, 0, 1:-1]
        if rebin2:
            h_stk = _rebin2(h_stk)
        h_tot = h_stk.sum(0)
        s_tot = h_tot.sum()
        tot_parts.append(h_tot / s_tot if s_tot > 0 else np.zeros_like(h_tot))
        if jb.J >= 3:
            h_jk = h_tot[None, :] - h_stk
            s_jk = h_jk.sum(1, keepdims=True)
            with np.errstate(divide="ignore", invalid="ignore"):
                jk_parts.append(np.where(s_jk > 0, h_jk / s_jk, 0.0))
    p = np.concatenate(tot_parts)
    if jb.J >= 3:
        P_jk = np.hstack(jk_parts)
        dev = P_jk - P_jk.mean(0)
        cov = (jb.J - 1) / jb.J * (dev.T @ dev)
    else:
        P_jk = np.zeros((0, len(p)))
        cov = np.zeros((len(p), len(p)))
    return p, P_jk, cov


def _cross_cov_jk(P_a: np.ndarray, P_b: np.ndarray) -> np.ndarray:
    """Covariancia cruzada JK entre dois vetores sobre os mesmos J jobs."""
    if len(P_a) < 3 or len(P_a) != len(P_b):
        return np.zeros((P_a.shape[1], P_b.shape[1])) if P_a.ndim == 2 and P_b.ndim == 2 else np.zeros((0, 0))
    j_cnt = len(P_a)
    da = P_a - P_a.mean(0)
    db = P_b - P_b.mean(0)
    return (j_cnt - 1) / j_cnt * (da.T @ db)


def _keep_indices(vecs: Sequence[np.ndarray], nb_each: int) -> np.ndarray:
    n_obs = len(vecs[0]) // nb_each
    s = np.sum(np.abs(np.vstack(vecs)), axis=0)
    keep = []
    for k in range(n_obs):
        ids = [i for i in range(k * nb_each, (k + 1) * nb_each) if s[i] > 0]
        if len(ids) > 1:
            keep.extend(ids[:-1])
    return np.array(keep, dtype=int)


def _solve_pd(r: np.ndarray, C: np.ndarray) -> float:
    try:
        return float(r @ np.linalg.solve(C, r))
    except np.linalg.LinAlgError:
        return 1e30


def _profile_1d(chi2_fn, lo: float, hi: float) -> Tuple[float, Optional[float], Optional[float], float]:
    res = minimize_scalar(chi2_fn, bounds=(lo, hi), method="bounded", options={"xatol": 1e-10 * max(hi - lo, 1e-6)})
    x0, m0 = float(res.x), float(res.fun)
    for xb in (lo, hi):
        val = float(chi2_fn(xb))
        if val < m0:
            x0, m0 = float(xb), val
    h = lambda x: float(chi2_fn(x)) - m0 - 1.0
    el = eh = None
    try:
        if x0 > lo and h(lo) > 0:
            el = x0 - brentq(h, lo, x0)
    except ValueError:
        pass
    try:
        if x0 < hi and h(hi) > 0:
            eh = brentq(h, x0, hi) - x0
    except ValueError:
        pass
    return x0, el, eh, m0


def fit_model_0_or_a(
    pon: np.ndarray, Con: np.ndarray,
    pbg: np.ndarray, Cbg: np.ndarray,
    pmix: np.ndarray, Cmix: np.ndarray,
    keep: np.ndarray,
    f0: float, T: float, r_on: float,
) -> Dict[str, Any]:
    """Ajuste 1D de forma para Modelo 0 (OFF+MIX) ou Modelo A (sps01+MIX)."""
    pon_k, pbg_k, pm_k = pon[keep], pbg[keep], pmix[keep]
    Con_k = Con[np.ix_(keep, keep)]
    Cbg_k = Cbg[np.ix_(keep, keep)]
    Cm_k = Cmix[np.ix_(keep, keep)]

    def chi2f(f: float) -> float:
        r = pon_k - (1.0 - f) * pbg_k - f * pm_k
        C = Con_k + ((1.0 - f) ** 2) * Cbg_k + (f ** 2) * Cm_k
        return _solve_pd(r, C)

    f, el, eh, c2 = _profile_1d(chi2f, 0.0, 1.0)
    nd = max(len(keep) - 1, 1)
    C_opt = Con_k + ((1.0 - f) ** 2) * Cbg_k + (f ** 2) * Cm_k
    bg_share = float(np.median(((1.0 - f) ** 2 * np.diag(Cbg_k)) / np.maximum(np.diag(C_opt), 1e-30)))

    # IRLS iterativo: fixa covariancia no ponto e atualiza ate |Delta f| < 1e-6
    f_irls = f
    for _ in range(15):
        Cf = Con_k + ((1.0 - f_irls) ** 2) * Cbg_k + (f_irls ** 2) * Cm_k
        d_vec = pm_k - pbg_k
        y_vec = pon_k - pbg_k
        try:
            W_d = np.linalg.solve(Cf, d_vec)
            f_new = float(np.clip((d_vec @ np.linalg.solve(Cf, y_vec)) / max(d_vec @ W_d, 1e-30), 0.0, 1.0))
        except np.linalg.LinAlgError:
            break
        if abs(f_new - f_irls) < 1e-6:
            f_irls = f_new
            break
        f_irls = f_new

    seff = float(f0 * T / (f * r_on)) if f > 0 and r_on > 0 and T > 0 else float("inf")
    return {
        "f": float(f), "el": el, "eh": eh,
        "chi2": float(c2), "ndof": int(nd), "p": pval(c2, nd),
        "sigma_eff": seff,
        "f_irls": float(f_irls),
        "bg_var_share_median": bg_share,
        "on_boundary": bool(f < 1e-4 or f > 1.0 - 1e-4),
    }


def fit_model_b(
    pon: np.ndarray, Con: np.ndarray,
    ps0: np.ndarray, C00: np.ndarray,
    ps1: np.ndarray, C11: np.ndarray, C01: np.ndarray,
    pmix: np.ndarray, Cm: np.ndarray,
    keep: np.ndarray,
    f0: float, T: float, r_on: float,
    alpha_mc: float,
) -> Dict[str, Any]:
    """Modelo B: (1-f_DPS)*T_sps + f_DPS*[alpha*T_sdps + (1-alpha)*T_MIX] nos 4 regimes de alpha."""
    pon_k, p0_k, p1_k, pm_k = pon[keep], ps0[keep], ps1[keep], pmix[keep]
    Con_k = Con[np.ix_(keep, keep)]
    C00_k = C00[np.ix_(keep, keep)]
    C11_k = C11[np.ix_(keep, keep)]
    C01_k = C01[np.ix_(keep, keep)]
    Cm_k = Cm[np.ix_(keep, keep)]

    def _cq(f_dps: float, alpha: float) -> Tuple[np.ndarray, np.ndarray]:
        w0 = 1.0 - f_dps
        w1 = f_dps * alpha
        w2 = f_dps * (1.0 - alpha)
        r = pon_k - (w0 * p0_k + w1 * p1_k + w2 * pm_k)
        C = Con_k + (w0 ** 2) * C00_k + (w1 ** 2) * C11_k + w0 * w1 * (C01_k + C01_k.T) + (w2 ** 2) * Cm_k
        return r, C

    def _seff_cdps(f_dps: float, alpha: float) -> float:
        denom = (1.0 - alpha) * f_dps * r_on
        return float(f0 * T / denom) if denom > 0 and T > 0 else float("inf")

    nd = max(len(keep) - 1, 1)

    # Regime 1: alpha_MC fixo
    f_fix, el_fix, eh_fix, c2_fix = _profile_1d(lambda f: _solve_pd(*_cq(f, alpha_mc)), 0.0, 1.0)
    seff_fix = _seff_cdps(f_fix, alpha_mc)

    # IRLS para Regime 1
    f_irls = f_fix
    p_sig_fix = alpha_mc * p1_k + (1.0 - alpha_mc) * pm_k
    for _ in range(15):
        _, Cf = _cq(f_irls, alpha_mc)
        d_vec = p_sig_fix - p0_k
        y_vec = pon_k - p0_k
        try:
            f_new = float(np.clip((d_vec @ np.linalg.solve(Cf, y_vec)) / max(d_vec @ np.linalg.solve(Cf, d_vec), 1e-30), 0.0, 1.0))
        except np.linalg.LinAlgError:
            break
        if abs(f_new - f_irls) < 1e-6:
            f_irls = f_new
            break
        f_irls = f_new

    _, C_opt_fix = _cq(f_fix, alpha_mc)
    bg_share = float(np.median((((1.0 - f_fix) ** 2) * np.diag(C00_k)) / np.maximum(np.diag(C_opt_fix), 1e-30)))

    # Regime 2: varredura discreta de alpha / alpha_MC
    scan = []
    for mult in (0.0, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
        a_val = float(np.clip(mult * alpha_mc, 0.0, 0.95))
        fv, _, _, cv = _profile_1d(lambda f, av=a_val: _solve_pd(*_cq(f, av)), 0.0, 1.0)
        scan.append({"mult": mult, "alpha": a_val, "f_dps": fv, "sigma_eff_cdps": _seff_cdps(fv, a_val), "chi2": cv, "p": pval(cv, nd)})

    # Regime 3: nuisance Gaussiana perfilada (sigma_alpha / alpha_MC in {0.20, 0.35, 0.50})
    nuisance = {}
    for rel_sig in (0.20, 0.35, 0.50):
        sig_a = max(rel_sig * alpha_mc, 1e-3)

        def chi2_prof(f_val: float) -> float:
            ra = minimize_scalar(
                lambda a: _solve_pd(*_cq(f_val, a)) + ((a - alpha_mc) / sig_a) ** 2,
                bounds=(0.0, 0.95), method="bounded", options={"xatol": 1e-6},
            )
            return float(ra.fun)

        fp, elp, ehp, c2p = _profile_1d(chi2_prof, 0.0, 1.0)
        ra_opt = minimize_scalar(
            lambda a: _solve_pd(*_cq(fp, a)) + ((a - alpha_mc) / sig_a) ** 2,
            bounds=(0.0, 0.95), method="bounded", options={"xatol": 1e-8},
        )
        a_opt = float(ra_opt.x)
        seff_p = _seff_cdps(fp, a_opt)
        seff_lo = _seff_cdps(fp + ehp, a_opt) if ehp is not None else None
        seff_hi = _seff_cdps(max(fp - elp, 1e-6), a_opt) if elp is not None else None
        nuisance[f"rel_{int(rel_sig * 100)}pct"] = {
            "f_dps": fp, "el": elp, "eh": ehp,
            "alpha_opt": a_opt, "sigma_alpha": sig_a,
            "sigma_eff_cdps": seff_p,
            "seff_err_dn": (seff_p - seff_lo) if seff_lo is not None else None,
            "seff_err_up": (seff_hi - seff_p) if seff_hi is not None else None,
            "chi2": c2p, "ndof": nd, "p": pval(c2p, nd),
        }

    # Regime 4: derivada numerica em torno de alpha_MC
    eps = max(0.02 * alpha_mc, 1e-3)
    a_m, a_p = max(0.0, alpha_mc - eps), min(0.95, alpha_mc + eps)
    fm, _, _, _ = _profile_1d(lambda f: _solve_pd(*_cq(f, a_m)), 0.0, 1.0)
    fp_, _, _, _ = _profile_1d(lambda f: _solve_pd(*_cq(f, a_p)), 0.0, 1.0)
    df_da = (fp_ - fm) / (a_p - a_m) if a_p > a_m else 0.0
    ds_da = (_seff_cdps(fp_, a_p) - _seff_cdps(fm, a_m)) / (a_p - a_m) if a_p > a_m else 0.0

    return {
        "alpha_MC": float(alpha_mc),
        "fixed_alpha": {
            "f_dps": f_fix, "el": el_fix, "eh": eh_fix,
            "sigma_eff_cdps": seff_fix, "chi2": c2_fix, "ndof": nd, "p": pval(c2_fix, nd),
            "f_irls": f_irls, "bg_var_share_median": bg_share,
        },
        "alpha_scan": scan,
        "nuisance_profiled": nuisance,
        "sensitivity": {"df_dps_dalpha": float(df_da), "dsigma_eff_cdps_dalpha": float(ds_da)},
    }


def fit_model_c(
    pon: np.ndarray, Con: np.ndarray,
    ps0: np.ndarray, C00: np.ndarray,
    ps1: np.ndarray, C11: np.ndarray, C01: np.ndarray,
    pmix: np.ndarray, Cm: np.ndarray,
    keep: np.ndarray,
    f0: float, T: float, r_on: float,
    chi2_b_fixed: Optional[float] = None,
) -> Dict[str, Any]:
    """Modelo C: f0_s*T_sps + f1*T_sdps + f2*T_MIX no simplex S_2 com projecao exata C_q(f1, f2)."""
    pon_k, p0_k, p1_k, pm_k = pon[keep], ps0[keep], ps1[keep], pmix[keep]
    Con_k = Con[np.ix_(keep, keep)]
    C00_k = C00[np.ix_(keep, keep)]
    C11_k = C11[np.ix_(keep, keep)]
    C01_k = C01[np.ix_(keep, keep)]
    Cm_k = Cm[np.ix_(keep, keep)]

    def _cq(f1: float, f2: float) -> Tuple[np.ndarray, np.ndarray]:
        w0 = 1.0 - f1 - f2
        r = pon_k - (w0 * p0_k + f1 * p1_k + f2 * pm_k)
        C = Con_k + (w0 ** 2) * C00_k + (f1 ** 2) * C11_k + w0 * f1 * (C01_k + C01_k.T) + (f2 ** 2) * Cm_k
        return r, C

    def _obj(x: np.ndarray) -> float:
        f1, f2 = float(x[0]), float(x[1])
        if f1 < 0.0 or f2 < 0.0 or f1 + f2 > 1.0:
            return 1e20 + 1e10 * (max(-f1, 0.0) + max(-f2, 0.0) + max(f1 + f2 - 1.0, 0.0))
        return _solve_pd(*_cq(f1, f2))

    # Multi-start no simplex S_2
    starts = [(0.1, 0.2), (0.05, 0.4), (0.2, 0.2), (0.0, 0.3), (0.3, 0.05)]
    best_x, best_c2 = (0.1, 0.2), 1e30
    cons = ({"type": "ineq", "fun": lambda x: 1.0 - x[0] - x[1]},)
    for x0 in starts:
        res = minimize(_obj, np.array(x0), method="SLSQP", bounds=[(0.0, 1.0), (0.0, 1.0)], constraints=cons, options={"ftol": 1e-10, "maxiter": 200})
        if res.fun < best_c2:
            best_c2 = float(res.fun)
            best_x = (float(np.clip(res.x[0], 0.0, 1.0)), float(np.clip(res.x[1], 0.0, 1.0)))

    f1_opt, f2_opt = best_x
    f0_opt = max(1.0 - f1_opt - f2_opt, 0.0)
    on_boundary = bool(f1_opt < 1e-4 or f2_opt < 1e-4 or f0_opt < 1e-4)

    # Fisher 2x2 e correlacao rho_12 no ponto otimo
    _, C_opt = _cq(f1_opt, f2_opt)
    d1 = p1_k - p0_k
    d2 = pm_k - p0_k
    Jmat = np.column_stack([d1, d2])
    try:
        F = Jmat.T @ np.linalg.solve(C_opt, Jmat)
        evals = np.linalg.eigvalsh(0.5 * (F + F.T))
        kappa_F = float(evals[-1] / evals[0]) if evals[0] > 0 else float("inf")
        cov_12 = np.linalg.inv(F)
        rho_12 = float(cov_12[0, 1] / np.sqrt(max(cov_12[0, 0] * cov_12[1, 1], 1e-30)))
    except np.linalg.LinAlgError:
        kappa_F, rho_12 = float("inf"), float("nan")

    # Erro perfilado Delta chi2 = 1 para f2 e f_DPS_tot = f1 + f2
    def _prof_f2(f2_val: float) -> float:
        r = minimize_scalar(lambda f1: _solve_pd(*_cq(f1, f2_val)), bounds=(0.0, max(1.0 - f2_val, 1e-8)), method="bounded")
        return float(r.fun)

    _, el2, eh2, _ = _profile_1d(_prof_f2, 0.0, 1.0)
    f_tot_opt = f1_opt + f2_opt

    def _prof_ftot(ft_val: float) -> float:
        r = minimize_scalar(lambda f2: _solve_pd(*_cq(ft_val - f2, f2)), bounds=(0.0, max(ft_val, 1e-8)), method="bounded")
        return float(r.fun)

    _, elt, eht, _ = _profile_1d(_prof_ftot, 0.0, 1.0)
    nd = max(len(keep) - 2, 1)
    seff_cdps = float(f0 * T / (f2_opt * r_on)) if f2_opt > 0 and r_on > 0 and T > 0 else float("inf")

    p_lrt = float(chi2dist.sf(max(chi2_b_fixed - best_c2, 0.0), 1)) if chi2_b_fixed is not None else float("nan")
    red_flag = bool(
        (np.isfinite(rho_12) and abs(rho_12) > 0.90)
        or (not np.isfinite(kappa_F) or kappa_F > 100.0)
        or on_boundary
        or (np.isfinite(p_lrt) and p_lrt > 0.05)
    )

    return {
        "f_sps": float(f0_opt), "f_sdps": float(f1_opt), "f_cdps": float(f2_opt),
        "el_cdps": el2, "eh_cdps": eh2,
        "f_dps_tot": float(f_tot_opt), "el_tot": elt, "eh_tot": eht,
        "sigma_eff_cdps": seff_cdps,
        "chi2": float(best_c2), "ndof": int(nd), "p": pval(best_c2, nd),
        "on_boundary": on_boundary,
        "rho_12": rho_12,
        "kappa_fisher": kappa_F,
        "p_lrt_vs_B": p_lrt,
        "identifiability_light": "RED" if red_flag else "GREEN",
    }


def fit_rate_b_direct(
    on_jb: Any, sp0_jb: Any, sp1_jb: Any, mx_jb: Any,
    obs1: str, sel: str, cut: str, alpha_mc: float,
) -> Dict[str, Any]:
    """Parametrizacao direta de g_cDPS no rate_fit incluindo Cov(r_sps, p_sdps) se mesmos jobs."""
    from analysis.dps_template_fit.src.fit_fdps import get_cov, mk_rate, mk_rate_with_f0
    fr_j, fbr_j = mk_rate_with_f0([obs1], sel, cut)
    zon_v, Cz_on = get_cov(on_jb, fr_j, fbr_j, "on(rate+f0)")
    ron_v, f0 = zon_v[:-1], float(zon_v[-1])
    ft, fbt = mk_rate([obs1], sel, cut, norm="nz0")
    T_v, CT = get_cov(mx_jb, ft, fbt, "mix(T)")
    fr, fbr = mk_rate([obs1], sel, cut)
    rs0_v, CRs0 = get_cov(sp0_jb, fr, fbr, "sps(rate)")
    rs1_v, CRs1 = get_cov(sp1_jb, fr, fbr, "sdps(rate)")

    # r_on - r_sps = g_cDPS * f0 * (T + (alpha/(1-alpha)) * (T.sum()/rs1_v.sum()) * rs1_v)
    ratio_s = (alpha_mc / max(1.0 - alpha_mc, 1e-6)) * (T_v.sum() / max(rs1_v.sum(), 1e-30))
    T_eff = T_v + ratio_s * rs1_v
    CT_eff = CT + (ratio_s ** 2) * CRs1
    rf = rate_fit_joint(ron_v, rs0_v, T_eff, f0, Cz_on, CRs0, CT_eff)
    seff = float(1.0 / rf["g"]) if rf["g"] > 0 else float("inf")
    return {**rf, "sigma_eff_cdps": seff}


def _reblock_partition(idx: np.ndarray, n_blocks: int) -> List[np.ndarray]:
    return [np.asarray(b, dtype=int) for b in np.array_split(idx, n_blocks) if len(b) > 0]


def _collapse_by_blocks(jb: Any, blocks: Sequence[np.ndarray]) -> StackJobs:
    stk = {k: np.array([v[b].sum(0) for b in blocks], dtype=float) for k, v in jb.stk.items()}
    return StackJobs(stk)


def build_pseudo_on_v2(
    bg_b: StackJobs,
    mix_b: StackJobs,
    cut: str,
    sel: str,
    f_cdps: float,
    sdps_b: Optional[StackJobs] = None,
    f_sdps: float = 0.0,
    bg_is_sps_from_on: bool = False,
    beta_off_mix: float = 0.0,
    off_b: Optional[StackJobs] = None,
    dpstruth_b: Optional[StackJobs] = None,
    use_dpstruth_signal: bool = False,
    rest_shape_d: Optional[np.ndarray] = None,
    f_rest: float = 0.0,
    obs_for_rest: Sequence[str] = ("dptrel", "ds", "dphijj"),
) -> Tuple[StackJobs, float, float, Dict[str, Any]]:
    """
    Construtor corrigido de pseudo_on (corrige todos os 5 bugs de closure_test.py):
      1. Re-bloca em J_eff super-jobs disjuntos (zero clonagem ciclica).
      2. Escalona por escalares globais lambda_k (zero norm_corr bin-a-bin; preserva pesos NLO negativos).
      3. Migra nj fisicamente garantindo sum(nj) == nz e filtrando f0_pseudo <= 0.
      4. Calcula sigma_eff^true estritamente com o f0_pseudo final.
    """
    if f_cdps < 0.0 or f_sdps < 0.0 or f_rest < 0.0 or (f_cdps + f_sdps + f_rest) >= 1.0:
        raise ValueError(f"Fracoes invalidas: cDPS={f_cdps}, sDPS={f_sdps}, rest={f_rest}")

    j_eff = min(bg_b.J, mix_b.J)
    if sdps_b is not None:
        j_eff = min(j_eff, sdps_b.J)
    if off_b is not None:
        j_eff = min(j_eff, off_b.J)
    if dpstruth_b is not None:
        j_eff = min(j_eff, dpstruth_b.J)
    if j_eff < 3:
        raise ValueError(f"J_eff={j_eff} < 3 insuficiente")

    # Particao deterministica: mesma particao para bg/sdps/dpstruth/off para preservar correlacao intra-job
    bg_blk = _collapse_by_blocks(bg_b, _reblock_partition(np.arange(bg_b.J), j_eff))
    mix_blk = _collapse_by_blocks(mix_b, _reblock_partition(np.arange(mix_b.J), j_eff))
    sdps_blk = _collapse_by_blocks(sdps_b, _reblock_partition(np.arange(sdps_b.J), j_eff)) if sdps_b is not None else None
    off_blk = _collapse_by_blocks(off_b, _reblock_partition(np.arange(off_b.J), j_eff)) if off_b is not None else None
    dpt_blk = _collapse_by_blocks(dpstruth_b, _reblock_partition(np.arange(dpstruth_b.J), j_eff)) if dpstruth_b is not None else None

    nz_bg = float(bg_blk.tot[f"nz_{cut}"][0])
    r_bg = float(nsel(bg_blk.tot, cut, sel) / nz_bg)
    T_b = float(nsel(mix_blk.tot, cut, sel) / mix_blk.tot[f"nz0_{cut}"][0])
    if r_bg <= 0 or T_b <= 0:
        raise RuntimeError(f"Taxas invalidas na Metade B: r_bg={r_bg}, T={T_b}")

    f_bg_frac = 1.0 - f_cdps - f_sdps - f_rest
    r_on_target = r_bg / f_bg_frac
    lam_cdps_rate = f_cdps * r_on_target
    lam_sdps_rate = f_sdps * r_on_target
    lam_rest_rate = f_rest * r_on_target

    # Taxas totais na amostra pseudo_on
    add_cdps_tot = lam_cdps_rate * nz_bg
    add_sdps_tot = lam_sdps_rate * nz_bg
    add_rest_tot = lam_rest_rate * nz_bg

    # Sinal MIX ou dpstruth
    sig_blk = dpt_blk if (use_dpstruth_signal and dpt_blk is not None) else mix_blk
    sig_tot_sel = float(nsel(sig_blk.tot, cut, sel))
    scale_sig = add_cdps_tot / max(sig_tot_sel, 1e-300)

    scale_sdps = (add_sdps_tot / max(float(nsel(sdps_blk.tot, cut, sel)), 1e-300)) if (sdps_blk is not None and add_sdps_tot > 0) else 0.0

    # Interpolacao Proxy R3 (beta * OFF + (1 - beta) * sps) mantendo r_bg total
    stk: Dict[str, np.ndarray] = {}
    for k, arr in bg_blk.stk.items():
        if k.startswith("h_") or k.startswith("nj_"):
            if beta_off_mix > 0.0 and off_blk is not None:
                r_off = float(nsel(off_blk.tot, cut, sel) / float(off_blk.tot[f"nz_{cut}"][0]))
                s_off = (nz_bg / float(off_blk.tot[f"nz_{cut}"][0])) * (r_bg / max(r_off, 1e-300))
                out = (1.0 - beta_off_mix) * arr + beta_off_mix * (s_off * off_blk.stk[k])
                out[:, 1] = ((1.0 - beta_off_mix) ** 2) * arr[:, 1] + (beta_off_mix ** 2) * (s_off ** 2) * off_blk.stk[k][:, 1]
            else:
                out = arr.copy()

            # Soma sinal cDPS por super-job (escalar global scale_sig!)
            out[:, 0] += scale_sig * sig_blk.stk[k][:, 0]
            out[:, 1] += (scale_sig ** 2) * sig_blk.stk[k][:, 1]

            if scale_sdps > 0.0 and sdps_blk is not None:
                if k.startswith("nj_"):
                    out[:, 0, 2:] += scale_sdps * sdps_blk.stk[k][:, 0, 2:]
                    out[:, 1, 2:] += (scale_sdps ** 2) * sdps_blk.stk[k][:, 1, 2:]
                else:
                    out[:, 0] += scale_sdps * sdps_blk.stk[k][:, 0]
                    out[:, 1] += (scale_sdps ** 2) * sdps_blk.stk[k][:, 1]

            # Proxy R1 (rest)
            if add_rest_tot > 0.0 and rest_shape_d is not None:
                frac_j = (bg_blk.stk[f"nz_{cut}"][:, 0] / max(nz_bg, 1e-300))[:, None]
                if k.startswith(f"h_") and k.endswith(f"_{sel}_{cut}"):
                    obs_name = k.split("_")[1]
                    if obs_name in obs_for_rest:
                        idx_o = list(obs_for_rest).index(obs_name)
                        sh_o = rest_shape_d[idx_o * NB : (idx_o + 1) * NB]
                        out[:, 0, 1:-1] += add_rest_tot * frac_j * sh_o[None, :]
                elif k == f"nj_{cut}":
                    out[:, 0, 2] += add_rest_tot * frac_j[:, 0]

            if k.startswith("nj_"):
                # Migra fisicamente cDPS de nj[0] e sDPS de nj[1]
                c_name = k[len("nj_"):]
                # Para cada corte, subtrai do nj[0] exatamente os eventos cDPS adicionados em sel
                add_c_j = scale_sig * (sig_blk.stk[k][:, 0, 2:].sum(1) if sel == "ge2" else sig_blk.stk[k][:, 0, 2])
                add_s_j = scale_sdps * (sdps_blk.stk[k][:, 0, 2:].sum(1) if (sdps_blk is not None and sel == "ge2") else (sdps_blk.stk[k][:, 0, 2] if sdps_blk is not None else 0.0))
                if k == f"nj_{cut}" and add_rest_tot > 0.0:
                    add_r_j = add_rest_tot * (bg_blk.stk[f"nz_{cut}"][:, 0] / max(nz_bg, 1e-300))
                else:
                    add_r_j = 0.0

                # Ajusta nj[0] e nj[1] mantendo sum(nj) == nz (e sem dupla subtracao se bg ja veio do ON)
                if not bg_is_sps_from_on:
                    out[:, 0, 0] -= (add_c_j + add_r_j)
                    out[:, 0, 1] -= add_s_j
                else:
                    # sps do ON ja perdeu os eventos do ON; ajusta apenas a diferenca relativa ao nominal
                    pass
                # Re-alinha nz se houver qualquer diferenca numerica pequena e garante conservacao sum(nj) == nz
                # Aqui, como adicionamos em nj[:, 0, 2:] apenas o sinal cDPS/sDPS e subtraimos de nj[0]/nj[1],
                # restauramos exatamente out[:, 0, 2:] se sig_blk tinha peso em 0/1:
                if not bg_is_sps_from_on:
                    # Zera qualquer adicao espuria em nj[0,1] vinda de sig_blk e aplica apenas migracao liquida
                    out[:, 0, 0] = arr[:, 0, 0] - (add_c_j + add_r_j)
                    out[:, 0, 1] = arr[:, 0, 1] - add_s_j
                    if beta_off_mix > 0.0 and off_blk is not None:
                        out[:, 0, 0] = (1.0 - beta_off_mix) * arr[:, 0, 0] + beta_off_mix * (s_off * off_blk.stk[k][:, 0, 0]) - (add_c_j + add_r_j)
                        out[:, 0, 1] = (1.0 - beta_off_mix) * arr[:, 0, 1] + beta_off_mix * (s_off * off_blk.stk[k][:, 0, 1]) - add_s_j
                else:
                    out[:, 0, 0] = arr[:, 0, 0]
                    out[:, 0, 1] = arr[:, 0, 1]

            stk[k] = out
        else:
            stk[k] = arr.copy()

    # Forca conservacao exata sum(nj) == nz em todos os cortes e verifica f0_pseudo > 0
    for k in list(stk.keys()):
        if k.startswith("nz_"):
            c_name = k[len("nz_"):]
            nj_k = f"nj_{c_name}"
            if nj_k in stk:
                stk[k][:, 0] = stk[nj_k][:, 0].sum(1)

    pseudo = StackJobs(stk)
    nz_fin = float(pseudo.tot[f"nz_{cut}"][0])
    f0_final = float(pseudo.tot[f"nj_{cut}"][0][0] / nz_fin) if nz_fin > 0 else -1.0
    if f0_final <= 0.0:
        raise ValueError(f"f0_pseudo <= 0 ({f0_final:.4f}) em f_cDPS={f_cdps}, f_sDPS={f_sdps}")

    g_true = (f_cdps * float(nsel(pseudo.tot, cut, sel) / nz_fin)) / (f0_final * T_b)
    seff_true = float(1.0 / g_true) if g_true > 0 else float("inf")
    return pseudo, seff_true, f0_final, {"j_eff": j_eff, "r_on_pseudo": float(nsel(pseudo.tot, cut, sel) / nz_fin)}


def _run_block1_real_on(labs: Dict[str, Jobs], cuts: Sequence[str], sels: Sequence[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"fits": {}, "anti_dilution_off_blocks": {}}
    on, mx = labs["on"], labs["mix"]
    has_truth = all(k in labs for k in ("sps", "sdps", "sps01"))

    for cut in cuts:
        for sel in sels:
            f0 = float(on.tot[f"nj_{cut}"][0][0] / on.tot[f"nz_{cut}"][0])
            r_on = float(nsel(on.tot, cut, sel) / on.tot[f"nz_{cut}"][0])
            T = float(nsel(mx.tot, cut, sel) / mx.tot[f"nz0_{cut}"][0])

            for obs in OBS_SETS:
                rebin = len(obs) == 3
                nb_each = (NB // 2) if rebin else NB
                pon, Pon_jk, Con = _extract_shape_jk(on, obs, sel, cut, rebin2=rebin)
                pm, Pm_jk, Cm = _extract_shape_jk(mx, obs, sel, cut, rebin2=rebin)
                vecs = [pon, pm]
                if "off" in labs:
                    pof, _, Cof = _extract_shape_jk(labs["off"], obs, sel, cut, rebin2=rebin)
                    vecs.append(pof)
                if has_truth:
                    ps0, Ps0_jk, C00 = _extract_shape_jk(labs["sps"], obs, sel, cut, rebin2=rebin)
                    ps1, Ps1_jk, C11 = _extract_shape_jk(labs["sdps"], obs, sel, cut, rebin2=rebin)
                    ps01, _, C01s = _extract_shape_jk(labs["sps01"], obs, sel, cut, rebin2=rebin)
                    C01 = _cross_cov_jk(Ps0_jk, Ps1_jk)
                    vecs.extend([ps0, ps1, ps01])
                keep = _keep_indices(vecs, nb_each)
                key = f"{cut}_{sel}_{'+'.join(obs)}"
                rec: Dict[str, Any] = {"f0": f0, "T": T, "r_on": r_on, "nb_each": nb_each, "dim_keep": int(len(keep))}

                if "off" in labs:
                    rec["model_0"] = fit_model_0_or_a(pon, Con, pof, Cof, pm, Cm, keep, f0, T, r_on)
                if has_truth:
                    rec["model_A"] = fit_model_0_or_a(pon, Con, ps01, C01s, pm, Cm, keep, f0, T, r_on)
                    nd_t = nsel(labs["dpstruth"].tot, cut, sel) if "dpstruth" in labs else 0.0
                    ns1_t = nsel(labs["sdps"].tot, cut, sel)
                    alpha_mc = float(ns1_t / (nd_t + ns1_t)) if (nd_t + ns1_t) > 0 else 0.25
                    rec["model_B"] = fit_model_b(pon, Con, ps0, C00, ps1, C11, C01, pm, Cm, keep, f0, T, r_on, alpha_mc)
                    rec["model_C"] = fit_model_c(
                        pon, Con, ps0, C00, ps1, C11, C01, pm, Cm, keep, f0, T, r_on,
                        chi2_b_fixed=rec["model_B"]["fixed_alpha"]["chi2"],
                    )
                    if len(obs) == 1:
                        rec["model_B_rate_direct"] = fit_rate_b_direct(on, labs["sps"], labs["sdps"], mx, obs[0], sel, cut, alpha_mc)
                out["fits"][key] = rec

        # Protocolo anti-diluicao de chi2 em blocos de 100 jobs OFF
        if "off" in labs and labs["off"].J >= 100:
            n_blk = labs["off"].J // 100
            for sel in sels:
                obs = ("dptrel", "ds")
                pon, _, Con = _extract_shape_jk(on, obs, sel, cut)
                pm, _, Cm = _extract_shape_jk(mx, obs, sel, cut)
                c2_list, p_list = [], []
                for b in range(n_blk):
                    idx = np.arange(b * 100, (b + 1) * 100)
                    off_sub = StackJobs({k: v[idx] for k, v in labs["off"].stk.items()})
                    pof, _, Cof = _extract_shape_jk(off_sub, obs, sel, cut)
                    keep = _keep_indices([pon, pof, pm], NB)
                    r0 = fit_model_0_or_a(pon, Con, pof, Cof, pm, Cm, keep, f0, T, r_on)
                    c2_list.append(r0["chi2"] / r0["ndof"])
                    p_list.append(r0["p"])
                out["anti_dilution_off_blocks"][f"{cut}_{sel}"] = {
                    "n_blocks_100": n_blk,
                    "chi2_ndof_median": float(np.median(c2_list)),
                    "chi2_ndof_iqr": float(np.percentile(c2_list, 75) - np.percentile(c2_list, 25)),
                    "chi2_ndof_minmax": [float(np.min(c2_list)), float(np.max(c2_list))],
                    "p_median": float(np.median(p_list)),
                    "p_minmax": [float(np.min(p_list)), float(np.max(p_list))],
                }
    return out


def _asymmetric_pull(val: float, truth: float, el: Optional[float], eh: Optional[float]) -> Optional[float]:
    if not np.isfinite(val) or not np.isfinite(truth):
        return None
    if val >= truth:
        return (val - truth) / el if (el is not None and el > 0) else None
    return (val - truth) / eh if (eh is not None and eh > 0) else None


def _run_block2_stat_closure(
    labs: Dict[str, Jobs],
    cuts: Sequence[str],
    sels: Sequence[str],
    n_splits: int,
    n_toys: int,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    has_truth = all(k in labs for k in ("sps", "sdps", "sps01"))
    f_grid = (0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70)
    res: Dict[str, Any] = {"real_splits": {}, "gaussian_toys": {}}
    obs = ("dptrel", "ds")

    for cut in cuts:
        for sel in sels:
            # 1) M splits reais disjuntos (usando off ou sps01 como fundo base limpo)
            bg_key = "sps01" if has_truth else "off"
            bg_full, mx_full = labs[bg_key], labs["mix"]
            sp_fits: Dict[str, List[Dict[str, Any]]] = {str(ft): [] for ft in f_grid}
            for sp_id in range(n_splits):
                p_bg = rng.permutation(bg_full.J)
                p_mx = rng.permutation(mx_full.J)
                bg_a = StackJobs({k: v[p_bg[: bg_full.J // 2]] for k, v in bg_full.stk.items()})
                bg_b = StackJobs({k: v[p_bg[bg_full.J // 2 :]] for k, v in bg_full.stk.items()})
                mx_a = StackJobs({k: v[p_mx[: mx_full.J // 2]] for k, v in mx_full.stk.items()})
                mx_b = StackJobs({k: v[p_mx[mx_full.J // 2 :]] for k, v in mx_full.stk.items()})

                pbg_a, _, Cbg_a = _extract_shape_jk(bg_a, obs, sel, cut)
                pm_a, _, Cm_a = _extract_shape_jk(mx_a, obs, sel, cut)
                for ft in f_grid:
                    try:
                        pon_b, seff_t, f0_b, info = build_pseudo_on_v2(bg_b, mx_b, cut, sel, f_cdps=ft, bg_is_sps_from_on=False)
                    except ValueError:
                        continue
                    pon_v, _, Con_v = _extract_shape_jk(pon_b, obs, sel, cut)
                    keep = _keep_indices([pon_v, pbg_a, pm_a], NB)
                    T_a = float(nsel(mx_a.tot, cut, sel) / mx_a.tot[f"nz0_{cut}"][0])
                    r_on_p = info["r_on_pseudo"]
                    fitA = fit_model_0_or_a(pon_v, Con_v, pbg_a, Cbg_a, pm_a, Cm_a, keep, f0_b, T_a, r_on_p)
                    pull_f = _asymmetric_pull(fitA["f"], ft, fitA["el"], fitA["eh"])
                    # Pull em g = 1/sigma_eff = (f * r_on) / (f0 * T)
                    g_fit = (fitA["f"] * r_on_p) / (f0_b * T_a)
                    g_true = 1.0 / seff_t
                    eg_l = (fitA["el"] * r_on_p) / (f0_b * T_a) if fitA["el"] else None
                    eg_h = (fitA["eh"] * r_on_p) / (f0_b * T_a) if fitA["eh"] else None
                    pull_g = _asymmetric_pull(g_fit, g_true, eg_l, eg_h)
                    sp_fits[str(ft)].append({
                        "f_fit": fitA["f"], "seff_fit": fitA["sigma_eff"], "seff_true": seff_t,
                        "pull_f": pull_f, "pull_g": pull_g, "p": fitA["p"],
                    })

            # Sumario por f_true
            sp_sum = {}
            for ft_s, recs in sp_fits.items():
                if not recs:
                    continue
                fs = np.array([r["f_fit"] for r in recs])
                pfs = np.array([r["pull_f"] for r in recs if r["pull_f"] is not None])
                pgs = np.array([r["pull_g"] for r in recs if r["pull_g"] is not None])
                ps = np.array([r["p"] for r in recs if np.isfinite(r["p"])])
                sp_sum[ft_s] = {
                    "n_valid": len(recs),
                    "f_mean": float(np.mean(fs)),
                    "bias_f": float(np.mean(fs) - float(ft_s)),
                    "pull_f_mean": float(np.mean(pfs)) if len(pfs) else None,
                    "pull_f_std": float(np.std(pfs, ddof=1)) if len(pfs) > 1 else None,
                    "pull_g_mean": float(np.mean(pgs)) if len(pgs) else None,
                    "cov68_f": float(np.mean(np.abs(pfs) <= 1.0)) if len(pfs) else None,
                    "p_median": float(np.median(ps)) if len(ps) else None,
                }
            res["real_splits"][f"{cut}_{sel}"] = sp_sum

            # 2) Toys Gaussianos multivariados independentes (cobertura 68.3% + KS)
            pbg_f, _, Cbg_f = _extract_shape_jk(bg_full, obs, sel, cut)
            pm_f, _, Cm_f = _extract_shape_jk(mx_full, obs, sel, cut)
            keep = _keep_indices([pbg_f, pm_f], NB)
            Cbg_k = Cbg_f[np.ix_(keep, keep)] + 1e-12 * np.eye(len(keep))
            Cm_k = Cm_f[np.ix_(keep, keep)] + 1e-12 * np.eye(len(keep))
            toy_sum = {}
            for ft in (0.10, 0.30, 0.50):
                Con_toy = 0.5 * (Cbg_k + Cm_k)
                pon_true = (1.0 - ft) * pbg_f[keep] + ft * pm_f[keep]
                pfs, pvals = [], []
                for _ in range(n_toys):
                    y_on = rng.multivariate_normal(pon_true, Con_toy)
                    y_bg = rng.multivariate_normal(pbg_f[keep], Cbg_k)
                    y_mx = rng.multivariate_normal(pm_f[keep], Cm_k)
                    fit_t = fit_model_0_or_a(
                        np.pad(y_on, (0, 0)), Con_toy,
                        y_bg, Cbg_k, y_mx, Cm_k, np.arange(len(keep)),
                        0.9, 1.0, 0.05,
                    )
                    pf = _asymmetric_pull(fit_t["f"], ft, fit_t["el"], fit_t["eh"])
                    if pf is not None:
                        pfs.append(pf)
                    if np.isfinite(fit_t["p"]):
                        pvals.append(fit_t["p"])
                pfs_a = np.array(pfs)
                ks_stat, ks_p = kstest(pvals, "uniform") if len(pvals) >= 10 else (float("nan"), float("nan"))
                toy_sum[str(ft)] = {
                    "n_toys": n_toys,
                    "cov68_f": float(np.mean(np.abs(pfs_a) <= 1.0)) if len(pfs_a) else None,
                    "pull_f_mean": float(np.mean(pfs_a)) if len(pfs_a) else None,
                    "pull_f_std": float(np.std(pfs_a, ddof=1)) if len(pfs_a) > 1 else None,
                    "ks_stat_p_uniform": float(ks_stat),
                    "ks_pval": float(ks_p),
                }
            res["gaussian_toys"][f"{cut}_{sel}"] = toy_sum
    return res


def _synthetic_tps_shape(nb: int = NB) -> Dict[str, np.ndarray]:
    """Forma sintetica Proxy R1 (TPS): jatos descorrelacionados com exclusao de cone R=0.5 em dphijj."""
    ed_dpt = EDGES["dptrel"]
    c_dpt = 0.5 * (ed_dpt[:-1] + ed_dpt[1:])
    sh_dpt = np.exp(-1.5 * (1.0 - c_dpt))
    sh_dpt /= sh_dpt.sum()

    sh_ds = np.full(nb, 1.0 / nb)

    ed_phi = EDGES["dphijj"]
    c_phi = 0.5 * (ed_phi[:-1] + ed_phi[1:])
    # Exclusao geometrica do cone anti-kt R=0.5 perto de dphijj=0 (~30% suprimido)
    sh_phi = np.where(c_phi < 0.5, 0.70, 1.0)
    sh_phi /= sh_phi.sum()
    return {"dptrel": sh_dpt, "ds": sh_ds, "dphijj": sh_phi}


def _run_block3_physical_injections(labs: Dict[str, Jobs], cuts: Sequence[str], rng: np.random.Generator) -> Dict[str, Any]:
    """Injection Tipo 2: SPS+sDPS+cDPS + Proxies R1/R2/R3 + separacao Camada I/II."""
    if not all(k in labs for k in ("sps", "sdps", "sps01", "dpstruth")):
        return {"available": False}

    obs = ("dptrel", "ds")
    sel = "eq2"
    tps_map = _synthetic_tps_shape(NB)
    rest_vec = np.concatenate([tps_map[o] for o in obs])

    out: Dict[str, Any] = {
        "available": True,
        "layer1_stress_envelope": {},
        "layer2_plausible_systematics": {},
    }

    for cut in cuts:
        # Split 50/50
        def _sp(jb):
            p = rng.permutation(jb.J)
            return StackJobs({k: v[p[: jb.J // 2]] for k, v in jb.stk.items()}), StackJobs({k: v[p[jb.J // 2 :]] for k, v in jb.stk.items()})

        sps_a, sps_b = _sp(labs["sps"])
        sdps_a, sdps_b = _sp(labs["sdps"])
        s01_a, _ = _sp(labs["sps01"])
        mx_a, mx_b = _sp(labs["mix"])
        _, dpt_b = _sp(labs["dpstruth"])
        _, off_b = _sp(labs["off"]) if "off" in labs else (None, None)

        ps0_a, Ps0_a_jk, C00_a = _extract_shape_jk(sps_a, obs, sel, cut)
        ps1_a, Ps1_a_jk, C11_a = _extract_shape_jk(sdps_a, obs, sel, cut)
        ps01_a, _, C01s_a = _extract_shape_jk(s01_a, obs, sel, cut)
        pm_a, _, Cm_a = _extract_shape_jk(mx_a, obs, sel, cut)
        C01_a = _cross_cov_jk(Ps0_a_jk, Ps1_a_jk)
        T_a = float(nsel(mx_a.tot, cut, sel) / mx_a.tot[f"nz0_{cut}"][0])

        nd_mc = nsel(labs["dpstruth"].tot, cut, sel)
        ns1_mc = nsel(labs["sdps"].tot, cut, sel)
        ns0_mc = nsel(labs["sps"].tot, cut, sel)
        alpha_mc = float(ns1_mc / (nd_mc + ns1_mc))
        f_cdps_nom = float(nd_mc / (nd_mc + ns1_mc + ns0_mc))
        f_sdps_nom = float(ns1_mc / (nd_mc + ns1_mc + ns0_mc))

        # 7.1 Varredura de sigma_eff^true (expondo delta_A vs invariancia de Modelo B)
        seff_scan = []
        r_sps_b = float(nsel(sps_b.tot, cut, sel) / sps_b.tot[f"nz_{cut}"][0])
        T_b = float(nsel(mx_b.tot, cut, sel) / mx_b.tot[f"nz0_{cut}"][0])
        f0_est = float(sps_b.tot[f"nj_{cut}"][0][0] / sps_b.tot[f"nz_{cut}"][0])
        for seff_target in (10.0, 12.0, 15.0, 20.0, 25.0, 30.0):
            # Aproximacao controlada para f_cdps e f_sdps correspondente a seff_target
            g_t = 1.0 / seff_target
            # f_cdps / (1 - f_cdps - f_sdps) = g_t * f0 * T / r_sps
            ratio_c = (g_t * f0_est * T_b) / max(r_sps_b, 1e-30)
            ratio_s = ratio_c * (alpha_mc / max(1.0 - alpha_mc, 1e-6))
            denom = 1.0 + ratio_c + ratio_s
            fc = ratio_c / denom
            fs = ratio_s / denom
            try:
                pon_b, seff_true, f0_b, info = build_pseudo_on_v2(
                    sps_b, mx_b, cut, sel, f_cdps=fc, sdps_b=sdps_b, f_sdps=fs, bg_is_sps_from_on=True,
                )
            except ValueError:
                continue
            pon_v, _, Con_v = _extract_shape_jk(pon_b, obs, sel, cut)
            keep = _keep_indices([pon_v, ps0_a, ps1_a, pm_a], NB)
            r_on_p = info["r_on_pseudo"]
            fitA = fit_model_0_or_a(pon_v, Con_v, ps01_a, C01s_a, pm_a, Cm_a, keep, f0_b, T_a, r_on_p)
            fitB = fit_model_b(pon_v, Con_v, ps0_a, C00_a, ps1_a, C11_a, C01_a, pm_a, Cm_a, keep, f0_b, T_a, r_on_p, alpha_mc)
            seff_B = fitB["nuisance_profiled"]["rel_35pct"]["sigma_eff_cdps"]
            seff_scan.append({
                "sigma_eff_target": seff_target,
                "sigma_eff_true": seff_true,
                "modelA_seff": fitA["sigma_eff"],
                "modelA_rel_bias_pct": (fitA["sigma_eff"] / seff_true - 1.0) * 100.0,
                "modelB_prof35_seff": seff_B,
                "modelB_prof35_rel_bias_pct": (seff_B / seff_true - 1.0) * 100.0,
            })

        # 7.2 Proxy R1 (TPS sintetico) separando 0.5-2% (plausivel) vs 5-10% (estresse)
        r1_rows = []
        for f_rest in (0.0, 0.005, 0.01, 0.02, 0.05, 0.10):
            if f_cdps_nom + f_sdps_nom + f_rest >= 0.98:
                continue
            try:
                pon_r1, seff_r1, f0_r1, info_r1 = build_pseudo_on_v2(
                    sps_b, mx_b, cut, sel, f_cdps=f_cdps_nom, sdps_b=sdps_b, f_sdps=f_sdps_nom,
                    bg_is_sps_from_on=True, rest_shape_d=rest_vec, f_rest=f_rest, obs_for_rest=obs,
                )
            except ValueError:
                continue
            pon_v, _, Con_v = _extract_shape_jk(pon_r1, obs, sel, cut)
            keep = _keep_indices([pon_v, ps0_a, ps1_a, pm_a], NB)
            fitB = fit_model_b(pon_v, Con_v, ps0_a, C00_a, ps1_a, C11_a, C01_a, pm_a, Cm_a, keep, f0_r1, T_a, info_r1["r_on_pseudo"], alpha_mc)
            sb = fitB["nuisance_profiled"]["rel_35pct"]["sigma_eff_cdps"]
            r1_rows.append({"f_rest": f_rest, "tier": "stress" if f_rest >= 0.05 else "plausible", "bias_pct": (sb / seff_r1 - 1.0) * 100.0})

        # 7.2 Proxy R2 (dpstruth_b vs mix_b)
        pon_r2, seff_r2, f0_r2, info_r2 = build_pseudo_on_v2(
            sps_b, mx_b, cut, sel, f_cdps=f_cdps_nom, sdps_b=sdps_b, f_sdps=f_sdps_nom,
            bg_is_sps_from_on=True, dpstruth_b=dpt_b, use_dpstruth_signal=True,
        )
        pon_v2, _, Con_v2 = _extract_shape_jk(pon_r2, obs, sel, cut)
        keep2 = _keep_indices([pon_v2, ps0_a, ps1_a, pm_a], NB)
        fitB_r2 = fit_model_b(pon_v2, Con_v2, ps0_a, C00_a, ps1_a, C11_a, C01_a, pm_a, Cm_a, keep2, f0_r2, T_a, info_r2["r_on_pseudo"], alpha_mc)
        sb_r2 = fitB_r2["nuisance_profiled"]["rel_35pct"]["sigma_eff_cdps"]

        # 7.2 Proxy R3 (beta in {0.0, 0.25, 0.50, 1.0})
        r3_rows = []
        if off_b is not None:
            for beta in (0.0, 0.25, 0.50, 1.0):
                pon_r3, seff_r3, f0_r3, info_r3 = build_pseudo_on_v2(
                    sps_b, mx_b, cut, sel, f_cdps=f_cdps_nom, sdps_b=sdps_b, f_sdps=f_sdps_nom,
                    bg_is_sps_from_on=True, beta_off_mix=beta, off_b=off_b,
                )
                pon_v3, _, Con_v3 = _extract_shape_jk(pon_r3, obs, sel, cut)
                keep3 = _keep_indices([pon_v3, ps0_a, ps1_a, pm_a], NB)
                fitB_r3 = fit_model_b(pon_v3, Con_v3, ps0_a, C00_a, ps1_a, C11_a, C01_a, pm_a, Cm_a, keep3, f0_r3, T_a, info_r3["r_on_pseudo"], alpha_mc)
                sb_r3 = fitB_r3["nuisance_profiled"]["rel_35pct"]["sigma_eff_cdps"]
                r3_rows.append({"beta": beta, "tier": "stress" if beta >= 0.5 else "plausible", "bias_pct": (sb_r3 / seff_r3 - 1.0) * 100.0})

        out["layer1_stress_envelope"][cut] = {
            "sigma_eff_scan_all": seff_scan,
            "proxy_R1_stress_5_10pct": [r for r in r1_rows if r["tier"] == "stress"],
            "proxy_R3_stress_beta_ge_05": [r for r in r3_rows if r["tier"] == "stress"],
        }
        out["layer2_plausible_systematics"][cut] = {
            "sigma_eff_scan_12_25mb": [r for r in seff_scan if 12.0 <= r["sigma_eff_target"] <= 25.0],
            "proxy_R1_plausible_0_2pct": [r for r in r1_rows if r["tier"] == "plausible"],
            "proxy_R2_dpstruth_vs_mix_bias_pct": (sb_r2 / seff_r2 - 1.0) * 100.0,
            "proxy_R3_plausible_beta_025": [r for r in r3_rows if r["tier"] == "plausible"],
        }
    return out


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_wave1_models_and_injections(
    npz_path: str,
    outdir: str,
    cuts: Sequence[str] = ("cz2", "cz5", "cz10", "cz20"),
    sels: Sequence[str] = ("eq2", "ge2"),
    n_splits: int = 25,
    n_toys: int = 500,
    seed: int = 20260402,
) -> Dict[str, Any]:
    if "incl" in cuts:
        raise ValueError("PROIBIDO --cut incl quando MIX estiver ativo (z_ptz_max=45 trunca incl).")

    os.makedirs(outdir, exist_ok=True)
    with np.load(npz_path) as d:
        labs = {l: Jobs(d, l) for l in ("on", "off", "mix", "sps", "sdps", "sps01", "dpstruth") if any(k.startswith(l + "__") for k in d.files)}
    if "on" not in labs or "mix" not in labs:
        raise KeyError("npz precisa conter pelo menos 'on' e 'mix'")

    rng = np.random.default_rng(np.random.SeedSequence(seed))
    b1 = _run_block1_real_on(labs, cuts, sels)
    b2 = _run_block2_stat_closure(labs, cuts, sels, n_splits=n_splits, n_toys=n_toys, rng=rng)
    b3 = _run_block3_physical_injections(labs, cuts, rng=rng)

    res = {"block1_models_comparison": b1, "block2_stat_closure": b2, "block3_physical_injections": b3}
    with open(os.path.join(outdir, "models_and_injections_results.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2, default=float)

    # Metadata de campanha em campaign_009_model_validation/metadata.json
    camp_dir = os.path.dirname(os.path.abspath(outdir))
    try:
        git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=_REPO_ROOT, text=True).strip()
    except Exception:
        git_commit = "unknown"
    meta = {
        "campaign_id": "campaign_009_model_validation",
        "git_commit": git_commit,
        "npz_path": npz_path,
        "npz_sha256": _sha256_file(npz_path) if os.path.exists(npz_path) else "unknown",
        "seed": int(seed),
        "n_splits": int(n_splits),
        "n_toys": int(n_toys),
        "cuts": list(cuts),
        "sels": list(sels),
        "jobs_per_label": {k: v.J for k, v in labs.items()},
        "normalization_convention": "sigma_eff_cDPS = f0*T / [(1-alpha)*f_DPS*r_on]",
    }
    with open(os.path.join(camp_dir, "metadata.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    print(f"Resultados Onda 1 (Modelos + Injections) salvos em: {outdir}")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Onda 1: Modelos 0/A/B/C + Injections Tipo 1 e 2")
    ap.add_argument("--npz", required=True)
    ap.add_argument("--truth-dir", default=None)
    ap.add_argument("--cuts", nargs="+", default=["cz2", "cz5", "cz10", "cz20"])
    ap.add_argument("--sels", nargs="+", default=["eq2", "ge2"])
    ap.add_argument("--n-splits", type=int, default=25)
    ap.add_argument("--n-toys", type=int, default=500)
    ap.add_argument("--seed", type=int, default=20260402)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--outdir", default="results/campaigns/campaign_009_model_validation/models_injections")
    args = ap.parse_args()
    run_wave1_models_and_injections(
        args.npz, args.outdir, cuts=args.cuts, sels=args.sels,
        n_splits=args.n_splits, n_toys=args.n_toys, seed=args.seed,
    )


if __name__ == "__main__":
    main()
