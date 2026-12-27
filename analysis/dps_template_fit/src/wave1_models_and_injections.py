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
import glob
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

from analysis.common.io.onoff_common import CUTS, EDGES, NB, NJMAX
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
    """Ajuste 1D de forma para Modelo 0 (OFF+MIX) ou Modelo A (sps01+MIX) via IRLS (sem Efeito Peelle)."""
    pon_k, pbg_k, pm_k = pon[keep], pbg[keep], pmix[keep]
    Con_k = Con[np.ix_(keep, keep)]
    Cbg_k = Cbg[np.ix_(keep, keep)]
    Cm_k = Cmix[np.ix_(keep, keep)]

    d_vec = pm_k - pbg_k
    y_vec = pon_k - pbg_k

    # IRLS iterativo: congela C(f^(t)) a cada passo e resolve GLS fechado (elimina Peelle)
    f = 0.3
    for _ in range(20):
        Cf = Con_k + ((1.0 - f) ** 2) * Cbg_k + (f ** 2) * Cm_k
        try:
            W_d = np.linalg.solve(Cf, d_vec)
            W_y = np.linalg.solve(Cf, y_vec)
            f_new = float(np.clip((d_vec @ W_y) / max(d_vec @ W_d, 1e-30), 0.0, 1.0))
        except np.linalg.LinAlgError:
            break
        if abs(f_new - f) < 1e-7:
            f = f_new
            break
        f = f_new

    C_opt = Con_k + ((1.0 - f) ** 2) * Cbg_k + (f ** 2) * Cm_k
    f_prof, el, eh, c2 = _profile_1d(lambda fv: _solve_pd(pon_k - (1.0 - fv) * pbg_k - fv * pm_k, C_opt), 0.0, 1.0)
    f = f_prof
    nd = max(len(keep) - 1, 1)
    bg_share = float(np.median(((1.0 - f) ** 2 * np.diag(Cbg_k)) / np.maximum(np.diag(C_opt), 1e-30)))
    seff = float(f0 * T / (f * r_on)) if f > 0 and r_on > 0 and T > 0 else float("inf")
    return {
        "f": float(f), "el": el, "eh": eh,
        "chi2": float(c2), "ndof": int(nd), "p": pval(c2, nd),
        "sigma_eff": seff,
        "f_irls": float(f),
        "bg_var_share_median": bg_share,
        "on_boundary": bool(f < 5e-3 or f > 1.0 - 5e-3),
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
    """Modelo B: (1-f_DPS)*T_sps + f_DPS*[alpha*T_sdps + (1-alpha)*T_MIX] via IRLS (sem Peelle)."""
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

    def _solve_fixed_alpha_irls(a_val: float) -> Tuple[float, Optional[float], Optional[float], float, np.ndarray]:
        f_cur = 0.3
        p_sig = a_val * p1_k + (1.0 - a_val) * pm_k
        d_v = p_sig - p0_k
        y_v = pon_k - p0_k
        C_fix = _cq(f_cur, a_val)[1]
        for _ in range(20):
            _, C_fix = _cq(f_cur, a_val)
            try:
                f_new = float(np.clip((d_v @ np.linalg.solve(C_fix, y_v)) / max(d_v @ np.linalg.solve(C_fix, d_v), 1e-30), 0.0, 1.0))
            except np.linalg.LinAlgError:
                break
            if abs(f_new - f_cur) < 1e-7:
                f_cur = f_new
                break
            f_cur = f_new
        _, C_opt = _cq(f_cur, a_val)
        fp, elp, ehp, c2p = _profile_1d(lambda f: _solve_pd(_cq(f, a_val)[0], C_opt), 0.0, 1.0)
        return fp, elp, ehp, c2p, C_opt

    nd = max(len(keep) - 1, 1)

    # Regime 1: alpha_MC fixo (IRLS)
    f_fix, el_fix, eh_fix, c2_fix, C_opt_fix = _solve_fixed_alpha_irls(alpha_mc)
    seff_fix = _seff_cdps(f_fix, alpha_mc)
    bg_share = float(np.median((((1.0 - f_fix) ** 2) * np.diag(C00_k)) / np.maximum(np.diag(C_opt_fix), 1e-30)))

    # Regime 2: varredura discreta de alpha / alpha_MC (IRLS)
    scan = []
    for mult in (0.0, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
        a_val = float(np.clip(mult * alpha_mc, 0.0, 0.95))
        fv, _, _, cv, _ = _solve_fixed_alpha_irls(a_val)
        scan.append({"mult": mult, "alpha": a_val, "f_dps": fv, "sigma_eff_cdps": _seff_cdps(fv, a_val), "chi2": cv, "p": pval(cv, nd)})

    # Regime 3: nuisance Gaussiana perfilada via IRLS externo (sem Peelle) + cross-check ln det C
    nuisance = {}
    for rel_sig in (0.20, 0.35, 0.50):
        sig_a = max(rel_sig * alpha_mc, 1e-3)
        f_cur, a_cur = f_fix, alpha_mc
        C_fix = C_opt_fix
        for _ in range(15):
            _, C_fix = _cq(f_cur, a_cur)
            res_2d = minimize(
                lambda x: _solve_pd(_cq(float(x[0]), float(x[1]))[0], C_fix) + ((float(x[1]) - alpha_mc) / sig_a) ** 2,
                np.array([f_cur, a_cur]),
                method="L-BFGS-B",
                bounds=[(0.0, 1.0), (0.0, 0.95)],
                options={"ftol": 1e-11, "maxiter": 100},
            )
            f_new, a_new = float(res_2d.x[0]), float(res_2d.x[1])
            if max(abs(f_new - f_cur), abs(a_new - a_cur)) < 1e-6:
                f_cur, a_cur = f_new, a_new
                break
            f_cur, a_cur = f_new, a_new

        _, C_opt_n = _cq(f_cur, a_cur)

        def chi2_prof_frozen(f_val: float, Cf: np.ndarray = C_opt_n) -> float:
            ra = minimize_scalar(
                lambda a: _solve_pd(_cq(f_val, a)[0], Cf) + ((a - alpha_mc) / sig_a) ** 2,
                bounds=(0.0, 0.95), method="bounded", options={"xatol": 1e-7},
            )
            return float(ra.fun)

        fp, elp, ehp, c2p = _profile_1d(chi2_prof_frozen, 0.0, 1.0)
        ra_opt = minimize_scalar(
            lambda a: _solve_pd(_cq(fp, a)[0], C_opt_n) + ((a - alpha_mc) / sig_a) ** 2,
            bounds=(0.0, 0.95), method="bounded", options={"xatol": 1e-8},
        )
        a_opt = float(ra_opt.x)
        seff_p = _seff_cdps(fp, a_opt)
        seff_lo = _seff_cdps(fp + ehp, a_opt) if ehp is not None else None
        seff_hi = _seff_cdps(max(fp - elp, 1e-6), a_opt) if elp is not None else None

        # Cross-check NLL Gaussiano completo (+ ln det C)
        def _nll_det(x: np.ndarray) -> float:
            r_v, C_v = _cq(float(x[0]), float(x[1]))
            _, logd = np.linalg.slogdet(C_v)
            return _solve_pd(r_v, C_v) + float(logd) + ((float(x[1]) - alpha_mc) / sig_a) ** 2

        rnll = minimize(_nll_det, np.array([fp, a_opt]), method="L-BFGS-B", bounds=[(0.0, 1.0), (0.0, 0.95)])
        f_nll, a_nll = float(rnll.x[0]), float(rnll.x[1])
        nuisance[f"rel_{int(rel_sig * 100)}pct"] = {
            "f_dps": fp, "el": elp, "eh": ehp,
            "alpha_opt": a_opt, "sigma_alpha": sig_a,
            "sigma_eff_cdps": seff_p,
            "seff_err_dn": (seff_p - seff_lo) if seff_lo is not None else None,
            "seff_err_up": (seff_hi - seff_p) if seff_hi is not None else None,
            "chi2": c2p, "ndof": nd, "p": pval(c2p, nd),
            "nll_det_check": {"f_dps": f_nll, "alpha_opt": a_nll, "sigma_eff_cdps": _seff_cdps(f_nll, a_nll)},
        }

    # Regime 4: derivada numerica em torno de alpha_MC
    eps = max(0.02 * alpha_mc, 1e-3)
    a_m, a_p = max(0.0, alpha_mc - eps), min(0.95, alpha_mc + eps)
    fm, _, _, _, _ = _solve_fixed_alpha_irls(a_m)
    fp_, _, _, _, _ = _solve_fixed_alpha_irls(a_p)
    df_da = (fp_ - fm) / (a_p - a_m) if a_p > a_m else 0.0
    ds_da = (_seff_cdps(fp_, a_p) - _seff_cdps(fm, a_m)) / (a_p - a_m) if a_p > a_m else 0.0

    return {
        "alpha_MC": float(alpha_mc),
        "fixed_alpha": {
            "f_dps": f_fix, "el": el_fix, "eh": eh_fix,
            "sigma_eff_cdps": seff_fix, "chi2": c2_fix, "ndof": nd, "p": pval(c2_fix, nd),
            "f_irls": f_fix, "bg_var_share_median": bg_share,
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
    neff_min_bin: Optional[float] = None,
    n_nonpos_bins: int = 0,
) -> Dict[str, Any]:
    """Modelo C: f0_s*T_sps + f1*T_sdps + f2*T_MIX no simplex S_2 via IRLS (sem Peelle)."""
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

    # Multi-start no simplex S_2 + IRLS externo
    starts = [(0.1, 0.2), (0.05, 0.4), (0.2, 0.2), (0.02, 0.3), (0.3, 0.05)]
    cons = ({"type": "ineq", "fun": lambda x: 1.0 - x[0] - x[1]},)
    f1_cur, f2_cur = 0.1, 0.2
    C_opt = _cq(f1_cur, f2_cur)[1]
    best_c2 = 1e30
    for it_irls in range(15):
        _, C_fix = _cq(f1_cur, f2_cur)
        best_step_x, best_step_c2 = (f1_cur, f2_cur), 1e30
        for x0 in ([(f1_cur, f2_cur)] if it_irls > 0 else starts):
            res = minimize(
                lambda x, Cf=C_fix: _solve_pd(_cq(float(x[0]), float(x[1]))[0], Cf),
                np.array(x0), method="SLSQP", bounds=[(0.0, 1.0), (0.0, 1.0)], constraints=cons,
                options={"ftol": 1e-10, "maxiter": 200},
            )
            if res.fun < best_step_c2:
                best_step_c2 = float(res.fun)
                best_step_x = (float(np.clip(res.x[0], 0.0, 1.0)), float(np.clip(res.x[1], 0.0, 1.0)))
        fn1, fn2 = best_step_x
        if abs(fn1 - f1_cur) + abs(fn2 - f2_cur) < 1e-6:
            f1_cur, f2_cur = fn1, fn2
            break
        f1_cur, f2_cur = fn1, fn2

    f1_opt, f2_opt = f1_cur, f2_cur
    f0_opt = max(1.0 - f1_opt - f2_opt, 0.0)
    r_opt, C_opt = _cq(f1_opt, f2_opt)
    best_c2 = _solve_pd(r_opt, C_opt)
    on_boundary = bool(f1_opt < 5e-3 or f2_opt < 5e-3 or f0_opt < 5e-3)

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

    def _prof_f2(f2_val: float) -> float:
        r = minimize_scalar(lambda f1: _solve_pd(_cq(f1, f2_val)[0], C_opt), bounds=(0.0, max(1.0 - f2_val, 1e-8)), method="bounded")
        return float(r.fun)

    _, el2, eh2, _ = _profile_1d(_prof_f2, 0.0, 1.0)
    f_tot_opt = f1_opt + f2_opt

    def _prof_ftot(ft_val: float) -> float:
        r = minimize_scalar(lambda f2: _solve_pd(_cq(ft_val - f2, f2)[0], C_opt), bounds=(0.0, max(ft_val, 1e-8)), method="bounded")
        return float(r.fun)

    _, elt, eht, _ = _profile_1d(_prof_ftot, 0.0, 1.0)
    nd = max(len(keep) - 2, 1)
    seff_cdps = float(f0 * T / (f2_opt * r_on)) if f2_opt > 0 and r_on > 0 and T > 0 else float("inf")

    p_lrt = float(chi2dist.sf(max(chi2_b_fixed - best_c2, 0.0), 1)) if chi2_b_fixed is not None else float("nan")
    red_reasons = []
    if np.isfinite(rho_12) and abs(rho_12) > 0.90:
        red_reasons.append(f"rho12={rho_12:.2f}")
    if not np.isfinite(kappa_F) or kappa_F > 100.0:
        red_reasons.append(f"kappa_F={kappa_F:.1f}")
    if on_boundary:
        red_reasons.append("on_boundary(<5e-3)")
    if np.isfinite(p_lrt) and p_lrt > 0.05:
        red_reasons.append(f"p_LRT={p_lrt:.3f}>0.05")
    if n_nonpos_bins > 0:
        red_reasons.append(f"nonpos_bins={n_nonpos_bins}")
    if neff_min_bin is not None and neff_min_bin < 5.0:
        red_reasons.append(f"neff_min={neff_min_bin:.1f}<5")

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
        "red_reasons": red_reasons,
        "identifiability_light": "RED" if red_reasons else "GREEN",
    }


def fit_rate_b_direct(
    on_jb: Any, sp0_jb: Any, sp1_jb: Any, mx_jb: Any,
    obs1: str, sel: str, cut: str, alpha_mc: float, rebin2: bool = False,
) -> Dict[str, Any]:
    """Parametrizacao direta de g_cDPS no rate_fit propagando Cov conjunta (r_sps, p_sdps) dos mesmos jobs Truth."""
    from analysis.dps_template_fit.src.fit_fdps import get_cov, mk_rate_with_f0

    def _rate_arr(jb: Any, norm_key: str) -> np.ndarray:
        h = jb.stk[f"h_{obs1}_{sel}_{cut}"][:, 0, 1:-1]
        if rebin2:
            h = _rebin2(h)
        nz = jb.stk[f"{norm_key}_{cut}"][:, 0][:, None]
        return h / nz

    if not rebin2:
        fr_j, fbr_j = mk_rate_with_f0([obs1], sel, cut)
        zon_v, Cz_on = get_cov(on_jb, fr_j, fbr_j, "on(rate+f0)")
        ron_v, f0 = zon_v[:-1], float(zon_v[-1])
    else:
        # JK vetorizado com rebin2=True para [r_on, f0]
        h_on = _rebin2(on_jb.stk[f"h_{obs1}_{sel}_{cut}"][:, 0, 1:-1])
        nz_on = on_jb.stk[f"nz_{cut}"][:, 0]
        n0_on = on_jb.stk[f"nj_{cut}"][:, 0, 0]
        ron_v = h_on.sum(0) / nz_on.sum()
        f0 = float(n0_on.sum() / nz_on.sum())
        jk_on = np.array([
            np.append((h_on.sum(0) - h_on[j]) / (nz_on.sum() - nz_on[j]), (n0_on.sum() - n0_on[j]) / (nz_on.sum() - nz_on[j]))
            for j in range(on_jb.J)
        ])
        dev = jk_on - jk_on.mean(0)
        Cz_on = (on_jb.J - 1) / on_jb.J * (dev.T @ dev)

    # T_v e CT
    h_mx = mx_jb.stk[f"h_{obs1}_{sel}_{cut}"][:, 0, 1:-1]
    if rebin2:
        h_mx = _rebin2(h_mx)
    nz0_mx = mx_jb.stk[f"nz0_{cut}"][:, 0]
    T_v = h_mx.sum(0) / nz0_mx.sum()
    jk_T = np.array([(h_mx.sum(0) - h_mx[j]) / (nz0_mx.sum() - nz0_mx[j]) for j in range(mx_jb.J)])
    dev_T = jk_T - jk_T.mean(0)
    CT = (mx_jb.J - 1) / mx_jb.J * (dev_T.T @ dev_T)

    # Covariancia conjunta Truth [r_sps, p_sdps] sobre os MESMOS J_truth jobs
    h_s0 = sp0_jb.stk[f"h_{obs1}_{sel}_{cut}"][:, 0, 1:-1]
    h_s1 = sp1_jb.stk[f"h_{obs1}_{sel}_{cut}"][:, 0, 1:-1]
    if rebin2:
        h_s0, h_s1 = _rebin2(h_s0), _rebin2(h_s1)
    nz_tr = sp0_jb.stk[f"nz_{cut}"][:, 0]
    rs0_v = h_s0.sum(0) / nz_tr.sum()
    ps1_v = h_s1.sum(0) / max(h_s1.sum(), 1e-30)

    nb = len(ron_v)
    if sp0_jb.J == sp1_jb.J and sp0_jb.J >= 3:
        jk_tr = np.zeros((sp0_jb.J, 2 * nb))
        h0_tot, h1_tot, nz_tot = h_s0.sum(0), h_s1.sum(0), nz_tr.sum()
        for j in range(sp0_jb.J):
            r0_j = (h0_tot - h_s0[j]) / (nz_tot - nz_tr[j])
            h1_j = h1_tot - h_s1[j]
            p1_j = h1_j / max(h1_j.sum(), 1e-30)
            jk_tr[j] = np.concatenate([r0_j, p1_j])
        dev_tr = jk_tr - jk_tr.mean(0)
        C_truth = (sp0_jb.J - 1) / sp0_jb.J * (dev_tr.T @ dev_tr)
        cov_joint = True
    else:
        C_truth = np.zeros((2 * nb, 2 * nb))
        cov_joint = False

    c_a = alpha_mc / max(1.0 - alpha_mc, 1e-6)
    T_tot = float(T_v.sum())
    U_vec = f0 * (T_v + c_a * T_tot * ps1_v)
    D_vec = ron_v - rs0_v
    eye_nb = np.eye(nb, dtype=float)
    ones_nb = np.ones((nb, nb), dtype=float)

    def _c_tot(g: float) -> np.ndarray:
        J_on = np.hstack([eye_nb, (-g * (T_v + c_a * T_tot * ps1_v))[:, None]])
        J_tr = np.hstack([-eye_nb, -(g * f0 * c_a * T_tot) * eye_nb])
        J_T = -g * f0 * (eye_nb + c_a * np.outer(ps1_v, ones_nb[0]))
        return J_on @ Cz_on @ J_on.T + J_tr @ C_truth @ J_tr.T + J_T @ CT @ J_T.T

    # IRLS para g_cDPS
    g_cur = max(float(D_vec.sum() / max(U_vec.sum(), 1e-30)), 0.0)
    gmax = max(20.0 * abs(g_cur), 1.0)
    for _ in range(15):
        Cf = _c_tot(g_cur)
        try:
            g_new = float(np.clip((U_vec @ np.linalg.solve(Cf, D_vec)) / max(U_vec @ np.linalg.solve(Cf, U_vec), 1e-30), 0.0, gmax))
        except np.linalg.LinAlgError:
            break
        if abs(g_new - g_cur) < 1e-9:
            g_cur = g_new
            break
        g_cur = g_new

    C_opt = _c_tot(g_cur)
    g_opt, el, eh, c2 = _profile_1d(lambda g: _solve_pd(D_vec - g * U_vec, C_opt), 0.0, gmax)
    nd = max(nb - 1, 1)
    seff = float(1.0 / g_opt) if g_opt > 0 else float("inf")
    return {
        "g": float(g_opt), "el": el, "eh": eh,
        "chi2": float(c2), "ndof": int(nd), "p": pval(c2, nd),
        "sigma_eff_cdps": seff,
        "cov_sps_sdps_included": cov_joint,
    }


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
    if add_cdps_tot > 0.0:
        if sig_tot_sel <= 0.0:
            raise ValueError(f"Template cDPS com soma <= 0 na Metade B ({cut}, {sel}): {sig_tot_sel}")
        scale_sig = add_cdps_tot / sig_tot_sel
        if not np.isfinite(scale_sig) or scale_sig > 1e12:
            raise ValueError(f"scale_sig invalido na Metade B ({cut}, {sel}): {scale_sig}")
    else:
        scale_sig = 0.0

    if sdps_blk is not None and add_sdps_tot > 0.0:
        sdps_tot_sel = float(nsel(sdps_blk.tot, cut, sel))
        if sdps_tot_sel <= 0.0:
            raise ValueError(f"Template sDPS com soma <= 0 na Metade B ({cut}, {sel}): {sdps_tot_sel}")
        scale_sdps = add_sdps_tot / sdps_tot_sel
        if not np.isfinite(scale_sdps) or scale_sdps > 1e12:
            raise ValueError(f"scale_sdps invalido na Metade B ({cut}, {sel}): {scale_sdps}")
    else:
        scale_sdps = 0.0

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
                    # Semaforo N_eff nos bins do ajuste (sps, sdps, mix)
                    neff_mins, n_nonpos = [], 0
                    for jb_chk in (labs["sps"], labs["sdps"], mx):
                        sw_chk = np.concatenate([
                            _rebin2(jb_chk.tot[f"h_{o}_{sel}_{cut}"][0, 1:-1]) if rebin else jb_chk.tot[f"h_{o}_{sel}_{cut}"][0, 1:-1]
                            for o in obs
                        ])
                        sw2_chk = np.concatenate([
                            _rebin2(jb_chk.tot[f"h_{o}_{sel}_{cut}"][1, 1:-1]) if rebin else jb_chk.tot[f"h_{o}_{sel}_{cut}"][1, 1:-1]
                            for o in obs
                        ])
                        n_nonpos += int(np.sum(sw_chk[keep] <= 0.0))
                        with np.errstate(divide="ignore", invalid="ignore"):
                            ne = np.where(sw2_chk[keep] > 0, (sw_chk[keep] ** 2) / sw2_chk[keep], 0.0)
                        if len(ne):
                            neff_mins.append(float(np.min(ne)))
                    rec["model_C"] = fit_model_c(
                        pon, Con, ps0, C00, ps1, C11, C01, pm, Cm, keep, f0, T, r_on,
                        chi2_b_fixed=rec["model_B"]["fixed_alpha"]["chi2"],
                        neff_min_bin=(min(neff_mins) if neff_mins else None),
                        n_nonpos_bins=n_nonpos,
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


def _run_block3_physical_injections(
    labs: Dict[str, Jobs],
    cuts: Sequence[str],
    rng: np.random.Generator,
    n_splits_b3: int = 10,
) -> Dict[str, Any]:
    """Injection Tipo 2: SPS+sDPS+cDPS + Proxies R1/R2/R3 com mesma permutacao, NB=5 (J>=3*dim), rate_B e vies em g=1/sigma_eff."""
    if not all(k in labs for k in ("sps", "sdps", "sps01", "dpstruth")):
        return {"available": False}

    obs = ("dptrel", "ds")
    sel = "eq2"
    nb_b3 = NB // 2  # rebin2=True -> NB=5, dim=8, 3*8=24 <= 37/50
    tps_map = _synthetic_tps_shape(NB)
    rest_vec = np.concatenate([tps_map[o] for o in obs])

    out: Dict[str, Any] = {
        "available": True,
        "rebin2": True,
        "nb_per_obs": nb_b3,
        "n_splits_b3": int(n_splits_b3),
        "layer1_stress_envelope": {},
        "layer2_plausible_systematics": {},
    }

    j_tr = labs["sps"].J
    if not (labs["sdps"].J == j_tr and labs["sps01"].J == j_tr and labs["dpstruth"].J == j_tr):
        raise ValueError("Truth labels precisam ter o mesmo numero de jobs para split pareado")

    def _agg_g_seff(recs: List[Dict[str, float]], prefix: str) -> Dict[str, Any]:
        gs = np.array([r[f"{prefix}_g_bias_pct"] for r in recs], float)
        ss = np.array([r[f"{prefix}_seff_bias_pct"] for r in recs], float)
        ss_fin = ss[np.isfinite(ss)]
        return {
            "g_bias_median_pct": float(np.median(gs)) if len(gs) else float("nan"),
            "g_bias_iqr_pct": float(np.percentile(gs, 75) - np.percentile(gs, 25)) if len(gs) > 1 else 0.0,
            "seff_bias_median_pct": float(np.median(ss_fin)) if len(ss_fin) else float("inf"),
        }

    for cut in cuts:
        nd_mc = nsel(labs["dpstruth"].tot, cut, sel)
        ns1_mc = nsel(labs["sdps"].tot, cut, sel)
        ns0_mc = nsel(labs["sps"].tot, cut, sel)
        alpha_mc = float(ns1_mc / (nd_mc + ns1_mc))
        f_cdps_nom = float(nd_mc / (nd_mc + ns1_mc + ns0_mc))
        f_sdps_nom = float(ns1_mc / (nd_mc + ns1_mc + ns0_mc))

        scan_acc: Dict[float, List[Dict[str, float]]] = {t: [] for t in (10.0, 12.0, 15.0, 20.0, 25.0, 30.0)}
        r1_acc: Dict[float, List[Dict[str, float]]] = {fr: [] for fr in (0.0, 0.005, 0.01, 0.02, 0.05, 0.10)}
        r2_acc: List[Dict[str, float]] = []
        r3_acc: Dict[float, List[Dict[str, float]]] = {b: [] for b in (0.0, 0.25, 0.50, 1.0)}

        for _ in range(max(1, int(n_splits_b3))):
            # MESMA permutacao para todos os templates Truth (preserva C_01!)
            p_tr = rng.permutation(j_tr)
            tr_a, tr_b = p_tr[: j_tr // 2], p_tr[j_tr // 2 :]
            p_mx = rng.permutation(labs["mix"].J)
            mx_a_idx, mx_b_idx = p_mx[: labs["mix"].J // 2], p_mx[labs["mix"].J // 2 :]

            sps_a = StackJobs({k: v[tr_a] for k, v in labs["sps"].stk.items()})
            sps_b = StackJobs({k: v[tr_b] for k, v in labs["sps"].stk.items()})
            sdps_a = StackJobs({k: v[tr_a] for k, v in labs["sdps"].stk.items()})
            sdps_b = StackJobs({k: v[tr_b] for k, v in labs["sdps"].stk.items()})
            s01_a = StackJobs({k: v[tr_a] for k, v in labs["sps01"].stk.items()})
            dpt_b = StackJobs({k: v[tr_b] for k, v in labs["dpstruth"].stk.items()})
            mx_a = StackJobs({k: v[mx_a_idx] for k, v in labs["mix"].stk.items()})
            mx_b = StackJobs({k: v[mx_b_idx] for k, v in labs["mix"].stk.items()})
            off_b = None
            if "off" in labs:
                p_of = rng.permutation(labs["off"].J)
                off_b = StackJobs({k: v[p_of[labs["off"].J // 2 :]] for k, v in labs["off"].stk.items()})

            ps0_a, Ps0_a_jk, C00_a = _extract_shape_jk(sps_a, obs, sel, cut, rebin2=True)
            ps1_a, Ps1_a_jk, C11_a = _extract_shape_jk(sdps_a, obs, sel, cut, rebin2=True)
            ps01_a, _, C01s_a = _extract_shape_jk(s01_a, obs, sel, cut, rebin2=True)
            pm_a, _, Cm_a = _extract_shape_jk(mx_a, obs, sel, cut, rebin2=True)
            C01_a = _cross_cov_jk(Ps0_a_jk, Ps1_a_jk)
            T_a = float(nsel(mx_a.tot, cut, sel) / mx_a.tot[f"nz0_{cut}"][0])

            def _eval_pseudo(pon_b: StackJobs, seff_true: float, f0_b: float, r_on_p: float) -> Dict[str, float]:
                g_true = 1.0 / seff_true
                pon_v, _, Con_v = _extract_shape_jk(pon_b, obs, sel, cut, rebin2=True)
                keep = _keep_indices([pon_v, ps0_a, ps1_a, pm_a], nb_b3)
                fitA = fit_model_0_or_a(pon_v, Con_v, ps01_a, C01s_a, pm_a, Cm_a, keep, f0_b, T_a, r_on_p)
                fitB = fit_model_b(pon_v, Con_v, ps0_a, C00_a, ps1_a, C11_a, C01_a, pm_a, Cm_a, keep, f0_b, T_a, r_on_p, alpha_mc)
                fitR = fit_rate_b_direct(pon_b, sps_a, sdps_a, mx_a, obs[0], sel, cut, alpha_mc, rebin2=True)
                sA = fitA["sigma_eff"]
                sB = fitB["nuisance_profiled"]["rel_35pct"]["sigma_eff_cdps"]
                sR = fitR["sigma_eff_cdps"]
                gA = 1.0 / sA if np.isfinite(sA) and sA > 0 else 0.0
                gB = 1.0 / sB if np.isfinite(sB) and sB > 0 else 0.0
                gR = 1.0 / sR if np.isfinite(sR) and sR > 0 else 0.0
                return {
                    "A_g_bias_pct": (gA / g_true - 1.0) * 100.0,
                    "A_seff_bias_pct": (sA / seff_true - 1.0) * 100.0 if np.isfinite(sA) else float("inf"),
                    "B_g_bias_pct": (gB / g_true - 1.0) * 100.0,
                    "B_seff_bias_pct": (sB / seff_true - 1.0) * 100.0 if np.isfinite(sB) else float("inf"),
                    "rateB_g_bias_pct": (gR / g_true - 1.0) * 100.0,
                    "rateB_seff_bias_pct": (sR / seff_true - 1.0) * 100.0 if np.isfinite(sR) else float("inf"),
                }

            r_sps_b = float(nsel(sps_b.tot, cut, sel) / sps_b.tot[f"nz_{cut}"][0])
            T_b = float(nsel(mx_b.tot, cut, sel) / mx_b.tot[f"nz0_{cut}"][0])
            f0_est = float(sps_b.tot[f"nj_{cut}"][0][0] / sps_b.tot[f"nz_{cut}"][0])
            for seff_target in scan_acc:
                g_t = 1.0 / seff_target
                ratio_c = (g_t * f0_est * T_b) / max(r_sps_b, 1e-30)
                ratio_s = ratio_c * (alpha_mc / max(1.0 - alpha_mc, 1e-6))
                denom = 1.0 + ratio_c + ratio_s
                try:
                    pon_b, seff_true, f0_b, info = build_pseudo_on_v2(
                        sps_b, mx_b, cut, sel, f_cdps=ratio_c / denom, sdps_b=sdps_b, f_sdps=ratio_s / denom, bg_is_sps_from_on=True,
                    )
                    scan_acc[seff_target].append(_eval_pseudo(pon_b, seff_true, f0_b, info["r_on_pseudo"]))
                except ValueError:
                    continue

            for f_rest in r1_acc:
                if f_cdps_nom + f_sdps_nom + f_rest >= 0.98:
                    continue
                try:
                    pon_r1, seff_r1, f0_r1, info_r1 = build_pseudo_on_v2(
                        sps_b, mx_b, cut, sel, f_cdps=f_cdps_nom, sdps_b=sdps_b, f_sdps=f_sdps_nom,
                        bg_is_sps_from_on=True, rest_shape_d=rest_vec, f_rest=f_rest, obs_for_rest=obs,
                    )
                    r1_acc[f_rest].append(_eval_pseudo(pon_r1, seff_r1, f0_r1, info_r1["r_on_pseudo"]))
                except ValueError:
                    continue

            try:
                pon_r2, seff_r2, f0_r2, info_r2 = build_pseudo_on_v2(
                    sps_b, mx_b, cut, sel, f_cdps=f_cdps_nom, sdps_b=sdps_b, f_sdps=f_sdps_nom,
                    bg_is_sps_from_on=True, dpstruth_b=dpt_b, use_dpstruth_signal=True,
                )
                r2_acc.append(_eval_pseudo(pon_r2, seff_r2, f0_r2, info_r2["r_on_pseudo"]))
            except ValueError:
                continue

            if off_b is not None:
                for beta in r3_acc:
                    try:
                        pon_r3, seff_r3, f0_r3, info_r3 = build_pseudo_on_v2(
                            sps_b, mx_b, cut, sel, f_cdps=f_cdps_nom, sdps_b=sdps_b, f_sdps=f_sdps_nom,
                            bg_is_sps_from_on=True, beta_off_mix=beta, off_b=off_b,
                        )
                        r3_acc[beta].append(_eval_pseudo(pon_r3, seff_r3, f0_r3, info_r3["r_on_pseudo"]))
                    except ValueError:
                        continue

        seff_scan = []
        for seff_target, recs in scan_acc.items():
            if not recs:
                continue
            seff_scan.append({
                "sigma_eff_target": seff_target,
                "modelA": _agg_g_seff(recs, "A"),
                "modelB_prof35": _agg_g_seff(recs, "B"),
                "rateB": _agg_g_seff(recs, "rateB"),
            })

        r1_rows = [{"f_rest": fr, "tier": "stress" if fr >= 0.05 else "plausible", "modelB_prof35": _agg_g_seff(recs, "B"), "rateB": _agg_g_seff(recs, "rateB")}
                   for fr, recs in r1_acc.items() if recs]
        r3_rows = [{"beta": b, "tier": "stress" if b >= 0.5 else "plausible", "modelB_prof35": _agg_g_seff(recs, "B"), "rateB": _agg_g_seff(recs, "rateB")}
                   for b, recs in r3_acc.items() if recs]

        out["layer1_stress_envelope"][cut] = {
            "sigma_eff_scan_all": seff_scan,
            "proxy_R1_stress_5_10pct": [r for r in r1_rows if r["tier"] == "stress"],
            "proxy_R3_stress_beta_ge_05": [r for r in r3_rows if r["tier"] == "stress"],
        }
        out["layer2_plausible_systematics"][cut] = {
            "sigma_eff_scan_12_25mb": [r for r in seff_scan if 12.0 <= r["sigma_eff_target"] <= 25.0],
            "proxy_R1_plausible_0_2pct": [r for r in r1_rows if r["tier"] == "plausible"],
            "proxy_R2_dpstruth_vs_mix": {"modelB_prof35": _agg_g_seff(r2_acc, "B"), "rateB": _agg_g_seff(r2_acc, "rateB")},
            "proxy_R3_plausible_beta_025": [r for r in r3_rows if r["tier"] == "plausible"],
        }
    return out


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_real_diff_mpi_shape(
    truth_dir: Optional[str],
    cut: str,
    sel: str = "eq2",
    obs: Sequence[str] = ("dptrel", "ds"),
) -> Optional[np.ndarray]:
    """Extrai forma normalizada de `diff-MPI` (cat==2 & same_mpi==0) de arquivos truth_v2 (22 col)."""
    if not truth_dir or not os.path.isdir(truth_dir):
        return None
    files = sorted(glob.glob(os.path.join(truth_dir, "*.cat.txt")))
    rows = []
    for fp in files:
        if fp.endswith(".prl.cat.txt") or fp.endswith(".ak4full.cat.txt") or os.path.getsize(fp) <= 40:
            continue
        arr = np.loadtxt(fp, ndmin=2)
        if arr.size == 0 or arr.shape[1] != 22:
            continue
        m = np.isfinite(arr[:, 0]) & (np.abs(arr[:, 0]) <= 1e7)
        if np.any(m):
            rows.append(arr[m])
    if not rows:
        return None
    R = np.vstack(rows)
    w, ptz, nj = R[:, 0], R[:, 1], R[:, 2].astype(int)
    cat = (R[:, 5] > 0.5).astype(int) + (R[:, 6] > 0.5).astype(int)
    same = R[:, 13].astype(int)
    ms = (ptz < CUTS[cut]) & ((nj == 2) if sel == "eq2" else (nj >= 2)) & (cat == 2) & (same == 0)
    if int(np.sum(ms)) < 20:
        return None
    col_map = {"dptrel": 9, "ds": 10, "dphijj": 11}
    parts = []
    for o in obs:
        v = R[ms, col_map[o]]
        ws = w[ms]
        if o == "ds":
            ok = v >= 0.0
            v, ws = v[ok], ws[ok]
        h, _ = np.histogram(v, bins=EDGES[o], weights=ws)
        h = np.maximum(h, 0.0)
        s = float(h.sum())
        if s <= 0:
            return None
        parts.append(h / s)
    return np.concatenate(parts)


def run_2d_rest_bias_scan(
    labs: Dict[str, Jobs],
    cuts: Sequence[str],
    rng: np.random.Generator,
    truth_dir: Optional[str] = None,
    n_splits_grid: int = 5,
    n_random_draws: int = 50,
    outdir: Optional[str] = None,
    make_plots: bool = True,
) -> Dict[str, Any]:
    """Scan 2D (f_DPS^true x f_rest^true) + sorteios aleatorios em ON = SPS + DPS + rest."""
    if not all(k in labs for k in ("sps", "sdps", "sps01", "dpstruth", "mix")):
        return {"available": False}

    obs = ("dptrel", "ds")
    sel = "eq2"
    nb_b3 = NB // 2
    tps_map = _synthetic_tps_shape(NB)
    synth_vec = np.concatenate([tps_map[o] for o in obs])
    j_tr = labs["sps"].J

    f_dps_grid = (0.10, 0.20, 0.30, 0.40, 0.50)
    f_rest_grid = (0.00, 0.005, 0.01, 0.02, 0.05, 0.10)

    out: Dict[str, Any] = {
        "available": True,
        "f_dps_grid": list(f_dps_grid),
        "f_rest_grid": list(f_rest_grid),
        "n_splits_grid": int(n_splits_grid),
        "n_random_draws": int(n_random_draws),
        "by_cut": {},
        "plots": [],
    }

    for cut in cuts:
        nd_mc = nsel(labs["dpstruth"].tot, cut, sel)
        ns1_mc = nsel(labs["sdps"].tot, cut, sel)
        alpha_mc = float(ns1_mc / (nd_mc + ns1_mc)) if (nd_mc + ns1_mc) > 0 else 0.15

        proxies: Dict[str, np.ndarray] = {"proxy_R1_synth_tps": synth_vec}
        real_vec = extract_real_diff_mpi_shape(truth_dir, cut, sel=sel, obs=obs)
        if real_vec is not None:
            proxies["proxy_R1_real_diffMPI"] = real_vec

        cut_res: Dict[str, Any] = {}
        for pname, rest_vec in proxies.items():
            # 1) Grade 2D deterministica
            grid_rows = []
            for fd in f_dps_grid:
                fs = fd * (alpha_mc / max(1.0 - alpha_mc, 1e-6))
                for fr in f_rest_grid:
                    if fd + fs + fr >= 0.92:
                        continue
                    g_b_arr, g_r_arr, g_a_arr = [], [], []
                    for _ in range(max(1, int(n_splits_grid))):
                        p_tr = rng.permutation(j_tr)
                        tr_a, tr_b = p_tr[: j_tr // 2], p_tr[j_tr // 2 :]
                        p_mx = rng.permutation(labs["mix"].J)
                        mx_a_i, mx_b_i = p_mx[: labs["mix"].J // 2], p_mx[labs["mix"].J // 2 :]

                        sps_a = StackJobs({k: v[tr_a] for k, v in labs["sps"].stk.items()})
                        sps_b = StackJobs({k: v[tr_b] for k, v in labs["sps"].stk.items()})
                        sdps_a = StackJobs({k: v[tr_a] for k, v in labs["sdps"].stk.items()})
                        sdps_b = StackJobs({k: v[tr_b] for k, v in labs["sdps"].stk.items()})
                        s01_a = StackJobs({k: v[tr_a] for k, v in labs["sps01"].stk.items()})
                        mx_a = StackJobs({k: v[mx_a_i] for k, v in labs["mix"].stk.items()})
                        mx_b = StackJobs({k: v[mx_b_i] for k, v in labs["mix"].stk.items()})

                        try:
                            pon_b, seff_t, f0_b, info = build_pseudo_on_v2(
                                sps_b, mx_b, cut, sel, f_cdps=fd, sdps_b=sdps_b, f_sdps=fs,
                                bg_is_sps_from_on=True, rest_shape_d=rest_vec, f_rest=fr, obs_for_rest=obs,
                            )
                        except ValueError:
                            continue
                        ps0_a, Ps0_jk, C00_a = _extract_shape_jk(sps_a, obs, sel, cut, rebin2=True)
                        ps1_a, Ps1_jk, C11_a = _extract_shape_jk(sdps_a, obs, sel, cut, rebin2=True)
                        ps01_a, _, C01s_a = _extract_shape_jk(s01_a, obs, sel, cut, rebin2=True)
                        pm_a, _, Cm_a = _extract_shape_jk(mx_a, obs, sel, cut, rebin2=True)
                        C01_a = _cross_cov_jk(Ps0_jk, Ps1_jk)
                        T_a = float(nsel(mx_a.tot, cut, sel) / mx_a.tot[f"nz0_{cut}"][0])

                        pon_v, _, Con_v = _extract_shape_jk(pon_b, obs, sel, cut, rebin2=True)
                        keep = _keep_indices([pon_v, ps0_a, ps1_a, pm_a], nb_b3)
                        fitA = fit_model_0_or_a(pon_v, Con_v, ps01_a, C01s_a, pm_a, Cm_a, keep, f0_b, T_a, info["r_on_pseudo"])
                        fitB = fit_model_b(pon_v, Con_v, ps0_a, C00_a, ps1_a, C11_a, C01_a, pm_a, Cm_a, keep, f0_b, T_a, info["r_on_pseudo"], alpha_mc)
                        fitR = fit_rate_b_direct(pon_b, sps_a, sdps_a, mx_a, obs[0], sel, cut, alpha_mc, rebin2=True)

                        g_true = 1.0 / seff_t
                        for arr_dst, sv in ((g_a_arr, fitA["sigma_eff"]), (g_b_arr, fitB["nuisance_profiled"]["rel_35pct"]["sigma_eff_cdps"]), (g_r_arr, fitR["sigma_eff_cdps"])):
                            gv = (1.0 / sv) if (np.isfinite(sv) and sv > 0) else 0.0
                            arr_dst.append((gv / g_true - 1.0) * 100.0)

                    if g_r_arr:
                        grid_rows.append({
                            "f_dps_true": fd,
                            "f_rest_true": fr,
                            "rateB_g_bias_med_pct": float(np.median(g_r_arr)),
                            "modelB_g_bias_med_pct": float(np.median(g_b_arr)),
                            "modelA_g_bias_med_pct": float(np.median(g_a_arr)),
                        })

            # 2) Sorteios aleatorios (f_DPS, f_rest) para medir sensibilidade linear d(bias_g%)/d(f_rest%)
            rand_draws = []
            for _ in range(max(0, int(n_random_draws))):
                fd = float(rng.uniform(0.10, 0.55))
                fs = fd * (alpha_mc / max(1.0 - alpha_mc, 1e-6))
                fr = float(rng.uniform(0.00, 0.10))
                if fd + fs + fr >= 0.92:
                    continue
                p_tr = rng.permutation(j_tr)
                tr_a, tr_b = p_tr[: j_tr // 2], p_tr[j_tr // 2 :]
                p_mx = rng.permutation(labs["mix"].J)
                mx_a_i, mx_b_i = p_mx[: labs["mix"].J // 2], p_mx[labs["mix"].J // 2 :]

                sps_a = StackJobs({k: v[tr_a] for k, v in labs["sps"].stk.items()})
                sps_b = StackJobs({k: v[tr_b] for k, v in labs["sps"].stk.items()})
                sdps_a = StackJobs({k: v[tr_a] for k, v in labs["sdps"].stk.items()})
                sdps_b = StackJobs({k: v[tr_b] for k, v in labs["sdps"].stk.items()})
                s01_a = StackJobs({k: v[tr_a] for k, v in labs["sps01"].stk.items()})
                mx_a = StackJobs({k: v[mx_a_i] for k, v in labs["mix"].stk.items()})
                mx_b = StackJobs({k: v[mx_b_i] for k, v in labs["mix"].stk.items()})

                try:
                    pon_b, seff_t, f0_b, info = build_pseudo_on_v2(
                        sps_b, mx_b, cut, sel, f_cdps=fd, sdps_b=sdps_b, f_sdps=fs,
                        bg_is_sps_from_on=True, rest_shape_d=rest_vec, f_rest=fr, obs_for_rest=obs,
                    )
                except ValueError:
                    continue
                ps0_a, Ps0_jk, C00_a = _extract_shape_jk(sps_a, obs, sel, cut, rebin2=True)
                ps1_a, Ps1_jk, C11_a = _extract_shape_jk(sdps_a, obs, sel, cut, rebin2=True)
                ps01_a, _, C01s_a = _extract_shape_jk(s01_a, obs, sel, cut, rebin2=True)
                pm_a, _, Cm_a = _extract_shape_jk(mx_a, obs, sel, cut, rebin2=True)
                C01_a = _cross_cov_jk(Ps0_jk, Ps1_jk)
                T_a = float(nsel(mx_a.tot, cut, sel) / mx_a.tot[f"nz0_{cut}"][0])

                pon_v, _, Con_v = _extract_shape_jk(pon_b, obs, sel, cut, rebin2=True)
                keep = _keep_indices([pon_v, ps0_a, ps1_a, pm_a], nb_b3)
                fitA = fit_model_0_or_a(pon_v, Con_v, ps01_a, C01s_a, pm_a, Cm_a, keep, f0_b, T_a, info["r_on_pseudo"])
                fitB = fit_model_b(pon_v, Con_v, ps0_a, C00_a, ps1_a, C11_a, C01_a, pm_a, Cm_a, keep, f0_b, T_a, info["r_on_pseudo"], alpha_mc)
                fitR = fit_rate_b_direct(pon_b, sps_a, sdps_a, mx_a, obs[0], sel, cut, alpha_mc, rebin2=True)

                g_true = 1.0 / seff_t
                sR, sB, sA = fitR["sigma_eff_cdps"], fitB["nuisance_profiled"]["rel_35pct"]["sigma_eff_cdps"], fitA["sigma_eff"]
                gR = (1.0 / sR) if (np.isfinite(sR) and sR > 0) else 0.0
                gB = (1.0 / sB) if (np.isfinite(sB) and sB > 0) else 0.0
                gA = (1.0 / sA) if (np.isfinite(sA) and sA > 0) else 0.0
                rand_draws.append({
                    "f_dps_true": fd,
                    "f_rest_true": fr,
                    "rateB_g_bias_pct": (gR / g_true - 1.0) * 100.0,
                    "modelB_g_bias_pct": (gB / g_true - 1.0) * 100.0,
                    "modelA_g_bias_pct": (gA / g_true - 1.0) * 100.0,
                })

            slopes = {}
            if len(rand_draws) >= 5:
                xs_pct = np.array([r["f_rest_true"] * 100.0 for r in rand_draws])
                for key in ("rateB_g_bias_pct", "modelB_g_bias_pct", "modelA_g_bias_pct"):
                    ys = np.array([r[key] for r in rand_draws])
                    sl, ic = np.polyfit(xs_pct, ys, 1)
                    slopes[key] = {"slope_per_1pct_rest": float(sl), "intercept_pct": float(ic)}

            cut_res[pname] = {"grid_2d": grid_rows, "random_draws": rand_draws, "linear_sensitivity": slopes}

            if outdir and make_plots and grid_rows:
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt

                os.makedirs(outdir, exist_ok=True)
                fds_u = sorted({r["f_dps_true"] for r in grid_rows})
                frs_u = sorted({r["f_rest_true"] for r in grid_rows})
                fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), constrained_layout=True)
                for ax, mkey, title in (
                    (axes[0], "rateB_g_bias_med_pct", "rate_B (taxa+forma)"),
                    (axes[1], "modelB_g_bias_med_pct", "Modelo B (p35, forma)"),
                ):
                    mat = np.full((len(frs_u), len(fds_u)), np.nan)
                    for r in grid_rows:
                        mat[frs_u.index(r["f_rest_true"]), fds_u.index(r["f_dps_true"])] = r[mkey]
                    im = ax.imshow(mat, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-25, vmax=25)
                    ax.set_xticks(range(len(fds_u)))
                    ax.set_xticklabels([f"{x:.2f}" for x in fds_u])
                    ax.set_yticks(range(len(frs_u)))
                    ax.set_yticklabels([f"{y * 100:.1f}%" for y in frs_u])
                    ax.set_xlabel(r"$f_{\mathrm{DPS}}^{\mathrm{true}}$")
                    ax.set_ylabel(r"$f_{\mathrm{rest}}^{\mathrm{true}}$")
                    ax.set_title(f"{title} [{cut}, {pname}]")
                    for yi in range(len(frs_u)):
                        for xi in range(len(fds_u)):
                            if np.isfinite(mat[yi, xi]):
                                ax.text(xi, yi, f"{mat[yi, xi]:+.1f}", ha="center", va="center", fontsize=7.5)
                    fig.colorbar(im, ax=ax, label=r"Viés mediano em $g$ [%]")
                for ext in ("png", "pdf"):
                    p = os.path.join(outdir, f"rest_2d_bias_heatmap_{cut}_{pname}.{ext}")
                    fig.savefig(p, dpi=140)
                    out["plots"].append(p)
                plt.close(fig)

        out["by_cut"][cut] = cut_res

    if outdir:
        os.makedirs(outdir, exist_ok=True)
        with open(os.path.join(outdir, "rest_2d_bias_scan.json"), "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2, default=float)
    return out


def run_wave1_models_and_injections(
    npz_path: str,
    outdir: str,
    cuts: Sequence[str] = ("cz2", "cz5", "cz10", "cz20"),
    sels: Sequence[str] = ("eq2", "ge2"),
    n_splits: int = 25,
    n_splits_b3: int = 10,
    n_toys: int = 500,
    seed: int = 20260402,
    truth_dir: Optional[str] = None,
    only_rest_2d: bool = False,
    n_rest_draws: int = 50,
    make_plots: bool = True,
) -> Dict[str, Any]:
    if "incl" in cuts:
        raise ValueError("PROIBIDO --cut incl quando MIX estiver ativo (z_ptz_max=45 trunca incl).")

    os.makedirs(outdir, exist_ok=True)
    with np.load(npz_path) as d:
        labs = {l: Jobs(d, l) for l in ("on", "off", "mix", "sps", "sdps", "sps01", "dpstruth") if any(k.startswith(l + "__") for k in d.files)}
    if "on" not in labs or "mix" not in labs:
        raise KeyError("npz precisa conter pelo menos 'on' e 'mix'")

    rng = np.random.default_rng(np.random.SeedSequence(seed))
    if only_rest_2d:
        res_2d = run_2d_rest_bias_scan(
            labs, cuts, rng, truth_dir=truth_dir,
            n_splits_grid=5, n_random_draws=n_rest_draws, outdir=outdir, make_plots=make_plots,
        )
        print(f"Scan 2D + {n_rest_draws} sorteios ON=SPS+DPS+rest salvos em: {outdir}/rest_2d_bias_scan.json")
        return {"rest_2d_bias_scan": res_2d}

    b1 = _run_block1_real_on(labs, cuts, sels)
    b2 = _run_block2_stat_closure(labs, cuts, sels, n_splits=n_splits, n_toys=n_toys, rng=rng)
    b3 = _run_block3_physical_injections(labs, cuts, rng=rng, n_splits_b3=n_splits_b3)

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
    ap.add_argument("--n-splits-b3", type=int, default=10)
    ap.add_argument("--n-toys", type=int, default=500)
    ap.add_argument("--seed", type=int, default=20260402)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only-rest-2d", action="store_true")
    ap.add_argument("--n-rest-draws", type=int, default=50)
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--outdir", default="results/campaigns/campaign_009_model_validation/models_injections")
    args = ap.parse_args()
    run_wave1_models_and_injections(
        args.npz, args.outdir, cuts=args.cuts, sels=args.sels,
        n_splits=args.n_splits, n_splits_b3=args.n_splits_b3, n_toys=args.n_toys, seed=args.seed,
        truth_dir=args.truth_dir, only_rest_2d=args.only_rest_2d,
        n_rest_draws=args.n_rest_draws, make_plots=(not args.no_plots),
    )


if __name__ == "__main__":
    main()
