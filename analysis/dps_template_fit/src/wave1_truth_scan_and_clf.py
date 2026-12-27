#!/usr/bin/env python3
"""
wave1_truth_scan_and_clf.py

Onda 1 — Varredura de f_thr (Secao 2.1) e Classificador C-reduzido (Secao 3.4)
sobre os 100 jobs Truth existentes (cat.txt + truth.json), em NumPy + SciPy puro.

Uso:
  python3 -m analysis.dps_template_fit.src.wave1_truth_scan_and_clf \
      --truth-dir <dir_cat_txt> \
      [--npz <merged_v2.npz>] \
      --outdir results/campaigns/campaign_009_model_validation/truth_scan \
      --seed 20260401 --n-boot 4000
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
from scipy.optimize import minimize
from scipy.stats import chi2 as chi2dist

from analysis.common.io.onoff_common import CUTS, EDGES, NB, NJMAX
from analysis.dps_template_fit.src.fit_fdps import Jobs, nsel, shape_fit

MAX_ABS_WEIGHT = 1.0e7
CUMUL_SLICES = [("cz2", 0.0, 2.0), ("cz5", 0.0, 5.0), ("cz10", 0.0, 10.0), ("cz20", 0.0, 20.0), ("incl", 0.0, np.inf)]
EXCL_SLICES = [("ptz_0_2", 0.0, 2.0), ("ptz_2_5", 2.0, 5.0), ("ptz_5_10", 5.0, 10.0), ("ptz_10_20", 10.0, 20.0)]
ALL_SLICES = CUMUL_SLICES + EXCL_SLICES


BRANCH_SUFFIX = {"default": ".cat.txt", "common_prl": ".prl.cat.txt", "ak4_full": ".ak4full.cat.txt"}


def load_truth_jobs(truth_dir: str, branch: str = "default") -> Dict[str, Any]:
    """Carrega pares .truth.json + .cat.txt (12 ou 22 colunas) com guarda |w| <= 1e7."""
    if branch not in BRANCH_SUFFIX:
        raise ValueError(f"branch desconhecido: {branch}")
    jfiles = sorted(glob.glob(os.path.join(truth_dir, "*.truth.json")))
    if not jfiles:
        raise FileNotFoundError(f"Nenhum *.truth.json encontrado em {truth_dir}")

    rows_list = []
    job_idx_list = []
    tj_list = []
    n_spikes = 0
    suffix = BRANCH_SUFFIX[branch]

    for jid, jf in enumerate(jfiles):
        prefix = jf[: -len(".truth.json")]
        with open(jf, encoding="utf-8") as fh:
            tj_root = json.load(fh)
        tj = tj_root["branches"][branch] if (branch != "default" and "branches" in tj_root and branch in tj_root["branches"]) else tj_root
        tj_list.append(tj)
        cat_path = prefix + suffix
        if os.path.exists(cat_path) and os.path.getsize(cat_path) > 40:
            arr = np.loadtxt(cat_path, ndmin=2)
            if arr.size > 0 and arr.shape[1] in (12, 22):
                mask = np.isfinite(arr[:, 0]) & (np.abs(arr[:, 0]) <= MAX_ABS_WEIGHT)
                n_spikes += int(np.sum(~mask))
                if np.any(mask):
                    rows_list.append(arr[mask])
                    job_idx_list.append(np.full(int(np.sum(mask)), jid, dtype=int))

    ncol = rows_list[0].shape[1] if rows_list else 12
    rows = np.vstack(rows_list) if rows_list else np.zeros((0, ncol))
    job_idx = np.concatenate(job_idx_list) if job_idx_list else np.zeros(0, dtype=int)
    return {
        "n_jobs": len(jfiles),
        "branch": branch,
        "ncol": int(ncol),
        "truth_jsons": tj_list,
        "rows": rows,
        "job_idx": job_idx,
        "n_spikes_gt_1e7": n_spikes,
    }


def _jk_cov(per_job_vecs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Dado (J, K) por job (somas), retorna (full_sum, cov_jk) ou usa fn sobre somas."""
    tot = per_job_vecs.sum(0)
    return tot, per_job_vecs


def _fractions_and_cov_from_job_weights(
    wcat_job: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = 4000,
) -> Dict[str, Any]:
    """wcat_job: (J, 3). Retorna fracoes, cov 3x3 JK e cov 3x3 Bootstrap."""
    j_cnt = wcat_job.shape[0]
    tot = wcat_job.sum(0)
    wtot = float(tot.sum())
    frac = tot / wtot if wtot != 0 else np.zeros(3)

    if j_cnt >= 3:
        jk_vals = np.zeros((j_cnt, 3))
        for i in range(j_cnt):
            s = tot - wcat_job[i]
            d = s.sum()
            jk_vals[i] = s / d if d != 0 else 0.0
        dev = jk_vals - jk_vals.mean(0)
        cov_jk = (j_cnt - 1) / j_cnt * (dev.T @ dev)
    else:
        cov_jk = np.zeros((3, 3))

    if j_cnt >= 2 and n_boot > 0:
        # Bootstrap multinomial vetorizado sobre os J jobs
        mult = rng.multinomial(j_cnt, np.full(j_cnt, 1.0 / j_cnt), size=n_boot).astype(float)
        boot_sums = mult @ wcat_job  # (B, 3)
        b_tot = boot_sums.sum(1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            boot_f = np.where(b_tot != 0, boot_sums / b_tot, 0.0)
        cov_boot = np.cov(boot_f, rowvar=False, ddof=1)
    else:
        cov_boot = np.zeros((3, 3))

    return {
        "frac": frac.tolist(),
        "err_jk": np.sqrt(np.clip(np.diag(cov_jk), 0.0, None)).tolist(),
        "err_boot": np.sqrt(np.clip(np.diag(cov_boot), 0.0, None)).tolist(),
        "cov_jk": cov_jk.tolist(),
        "cov_boot": cov_boot.tolist(),
    }


def _paired_delta_frac(w_t_job: np.ndarray, w_ref_job: np.ndarray, mult_boot: Optional[np.ndarray]) -> Dict[str, Any]:
    """Calcula Delta f(t) = f(t) - f(0.5) pareado por job (JK + Bootstrap)."""
    j_cnt = w_t_job.shape[0]
    ft = w_t_job.sum(0) / max(w_t_job.sum(), 1e-300)
    fr = w_ref_job.sum(0) / max(w_ref_job.sum(), 1e-300)
    delta = ft - fr

    err_jk = np.zeros(3)
    if j_cnt >= 3:
        tot_t, tot_r = w_t_job.sum(0), w_ref_job.sum(0)
        vals = np.zeros((j_cnt, 3))
        for i in range(j_cnt):
            st = tot_t - w_t_job[i]
            sr = tot_r - w_ref_job[i]
            vals[i] = (st / max(st.sum(), 1e-300)) - (sr / max(sr.sum(), 1e-300))
        dev = vals - vals.mean(0)
        err_jk = np.sqrt((j_cnt - 1) / j_cnt * np.sum(dev * dev, axis=0))

    err_boot = np.zeros(3)
    if mult_boot is not None:
        bt = mult_boot @ w_t_job
        br = mult_boot @ w_ref_job
        dt = bt / np.maximum(bt.sum(1, keepdims=True), 1e-300)
        dr = br / np.maximum(br.sum(1, keepdims=True), 1e-300)
        err_boot = np.std(dt - dr, axis=0, ddof=1)

    return {"delta": delta.tolist(), "err_jk": err_jk.tolist(), "err_boot": err_boot.tolist()}


def _neff_traffic_light(sw: np.ndarray, sw2: np.ndarray) -> Dict[str, Any]:
    with np.errstate(divide="ignore", invalid="ignore"):
        neff_bins = np.where(sw2 > 0, (sw ** 2) / sw2, 0.0)
    tot_w, tot_w2 = float(sw.sum()), float(sw2.sum())
    neff_tot = float((tot_w ** 2) / tot_w2) if tot_w2 > 0 else 0.0
    min_bin = float(np.min(neff_bins)) if len(neff_bins) else 0.0
    n_nonpos = int(np.sum(sw <= 0.0))
    if n_nonpos > 0 or min_bin < 5.0 or neff_tot < 50.0:
        flag = "RED"
    elif neff_tot < 200.0 or min_bin < 15.0:
        flag = "YELLOW"
    else:
        flag = "GREEN"
    return {"status": flag, "neff_tot": neff_tot, "neff_min_bin": min_bin, "n_nonpos_bins": n_nonpos}


def _weighted_ks(v1: np.ndarray, w1: np.ndarray, v2: np.ndarray, w2: np.ndarray) -> float:
    if len(v1) == 0 or len(v2) == 0 or np.sum(w1) <= 0 or np.sum(w2) <= 0:
        return float("nan")
    grid = np.sort(np.unique(np.concatenate([v1, v2])))
    i1 = np.argsort(v1)
    i2 = np.argsort(v2)
    c1 = np.cumsum(w1[i1]) / np.sum(w1)
    c2 = np.cumsum(w2[i2]) / np.sum(w2)
    cdf1 = np.interp(grid, v1[i1], c1, left=0.0, right=1.0)
    cdf2 = np.interp(grid, v2[i2], c2, left=0.0, right=1.0)
    return float(np.max(np.abs(cdf1 - cdf2)))


def _paired_shape_stability(
    vals: np.ndarray,
    w: np.ndarray,
    job_idx: np.ndarray,
    n_jobs: int,
    cat_t: np.ndarray,
    cat_ref: np.ndarray,
    edges: np.ndarray,
    c: int,
) -> Dict[str, Any]:
    """Compara p_c(t) vs p_c(0.5) pareado por JK com fallback L1/KS se mal-condicionado."""
    nb = len(edges) - 1
    ht_j = np.zeros((n_jobs, nb))
    hr_j = np.zeros((n_jobs, nb))
    ht_w2 = np.zeros(nb)

    mt = cat_t == c
    mr = cat_ref == c
    mig_mask = mt ^ mr
    n_mig = int(np.sum(mig_mask))
    j_mig_nz = int(len(np.unique(job_idx[mig_mask]))) if n_mig > 0 else 0

    for j in range(n_jobs):
        mj = job_idx == j
        mjt = mj & mt
        mjr = mj & mr
        if np.any(mjt):
            ht_j[j], _ = np.histogram(vals[mjt], bins=edges, weights=w[mjt])
            ht_w2 += np.histogram(vals[mjt], bins=edges, weights=w[mjt] ** 2)[0]
        if np.any(mjr):
            hr_j[j], _ = np.histogram(vals[mjr], bins=edges, weights=w[mjr])

    st_tot, sr_tot = ht_j.sum(0), hr_j.sum(0)
    pt = st_tot / max(st_tot.sum(), 1e-300)
    pr = sr_tot / max(sr_tot.sum(), 1e-300)
    dp = pt - pr
    l1 = float(0.5 * np.sum(np.abs(dp)))
    ks = _weighted_ks(vals[mt], w[mt], vals[mr], w[mr])
    tl = _neff_traffic_light(st_tot, ht_w2)

    keep = np.where((st_tot > 0) | (sr_tot > 0))[0][:-1]
    chi2_val, p_val, kappa = float("nan"), float("nan"), float("inf")
    fallback_used = True
    fallback_reason = "insufficient_migrations"

    if len(keep) >= 1 and n_jobs >= 3 and n_mig >= 30 and j_mig_nz >= 30:
        jk_dp = np.zeros((n_jobs, len(keep)))
        for j in range(n_jobs):
            st_j = st_tot - ht_j[j]
            sr_j = sr_tot - hr_j[j]
            p_tj = st_j / max(st_j.sum(), 1e-300)
            p_rj = sr_j / max(sr_j.sum(), 1e-300)
            jk_dp[j] = (p_tj - p_rj)[keep]
        dev = jk_dp - jk_dp.mean(0)
        C = (n_jobs - 1) / n_jobs * (dev.T @ dev)
        evals = np.linalg.eigvalsh(0.5 * (C + C.T))
        rank = int(np.sum(evals > 1e-14 * max(evals[-1], 1e-30)))
        if evals[0] > 0 and rank == len(keep):
            kappa = float(evals[-1] / evals[0])
            if kappa <= 1e4:
                try:
                    chi2_val = float(dp[keep] @ np.linalg.solve(C, dp[keep]))
                    p_val = float(chi2dist.sf(chi2_val, len(keep)))
                    fallback_used = False
                    fallback_reason = "none"
                except np.linalg.LinAlgError:
                    fallback_reason = "singular_cov"
            else:
                fallback_reason = f"ill_conditioned_kappa={kappa:.1e}"
        else:
            fallback_reason = f"rank_deficient({rank}<{len(keep)})"
    elif n_mig < 30 or j_mig_nz < 30:
        fallback_reason = f"low_migrations(N={n_mig},J={j_mig_nz})"

    return {
        "n_mig": n_mig,
        "j_mig_nonzero": j_mig_nz,
        "l1_distance": l1,
        "ks_distance": ks,
        "chi2_paired": chi2_val,
        "ndof": int(len(keep)),
        "p_value": p_val,
        "kappa": kappa,
        "fallback_used": fallback_used,
        "fallback_reason": fallback_reason,
        "neff_light": tl,
    }


def _truth_npz_stacks_for_fthr(
    data_obj: Dict[str, Any],
    fthr: float,
    method: str = "gen",
) -> Dict[str, Dict[str, np.ndarray]]:
    """Constroi stacks (J, ...) de sps, sdps, sps01, dpstruth em um fthr dado."""
    n_jobs = data_obj["n_jobs"]
    rows = data_obj["rows"]
    job_idx = data_obj["job_idx"]
    tj_list = data_obj["truth_jsons"]
    cuts_list = list(CUTS.keys())

    stacks: Dict[str, Dict[str, np.ndarray]] = {}
    for lab in ("sps", "sdps", "sps01", "dpstruth"):
        stk: Dict[str, np.ndarray] = {}
        for c in cuts_list:
            stk[f"nz_{c}"] = np.zeros((n_jobs, 3))
            stk[f"nj_{c}"] = np.zeros((n_jobs, 2, NJMAX + 1))
            for s in ("eq2", "ge2"):
                for o in ("dptrel", "ds", "dphijj"):
                    stk[f"h_{o}_{s}_{c}"] = np.zeros((n_jobs, 2, NB + 2))
        stacks[lab] = stk

    for jid, tj in enumerate(tj_list):
        for k, c in enumerate(cuts_list):
            for lab in stacks:
                stacks[lab][f"nz_{c}"][jid] = (tj["nz_w"][k], tj["nz_w2"][k], tj["nz_n"][k])
            for lab in ("sps", "sps01"):
                stacks[lab][f"nj_{c}"][jid, :, 0] = (tj["n0_w"][k], tj["n0_w2"][k])
                stacks[lab][f"nj_{c}"][jid, :, 1] = (tj["n1_w"][k], tj["n1_w2"][k])

    if len(rows) > 0:
        w = rows[:, 0]
        w2 = w * w
        ptz = rows[:, 1]
        nj = rows[:, 2].astype(int)
        f1, f2 = (rows[:, 5], rows[:, 6]) if method == "gen" else (rows[:, 3], rows[:, 4])
        cat = (f1 > fthr).astype(int) + (f2 > fthr).astype(int)
        obs_vals = {"dptrel": rows[:, 9], "ds": rows[:, 10], "dphijj": rows[:, 11]}

        for c, cval in CUTS.items():
            mc = ptz < cval
            for k_cat, targets in ((0, ("sps", "sps01")), (1, ("sdps", "sps01")), (2, ("dpstruth",))):
                mk = mc & (cat == k_cat)
                if not np.any(mk):
                    continue
                j_sub = job_idx[mk]
                w_sub, w2_sub, nj_sub = w[mk], w2[mk], np.minimum(nj[mk], NJMAX)
                for lab in targets:
                    np.add.at(stacks[lab][f"nj_{c}"][:, 0], (j_sub, nj_sub), w_sub)
                    np.add.at(stacks[lab][f"nj_{c}"][:, 1], (j_sub, nj_sub), w2_sub)
                for s in ("eq2", "ge2"):
                    ms = mk & ((nj == 2) if s == "eq2" else (nj >= 2))
                    if not np.any(ms):
                        continue
                    js, ws, w2s = job_idx[ms], w[ms], w2[ms]
                    for o, varr in obs_vals.items():
                        v = varr[ms]
                        valid = (v >= 0.0) if o == "ds" else np.ones(len(v), dtype=bool)
                        if not np.any(valid):
                            continue
                        bidx = np.clip(np.searchsorted(EDGES[o], v[valid], side="right"), 1, NB)
                        for lab in targets:
                            np.add.at(stacks[lab][f"h_{o}_{s}_{c}"][:, 0], (js[valid], bidx), ws[valid])
                            np.add.at(stacks[lab][f"h_{o}_{s}_{c}"][:, 1], (js[valid], bidx), w2s[valid])
    return stacks


def _fit_sigma_eff_for_truth_stacks(
    d_npz: Any,
    labs_base: Dict[str, Jobs],
    truth_stacks: Dict[str, Dict[str, np.ndarray]],
    cut: str,
    sel: str,
    obs: Sequence[str] = ("dptrel", "ds"),
) -> Dict[str, float]:
    """Roda shape_fit rapido para Modelo A (sps01) e Modelo B (alpha_MC fixo)."""
    from analysis.dps_template_fit.src.closure_test import StackJobs
    on, mx = labs_base["on"], labs_base["mix"]
    sp_a = StackJobs(truth_stacks["sps01"])
    sp_0 = StackJobs(truth_stacks["sps"])
    sp_1 = StackJobs(truth_stacks["sdps"])
    dp_t = StackJobs(truth_stacks["dpstruth"])

    f0 = float(on.tot[f"nj_{cut}"][0][0] / on.tot[f"nz_{cut}"][0])
    r_on = float(nsel(on.tot, cut, sel) / on.tot[f"nz_{cut}"][0])
    T = float(nsel(mx.tot, cut, sel) / mx.tot[f"nz0_{cut}"][0])

    def _get_p(jb):
        out = []
        for o in obs:
            h = jb.tot[f"h_{o}_{sel}_{cut}"][0, 1:-1]
            s = h.sum()
            out.append(h / s if s > 0 else np.zeros_like(h))
        return np.concatenate(out)

    pon = _get_p(on)
    pm = _get_p(mx)
    ps01 = _get_p(sp_a)
    ps0 = _get_p(sp_0)
    ps1 = _get_p(sp_1)
    nb = len(pon) // len(obs)
    blocks = [(k * nb, (k + 1) * nb) for k in range(len(obs))]

    # Covariancias JK rapidas
    def _cov_p(jb):
        vals = []
        for j in range(jb.J):
            out = []
            for o in obs:
                h = jb.tot[f"h_{o}_{sel}_{cut}"][0, 1:-1] - jb.stk[f"h_{o}_{sel}_{cut}"][j, 0, 1:-1]
                s = h.sum()
                out.append(h / s if s > 0 else np.zeros_like(h))
            vals.append(np.concatenate(out))
        v = np.array(vals)
        dev = v - v.mean(0)
        return (jb.J - 1) / jb.J * (dev.T @ dev)

    Con = _cov_p(on)
    Cm = _cov_p(mx)
    Cs01 = _cov_p(sp_a)
    sfA = shape_fit(pon, Con, ps01, Cs01, pm, Cm, blocks)
    gA = (sfA["f"] * r_on) / (f0 * T) if f0 > 0 and T > 0 else float("nan")

    nd = nsel(dp_t.tot, cut, sel)
    ns1 = nsel(sp_1.tot, cut, sel)
    alpha_mc = ns1 / (nd + ns1) if (nd + ns1) > 0 else 0.0
    p_sig_B = alpha_mc * ps1 + (1.0 - alpha_mc) * pm
    Cs0 = _cov_p(sp_0)
    Cs1 = _cov_p(sp_1)
    sfB = shape_fit(pon, Con, ps0, Cs0, p_sig_B, (alpha_mc ** 2) * Cs1 + ((1.0 - alpha_mc) ** 2) * Cm, blocks)
    gB = ((1.0 - alpha_mc) * sfB["f"] * r_on) / (f0 * T) if f0 > 0 and T > 0 else float("nan")
    return {
        "g_A": float(gA),
        "sigma_eff_A": float(1.0 / gA) if gA > 0 else float("inf"),
        "f_A": float(sfA["f"]),
        "g_B": float(gB),
        "sigma_eff_B": float(1.0 / gB) if gB > 0 else float("inf"),
        "f_B": float(sfB["f"]),
        "alpha_MC": float(alpha_mc),
    }


def run_part_a_fthr_scan(
    data_obj: Dict[str, Any],
    fthr_grid: Sequence[float],
    n_boot: int,
    seed: int,
    d_npz: Optional[Any] = None,
    labs_base: Optional[Dict[str, Jobs]] = None,
) -> Dict[str, Any]:
    rows = data_obj["rows"]
    job_idx = data_obj["job_idx"]
    n_jobs = data_obj["n_jobs"]
    w = rows[:, 0]
    ptz = rows[:, 1]
    nj = rows[:, 2].astype(int)

    rng = np.random.default_rng(np.random.SeedSequence(seed))
    mult_boot = rng.multinomial(n_jobs, np.full(n_jobs, 1.0 / n_jobs), size=n_boot).astype(float) if n_jobs >= 2 and n_boot > 0 else None

    scan_res: Dict[str, Any] = {"fthr_grid": list(fthr_grid), "slices": {}}
    for meth, c1, c2 in (("gen", 5, 6), ("dr", 3, 4)):
        f1, f2 = rows[:, c1], rows[:, c2]
        mres: Dict[str, Any] = {}
        for s_name, lo, hi in ALL_SLICES:
            for sel in ("eq2", "ge2"):
                ms = (ptz >= lo) & (ptz < hi) & ((nj == 2) if sel == "eq2" else (nj >= 2))
                w_sub = w[ms]
                j_sub = job_idx[ms]
                f1_s, f2_s = f1[ms], f2[ms]

                wcat_by_t = {}
                cat_by_t = {}
                by_t = {}
                for t in fthr_grid:
                    cat = (f1_s > t).astype(int) + (f2_s > t).astype(int)
                    cat_by_t[t] = cat
                    wcat_job = np.zeros((n_jobs, 3))
                    for k_cat in (0, 1, 2):
                        mk = cat == k_cat
                        if np.any(mk):
                            np.add.at(wcat_job[:, k_cat], j_sub[mk], w_sub[mk])
                    wcat_by_t[t] = wcat_job
                    by_t[str(t)] = _fractions_and_cov_from_job_weights(wcat_job, rng, n_boot=n_boot)

                # Diferencas pareadas vs t = 0.5
                t_ref = 0.5 if 0.5 in fthr_grid else fthr_grid[len(fthr_grid) // 2]
                paired_deltas = {}
                shape_stab = {}
                for t in fthr_grid:
                    if t == t_ref:
                        continue
                    paired_deltas[str(t)] = _paired_delta_frac(wcat_by_t[t], wcat_by_t[t_ref], mult_boot)
                    if s_name in ("cz2", "cz10", "cz20"):
                        st_obs = {}
                        for o, col_o in (("dptrel", 9), ("ds", 10), ("dphijj", 11)):
                            vo = rows[ms, col_o]
                            vo_valid = vo >= 0.0 if o == "ds" else np.ones(len(vo), dtype=bool)
                            st_obs[o] = {
                                f"cat{c}": _paired_shape_stability(
                                    vo[vo_valid], w_sub[vo_valid], j_sub[vo_valid], n_jobs,
                                    cat_by_t[t][vo_valid], cat_by_t[t_ref][vo_valid], EDGES[o], c
                                )
                                for c in (0, 1, 2)
                            }
                        shape_stab[str(t)] = st_obs

                mres[f"{s_name}_{sel}"] = {
                    "by_fthr": by_t,
                    "t_ref": t_ref,
                    "paired_delta_vs_ref": paired_deltas,
                    "paired_shape_stability_vs_ref": shape_stab,
                }
        scan_res["slices"][meth] = mres

    # Diagnosticos continuos de ambiguidade (cz2, cz10, cz20, incl; eq2)
    f1_g, f2_g = rows[:, 5], rows[:, 6]
    f1_d, f2_d = rows[:, 3], rows[:, 4]
    hist2d, xedges, yedges = np.histogram2d(
        np.clip(f1_g, 0.0, 1.0), np.clip(f2_g, 0.0, 1.0),
        bins=np.linspace(0.0, 1.0, 11), weights=w,
    )
    grey1 = (f1_g >= 0.3) & (f1_g <= 0.7)
    grey2 = (f2_g >= 0.3) & (f2_g <= 0.7)
    cat1_g = ((f1_g > 0.5).astype(int) + (f2_g > 0.5).astype(int)) == 1
    wt = float(np.sum(w))
    scan_res["ambiguity_diagnostics"] = {
        "hist2d_frac1_frac2_gen": hist2d.tolist(),
        "edges": xedges.tolist(),
        "grey_zone_frac_j1_or_j2": float(np.sum(w[grey1 | grey2]) / wt) if wt != 0 else 0.0,
        "cat1_j1_is_mpi_frac": float(np.sum(w[cat1_g & (f1_g > 0.5)]) / max(np.sum(w[cat1_g]), 1e-300)),
        "cat1_j2_is_mpi_frac": float(np.sum(w[cat1_g & (f2_g > 0.5)]) / max(np.sum(w[cat1_g]), 1e-300)),
        "r_scale_dr_over_gen_mean_j1": float(np.sum(w[f1_g > 0.1] * (f1_d[f1_g > 0.1] / f1_g[f1_g > 0.1])) / max(np.sum(w[f1_g > 0.1]), 1e-300)),
        "r_scale_dr_over_gen_mean_j2": float(np.sum(w[f2_g > 0.1] * (f2_d[f2_g > 0.1] / f2_g[f2_g > 0.1])) / max(np.sum(w[f2_g > 0.1]), 1e-300)),
    }

    if rows.shape[1] == 22:
        same_col = rows[:, 13].astype(int)
        cat_g05 = (f1_g > 0.5).astype(int) + (f2_g > 0.5).astype(int)
        sm_sum = {}
        for s_name, lo, hi in CUMUL_SLICES:
            for sel in ("eq2", "ge2"):
                ms = (ptz >= lo) & (ptz < hi) & ((nj == 2) if sel == "eq2" else (nj >= 2)) & (cat_g05 == 2)
                w_same = float(np.sum(w[ms & (same_col == 1)]))
                w_diff = float(np.sum(w[ms & (same_col == 0)]))
                sm_sum[f"{s_name}_{sel}"] = {
                    "n_same": int(np.sum(same_col[ms] == 1)),
                    "n_diff": int(np.sum(same_col[ms] == 0)),
                    "n_amb": int(np.sum(same_col[ms] == -1)),
                    "same_frac_w": float(w_same / (w_same + w_diff)) if (w_same + w_diff) > 0 else float("nan"),
                }
        scan_res["same_mpi_summary"] = sm_sum

    # Estabilidade pareada de g(t) e sigma_eff(t) se --npz fornecido
    if d_npz is not None and labs_base is not None:
        seff_stab: Dict[str, Any] = {}
        t_ref = 0.5 if 0.5 in fthr_grid else fthr_grid[len(fthr_grid) // 2]
        by_t_fits = {str(t): {} for t in fthr_grid}
        for t in fthr_grid:
            tstk = _truth_npz_stacks_for_fthr(data_obj, t, method="gen")
            for cut in ("cz2", "cz5", "cz10", "cz20"):
                for sel in ("eq2", "ge2"):
                    by_t_fits[str(t)][f"{cut}_{sel}"] = _fit_sigma_eff_for_truth_stacks(d_npz, labs_base, tstk, cut, sel)
        seff_stab["by_fthr"] = by_t_fits
        seff_stab["t_ref"] = t_ref
        seff_stab["delta_vs_ref"] = {}
        for t in fthr_grid:
            if t == t_ref:
                continue
            dmap = {}
            for k in by_t_fits[str(t)]:
                vt, vr = by_t_fits[str(t)][k], by_t_fits[str(t_ref)][k]
                dmap[k] = {
                    "delta_g_A": vt["g_A"] - vr["g_A"],
                    "delta_sigma_eff_A": vt["sigma_eff_A"] - vr["sigma_eff_A"],
                    "delta_g_B": vt["g_B"] - vr["g_B"],
                    "delta_sigma_eff_B": vt["sigma_eff_B"] - vr["sigma_eff_B"],
                }
            seff_stab["delta_vs_ref"][str(t)] = dmap
        scan_res["sigma_eff_fthr_stability"] = seff_stab

    return scan_res


# ---------------- Parte B: Classificador C-reduzido (NumPy/SciPy puro) ----------------
def _roc_auc_weighted(y_bin: np.ndarray, scores: np.ndarray, w: np.ndarray) -> float:
    """ROC/AUC ponderada com pesos NLO (clipando negativos apenas na ordenacao? Nao: usa w assinado!)."""
    order = np.argsort(-scores)
    y_s = y_bin[order]
    w_s = w[order]
    pos_tot = float(np.sum(w_s[y_s == 1]))
    neg_tot = float(np.sum(w_s[y_s == 0]))
    if pos_tot <= 0 or neg_tot <= 0:
        return float("nan")
    tpr = np.concatenate([[0.0], np.cumsum(np.where(y_s == 1, w_s, 0.0)) / pos_tot])
    fpr = np.concatenate([[0.0], np.cumsum(np.where(y_s == 0, w_s, 0.0)) / neg_tot])
    return float(np.sum((fpr[1:] - fpr[:-1]) * 0.5 * (tpr[1:] + tpr[:-1])))


def _fit_lda(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> Dict[str, Any]:
    """Fisher LDA multiclasse com pesos NLO assinados w."""
    means = []
    priors = []
    Sw = np.zeros((X.shape[1], X.shape[1]))
    wtot = float(np.sum(w))
    for c in (0, 1, 2):
        mc = y == c
        wc = w[mc]
        sc = float(np.sum(wc))
        if abs(sc) < 1e-12:
            mu = np.zeros(X.shape[1])
            priors.append(1e-6)
        else:
            mu = np.sum(X[mc] * wc[:, None], axis=0) / sc
            priors.append(max(sc / wtot, 1e-6))
            diff = X[mc] - mu
            Sw += (diff * wc[:, None]).T @ diff
        means.append(mu)
    Sw = Sw / max(wtot, 1e-12) + 1e-4 * np.eye(X.shape[1])
    inv_Sw = np.linalg.inv(Sw)
    W = np.array([inv_Sw @ mu for mu in means])  # (3, 3)
    b = np.array([-0.5 * (mu @ inv_Sw @ mu) + np.log(pr) for mu, pr in zip(means, priors)])
    return {"W": W, "b": b}


def _predict_lda(mod: Dict[str, Any], X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    logits = X @ mod["W"].T + mod["b"]
    logits -= logits.max(1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(1, keepdims=True)
    return np.argmax(probs, axis=1), probs


def _fit_logreg(X: np.ndarray, y: np.ndarray, w: np.ndarray, l2: float = 1e-2) -> Dict[str, Any]:
    mu = X.mean(0)
    sd = np.maximum(X.std(0), 1e-6)
    Xs = (X - mu) / sd
    wa = np.abs(w)
    wa = wa / max(wa.mean(), 1e-12)
    n_feat = Xs.shape[1]

    def loss_grad(theta):
        T = theta.reshape(3, n_feat + 1)
        Z = Xs @ T[:, :-1].T + T[:, -1]
        Z -= Z.max(1, keepdims=True)
        P = np.exp(Z)
        P /= P.sum(1, keepdims=True)
        Y = np.eye(3)[y]
        loss = -np.mean(wa * np.sum(Y * np.log(np.clip(P, 1e-15, 1.0)), axis=1)) + 0.5 * l2 * np.sum(T[:, :-1] ** 2)
        diff = ((P - Y) * wa[:, None]) / len(Xs)
        gW = diff.T @ Xs + l2 * T[:, :-1]
        gb = diff.sum(0)
        return float(loss), np.hstack([gW, gb[:, None]]).ravel()

    res = minimize(loss_grad, np.zeros(3 * (n_feat + 1)), jac=True, method="L-BFGS-B", options={"maxiter": 150})
    return {"T": res.x.reshape(3, n_feat + 1), "mu": mu, "sd": sd}


def _predict_logreg(mod: Dict[str, Any], X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    Xs = (X - mod["mu"]) / mod["sd"]
    T = mod["T"]
    Z = Xs @ T[:, :-1].T + T[:, -1]
    Z -= Z.max(1, keepdims=True)
    P = np.exp(Z)
    P /= P.sum(1, keepdims=True)
    return np.argmax(P, axis=1), P


def _fit_tree(X: np.ndarray, y: np.ndarray, wa: np.ndarray, depth: int = 0, max_depth: int = 3) -> Dict[str, Any]:
    counts = np.array([np.sum(wa[y == c]) for c in (0, 1, 2)], float)
    tot = float(counts.sum())
    probs = counts / tot if tot > 0 else np.full(3, 1.0 / 3.0)
    if depth >= max_depth or len(X) < 30 or np.max(probs) > 0.98:
        return {"leaf": True, "probs": probs}
    best_gain = 0.0
    best_split = None
    parent_gini = 1.0 - np.sum(probs ** 2)
    for f in range(X.shape[1]):
        qs = np.quantile(X[:, f], np.linspace(0.1, 0.9, 9))
        for thr in np.unique(qs):
            ml = X[:, f] <= thr
            mr = ~ml
            wl, wr = float(np.sum(wa[ml])), float(np.sum(wa[mr]))
            if wl <= 0 or wr <= 0 or np.sum(ml) < 15 or np.sum(mr) < 15:
                continue
            pl = np.array([np.sum(wa[ml & (y == c)]) for c in (0, 1, 2)]) / wl
            pr = np.array([np.sum(wa[mr & (y == c)]) for c in (0, 1, 2)]) / wr
            gl = 1.0 - np.sum(pl ** 2)
            gr = 1.0 - np.sum(pr ** 2)
            gain = parent_gini - (wl * gl + wr * gr) / tot
            if gain > best_gain:
                best_gain = gain
                best_split = (f, float(thr), ml, mr)
    if best_split is None:
        return {"leaf": True, "probs": probs}
    f, thr, ml, mr = best_split
    return {
        "leaf": False, "feat": f, "thr": thr,
        "left": _fit_tree(X[ml], y[ml], wa[ml], depth + 1, max_depth),
        "right": _fit_tree(X[mr], y[mr], wa[mr], depth + 1, max_depth),
    }


def _predict_tree(node: Dict[str, Any], X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    probs = np.zeros((len(X), 3))
    for i in range(len(X)):
        cur = node
        while not cur["leaf"]:
            cur = cur["left"] if X[i, cur["feat"]] <= cur["thr"] else cur["right"]
        probs[i] = cur["probs"]
    return np.argmax(probs, axis=1), probs


def _fit_bayes_grid(X: np.ndarray, y: np.ndarray, w: np.ndarray, n_bins: int = 5) -> Dict[str, Any]:
    edges = [np.linspace(0.0, 1.0, n_bins + 1), np.linspace(0.0, np.pi, n_bins + 1), np.linspace(0.0, np.pi, n_bins + 1)]
    grid = np.ones((n_bins, n_bins, n_bins, 3), float)  # Laplace smoothing = 1
    idx = [np.clip(np.searchsorted(edges[k], X[:, k], side="right") - 1, 0, n_bins - 1) for k in range(3)]
    for c in (0, 1, 2):
        mc = y == c
        np.add.at(grid[:, :, :, c], (idx[0][mc], idx[1][mc], idx[2][mc]), np.maximum(w[mc], 0.0))
    probs = grid / np.maximum(grid.sum(-1, keepdims=True), 1e-12)
    return {"edges": edges, "probs": probs, "n_bins": n_bins}


def _predict_bayes_grid(mod: Dict[str, Any], X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    edges, n_bins = mod["edges"], mod["n_bins"]
    idx = [np.clip(np.searchsorted(edges[k], X[:, k], side="right") - 1, 0, n_bins - 1) for k in range(3)]
    probs = mod["probs"][idx[0], idx[1], idx[2]]
    return np.argmax(probs, axis=1), probs


def _fit_c1_cuts(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> Dict[str, Any]:
    """Otimiza cortes simples para sinal cat=2 vs (0+1): dptrel > t1 & ds < t2."""
    best_score, best_t = -1e18, (0.5, 2.0)
    y_sig = (y == 2).astype(int)
    for t1 in np.linspace(0.2, 0.8, 7):
        for t2 in np.linspace(0.8, 2.8, 6):
            pred = (X[:, 0] > t1) & (X[:, 1] < t2)
            tp = float(np.sum(w[pred & (y_sig == 1)]))
            fp = float(np.sum(w[pred & (y_sig == 0)]))
            sc = tp / np.sqrt(max(tp + fp, 1e-12)) if (tp + fp) > 0 else 0.0
            if sc > best_score:
                best_score, best_t = sc, (float(t1), float(t2))
    return {"t_dpt": best_t[0], "t_ds": best_t[1]}


def _predict_c1_cuts(mod: Dict[str, Any], X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    sig = (X[:, 0] > mod["t_dpt"]) & (X[:, 1] < mod["t_ds"])
    pred = np.where(sig, 2, 0)
    # Score continuo simples para ROC
    s2 = np.clip(0.5 + 0.5 * (X[:, 0] - mod["t_dpt"]) + 0.15 * (mod["t_ds"] - X[:, 1]), 0.0, 1.0)
    probs = np.column_stack([1.0 - s2, np.zeros_like(s2), s2])
    return pred, probs


def _evaluate_oof(y: np.ndarray, pred: np.ndarray, probs: np.ndarray, w: np.ndarray) -> Dict[str, Any]:
    cm_w = np.zeros((3, 3))
    fneg_cell = np.zeros((3, 3))
    for yt in (0, 1, 2):
        for yp in (0, 1, 2):
            m = (y == yt) & (pred == yp)
            cm_w[yt, yp] = float(np.sum(w[m]))
            fneg_cell[yt, yp] = float(np.mean(w[m] < 0)) if np.any(m) else 0.0
    tot_w = float(cm_w.sum())
    acc_w = float(np.trace(cm_w) / tot_w) if tot_w != 0 else 0.0
    eff = [float(cm_w[c, c] / cm_w[c, :].sum()) if cm_w[c, :].sum() != 0 else 0.0 for c in (0, 1, 2)]
    pur = [float(cm_w[c, c] / cm_w[:, c].sum()) if cm_w[:, c].sum() != 0 else 0.0 for c in (0, 1, 2)]
    auc_cdps = _roc_auc_weighted((y == 2).astype(int), probs[:, 2], w)
    auc_dps_tot = _roc_auc_weighted((y >= 1).astype(int), probs[:, 1] + probs[:, 2], w)
    return {
        "confusion_weighted": cm_w.tolist(),
        "f_neg_by_cell": fneg_cell.tolist(),
        "weighted_accuracy": acc_w,
        "efficiency_per_class": eff,
        "purity_per_class": pur,
        "auc_cat2_vs_01": auc_cdps,
        "auc_cat12_vs_0": auc_dps_tot,
    }


def run_part_b_classifier(data_obj: Dict[str, Any], fthr: float = 0.5) -> Dict[str, Any]:
    rows = data_obj["rows"]
    job_idx = data_obj["job_idx"]
    n_jobs = data_obj["n_jobs"]

    valid_ds = rows[:, 10] >= 0.0
    n_invalid_ds = int(np.sum(~valid_ds))
    R = rows[valid_ds]
    J_id = job_idx[valid_ds]
    w = R[:, 0]
    ptz = R[:, 1]
    X = R[:, [9, 10, 11]]  # APENAS {dptrel, ds, dphijj}
    y = (R[:, 5] > fthr).astype(int) + (R[:, 6] > fthr).astype(int)

    folds = np.array_split(np.arange(n_jobs), 5)
    models = {
        "C1_cuts": (_fit_c1_cuts, _predict_c1_cuts),
        "C2a_fisher_lda": (_fit_lda, _predict_lda),
        "C2b_logreg_l2": (_fit_logreg, _predict_logreg),
        "C2c_cart_depth3": (lambda Xtr, ytr, wtr: _fit_tree(Xtr, ytr, np.abs(wtr), max_depth=3), _predict_tree),
        "C2d_bayes_grid5": (_fit_bayes_grid, _predict_bayes_grid),
    }

    res: Dict[str, Any] = {
        "features": ["dptrel", "ds", "dphijj"],
        "anti_circularity_note": "ptz usado APENAS como estratificacao externa; proibido pre-selecionar eventos de fit_fdps usando C-reduzido treinado nesses mesmos observaveis.",
        "shared_cr_bias_note": "Metodo A (gen) e B (dr) compartilham viés de clusterizacao e Colour Reconnection (ColourReconnection:range=5.176).",
        "n_events_total": int(len(rows)),
        "n_events_invalid_ds_sentinel": n_invalid_ds,
        "fthr_target": float(fthr),
        "models": {},
    }

    for mname, (fit_fn, pred_fn) in models.items():
        oof_pred = np.zeros(len(R), dtype=int)
        oof_probs = np.zeros((len(R), 3), dtype=float)
        for fold_jobs in folds:
            m_te = np.isin(J_id, fold_jobs)
            m_tr = ~m_te
            if not np.any(m_tr) or not np.any(m_te):
                continue
            mod = fit_fn(X[m_tr], y[m_tr], w[m_tr])
            p_te, pr_te = pred_fn(mod, X[m_te])
            oof_pred[m_te] = p_te
            oof_probs[m_te] = pr_te

        ev_all = _evaluate_oof(y, oof_pred, oof_probs, w)
        by_ptz = {}
        for s_name, lo, hi in (("cz2", 0.0, 2.0), ("cz10", 0.0, 10.0), ("cz20", 0.0, 20.0)):
            ms = (ptz >= lo) & (ptz < hi)
            if np.any(ms):
                by_ptz[s_name] = _evaluate_oof(y[ms], oof_pred[ms], oof_probs[ms], w[ms])
        res["models"][mname] = {"incl": ev_all, "by_ptz": by_ptz}

    # Bloco paralelo para os novos observaveis angulares (cols 16..18: dphi_Zj1, dphi_Zj2, dptrel_Zjj) em 22 col
    if R.shape[1] == 22:
        extra_cols = {"dphi_Zj1": 16, "dphi_Zj2": 17, "dptrel_Zjj": 18}
        extra_auc: Dict[str, Any] = {}
        y_bin = (y == 2).astype(int)
        for ename, col_i in extra_cols.items():
            v = R[:, col_i]
            m_ok = v >= 0.0
            a1 = _roc_auc_weighted(y_bin[m_ok], v[m_ok], w[m_ok])
            a2 = _roc_auc_weighted(y_bin[m_ok], -v[m_ok], w[m_ok])
            extra_auc[ename] = {"incl_auc_cat2": float(max(a1, a2)) if np.isfinite(a1) else float("nan")}
            for s_name, lo, hi in (("cz2", 0.0, 2.0), ("cz10", 0.0, 10.0), ("cz20", 0.0, 20.0)):
                ms = m_ok & (ptz >= lo) & (ptz < hi)
                if np.any(ms):
                    b1 = _roc_auc_weighted(y_bin[ms], v[ms], w[ms])
                    b2 = _roc_auc_weighted(y_bin[ms], -v[ms], w[ms])
                    extra_auc[ename][f"{s_name}_auc_cat2"] = float(max(b1, b2)) if np.isfinite(b1) else float("nan")
        # LDA conjunto com 6 features ({dptrel, ds, dphijj, dphi_Zj1, dphi_Zj2, dptrel_Zjj})
        X6 = R[:, [9, 10, 11, 16, 17, 18]]
        m6 = np.all(X6 >= 0.0, axis=1)
        if np.sum(m6) > 50:
            oof6 = np.zeros((int(np.sum(m6)), 3))
            X6m, ym, wm, Jm = X6[m6], y[m6], w[m6], J_id[m6]
            for fold_jobs in folds:
                m_te = np.isin(Jm, fold_jobs)
                m_tr = ~m_te
                if np.any(m_tr) and np.any(m_te):
                    mod6 = _fit_lda(X6m[m_tr], ym[m_tr], wm[m_tr])
                    _, oof6[m_te] = _predict_lda(mod6, X6m[m_te])
            extra_auc["lda_6features"] = {
                "incl_auc_cat2": _roc_auc_weighted((ym == 2).astype(int), oof6[:, 2], wm),
                "cz10_auc_cat2": _roc_auc_weighted((ym[ptz[m6] < 10.0] == 2).astype(int), oof6[ptz[m6] < 10.0, 2], wm[ptz[m6] < 10.0]) if np.any(ptz[m6] < 10.0) else float("nan"),
                "cz2_auc_cat2": _roc_auc_weighted((ym[ptz[m6] < 2.0] == 2).astype(int), oof6[ptz[m6] < 2.0, 2], wm[ptz[m6] < 2.0]) if np.any(ptz[m6] < 2.0) else float("nan"),
            }
        res["extra_angular_auc_22col"] = extra_auc
    return res


def make_wave1_truth_plots(scan_res: Dict[str, Any], clf_res: Dict[str, Any], outdir: str) -> List[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    saved: List[str] = []
    fthrs = np.array(scan_res["fthr_grid"], float)

    # 1. Varredura f_thr em cz2, cz10, cz20 (eq2, gen)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True, constrained_layout=True)
    for ax, c in zip(axes, ("cz2", "cz10", "cz20")):
        sl = scan_res["slices"]["gen"][f"{c}_eq2"]["by_fthr"]
        for k_cat, lab, col in ((0, "cat=0 (SPS)", "C0"), (1, "cat=1 (sDPS)", "C1"), (2, "cat=2 (cDPS)", "C2")):
            ys = [sl[str(t)]["frac"][k_cat] for t in fthrs]
            es = [sl[str(t)]["err_jk"][k_cat] for t in fthrs]
            ax.errorbar(fthrs, ys, yerr=es, fmt="o-", color=col, label=lab)
        ax.set_title(f"{c} (eq2, gen)")
        ax.set_xlabel(r"$f_{\mathrm{thr}}$")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Fracao ponderada")
    axes[0].legend(frameon=False)
    for ext in ("png", "pdf"):
        p = os.path.join(outdir, f"truth_fthr_scan_eq2.{ext}")
        fig.savefig(p, dpi=140)
        saved.append(p)
    plt.close(fig)

    # 2. Mapa 2D (frac1_gen, frac2_gen)
    amb = scan_res["ambiguity_diagnostics"]
    h2d = np.array(amb["hist2d_frac1_frac2_gen"], float)
    ed = np.array(amb["edges"], float)
    fig, ax = plt.subplots(figsize=(5.6, 4.8), constrained_layout=True)
    im = ax.pcolormesh(ed, ed, np.maximum(h2d.T, 0.0), cmap="viridis")
    ax.axvline(0.5, color="w", ls="--", lw=1)
    ax.axhline(0.5, color="w", ls="--", lw=1)
    fig.colorbar(im, ax=ax, label="Soma de pesos")
    ax.set_xlabel("frac1_gen")
    ax.set_ylabel("frac2_gen")
    ax.set_title("Mapa 2D (frac1_gen, frac2_gen)")
    for ext in ("png", "pdf"):
        p = os.path.join(outdir, f"truth_frac1_frac2_2d.{ext}")
        fig.savefig(p, dpi=140)
        saved.append(p)
    plt.close(fig)

    # 3. Comparacao AUC dos modelos C-reduzido
    mnames = list(clf_res["models"].keys())
    aucs = [clf_res["models"][m]["incl"]["auc_cat2_vs_01"] for m in mnames]
    fig, ax = plt.subplots(figsize=(6.8, 4.0), constrained_layout=True)
    ax.bar(np.arange(len(mnames)), aucs, color="C0", alpha=0.85)
    ax.set_xticks(np.arange(len(mnames)))
    ax.set_xticklabels(mnames, rotation=20, ha="right")
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("AUC (cat=2 vs 0+1, out-of-fold)")
    ax.set_title("Classificador C-reduzido ({dptrel, ds, dphijj}, 5-fold CV)")
    ax.grid(axis="y", alpha=0.25)
    for ext in ("png", "pdf"):
        p = os.path.join(outdir, f"classifier_c_reduced_auc.{ext}")
        fig.savefig(p, dpi=140)
        saved.append(p)
    plt.close(fig)
    return saved


def run_wave1_truth_scan_and_clf(
    truth_dir: str,
    outdir: str,
    npz_path: Optional[str] = None,
    fthr_grid: Sequence[float] = (0.3, 0.4, 0.5, 0.6, 0.7),
    n_boot: int = 4000,
    seed: int = 20260401,
    make_plots: bool = True,
    branch: str = "default",
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    os.makedirs(outdir, exist_ok=True)
    data_obj = load_truth_jobs(truth_dir, branch=branch)
    d_npz = np.load(npz_path) if npz_path else None
    try:
        labs_base = {l: Jobs(d_npz, l) for l in ("on", "mix") if any(k.startswith(l + "__") for k in d_npz.files)} if d_npz is not None else None
        scan_res = run_part_a_fthr_scan(data_obj, fthr_grid=fthr_grid, n_boot=n_boot, seed=seed, d_npz=d_npz, labs_base=labs_base)
        clf_res = run_part_b_classifier(data_obj, fthr=0.5)
    finally:
        if d_npz is not None:
            d_npz.close()

    if make_plots:
        plots = make_wave1_truth_plots(scan_res, clf_res, outdir)
        scan_res["plots"] = plots

    with open(os.path.join(outdir, "truth_scan_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(scan_res, fh, indent=2, default=float)
    with open(os.path.join(outdir, "classifier_c_reduced.json"), "w", encoding="utf-8") as fh:
        json.dump(clf_res, fh, indent=2, default=float)
    print(f"Truth scan + C-reduzido salvos em: {outdir}")
    return scan_res, clf_res


def main() -> None:
    ap = argparse.ArgumentParser(description="Onda 1: Varredura f_thr + Classificador C-reduzido")
    ap.add_argument("--truth-dir", required=True)
    ap.add_argument("--npz", default=None)
    ap.add_argument("--fthr-grid", type=float, nargs="+", default=[0.3, 0.4, 0.5, 0.6, 0.7])
    ap.add_argument("--n-boot", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=20260401)
    ap.add_argument("--branch", default="default", choices=list(BRANCH_SUFFIX.keys()))
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--outdir", default="results/campaigns/campaign_009_model_validation/truth_scan")
    args = ap.parse_args()
    run_wave1_truth_scan_and_clf(
        args.truth_dir, args.outdir, npz_path=args.npz,
        fthr_grid=args.fthr_grid, n_boot=args.n_boot, seed=args.seed,
        make_plots=(not args.no_plots), branch=args.branch,
    )


if __name__ == "__main__":
    main()
