#!/usr/bin/env python3
"""
run_3tier_data_mixing.py -- Parallel 3-tier Real-Data Event Mixing for Run 2017H Low-PU.

Combines Z+0j seeds (SingleMuon D7_z_all) with a 3-tier unbiased dijet donor pool:
  - ZeroBias  (20 <= pT_j1 < 43 GeV, stitched to LowEGJet in [43, 84) GeV)
  - LowEGJet  (43 <= pT_j1 < 133 GeV)
  - HighEGJet (pT_j1 >= 133 GeV)

Applies CMS Tight JetID (j.Weight() > 0) and uses minimum-variance importance sampling
within K=20 disjoint jackknife blocks, exporting `onoff_common` .npz files for
`ana_onoffmix_merge_v2.py` and generating Data vs DPS-Mix vs MC comparison plots.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import multiprocessing as mp
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np

from analysis.data_das.src.das_to_onoff_npz import (
    Acc,
    CUTS,
    OBS,
    PB_TO_MB,
    _n_above_grid,
    clean_and_select_jets,
    compute_dps_observables,
    delta_r,
    fill_onoff_from_events,
    select_dimuon,
)

_CMS_CUTS_TEXT = (
    r"$\mathrm{anti}\text{-}k_T\ R=0.4,\ |y_j|<2.0,\ p_T^j>20\ \mathrm{GeV}$" + "\n"
    r"$60 < M_{\mu\mu} < 120\ \mathrm{GeV},\ p_T^\mu>25\ \mathrm{GeV},\ |y_\mu|<2.4$"
)


def _dynamic_ratio_ylim(
    vals_list: list[np.ndarray],
    errs_list: list[np.ndarray] | None = None,
    *,
    default_lo: float = 0.5,
    default_hi: float = 1.5,
    hard_lo: float = 0.0,
    hard_hi: float = 5.0,
) -> tuple[float, float]:
    """Computes clean ratio-panel Y limits that avoid clipping points above default_hi."""
    lows, highs = [], []
    for idx, v in enumerate(vals_list):
        arr = np.asarray(v, dtype=float)
        err = np.asarray(errs_list[idx], dtype=float) if (errs_list is not None and idx < len(errs_list)) else np.zeros_like(arr)
        fin = np.isfinite(arr)
        if not np.any(fin):
            continue
        e_clean = np.where(np.isfinite(err) & (err >= 0.0), err, 0.0)
        lows.append(float(np.nanmin(arr[fin] - e_clean[fin])))
        highs.append(float(np.nanmax(arr[fin] + e_clean[fin])))
    if not lows:
        return default_lo, default_hi
    min_v = min(lows)
    max_v = max(highs)
    span = max(0.2, max_v - min_v)
    lo = max(hard_lo, min(default_lo, min_v - 0.15 * span))
    hi = min(hard_hi, max(default_hi, max_v + 0.15 * span))
    return lo, hi


def stitch_zb_weight_from_donors(
    zb_donors: list[dict[str, Any]],
    low_donors: list[dict[str, Any]],
    pt_min: float = 43.0,
    pt_max: float = 84.0,
) -> dict[str, float]:
    """Computes effective pb/event for ZeroBias by matching LowEGJet in [pt_min, pt_max)."""
    sigma_low_ov = sum(
        float(d["w_pb"])
        for d in low_donors
        if pt_min <= float(d["pt1"]) < pt_max and float(d["w_pb"]) > 0.0
    )
    n_zb_ov = sum(1 for d in zb_donors if pt_min <= float(d["pt1"]) < pt_max)
    w_zb_pb = (sigma_low_ov / float(n_zb_ov)) if n_zb_ov > 0 else 0.0
    return {
        "w_zb_pb": float(w_zb_pb),
        "l_eff_zb_pb": float(1.0 / w_zb_pb) if w_zb_pb > 0.0 else 0.0,
        "sigma_low_overlap_pb": float(sigma_low_ov),
        "n_zb_overlap": float(n_zb_ov),
    }


def build_3tier_donor_pool(
    zb_donors: list[dict[str, Any]],
    low_donors: list[dict[str, Any]],
    high_donors: list[dict[str, Any]],
    *,
    w_zb_pb: float,
    pt_zb_max: float = 43.0,
    pt_low_max: float = 133.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Assembles disjoint 3-tier dijet donor pool with weights converted to mb."""
    pool: list[dict[str, Any]] = []
    n_zb, n_low, n_high = 0, 0, 0
    s_zb, s_low, s_high = 0.0, 0.0, 0.0

    if w_zb_pb > 0.0:
        w_zb_mb = float(w_zb_pb) * PB_TO_MB
        for d in zb_donors:
            if float(d["pt1"]) < pt_zb_max:
                pool.append({"jets": d["jets"], "w_mb": w_zb_mb, "tier": "zb"})
                n_zb += 1
                s_zb += w_zb_mb

    for d in low_donors:
        pt1 = float(d["pt1"])
        w_pb = float(d["w_pb"])
        if pt_zb_max <= pt1 < pt_low_max and w_pb > 0.0:
            w_mb = w_pb * PB_TO_MB
            pool.append({"jets": d["jets"], "w_mb": w_mb, "tier": "low"})
            n_low += 1
            s_low += w_mb

    for d in high_donors:
        pt1 = float(d["pt1"])
        w_pb = float(d["w_pb"])
        if pt1 >= pt_low_max and w_pb > 0.0:
            w_mb = w_pb * PB_TO_MB
            pool.append({"jets": d["jets"], "w_mb": w_mb, "tier": "high"})
            n_high += 1
            s_high += w_mb

    summary = {
        "n_zb": n_zb,
        "n_low": n_low,
        "n_high": n_high,
        "sigma_zb_mb": s_zb,
        "sigma_low_mb": s_low,
        "sigma_high_mb": s_high,
        "sigma_tot_mb": s_zb + s_low + s_high,
    }
    return pool, summary


def run_importance_sampled_mixing(
    z0_seeds: list[dict[str, Any]],
    donors_mb: list[dict[str, Any]],
    out_dir: str | Path,
    *,
    k_reuse: int = 20,
    n_blocks: int = 20,
    pt_min: float = 20.0,
    abs_y_max: float = 2.0,
    dr_mu_jet: float = 0.4,
    dr_jet_jet: float = 0.4,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Performs importance-sampled K-fold Event Mixing in disjoint jackknife blocks.

    Within each block, donors are sampled with probability p_i = w_i / sum(w),
    giving constant minimum-variance pair weight w_pair = w_Z * sigma_sel_mb / k_reuse.
    """
    if not z0_seeds or not donors_mb:
        raise ValueError(f"Insufficient events for mixing: Z+0j={len(z0_seeds)}, donors={len(donors_mb)}")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    n_dj_tot = len(donors_mb)
    n_b = max(1, min(int(n_blocks), len(z0_seeds), n_dj_tot))
    rng = np.random.default_rng(seed)

    z_idx = rng.permutation(len(z0_seeds))
    d_idx = rng.permutation(n_dj_tot)
    z_blocks = np.array_split(z_idx, n_b)
    d_blocks = np.array_split(d_idx, n_b)

    tot_attempted = 0
    tot_accepted = 0
    tot_veto_mu = 0
    tot_veto_jj = 0
    sigma_sel_tot_mb = sum(float(d["w_mb"]) for d in donors_mb)

    for b in range(n_b):
        zb = [z0_seeds[i] for i in z_blocks[b]]
        db = [donors_mb[i] for i in d_blocks[b]]
        w_arr = np.array([float(d["w_mb"]) for d in db], dtype=float)
        sum_w = float(np.sum(w_arr))
        sum_w2 = float(np.sum(w_arr * w_arr))
        probs = w_arr / sum_w
        sigma_sel_mb = sum_w * (float(n_dj_tot) / float(len(db)))
        neff_partners = (sum_w * sum_w / sum_w2) if sum_w2 > 0.0 else 0.0

        acc = Acc()
        b_veto_mu = 0
        b_veto_jj = 0
        k_draw = int(k_reuse)

        for zev in zb:
            z_info = zev["z_info"]
            w_z = float(zev["w"])
            w_z_scaled = w_z * sigma_sel_mb
            for c, cut in CUTS.items():
                if z_info["ptz"] < cut:
                    acc.d[f"nz_{c}"] += (w_z_scaled, w_z_scaled * w_z_scaled, 1.0)

            chosen = rng.choice(len(db), size=k_draw, replace=True, p=probs)
            mu1, mu2 = z_info["mu1"], z_info["mu2"]
            w_pair = w_z * sigma_sel_mb / float(k_draw)

            for pos in chosen:
                tot_attempted += 1
                dj_jets = db[int(pos)]["jets"]

                mu_overlap = any(
                    delta_r(j["eta"], j["phi"], mu["eta"], mu["phi"]) < dr_mu_jet
                    for j in dj_jets
                    for mu in (mu1, mu2)
                )
                if mu_overlap:
                    b_veto_mu += 1
                    tot_veto_mu += 1
                    continue

                jj_overlap = False
                for i1 in range(len(dj_jets)):
                    for i2 in range(i1 + 1, len(dj_jets)):
                        if delta_r(dj_jets[i1]["eta"], dj_jets[i1]["phi"], dj_jets[i2]["eta"], dj_jets[i2]["phi"]) < dr_jet_jet:
                            jj_overlap = True
                            break
                    if jj_overlap:
                        break
                if jj_overlap:
                    b_veto_jj += 1
                    tot_veto_jj += 1
                    continue

                tot_accepted += 1
                obs = compute_dps_observables(z_info, dj_jets)
                n_above = _n_above_grid(dj_jets, abs_y_max=abs_y_max)
                acc.fill(w_pair, z_info["ptz"], len(dj_jets), obs=obs, n_above=n_above, count_z=False)

        acc.save(
            out_path / f"partial_onoffmix_mix_{b:04d}.npz",
            extra={
                "mix_N": np.array([1]),
                "mix_sigma_sel_mb": np.array([sigma_sel_mb]),
                "mix_neff_partners": np.array([neff_partners]),
                "mix_veto_mu_jet": np.array([b_veto_mu]),
                "mix_veto_jet_jet": np.array([b_veto_jj]),
            },
        )

    p_acc = (float(tot_accepted) / float(tot_attempted)) if tot_attempted > 0 else 0.0
    return {
        "n_blocks": n_b,
        "n_z0": len(z0_seeds),
        "n_donors": n_dj_tot,
        "attempted": tot_attempted,
        "accepted": tot_accepted,
        "p_acc": p_acc,
        "veto_mu_jet": tot_veto_mu,
        "veto_jet_jet": tot_veto_jj,
        "sigma_sel_tot_mb": sigma_sel_tot_mb,
    }


def _rebin_if_needed(
    w: np.ndarray,
    w2: np.ndarray,
    edges: np.ndarray,
    rebin2: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not rebin2 or len(w) % 2 != 0:
        return w, w2, edges
    return w.reshape(-1, 2).sum(axis=1), w2.reshape(-1, 2).sum(axis=1), edges[::2]


def plot_data_mix_mc_comparison(
    merged_npz: str | Path,
    out_dir: str | Path,
    *,
    sel: str = "eq2",
    cuts: tuple[str, ...] = ("incl", "cz20", "cz10", "cz5"),
    rebin_low_stat: bool = False,
    also_log_dnn: bool = True,
) -> list[str]:
    """Generates CMS Work in Progress overlay plots: Data vs 3-tier DPS Mix vs MC."""
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cut_txt = {
        "incl": r"$p_{T}^{Z}$ inclusive",
        "cz20": r"$p_{T}^{Z} < 20\ \mathrm{GeV}$",
        "cz10": r"$p_{T}^{Z} < 10\ \mathrm{GeV}$",
        "cz5": r"$p_{T}^{Z} < 5\ \mathrm{GeV}$",
    }
    obs_xlabel = {
        "dptrel": r"$\Delta p_{T}^{\mathrm{rel}}(j_1, j_2)$",
        "ds": r"$\Delta S(Z, \mathrm{dijet})$ [rad]",
        "dphijj": r"$\Delta\phi(j_1, j_2)$ [rad]",
    }

    created: list[str] = []
    with np.load(merged_npz) as z:
        has_mc = f"off__h_dptrel_{sel}_incl" in z.files
        for cut in cuts:
            rebin2 = bool(rebin_low_stat and cut in ("cz10", "cz5"))
            for obs in OBS:
                kd = f"on__h_{obs}_{sel}_{cut}"
                kx = f"mix__h_{obs}_{sel}_{cut}"
                km = f"off__h_{obs}_{sel}_{cut}"
                if kd not in z.files or kx not in z.files:
                    continue

                edges_raw = z[f"edge_{obs}"]
                dw, dw2, edges = _rebin_if_needed(
                    np.sum(z[kd][:, 0, 1:-1], axis=0),
                    np.sum(z[kd][:, 1, 1:-1], axis=0),
                    edges_raw,
                    rebin2,
                )
                xw, xw2, _ = _rebin_if_needed(
                    np.sum(z[kx][:, 0, 1:-1], axis=0),
                    np.sum(z[kx][:, 1, 1:-1], axis=0),
                    edges_raw,
                    rebin2,
                )
                dtot = float(np.sum(dw))
                xtot = float(np.sum(xw))
                if dtot <= 0.0 or xtot <= 0.0:
                    continue

                widths = np.diff(edges)
                centers = 0.5 * (edges[:-1] + edges[1:])
                d_pdf = dw / (dtot * widths)
                d_err = np.sqrt(np.maximum(dw2, 0.0)) / (dtot * widths)
                x_pdf = xw / (xtot * widths)

                fig, (ax, rax) = plt.subplots(
                    2, 1, figsize=(7.2, 6.2), sharex=True, gridspec_kw={"height_ratios": [3, 1], "hspace": 0.06}
                )
                ax.step(edges, np.r_[x_pdf, x_pdf[-1]], where="post", color="#9467bd", lw=2.1, label="Data DPS Mix (3-tier)")

                m_pdf = None
                mw = None
                mtot = 0.0
                if has_mc and km in z.files:
                    mw, _, _ = _rebin_if_needed(
                        np.sum(z[km][:, 0, 1:-1], axis=0),
                        np.sum(z[km][:, 1, 1:-1], axis=0),
                        edges_raw,
                        rebin2,
                    )
                    mtot = float(np.sum(mw))
                    if mtot > 0.0:
                        m_pdf = mw / (mtot * widths)
                        ax.step(edges, np.r_[m_pdf, m_pdf[-1]], where="post", color="#1f77b4", ls="--", lw=1.7, label="MC FullSim (UL17 CP5)")

                ax.errorbar(centers, d_pdf, yerr=d_err, fmt="o", color="black", ms=4.2, lw=1.2, label="Data Run 2017H", zorder=5)
                ax.set_ylim(0.0, float(max(np.max(d_pdf), np.max(x_pdf), np.max(m_pdf) if m_pdf is not None else 0.0)) * 1.38)
                ax.set_ylabel(r"$(1/N)\,\mathrm{d}N/\mathrm{d}x$", fontsize=11)
                ax.legend(frameon=False, loc="upper left", fontsize=9.0)
                ax.text(0.0, 1.02, r"$\mathbf{CMS}\ \mathit{Work\ in\ Progress}$", transform=ax.transAxes, fontsize=11.5)
                ax.text(1.0, 1.02, r"219 pb$^{-1}$ (13 TeV)", transform=ax.transAxes, ha="right", fontsize=10.5)
                ax.text(
                    0.96, 0.94,
                    f"{cut_txt.get(cut, cut)}, "
                    + (r"$N_{\mathrm{jet}} = 2$" if sel == "eq2" else r"$N_{\mathrm{jet}} \geq 2$")
                    + "\n"
                    + _CMS_CUTS_TEXT,
                    transform=ax.transAxes, ha="right", va="top", fontsize=7.8,
                )

                rax.axhline(1.0, color="gray", ls="--", lw=1.0)
                if m_pdf is not None:
                    rm = np.divide(d_pdf, m_pdf, out=np.full_like(d_pdf, np.nan), where=(m_pdf > 0))
                    rax.plot(centers, rm, "o", ms=3.4, mfc="none", mec="#1f77b4", alpha=0.85, label="Data/MC")
                rx = np.divide(d_pdf, x_pdf, out=np.full_like(d_pdf, np.nan), where=(x_pdf > 0))
                rx_e = np.divide(d_err, x_pdf, out=np.full_like(d_err, np.nan), where=(x_pdf > 0))
                rax.errorbar(centers, rx, yerr=rx_e, fmt="o", color="#9467bd", ms=3.8, lw=1.0, label="Data/Mix")
                rax.set_ylim(0.2, 2.0)
                rax.set_ylabel("Data / Model", fontsize=9.8)
                rax.set_xlabel(obs_xlabel.get(obs, obs), fontsize=11)

                fp = out / f"data_vs_dpsmix_{obs}_{sel}_{cut}.png"
                fig.savefig(fp, dpi=150, bbox_inches="tight")
                plt.close(fig)
                created.append(str(fp))

                if also_log_dnn and cut == "cz10" and obs == "dptrel":
                    d_f = dw / dtot
                    d_fe = np.sqrt(np.maximum(dw2, 0.0)) / dtot
                    x_f = xw / xtot
                    m_f = (mw / mtot) if (mw is not None and mtot > 0.0) else None

                    fig_l, (ax_l, rax_l) = plt.subplots(
                        2, 1, figsize=(7.2, 6.2), sharex=True, gridspec_kw={"height_ratios": [3, 1], "hspace": 0.06}
                    )
                    ax_l.step(edges, np.r_[x_f, x_f[-1]], where="post", color="#9467bd", lw=2.1, label="Data DPS Mix (3-tier)")
                    if m_f is not None:
                        ax_l.step(edges, np.r_[m_f, m_f[-1]], where="post", color="#1f77b4", ls="--", lw=1.7, label="MC FullSim (UL17 CP5)")
                    ax_l.errorbar(centers, d_f, yerr=d_fe, fmt="o", color="black", ms=4.2, lw=1.2, label="Data Run 2017H", zorder=5)

                    pos_l = np.concatenate([d_f[d_f > 0], x_f[x_f > 0], m_f[m_f > 0] if m_f is not None else np.array([])])
                    ymin_l = max(1e-3, float(np.min(pos_l)) * 0.5) if pos_l.size > 0 else 1e-3
                    ymax_l = float(np.max(pos_l)) * 3.2 if pos_l.size > 0 else 1.0
                    ax_l.set_yscale("log")
                    ax_l.set_ylim(ymin_l, ymax_l)
                    ax_l.set_ylabel(r"$\mathrm{d}N / N$", fontsize=11)
                    ax_l.legend(frameon=False, loc="lower left", fontsize=9.0)
                    ax_l.text(0.0, 1.02, r"$\mathbf{CMS}\ \mathit{Work\ in\ Progress}$", transform=ax_l.transAxes, fontsize=11.5)
                    ax_l.text(1.0, 1.02, r"219 pb$^{-1}$ (13 TeV)", transform=ax_l.transAxes, ha="right", fontsize=10.5)
                    ax_l.text(
                        0.96, 0.94,
                        f"{cut_txt.get(cut, cut)}, "
                        + (r"$N_{\mathrm{jet}} = 2$" if sel == "eq2" else r"$N_{\mathrm{jet}} \geq 2$")
                        + "\n"
                        + _CMS_CUTS_TEXT,
                        transform=ax_l.transAxes, ha="right", va="top", fontsize=7.8,
                    )

                    rax_l.axhline(1.0, color="gray", ls="--", lw=1.0)
                    if m_f is not None:
                        rm_l = np.divide(d_f, m_f, out=np.full_like(d_f, np.nan), where=(m_f > 0))
                        rax_l.plot(centers, rm_l, "o", ms=3.4, mfc="none", mec="#1f77b4", alpha=0.85, label="Data/MC")
                    rx_l = np.divide(d_f, x_f, out=np.full_like(d_f, np.nan), where=(x_f > 0))
                    rx_le = np.divide(d_fe, x_f, out=np.full_like(d_fe, np.nan), where=(x_f > 0))
                    rax_l.errorbar(centers, rx_l, yerr=rx_le, fmt="o", color="#9467bd", ms=3.8, lw=1.0, label="Data/Mix")
                    rax_l.set_ylim(0.2, 2.0)
                    rax_l.set_ylabel("Data / Model", fontsize=9.8)
                    rax_l.set_xlabel(obs_xlabel.get(obs, obs), fontsize=11)

                    fp_l = out / f"data_vs_dpsmix_{obs}_{sel}_{cut}_log_dnn.png"
                    fig_l.savefig(fp_l, dpi=150, bbox_inches="tight")
                    plt.close(fig_l)
                    created.append(str(fp_l))
    return created


def plot_prl_observables_data_mc(
    merged_npz: str | Path,
    out_dir: str | Path,
    *,
    sigma_eff_ref_mb: float = 15.0,
) -> list[str]:
    """Generates PRL 132 (2024) cumulative jet-rate and multiplicity plots from merged .npz."""
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.gridspec as gridspec  # noqa: PLC0415
    import matplotlib.pyplot as plt  # noqa: PLC0415
    from matplotlib.ticker import FixedLocator, ScalarFormatter  # noqa: PLC0415

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    created: list[str] = []

    cut_labels = {
        "incl": r"$p_T^Z$ inclusive",
        "cz20": r"$p_T^Z < 20$ GeV",
        "cz10": r"$p_T^Z < 10$ GeV",
        "cz5": r"$p_T^Z < 5$ GeV",
        "cz2": r"$p_T^Z < 2$ GeV",
    }
    colors = {
        "incl": "#1f77b4",
        "cz20": "#ff7f0e",
        "cz10": "#2ca02c",
        "cz5": "#d62728",
        "cz2": "#9467bd",
    }

    def _apply_prl_ptmin_xaxis(ax: Any) -> None:
        ax.set_xscale("log")
        ax.set_xlim(2.0, 60.0)
        ax.xaxis.set_major_locator(FixedLocator([2, 3, 5, 10, 20, 30, 40, 50, 60]))
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.ticklabel_format(axis="x", style="plain")
        ax.axvspan(2.0, 20.0, color="#dddddd", alpha=0.35, zorder=0)
        ax.axvline(20.0, color="gray", ls=":", lw=1.1, zorder=1)

    with np.load(merged_npz) as z:
        thr = np.asarray(z["thr_grid"], dtype=float)
        mask = (thr >= 20.0) & (thr <= 60.0)
        pts = thr[mask]
        has_mc = "off__nja_incl" in z.files
        has_mix = "mix__nja_cz10" in z.files

        def _mean_nja(lab: str, cut: str) -> tuple[np.ndarray, np.ndarray]:
            nz_key = f"{lab}__nz0_{cut}" if lab == "mix" else f"{lab}__nz_{cut}"
            nz = float(np.sum(z[nz_key])) if lab == "mix" else float(np.sum(z[nz_key][:, 0]))
            if nz <= 0.0:
                return np.zeros_like(pts), np.zeros_like(pts)
            w = np.sum(z[f"{lab}__nja_{cut}"][:, 0, :], axis=0)[mask]
            w2 = np.sum(z[f"{lab}__nja_{cut}"][:, 1, :], axis=0)[mask]
            return w / nz, np.sqrt(np.maximum(w2, 0.0)) / nz

        # 1) prl_mean_njet_vs_ptmin.png (linear 18..62 GeV with full headroom)
        fig1, (ax1, rax1) = plt.subplots(
            2, 1, figsize=(7.6, 6.4), sharex=True, gridspec_kw={"height_ratios": [3, 1], "hspace": 0.06}
        )
        r_vals_1, r_errs_1 = [], []
        top_vals_1 = []
        for c in ("incl", "cz20", "cz10", "cz5", "cz2"):
            dm, de = _mean_nja("on", c)
            pos = dm > 0
            if np.any(pos):
                top_vals_1.append(dm[pos])
                ax1.errorbar(pts[pos], dm[pos], yerr=de[pos], fmt="o", ms=4.5, lw=1.1, color=colors[c], label=f"Data {cut_labels[c]}")
            if has_mc and f"off__nja_{c}" in z.files:
                mm, _ = _mean_nja("off", c)
                pos_m = mm > 0
                if np.any(pos_m):
                    top_vals_1.append(mm[pos_m])
                    ax1.plot(pts[pos_m], mm[pos_m], "--", lw=1.6, color=colors[c])
                if c in ("incl", "cz20", "cz10"):
                    rat = np.divide(dm, mm, out=np.full_like(dm, np.nan), where=(mm > 0))
                    rat_e = np.divide(de, mm, out=np.full_like(de, np.nan), where=(mm > 0))
                    r_vals_1.append(rat)
                    r_errs_1.append(rat_e)
                    rax1.errorbar(pts, rat, yerr=rat_e, fmt="o", ms=3.8, lw=1.0, color=colors[c], label=cut_labels[c])

        ax1.set_yscale("log")
        ax1.set_xlim(18.0, 62.0)
        if top_vals_1:
            all_t1 = np.concatenate(top_vals_1)
            ax1.set_ylim(max(1e-5, float(np.min(all_t1)) * 0.4), float(np.max(all_t1)) * 3.5)
        ax1.set_ylabel(r"$\langle n_{\mathrm{jet}}(p_T > p_T^{\min},\, |y|<2.0)\rangle$", fontsize=10.5)
        ax1.legend(frameon=False, loc="lower left", ncol=2, fontsize=8.0)
        ax1.text(0.0, 1.02, r"$\mathbf{CMS}\ \mathit{Work\ in\ Progress}$", transform=ax1.transAxes, fontsize=11.5)
        ax1.text(1.0, 1.02, r"219 pb$^{-1}$ (13 TeV)", transform=ax1.transAxes, ha="right", fontsize=10.5)
        cuts_note_1 = _CMS_CUTS_TEXT + ("\nMarkers: Data | Dashed: MC (UL17 CP5)" if has_mc else "")
        ax1.text(0.97, 0.95, cuts_note_1, transform=ax1.transAxes, ha="right", va="top", fontsize=7.8)

        rax1.axhline(1.0, color="gray", ls="--", lw=1.0)
        lo1, hi1 = _dynamic_ratio_ylim(r_vals_1, r_errs_1, default_lo=0.5, default_hi=1.5)
        rax1.set_ylim(lo1, hi1)
        rax1.set_ylabel("Data / MC", fontsize=10)
        rax1.set_xlabel(r"$p_{T,j}^{\min}$ [GeV]", fontsize=11)
        rax1.legend(frameon=False, loc="upper right", ncol=3, fontsize=8.0)
        fp1 = out / "prl_mean_njet_vs_ptmin.png"
        fig1.savefig(fp1, dpi=150, bbox_inches="tight")
        plt.close(fig1)
        created.append(str(fp1))

        # 2) prl_fig3_{cz2,cz10}_data_mc_mix.png (linear 18..62 GeV) + 1 copy 2..60 GeV
        def _plot_fig3_single(cut_key: str, out_path: Path, *, full_2to60: bool = False) -> None:
            fig_c, (ax_c, rax_c) = plt.subplots(
                2, 1, figsize=(7.6, 6.4), sharex=True, gridspec_kw={"height_ratios": [3, 1], "hspace": 0.06}
            )
            if full_2to60:
                _apply_prl_ptmin_xaxis(ax_c)
                _apply_prl_ptmin_xaxis(rax_c)
            else:
                ax_c.set_xlim(18.0, 62.0)

            top_vals_c = []
            dm, de = _mean_nja("on", cut_key)
            pos_d = dm > 0
            if np.any(pos_d):
                top_vals_c.append(dm[pos_d])
                ax_c.errorbar(pts[pos_d], dm[pos_d], yerr=de[pos_d], fmt="o", ms=4.8, lw=1.2, color="black", label="Data Run 2017H", zorder=5)

            r_vals_c, r_errs_c = [], []
            if has_mc and f"off__nja_{cut_key}" in z.files:
                mm, _ = _mean_nja("off", cut_key)
                pos_m = mm > 0
                if np.any(pos_m):
                    top_vals_c.append(mm[pos_m])
                    ax_c.plot(pts[pos_m], mm[pos_m], "--", lw=1.9, color="#1f77b4", label="MC FullSim (UL17 CP5)")
                rm = np.divide(dm, mm, out=np.full_like(dm, np.nan), where=(mm > 0))
                r_vals_c.append(rm)
                r_errs_c.append(np.zeros_like(rm))
                rax_c.plot(pts, rm, "o", ms=4.0, mfc="none", mec="#1f77b4", alpha=0.9, label="Data / MC")

            if has_mix and f"mix__nja_{cut_key}" in z.files:
                tm, te = _mean_nja("mix", cut_key)
                xm = tm / float(sigma_eff_ref_mb)
                xe = te / float(sigma_eff_ref_mb)
                pos_x = xm > 0
                if np.any(pos_x):
                    top_vals_c.append(xm[pos_x])
                    ax_c.plot(pts[pos_x], xm[pos_x], "-", lw=2.0, color="#9467bd", label=rf"Data DPS Mix ($T_{{\mathrm{{Mix}}}} / {sigma_eff_ref_mb:g}\ \mathrm{{mb}}$)")
                    ax_c.fill_between(pts[pos_x], np.maximum(1e-7, (xm - xe)[pos_x]), (xm + xe)[pos_x], color="#9467bd", alpha=0.22)
                rx = np.divide(dm, xm, out=np.full_like(dm, np.nan), where=(xm > 0))
                rxe = np.divide(de, xm, out=np.full_like(de, np.nan), where=(xm > 0))
                r_vals_c.append(rx)
                r_errs_c.append(rxe)
                rax_c.errorbar(pts, rx, yerr=rxe, fmt="o", ms=4.0, lw=1.0, color="#9467bd", label="Data / Mix")

            ax_c.set_yscale("log")
            if top_vals_c:
                all_tc = np.concatenate(top_vals_c)
                ax_c.set_ylim(max(1e-5, float(np.min(all_tc)) * 0.4), float(np.max(all_tc)) * 3.5)
            ax_c.set_ylabel(r"$\langle n_{\mathrm{jet}}(p_T > p_T^{\min},\, |y|<2.0)\rangle$", fontsize=10.5)
            ax_c.legend(frameon=False, loc="lower left", fontsize=8.5)
            ax_c.text(0.0, 1.02, r"$\mathbf{CMS}\ \mathit{Work\ in\ Progress}$", transform=ax_c.transAxes, fontsize=11.5)
            ax_c.text(1.0, 1.02, r"219 pb$^{-1}$ (13 TeV)", transform=ax_c.transAxes, ha="right", fontsize=10.5)
            if full_2to60:
                ax_c.text(
                    0.34, 0.45,
                    "CMS AK4 jet threshold\n" + r"($p_T^j < 20$ GeV)",
                    transform=ax_c.transAxes, ha="center", va="center", fontsize=8.5, color="#444444",
                )
                ax_c.text(
                    0.04, 0.95,
                    f"{cut_labels[cut_key]}\n{_CMS_CUTS_TEXT}",
                    transform=ax_c.transAxes, ha="left", va="top", fontsize=7.8,
                )
            else:
                ax_c.text(
                    0.97, 0.95,
                    f"{cut_labels[cut_key]}\n{_CMS_CUTS_TEXT}",
                    transform=ax_c.transAxes, ha="right", va="top", fontsize=8.0,
                )

            rax_c.axhline(1.0, color="gray", ls="--", lw=1.0)
            loc_y, hic_y = _dynamic_ratio_ylim(r_vals_c, r_errs_c, default_lo=0.3, default_hi=2.0)
            rax_c.set_ylim(loc_y, hic_y)
            rax_c.set_ylabel("Data / Model", fontsize=10)
            rax_c.set_xlabel(r"$p_{T,j}^{\min}$ [GeV]", fontsize=11)
            rax_c.legend(frameon=False, loc="upper left", ncol=2, fontsize=8.2)
            fig_c.savefig(out_path, dpi=150, bbox_inches="tight")
            plt.close(fig_c)
            created.append(str(out_path))

        _plot_fig3_single("cz2", out / "prl_fig3_cz2_data_mc_mix.png", full_2to60=False)
        _plot_fig3_single("cz10", out / "prl_fig3_cz10_data_mc_mix.png", full_2to60=False)
        _plot_fig3_single("cz2", out / "prl_fig3_cz2_data_mc_mix_2to60.png", full_2to60=True)

        # 3) prl_njet_multiplicity_cuts.png (dynamic Data/MC Y-axis + full cuts)
        fig2 = plt.figure(figsize=(10.6, 8.2))
        outer = gridspec.GridSpec(2, 2, wspace=0.28, hspace=0.32)
        nj_edges = np.arange(-0.5, 6.5, 1.0)
        nj_centers = np.arange(0, 6, dtype=float)
        for idx, c in enumerate(("incl", "cz20", "cz10", "cz5")):
            inner = gridspec.GridSpecFromSubplotSpec(
                2, 1, subplot_spec=outer[idx // 2, idx % 2], height_ratios=[3.2, 1.1], hspace=0.06
            )
            ax = fig2.add_subplot(inner[0])
            rax = fig2.add_subplot(inner[1], sharex=ax)
            dnz = float(np.sum(z[f"on__nz_{c}"][:, 0]))
            dw = np.sum(z[f"on__nj_{c}"][:, 0, :6], axis=0) / max(dnz, 1e-12)
            de = np.sqrt(np.maximum(np.sum(z[f"on__nj_{c}"][:, 1, :6], axis=0), 0.0)) / max(dnz, 1e-12)
            mp = None
            if has_mc and f"off__nj_{c}" in z.files:
                mnz = float(np.sum(z[f"off__nz_{c}"][:, 0]))
                mp = np.sum(z[f"off__nj_{c}"][:, 0, :6], axis=0) / max(mnz, 1e-12)
                ax.stairs(mp, nj_edges, color="#1f77b4", lw=1.8, label="MC FullSim (UL17 CP5)")
            ax.errorbar(nj_centers, dw, yerr=de, fmt="o", color="black", ms=4.0, lw=1.1, label="Data Run 2017H", zorder=5)
            ax.set_yscale("log")
            pos_v = np.concatenate([dw[dw > 0], mp[mp > 0] if mp is not None else np.array([])])
            if pos_v.size > 0:
                ax.set_ylim(max(1e-5, float(np.min(pos_v)) * 0.3), 3.0)
            ax.set_ylabel(r"$P(N_{\mathrm{jet}})$", fontsize=9.8)
            plt.setp(ax.get_xticklabels(), visible=False)
            note = f"{cut_labels[c]}\n{_CMS_CUTS_TEXT}" if idx == 0 else cut_labels[c]
            ax.text(0.96, 0.94, note, transform=ax.transAxes, ha="right", va="top", fontsize=7.6 if idx == 0 else 9.0)
            if idx == 0:
                ax.text(0.0, 1.02, r"$\mathbf{CMS}\ \mathit{Work\ in\ Progress}$", transform=ax.transAxes, fontsize=11)
                ax.text(1.0, 1.02, r"219 pb$^{-1}$ (13 TeV)", transform=ax.transAxes, ha="right", fontsize=10)
                ax.legend(frameon=False, loc="lower left", fontsize=8.0)
            rax.axhline(1.0, color="gray", ls="--", lw=1.0)
            if mp is not None:
                r = np.divide(dw, mp, out=np.full_like(dw, np.nan), where=(mp > 0))
                re = np.divide(de, mp, out=np.full_like(de, np.nan), where=(mp > 0))
                rax.errorbar(nj_centers, r, yerr=re, fmt="o", color="black", ms=3.5, lw=1.0)
                lo_n, hi_n = _dynamic_ratio_ylim([r], [re], default_lo=0.5, default_hi=1.55, hard_lo=0.0, hard_hi=5.0)
            else:
                lo_n, hi_n = 0.5, 1.55
            rax.set_ylim(lo_n, hi_n)
            rax.set_xlim(-0.5, 5.5)
            rax.set_xticks(nj_centers)
            rax.set_ylabel("Data / MC", fontsize=9.0)
            rax.set_xlabel(r"$N_{\mathrm{jet}}$ ($p_T > 20$ GeV, $|y|<2.0$)", fontsize=9.5)
        fp2 = out / "prl_njet_multiplicity_cuts.png"
        fig2.savefig(fp2, dpi=150, bbox_inches="tight")
        plt.close(fig2)
        created.append(str(fp2))

        # 4) prl_ratio_to_cz2_vs_ptmin.png (jackknife correlated error + dynamic Y + full cuts)
        fig3, ax3 = plt.subplots(figsize=(7.6, 5.4))
        d2, d2e = _mean_nja("on", "cz2")
        m2 = _mean_nja("off", "cz2")[0] if (has_mc and "off__nja_cz2" in z.files) else None
        max_ratio_y = 2.0

        def _jackknife_ratio_err(cut_num: str) -> np.ndarray | None:
            w_num_f = np.asarray(z[f"on__nja_{cut_num}"][:, 0, :], dtype=float)[:, mask]
            nz_num_f = np.asarray(z[f"on__nz_{cut_num}"][:, 0], dtype=float)
            w_den_f = np.asarray(z["on__nja_cz2"][:, 0, :], dtype=float)[:, mask]
            nz_den_f = np.asarray(z["on__nz_cz2"][:, 0], dtype=float)
            n_f = len(nz_num_f)
            if n_f < 2:
                return None
            tot_wn, tot_nzn = np.sum(w_num_f, axis=0), float(np.sum(nz_num_f))
            tot_wd, tot_nzd = np.sum(w_den_f, axis=0), float(np.sum(nz_den_f))
            loo_r = []
            for k in range(n_f):
                nzn = tot_nzn - nz_num_f[k]
                nzd = tot_nzd - nz_den_f[k]
                if nzn <= 0.0 or nzd <= 0.0:
                    continue
                rn = (tot_wn - w_num_f[k]) / nzn
                rd = (tot_wd - w_den_f[k]) / nzd
                loo_r.append(np.divide(rn, rd, out=np.full_like(rn, np.nan), where=(rd > 0)))
            if len(loo_r) < 2:
                return None
            arr = np.asarray(loo_r, dtype=float)
            mean_loo = np.nanmean(arr, axis=0)
            return np.sqrt(((len(loo_r) - 1.0) / len(loo_r)) * np.nansum((arr - mean_loo) ** 2, axis=0))

        for c, col, mk in [("cz20", "#ff7f0e", "o"), ("cz10", "#2ca02c", "s")]:
            dc, dce = _mean_nja("on", c)
            valid = (dc > 0) & (d2 > 0)
            if np.any(valid):
                rc = dc[valid] / d2[valid]
                jk_err = _jackknife_ratio_err(c)
                if jk_err is not None and np.all(np.isfinite(jk_err[valid])):
                    rce = jk_err[valid]
                else:
                    rce = rc * np.hypot(dce[valid] / dc[valid], d2e[valid] / d2[valid])
                max_ratio_y = max(max_ratio_y, float(np.nanmax(rc + rce)))
                ax3.errorbar(pts[valid], rc, yerr=rce, fmt=mk, ms=5.0, lw=1.2, color=col, label=rf"Data $\langle n\rangle_{{{c}}} / \langle n\rangle_{{\mathrm{{cz2}}}}$")
            if m2 is not None and f"off__nja_{c}" in z.files:
                mc = _mean_nja("off", c)[0]
                vm = (mc > 0) & (m2 > 0)
                if np.any(vm):
                    rm_c = mc[vm] / m2[vm]
                    max_ratio_y = max(max_ratio_y, float(np.nanmax(rm_c)))
                    ax3.plot(pts[vm], rm_c, "--", lw=1.7, color=col, label=rf"MC $\langle n\rangle_{{{c}}} / \langle n\rangle_{{\mathrm{{cz2}}}}$")
        ax3.axhline(1.0, color="gray", ls=":", lw=1.1)
        ax3.set_xlim(18.0, 62.0)
        ax3.set_ylim(0.0, max(3.2, min(6.0, max_ratio_y * 1.25)))
        ax3.set_xlabel(r"$p_{T,j}^{\min}$ [GeV]", fontsize=11)
        ax3.set_ylabel(r"$\langle n_{\mathrm{jet}}(p_T^Z < X)\rangle / \langle n_{\mathrm{jet}}(p_T^Z < 2\ \mathrm{GeV})\rangle$", fontsize=10.5)
        ax3.legend(frameon=False, loc="upper left", fontsize=8.5)
        ax3.text(0.0, 1.02, r"$\mathbf{CMS}\ \mathit{Work\ in\ Progress}$", transform=ax3.transAxes, fontsize=11.5)
        ax3.text(1.0, 1.02, r"219 pb$^{-1}$ (13 TeV)", transform=ax3.transAxes, ha="right", fontsize=10.5)
        ax3.text(
            0.97, 0.95,
            "Total ratio (before SPS MPI-off subtraction)\n" + _CMS_CUTS_TEXT,
            transform=ax3.transAxes, ha="right", va="top", fontsize=7.8,
        )
        fp3 = out / "prl_ratio_to_cz2_vs_ptmin.png"
        fig3.savefig(fp3, dpi=150, bbox_inches="tight")
        plt.close(fig3)
        created.append(str(fp3))

    return created


def _extract_z_file_worker(
    args: tuple[str, int, str, bool, str, bool, bool],
) -> dict[str, Any]:
    fp, job_id, label, is_mc, out_npz, collect_z0, only_npv1 = args
    import ROOT  # noqa: PLC0415

    ROOT.gROOT.SetBatch(True)
    f = ROOT.TFile.Open(fp)
    t = f.Get("events") or f.Get("ntupliser/events")
    n_tot = int(t.GetEntries())
    z0_seeds: list[dict[str, Any]] = []

    def _iter():
        for i in range(n_tot):
            t.GetEntry(i)
            npv = len(t.recPVs) if hasattr(t, "recPVs") else 1
            if only_npv1 and npv != 1:
                continue
            w = float(t.recEvent.Weight())
            if is_mc and hasattr(t, "genEvent"):
                w *= float(t.genEvent.Weight())
            mus = [
                {
                    "pt": float(m.CorrPt()),
                    "eta": float(m.p4.Eta()),
                    "y": float(m.p4.Rapidity()),
                    "phi": float(m.p4.Phi()),
                    "m": float(m.p4.M()),
                    "q": int(m.Q),
                    "w": float(m.Weight()),
                }
                for m in t.recMuons
                if float(m.Weight()) > 0.0
            ]
            jets = [
                {
                    "pt": float(j.CorrPt()),
                    "eta": float(j.p4.Eta()),
                    "y": float(j.p4.Rapidity()),
                    "phi": float(j.p4.Phi()),
                    "m": float(j.p4.M()),
                    "w": float(j.Weight()),
                }
                for j in t.recJets
                if float(j.Weight()) > 0.0
            ]
            ev = {"weight": w, "npv": int(npv), "muons": mus, "jets": jets}
            if collect_z0:
                z_info = select_dimuon(mus)
                if z_info is not None:
                    w_z = w * float(z_info["mu_sf"])
                    if math.isfinite(w_z) and 0.0 < w_z <= 1e7:
                        _, sel_j = clean_and_select_jets(jets, z_info["mu1"], z_info["mu2"])
                        if len(sel_j) == 0:
                            z0_seeds.append({"z_info": z_info, "w": w_z})
            yield ev

    stats = fill_onoff_from_events(_iter(), out_npz, job_id=job_id, label=label, only_npv1=only_npv1)
    f.Close()
    return {"stats": stats, "z0_seeds": z0_seeds}


def _extract_dijet_file_worker(
    args: tuple[str, bool, float, float, float, float, int, bool],
) -> list[dict[str, Any]]:
    fp, use_unit_weight, pt_min, abs_y_max, pt1_lo, pt1_hi, max_events, only_npv1 = args
    import ROOT  # noqa: PLC0415

    ROOT.gROOT.SetBatch(True)
    f = ROOT.TFile.Open(fp)
    t = f.Get("events") or f.Get("ntupliser/events")
    n_tot = int(t.GetEntries())
    n_read = n_tot if max_events <= 0 else min(n_tot, int(max_events))
    scale = (float(n_tot) / float(n_read)) if n_read > 0 else 1.0

    donors: list[dict[str, Any]] = []
    for i in range(n_read):
        t.GetEntry(i)
        w = 1.0 if use_unit_weight else float(t.recEvent.Weight())
        if not math.isfinite(w) or w <= 0.0:
            continue
        if only_npv1 and hasattr(t, "recPVs") and len(t.recPVs) != 1:
            continue
        sel = [
            {
                "pt": float(j.CorrPt()),
                "eta": float(j.p4.Eta()),
                "y": float(j.p4.Rapidity()),
                "phi": float(j.p4.Phi()),
            }
            for j in t.recJets
            if float(j.Weight()) > 0.0 and float(j.CorrPt()) > pt_min and abs(float(j.p4.Rapidity())) < abs_y_max
        ]
        if len(sel) < 2:
            continue
        sel.sort(key=lambda j: j["pt"], reverse=True)
        pt1 = sel[0]["pt"]
        if pt1 < pt1_lo or pt1 >= pt1_hi:
            continue
        donors.append({"w_pb": w * scale, "pt1": pt1, "jets": sel})

    f.Close()
    return donors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run parallel 3-tier Real-Data Event Mixing and export onoff_common .npz.")
    ap.add_argument("--data-z-dir", default=None, help="Directory with Data Z ROOT files (D7_z_all)")
    ap.add_argument("--zb-dir", default=None, help="Directory with ZeroBias dijet ROOT files (J_zb_clean)")
    ap.add_argument("--low-dir", default=None, help="Directory with LowEGJet dijet ROOT files (J_low_clean)")
    ap.add_argument("--high-dir", default=None, help="Directory with HighEGJet dijet ROOT files (J_high_clean)")
    ap.add_argument("--mc-z-dir", default=None, help="Optional directory with MC Z ROOT files (M6_jer)")
    ap.add_argument("--out-dir", required=True, help="Output directory for partials, merged .npz, and plots")
    ap.add_argument("--replot-only", default=None, help="Skip mixing and regenerate plots directly from merged .npz")
    ap.add_argument("--sel", choices=["eq2", "ge2", "both"], default="eq2", help="Jet multiplicity selection for plots")
    ap.add_argument("--rebin-low-stat", action="store_true", help="Rebin cz10/cz5 from 10 to 5 bins in plots")
    ap.add_argument("--prl-plots", action="store_true", help="Also generate PRL 132 cumulative jet-rate plots")
    ap.add_argument("--k-reuse", type=int, default=20)
    ap.add_argument("--n-blocks", type=int, default=20)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--zb-stitch-max", type=float, default=84.0)
    ap.add_argument("--max-events-per-file-dijet", type=int, default=0)
    ap.add_argument("--only-npv1", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    sels = ("eq2", "ge2") if args.sel == "both" else (args.sel,)
    if args.replot_only:
        created: list[str] = []
        for s in sels:
            created.extend(
                plot_data_mix_mc_comparison(
                    args.replot_only, args.out_dir, sel=s, rebin_low_stat=args.rebin_low_stat
                )
            )
        if args.prl_plots:
            created.extend(plot_prl_observables_data_mc(args.replot_only, args.out_dir))
        print(f"[mix3] Replotted {len(created)} figures into {args.out_dir}")
        return 0

    if not all([args.data_z_dir, args.zb_dir, args.low_dir, args.high_dir]):
        ap.error("--data-z-dir, --zb-dir, --low-dir, and --high-dir are required unless --replot-only is set")

    out = Path(args.out_dir)
    partials = out / "partials"
    plots = out / "plots"
    partials.mkdir(parents=True, exist_ok=True)
    plots.mkdir(parents=True, exist_ok=True)

    data_files = sorted(glob.glob(str(Path(args.data_z_dir) / "*.root")))
    zb_files = sorted(glob.glob(str(Path(args.zb_dir) / "*.root")))
    low_files = sorted(glob.glob(str(Path(args.low_dir) / "*.root")))
    high_files = sorted(glob.glob(str(Path(args.high_dir) / "*.root")))
    if not data_files or not zb_files or not low_files or not high_files:
        raise FileNotFoundError("Missing .root files in one or more input directories")

    with mp.Pool(processes=args.workers) as pool:
        print(f"[mix3] Extracting Data Z ({len(data_files)} files) + Z+0j seeds...")
        d_res = pool.map(
            _extract_z_file_worker,
            [(fp, idx, "on", False, str(partials / f"partial_onoffmix_on_{idx:04d}.npz"), True, args.only_npv1) for idx, fp in enumerate(data_files)],
        )
        z0_seeds = [ev for r in d_res for ev in r["z0_seeds"]]
        print(f"[mix3] Collected Z+0j seeds: {len(z0_seeds)}")

        if args.mc_z_dir:
            mc_files = sorted(glob.glob(str(Path(args.mc_z_dir) / "*.root")))
            print(f"[mix3] Extracting MC Z ({len(mc_files)} files)...")
            pool.map(
                _extract_z_file_worker,
                [(fp, idx, "off", True, str(partials / f"partial_onoffmix_off_{idx:04d}.npz"), False, args.only_npv1) for idx, fp in enumerate(mc_files)],
            )

        print(f"[mix3] Extracting ZeroBias donors ({len(zb_files)} files)...")
        zb_donors = [
            d for sub in pool.map(
                _extract_dijet_file_worker,
                [(fp, True, 20.0, 2.0, 20.0, 1e9, 0, args.only_npv1) for fp in zb_files],
            ) for d in sub
        ]
        print(f"[mix3] Extracting LowEGJet donors ({len(low_files)} files)...")
        low_donors = [
            d for sub in pool.map(
                _extract_dijet_file_worker,
                [(fp, False, 20.0, 2.0, 43.0, 133.0, args.max_events_per_file_dijet, args.only_npv1) for fp in low_files],
            ) for d in sub
        ]
        print(f"[mix3] Extracting HighEGJet donors ({len(high_files)} files)...")
        high_donors = [
            d for sub in pool.map(
                _extract_dijet_file_worker,
                [(fp, False, 20.0, 2.0, 133.0, 1e9, args.max_events_per_file_dijet, args.only_npv1) for fp in high_files],
            ) for d in sub
        ]

    stitch = stitch_zb_weight_from_donors(zb_donors, low_donors, pt_min=43.0, pt_max=args.zb_stitch_max)
    pool_mb, tier_info = build_3tier_donor_pool(
        zb_donors, low_donors, high_donors, w_zb_pb=stitch["w_zb_pb"], pt_zb_max=43.0, pt_low_max=133.0
    )
    mix_stats = run_importance_sampled_mixing(
        z0_seeds, pool_mb, partials, k_reuse=args.k_reuse, n_blocks=args.n_blocks, seed=args.seed
    )

    merger_py = Path(__file__).resolve().parents[2] / "dps_template_fit" / "src" / "ana_onoffmix_merge_v2.py"
    merged_npz = out / "merged_data_3tier_mix.npz"
    subprocess.run([sys.executable, str(merger_py), str(partials), str(merged_npz)], check=True)

    for s in sels:
        plot_data_mix_mc_comparison(merged_npz, plots, sel=s, rebin_low_stat=args.rebin_low_stat)
    if args.prl_plots:
        plot_prl_observables_data_mc(merged_npz, plots)

    with np.load(merged_npz) as z:
        nz0_incl = float(np.sum(z["mix__nz0_incl"]))
        nz0_cz10 = float(np.sum(z["mix__nz0_cz10"]))
        t_eq2_incl = float(np.sum(z["mix__h_dptrel_eq2_incl"][:, 0, 1:-1])) / nz0_incl if nz0_incl > 0 else 0.0
        t_eq2_cz10 = float(np.sum(z["mix__h_dptrel_eq2_cz10"][:, 0, 1:-1])) / nz0_cz10 if nz0_cz10 > 0 else 0.0

        def _pdf5(key: str) -> list[float]:
            if key not in z.files:
                return []
            h = np.sum(z[key][:, 0, 1:-1], axis=0).reshape(5, 2).sum(axis=1)
            w = np.diff(z["edge_dptrel"][::2])
            s = float(np.sum(h))
            return [round(float(v), 3) for v in (h / (s * w))] if s > 0 else []

        summary = {
            "stitch": stitch,
            "tiers": tier_info,
            "mixing": mix_stats,
            "T_eq2_incl_mb": t_eq2_incl,
            "T_eq2_cz10_mb": t_eq2_cz10,
            "cz10_dptrel_5bins": {
                "data": _pdf5("on__h_dptrel_eq2_cz10"),
                "dps_mix": _pdf5("mix__h_dptrel_eq2_cz10"),
                "mc": _pdf5("off__h_dptrel_eq2_cz10"),
            },
        }

    (out / "mixing_3tier_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
