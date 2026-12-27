#!/usr/bin/env python3
"""
plot_campaign009_results.py -- Geracao de graficos de publicacao/dissertacao da Campanha 009.

Tres familias de plots:
  1. Observaveis PRD (dptrel, ds, njets) + dphijj: MPI ON vs MPI OFF vs cat=0,1,2 em pT(Z) < 2, 10, inclusivo.
  2. Variacao do limiar f_thr in {20%, 50%, 70%, 90%} para cat=0,1,2 em truth_v2 (pT(Z) < 2, 10, inclusivo).
  3. Resultados dos testes de injecao (Block 1 comparacao, Block 3 scans/proxies, Scan 2D + 50 sorteios rest, toys).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analysis.common.io.onoff_common import CUTS, EDGES, NB
from analysis.common.plotting.style import PAPER_DPI
from analysis.dps_template_fit.src.fit_fdps import Jobs, nsel, sig_from_g
from analysis.dps_template_fit.src.wave1_models_and_injections import fit_rate_b_direct
from analysis.dps_template_fit.src.wave1_truth_scan_and_clf import BRANCH_SUFFIX, load_truth_jobs

OBS_META: Dict[str, Dict[str, Any]] = {
    "dptrel": {"label": r"$\Delta p_T^{\mathrm{rel}}(j_1, j_2)$", "col": 9, "xlim": (0.0, 1.0)},
    "ds": {"label": r"$\Delta S(Z, \mathrm{dijet})\ [\mathrm{rad}]$", "col": 10, "xlim": (0.0, np.pi)},
    "dphijj": {"label": r"$\Delta\phi(j_1, j_2)\ [\mathrm{rad}]$", "col": 11, "xlim": (0.0, np.pi)},
    "njets": {"label": r"Multiplicidade de jatos ($n_{\mathrm{jet}}$)", "col": 2, "xlim": (-0.5, 5.5)},
}

CUT_LABELS: Dict[str, str] = {
    "cz2": r"$p_T^Z < 2\ \mathrm{GeV}$",
    "cz5": r"$p_T^Z < 5\ \mathrm{GeV}$",
    "cz10": r"$p_T^Z < 10\ \mathrm{GeV}$",
    "cz20": r"$p_T^Z < 20\ \mathrm{GeV}$",
    "incl": r"$p_T^Z$ inclusivo",
}

CAT_STYLES: Dict[int, Dict[str, Any]] = {
    0: {"label": "cat = 0 (SPS)", "color": "#1f77b4", "ls": "-", "lw": 2.0, "marker": "s"},
    1: {"label": "cat = 1 (sDPS)", "color": "#d95f02", "ls": "-.", "lw": 2.0, "marker": "D"},
    2: {"label": "cat = 2 (cDPS)", "color": "#2ca02c", "ls": ":", "lw": 2.2, "marker": "v"},
}

ONOFF_STYLES: Dict[str, Dict[str, Any]] = {
    "on": {"label": "MPI ON", "color": "#111111", "ls": "-", "lw": 2.2, "marker": "o"},
    "off": {"label": "MPI OFF", "color": "#d62728", "ls": "--", "lw": 2.0, "marker": "^"},
    "sps": CAT_STYLES[0],
    "sdps": CAT_STYLES[1],
    "dpstruth": CAT_STYLES[2],
}

FTHR_COLORS = ["#7570b3", "#1b9e77", "#e7298a", "#e6ab02"]
FTHR_LS = ["-", "--", "-.", ":"]


def _style_axes(ax: Any, grid_axis: str = "both") -> None:
    ax.minorticks_on()
    ax.tick_params(which="both", direction="in", top=True, right=True, labelsize=10)
    ax.tick_params(which="major", length=5.5, width=1.0)
    ax.tick_params(which="minor", length=3.0)
    ax.grid(True, which="major", axis=grid_axis, ls=":", color="0.72", lw=0.75)


def _save_fig(fig: Any, outdir: str, stem: str) -> List[str]:
    os.makedirs(outdir, exist_ok=True)
    paths: List[str] = []
    for ext in ("png", "pdf"):
        p = os.path.join(outdir, f"{stem}.{ext}")
        fig.savefig(p, dpi=PAPER_DPI, bbox_inches="tight")
        paths.append(p)
    plt.close(fig)
    return paths


def _norm_shape_and_jk_err(jb: Jobs, obs: str, sel: str, cut: str, edges: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Densidade normalizada a area unitaria (1/N dN/dx) e erro via delete-1-job JK."""
    widths = np.diff(edges)
    h_tot = np.maximum(jb.tot[f"h_{obs}_{sel}_{cut}"][0, 1:-1], 0.0)
    s_tot = float(h_tot.sum())
    if s_tot <= 0.0:
        return np.zeros_like(widths), np.zeros_like(widths)
    y = h_tot / (s_tot * widths)

    stk_h = jb.stk[f"h_{obs}_{sel}_{cut}"]
    if jb.J >= 3:
        h_jk = np.maximum(h_tot[None, :] - stk_h[:, 0, 1:-1], 0.0)
        s_jk = h_jk.sum(axis=1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            y_jk = np.where(s_jk > 0.0, h_jk / (s_jk * widths[None, :]), 0.0)
        dev = y_jk - y_jk.mean(axis=0, keepdims=True)
        err = np.sqrt((jb.J - 1.0) / jb.J * np.sum(dev * dev, axis=0))
    else:
        w2 = np.maximum(jb.tot[f"h_{obs}_{sel}_{cut}"][1, 1:-1], 0.0)
        err = np.sqrt(w2) / (s_tot * widths)
    return y, err


def _njets_and_jk_err(jb: Jobs, cut: str, max_n: int = 5) -> Tuple[np.ndarray, np.ndarray]:
    """Multiplicidade de jatos normalizada por N_Z (nz_<cut>[0]) com erro JK."""
    nz = float(jb.tot[f"nz_{cut}"][0])
    if nz <= 0.0:
        return np.zeros(max_n + 1), np.zeros(max_n + 1)
    nj = jb.tot[f"nj_{cut}"][0, : max_n + 1]
    y = nj / nz
    if jb.J >= 3:
        nz_jk = nz - jb.stk[f"nz_{cut}"][:, 0]
        nj_jk = nj[None, :] - jb.stk[f"nj_{cut}"][:, 0, : max_n + 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            y_jk = np.where(nz_jk[:, None] > 0.0, nj_jk / nz_jk[:, None], 0.0)
        dev = y_jk - y_jk.mean(axis=0, keepdims=True)
        err = np.sqrt((jb.J - 1.0) / jb.J * np.sum(dev * dev, axis=0))
    else:
        w2 = np.maximum(jb.tot[f"nj_{cut}"][1, : max_n + 1], 0.0)
        err = np.sqrt(w2) / nz
    return y, err


def _draw_ratio(ax_r: Any, edges: np.ndarray, y_num: np.ndarray, e_num: np.ndarray, y_den: np.ndarray, e_den: np.ndarray, style: Dict[str, Any], draw_band: bool = False) -> None:
    centers = 0.5 * (edges[:-1] + edges[1:])
    if draw_band:
        with np.errstate(divide="ignore", invalid="ignore"):
            rel_den = np.where(y_den > 0.0, e_den / y_den, 0.0)
        ax_r.fill_between(
            edges,
            np.append(1.0 - rel_den, 1.0 - rel_den[-1]),
            np.append(1.0 + rel_den, 1.0 + rel_den[-1]),
            step="post", color="0.82", alpha=0.75, label="Erro est. ref.",
        )
        ax_r.axhline(1.0, color="0.25", ls="-", lw=0.9)
        return

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(y_den > 0.0, y_num / y_den, np.nan)
        r_err = np.where(y_den > 0.0, e_num / y_den, np.nan)
    ax_r.step(edges, np.append(ratio, ratio[-1]), where="post", color=style["color"], ls=style["ls"], lw=style["lw"] * 0.85)
    ok = np.isfinite(ratio) & np.isfinite(r_err)
    if np.any(ok):
        ax_r.errorbar(centers[ok], ratio[ok], yerr=r_err[ok], fmt=style["marker"], ms=3.5, color=style["color"], elinewidth=0.9, capsize=0)


# ==============================================================================
# Familia 1: Observaveis PRD + dphijj (cat=0,1,2 + MPI ON + MPI OFF)
# ==============================================================================
def plot_obs_cats_on_off(
    npz_path: str,
    outdir: str,
    cuts: Sequence[str] = ("cz2", "cz10", "incl"),
    sel: str = "eq2",
) -> List[str]:
    """Gera plots comparando MPI ON, MPI OFF, cat=0 (SPS), cat=1 (sDPS), cat=2 (cDPS) em 3 cortes de pT(Z)."""
    saved: List[str] = []
    with np.load(npz_path) as d:
        avail = [l for l in ("on", "off", "sps", "sdps", "dpstruth") if any(k.startswith(l + "__") for k in d.files)]
        if "on" not in avail:
            raise KeyError("Arquivo .npz precisa conter o label 'on'")
        labs = {l: Jobs(d, l) for l in avail}
        edges_map = {o: np.asarray(d[f"edge_{o}"], float) if f"edge_{o}" in d.files else EDGES[o] for o in ("dptrel", "ds", "dphijj")}

    # 1) Observaveis continuos: dptrel, ds, dphijj (3 cortes individuais + painel 1x3)
    for obs in ("dptrel", "ds", "dphijj"):
        edges = edges_map[obs]
        centers = 0.5 * (edges[:-1] + edges[1:])
        meta = OBS_META[obs]

        # Plots individuais por corte
        for cut in cuts:
            fig, (ax, ax_r) = plt.subplots(
                2, 1, figsize=(6.4, 5.6), sharex=True,
                gridspec_kw={"height_ratios": [2.6, 1.0], "hspace": 0.06},
            )
            y_on, e_on = _norm_shape_and_jk_err(labs["on"], obs, sel, cut, edges)
            _draw_ratio(ax_r, edges, y_on, e_on, y_on, e_on, ONOFF_STYLES["on"], draw_band=True)

            for l in avail:
                st = ONOFF_STYLES[l]
                y, e = _norm_shape_and_jk_err(labs[l], obs, sel, cut, edges)
                ax.step(edges, np.append(y, y[-1]), where="post", color=st["color"], ls=st["ls"], lw=st["lw"], label=st["label"])
                ax.errorbar(centers, y, yerr=e, fmt=st["marker"], ms=3.8, color=st["color"], elinewidth=1.0, capsize=0)
                if l != "on":
                    _draw_ratio(ax_r, edges, y, e, y_on, e_on, st)

            ax.set_ylabel(r"$(1/N)\,\mathrm{d}N/\mathrm{d}x$", fontsize=11)
            ax.set_title(f"{meta['label']} — {CUT_LABELS.get(cut, cut)} ({sel})", fontsize=11.5)
            ax.set_ylim(bottom=0.0)
            ax.legend(frameon=False, fontsize=8.8, ncol=2)
            _style_axes(ax)

            ax_r.set_xlabel(meta["label"], fontsize=11)
            ax_r.set_ylabel("Curva / ON", fontsize=10)
            ax_r.set_xlim(meta["xlim"])
            ax_r.set_ylim(0.0, 2.2)
            _style_axes(ax_r)
            saved.extend(_save_fig(fig, outdir, f"obs_{obs}_{sel}_{cut}"))

        # Painel 1x3 comparando os 3 cortes
        fig, axes = plt.subplots(
            2, len(cuts), figsize=(5.2 * len(cuts), 5.6), sharex="col", sharey="row",
            gridspec_kw={"height_ratios": [2.6, 1.0], "hspace": 0.06, "wspace": 0.08},
        )
        if len(cuts) == 1:
            axes = axes[:, None]
        for j, cut in enumerate(cuts):
            ax, ax_r = axes[0, j], axes[1, j]
            y_on, e_on = _norm_shape_and_jk_err(labs["on"], obs, sel, cut, edges)
            _draw_ratio(ax_r, edges, y_on, e_on, y_on, e_on, ONOFF_STYLES["on"], draw_band=True)
            for l in avail:
                st = ONOFF_STYLES[l]
                y, e = _norm_shape_and_jk_err(labs[l], obs, sel, cut, edges)
                ax.step(edges, np.append(y, y[-1]), where="post", color=st["color"], ls=st["ls"], lw=st["lw"], label=st["label"] if j == 0 else None)
                ax.errorbar(centers, y, yerr=e, fmt=st["marker"], ms=3.5, color=st["color"], elinewidth=0.9, capsize=0)
                if l != "on":
                    _draw_ratio(ax_r, edges, y, e, y_on, e_on, st)
            ax.set_title(f"{CUT_LABELS.get(cut, cut)} ({sel})", fontsize=11)
            ax.set_ylim(bottom=0.0)
            _style_axes(ax)
            ax_r.set_xlabel(meta["label"], fontsize=10.5)
            ax_r.set_xlim(meta["xlim"])
            ax_r.set_ylim(0.0, 2.2)
            _style_axes(ax_r)
        axes[0, 0].set_ylabel(r"$(1/N)\,\mathrm{d}N/\mathrm{d}x$", fontsize=11)
        axes[1, 0].set_ylabel("Curva / ON", fontsize=10)
        axes[0, 0].legend(frameon=False, fontsize=8.5, ncol=2)
        saved.extend(_save_fig(fig, outdir, f"obs_{obs}_{sel}_panel_3cuts"))

    # 2) Multiplicidade de jatos (njets, PRD): n=0..5 para ON/OFF, n=2..5 para cat=0,1,2
    edges_nj = np.arange(-0.5, 6.5, 1.0)
    n_vals = np.arange(0, 6)
    for cut in cuts:
        fig, (ax, ax_r) = plt.subplots(
            2, 1, figsize=(6.4, 5.6), sharex=True,
            gridspec_kw={"height_ratios": [2.6, 1.0], "hspace": 0.06},
        )
        y_on, e_on = _njets_and_jk_err(labs["on"], cut, max_n=5)
        _draw_ratio(ax_r, edges_nj, y_on, e_on, y_on, e_on, ONOFF_STYLES["on"], draw_band=True)

        for l in avail:
            st = ONOFF_STYLES[l]
            y, e = _njets_and_jk_err(labs[l], cut, max_n=5)
            if l in ("sps", "sdps", "dpstruth"):
                # Decomposicao de cat=0,1,2 definida apenas para >= 2 jatos
                sl_ed = edges_nj[2:]
                sl_y, sl_e, sl_x = y[2:], e[2:], n_vals[2:]
                ax.step(sl_ed, np.append(sl_y, sl_y[-1]), where="post", color=st["color"], ls=st["ls"], lw=st["lw"], label=st["label"])
                ax.errorbar(sl_x, sl_y, yerr=sl_e, fmt=st["marker"], ms=4.2, color=st["color"], elinewidth=1.0, capsize=0)
                _draw_ratio(ax_r, sl_ed, sl_y, sl_e, y_on[2:], e_on[2:], st)
            else:
                ax.step(edges_nj, np.append(y, y[-1]), where="post", color=st["color"], ls=st["ls"], lw=st["lw"], label=st["label"])
                ax.errorbar(n_vals, y, yerr=e, fmt=st["marker"], ms=4.2, color=st["color"], elinewidth=1.0, capsize=0)
                if l != "on":
                    _draw_ratio(ax_r, edges_nj, y, e, y_on, e_on, st)

        ax.set_yscale("log")
        ax.set_ylim(1e-5, 2.0)
        ax.set_ylabel(r"$(1/N_Z)\,\mathrm{d}N/\mathrm{d}n_{\mathrm{jet}}$", fontsize=11)
        ax.set_title(f"{OBS_META['njets']['label']} — {CUT_LABELS.get(cut, cut)}", fontsize=11.5)
        ax.legend(frameon=False, fontsize=8.8, ncol=2)
        _style_axes(ax)

        ax_r.set_xlabel(OBS_META["njets"]["label"], fontsize=11)
        ax_r.set_ylabel("Curva / ON", fontsize=10)
        ax_r.set_xticks(n_vals)
        ax_r.set_xlim(-0.5, 5.5)
        ax_r.set_ylim(0.0, 1.35)
        _style_axes(ax_r)
        saved.extend(_save_fig(fig, outdir, f"obs_njets_{cut}"))

    # Painel 1x3 para njets
    fig, axes = plt.subplots(
        2, len(cuts), figsize=(5.2 * len(cuts), 5.6), sharex="col", sharey="row",
        gridspec_kw={"height_ratios": [2.6, 1.0], "hspace": 0.06, "wspace": 0.08},
    )
    if len(cuts) == 1:
        axes = axes[:, None]
    for j, cut in enumerate(cuts):
        ax, ax_r = axes[0, j], axes[1, j]
        y_on, e_on = _njets_and_jk_err(labs["on"], cut, max_n=5)
        _draw_ratio(ax_r, edges_nj, y_on, e_on, y_on, e_on, ONOFF_STYLES["on"], draw_band=True)
        for l in avail:
            st = ONOFF_STYLES[l]
            y, e = _njets_and_jk_err(labs[l], cut, max_n=5)
            if l in ("sps", "sdps", "dpstruth"):
                sl_ed = edges_nj[2:]
                ax.step(sl_ed, np.append(y[2:], y[-1]), where="post", color=st["color"], ls=st["ls"], lw=st["lw"], label=st["label"] if j == 0 else None)
                ax.errorbar(n_vals[2:], y[2:], yerr=e[2:], fmt=st["marker"], ms=3.8, color=st["color"], elinewidth=0.9, capsize=0)
                _draw_ratio(ax_r, sl_ed, y[2:], e[2:], y_on[2:], e_on[2:], st)
            else:
                ax.step(edges_nj, np.append(y, y[-1]), where="post", color=st["color"], ls=st["ls"], lw=st["lw"], label=st["label"] if j == 0 else None)
                ax.errorbar(n_vals, y, yerr=e, fmt=st["marker"], ms=3.8, color=st["color"], elinewidth=0.9, capsize=0)
                if l != "on":
                    _draw_ratio(ax_r, edges_nj, y, e, y_on, e_on, st)
        ax.set_yscale("log")
        ax.set_ylim(1e-5, 2.0)
        ax.set_title(CUT_LABELS.get(cut, cut), fontsize=11)
        _style_axes(ax)
        ax_r.set_xlabel(OBS_META["njets"]["label"], fontsize=10.5)
        ax_r.set_xticks(n_vals)
        ax_r.set_xlim(-0.5, 5.5)
        ax_r.set_ylim(0.0, 1.35)
        _style_axes(ax_r)
    axes[0, 0].set_ylabel(r"$(1/N_Z)\,\mathrm{d}N/\mathrm{d}n_{\mathrm{jet}}$", fontsize=11)
    axes[1, 0].set_ylabel("Curva / ON", fontsize=10)
    axes[0, 0].legend(frameon=False, fontsize=8.5, ncol=2)
    saved.extend(_save_fig(fig, outdir, "obs_njets_panel_3cuts"))
    return saved


# ==============================================================================
# Familia 2: Variacao do limiar f_thr in {20%, 50%, 70%, 90%} em truth_v2
# ==============================================================================
def _hist_truth_cat_jk(
    vals: np.ndarray,
    w: np.ndarray,
    job_idx: np.ndarray,
    n_jobs: int,
    cat: np.ndarray,
    c_target: int,
    edges: np.ndarray,
    density: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Histograma de uma categoria cat==c_target com erro delete-1-job jackknife."""
    m = cat == c_target
    widths = np.diff(edges) if density else np.ones(len(edges) - 1)
    nb = len(edges) - 1
    if not np.any(m):
        return np.zeros(nb), np.zeros(nb)

    v_c, w_c, j_c = vals[m], w[m], job_idx[m]
    h_tot, _ = np.histogram(v_c, bins=edges, weights=w_c)
    h_tot = np.maximum(h_tot, 0.0)
    s_tot = float(h_tot.sum())
    if s_tot <= 0.0:
        return np.zeros(nb), np.zeros(nb)
    y = h_tot / (s_tot * widths)

    if n_jobs >= 3:
        h_by_j = np.zeros((n_jobs, nb), dtype=float)
        for j in np.unique(j_c):
            mj = j_c == j
            h_by_j[int(j)], _ = np.histogram(v_c[mj], bins=edges, weights=w_c[mj])
        h_jk = np.maximum(h_tot[None, :] - h_by_j, 0.0)
        s_jk = h_jk.sum(axis=1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            y_jk = np.where(s_jk > 0.0, h_jk / (s_jk * widths[None, :]), 0.0)
        dev = y_jk - y_jk.mean(axis=0, keepdims=True)
        err = np.sqrt((n_jobs - 1.0) / n_jobs * np.sum(dev * dev, axis=0))
    else:
        h_w2, _ = np.histogram(v_c, bins=edges, weights=w_c * w_c)
        err = np.sqrt(np.maximum(h_w2, 0.0)) / (s_tot * widths)
    return y, err


def plot_obs_fthr_variation(
    truth_dir: str,
    outdir: str,
    branch: str = "default",
    cuts: Sequence[str] = ("cz2", "cz10", "incl"),
    sel: str = "eq2",
    fthrs: Sequence[float] = (0.2, 0.5, 0.7, 0.9),
) -> List[str]:
    """Gera plots comparando cat=0,1,2 variando f_thr em {20%, 50%, 70%, 90%}."""
    if branch not in BRANCH_SUFFIX:
        raise ValueError(f"branch invalido: {branch}")
    data_obj = load_truth_jobs(truth_dir, branch=branch)
    rows = data_obj["rows"]
    job_idx = data_obj["job_idx"]
    n_jobs = int(data_obj["n_jobs"])

    w_all = rows[:, 0]
    ptz_all = rows[:, 1]
    nj_all = rows[:, 2].astype(int)
    f1_all = rows[:, 5]
    f2_all = rows[:, 6]

    saved: List[str] = []
    f_ref = 0.5 if 0.5 in fthrs else fthrs[len(fthrs) // 2]

    # 1) Resumo de fracoes por categoria vs f_thr nos 3 cortes
    fig, axes = plt.subplots(1, len(cuts), figsize=(5.0 * len(cuts), 4.2), sharey=True, constrained_layout=True)
    if len(cuts) == 1:
        axes = [axes]
    for ax, cut in zip(axes, cuts):
        ms = (ptz_all < CUTS[cut]) & ((nj_all == 2) if sel == "eq2" else (nj_all >= 2))
        w_s, j_s = w_all[ms], job_idx[ms]
        f1_s, f2_s = f1_all[ms], f2_all[ms]
        fracs_c = {c: [] for c in (0, 1, 2)}
        errs_c = {c: [] for c in (0, 1, 2)}
        for ft in fthrs:
            cat = (f1_s > ft).astype(int) + (f2_s > ft).astype(int)
            wtot = float(np.sum(w_s))
            w_by_j = np.bincount(j_s, weights=w_s, minlength=n_jobs)
            for c in (0, 1, 2):
                wc = float(np.sum(w_s[cat == c]))
                fracs_c[c].append(wc / wtot if wtot != 0 else 0.0)
                if n_jobs >= 3:
                    wc_j = np.bincount(j_s[cat == c], weights=w_s[cat == c], minlength=n_jobs)
                    f_jk = (wc - wc_j) / np.maximum(wtot - w_by_j, 1e-30)
                    dev = f_jk - f_jk.mean()
                    errs_c[c].append(float(np.sqrt((n_jobs - 1.0) / n_jobs * np.sum(dev * dev))))
                else:
                    errs_c[c].append(0.0)
        xs = [ft * 100.0 for ft in fthrs]
        for c in (0, 1, 2):
            st = CAT_STYLES[c]
            ax.errorbar(xs, fracs_c[c], yerr=errs_c[c], fmt=f"{st['marker']}-", color=st["color"], lw=1.8, label=st["label"])
        ax.set_title(f"{CUT_LABELS.get(cut, cut)} ({sel})", fontsize=11)
        ax.set_xlabel(r"Limiar $f_{\mathrm{thr}}$ [%]", fontsize=10.5)
        ax.set_xticks(xs)
        _style_axes(ax)
    axes[0].set_ylabel("Fração ponderada", fontsize=11)
    axes[0].legend(frameon=False, fontsize=9)
    saved.extend(_save_fig(fig, outdir, f"fthr_fractions_summary_{sel}"))

    # 2) Observaveis (dptrel, ds, dphijj, njets) em cada corte
    obs_list = ("dptrel", "ds", "dphijj", "njets")
    for obs in obs_list:
        meta = OBS_META[obs]
        if obs == "njets":
            edges = np.arange(1.5, 6.5, 1.0)  # n=2,3,4,5
            density = False
        else:
            edges = EDGES[obs]
            density = True
        centers = 0.5 * (edges[:-1] + edges[1:])

        for cut in cuts:
            ms = (ptz_all < CUTS[cut]) & ((nj_all == 2) if (sel == "eq2" and obs != "njets") else (nj_all >= 2))
            if obs == "ds":
                ms = ms & (rows[:, 10] >= 0.0)
            v_s = rows[ms, meta["col"]]
            w_s = w_all[ms]
            j_s = job_idx[ms]
            f1_s, f2_s = f1_all[ms], f2_all[ms]

            cache: Dict[Tuple[float, int], Tuple[np.ndarray, np.ndarray]] = {}
            for ft in fthrs:
                cat = (f1_s > ft).astype(int) + (f2_s > ft).astype(int)
                for c in (0, 1, 2):
                    cache[(ft, c)] = _hist_truth_cat_jk(v_s, w_s, j_s, n_jobs, cat, c, edges, density=density)

            # Vista A: 1x3 por categoria (sobrepoe 20%, 50%, 70%, 90% + razao vs 50%)
            fig, axes = plt.subplots(
                2, 3, figsize=(15.0, 5.6), sharex="col", sharey="row",
                gridspec_kw={"height_ratios": [2.5, 1.0], "hspace": 0.06, "wspace": 0.08},
            )
            for c in (0, 1, 2):
                ax, ax_r = axes[0, c], axes[1, c]
                y_ref, e_ref = cache[(f_ref, c)]
                _draw_ratio(ax_r, edges, y_ref, e_ref, y_ref, e_ref, {"color": "0.3", "ls": "-", "lw": 1.0, "marker": "o"}, draw_band=True)
                for idx_f, ft in enumerate(fthrs):
                    y, e = cache[(ft, c)]
                    col_f, ls_f = FTHR_COLORS[idx_f % len(FTHR_COLORS)], FTHR_LS[idx_f % len(FTHR_LS)]
                    lbl = f"{int(round(ft * 100))}%" if c == 0 else None
                    ax.step(edges, np.append(y, y[-1]), where="post", color=col_f, ls=ls_f, lw=1.9, label=lbl)
                    ax.errorbar(centers, y, yerr=e, fmt=".", ms=4, color=col_f, elinewidth=0.9, capsize=0)
                    if ft != f_ref:
                        _draw_ratio(ax_r, edges, y, e, y_ref, e_ref, {"color": col_f, "ls": ls_f, "lw": 1.7, "marker": "."})
                ax.set_title(f"{CAT_STYLES[c]['label']} — {CUT_LABELS.get(cut, cut)}", fontsize=11)
                if obs == "njets":
                    ax.set_yscale("log")
                    ax.set_ylim(1e-3, 1.5)
                    ax_r.set_xticks([2, 3, 4, 5])
                else:
                    ax.set_ylim(bottom=0.0)
                _style_axes(ax)
                ax_r.set_xlabel(meta["label"], fontsize=10.5)
                ax_r.set_xlim(edges[0], edges[-1])
                ax_r.set_ylim(0.5, 1.5)
                _style_axes(ax_r)
            axes[0, 0].set_ylabel("Fração" if obs == "njets" else r"$(1/N)\,\mathrm{d}N/\mathrm{d}x$", fontsize=11)
            axes[1, 0].set_ylabel(f"f_thr / {int(round(f_ref * 100))}%", fontsize=10)
            axes[0, 0].legend(frameon=False, title=r"$f_{\mathrm{thr}}$", fontsize=9, ncol=2)
            saved.extend(_save_fig(fig, outdir, f"fthr_by_cat_{obs}_{sel}_{cut}"))

            # Vista B: 2x2 por limiar (20%, 50%, 70%, 90% -> compara cat=0 vs cat=1 vs cat=2)
            fig, axes2 = plt.subplots(2, 2, figsize=(11.2, 8.2), sharex=True, sharey=True, constrained_layout=True)
            for idx_f, (ax, ft) in enumerate(zip(axes2.ravel(), fthrs)):
                for c in (0, 1, 2):
                    st = CAT_STYLES[c]
                    y, e = cache[(ft, c)]
                    ax.step(edges, np.append(y, y[-1]), where="post", color=st["color"], ls=st["ls"], lw=2.0, label=st["label"])
                    ax.errorbar(centers, y, yerr=e, fmt=st["marker"], ms=3.8, color=st["color"], elinewidth=0.9, capsize=0)
                ax.set_title(rf"$f_{{\mathrm{{thr}}}} = {int(round(ft * 100))}\%$ — {CUT_LABELS.get(cut, cut)}", fontsize=11)
                if obs == "njets":
                    ax.set_yscale("log")
                    ax.set_ylim(1e-3, 1.5)
                    ax.set_xticks([2, 3, 4, 5])
                else:
                    ax.set_ylim(bottom=0.0)
                ax.set_xlim(edges[0], edges[-1])
                _style_axes(ax)
                if idx_f == 0:
                    ax.legend(frameon=False, fontsize=9)
            for ax in axes2[1, :]:
                ax.set_xlabel(meta["label"], fontsize=10.5)
            for ax in axes2[:, 0]:
                ax.set_ylabel("Fração" if obs == "njets" else r"$(1/N)\,\mathrm{d}N/\mathrm{d}x$", fontsize=10.5)
            saved.extend(_save_fig(fig, outdir, f"fthr_by_thr_{obs}_{sel}_{cut}"))

    return saved


# ==============================================================================
# Familia 3: Resultados dos testes de injecao e comparacao de modelos
# ==============================================================================
def _truth_seff_from_npz(npz_path: Optional[str], cuts: Sequence[str], sel: str = "eq2") -> Dict[str, float]:
    if not npz_path or not os.path.exists(npz_path):
        return {}
    out: Dict[str, float] = {}
    with np.load(npz_path) as d:
        if not all(any(k.startswith(l + "__") for k in d.files) for l in ("on", "mix", "sps", "sdps", "dpstruth")):
            return {}
        on, mx = Jobs(d, "on"), Jobs(d, "mix")
        sps, sdps, dpt = Jobs(d, "sps"), Jobs(d, "sdps"), Jobs(d, "dpstruth")
        for c in cuts:
            f0 = float(on.tot[f"nj_{c}"][0, 0] / on.tot[f"nz_{c}"][0])
            T = float(mx.tot[f"h_dptrel_{sel}_{c}"][0, 1:-1].sum() / mx.tot[f"nz0_{c}"][0])
            r_cdps = float(dpt.tot[f"h_dptrel_{sel}_{c}"][0, 1:-1].sum() / (sps.tot[f"nz_{c}"][0] if sps.tot[f"nz_{c}"][0] > 0 else 1.0))
            if r_cdps > 0:
                out[c] = float(f0 * T / r_cdps)
    return out


def plot_injection_results(
    inj_json: Optional[str],
    rest2d_json: Optional[str],
    outdir: str,
    npz_path: Optional[str] = None,
    cuts: Sequence[str] = ("cz2", "cz5", "cz10", "cz20"),
    sel: str = "eq2",
) -> List[str]:
    """Gera graficos resumo de comparacao de modelos, Block 2 toys, Block 3 injecoes e Scan 2D rest."""
    saved: List[str] = []
    os.makedirs(outdir, exist_ok=True)

    inj: Optional[Dict[str, Any]] = None
    if inj_json and os.path.exists(inj_json):
        with open(inj_json, encoding="utf-8") as fh:
            inj = json.load(fh)

    r2d: Optional[Dict[str, Any]] = None
    if rest2d_json and os.path.exists(rest2d_json):
        with open(rest2d_json, encoding="utf-8") as fh:
            r2d = json.load(fh)

    if inj is not None:
        # 1) Comparacao de modelos em Block 1 (sigma_eff por corte)
        fits = inj.get("block1_models_comparison", {}).get("fits", {})
        if fits:
            truth_seff = _truth_seff_from_npz(npz_path, cuts, sel=sel)
            xs = np.arange(len(cuts))
            fig, ax = plt.subplots(figsize=(8.0, 4.8), constrained_layout=True)

            def _extract_series(fn):
                ys, els, ehs = [], [], []
                for c in cuts:
                    val, el, eh = fn(c)
                    ys.append(val)
                    els.append(el)
                    ehs.append(eh)
                return np.array(ys, float), np.array(els, float), np.array(ehs, float)

            def _rb_err(c: str) -> Tuple[float, float, float]:
                rb = fits.get(f"{c}_{sel}_dptrel", {}).get("model_B_rate_direct", {})
                if "g" in rb and rb.get("g", 0.0) > 0:
                    s_val, el_s, eh_s = sig_from_g(rb["g"], rb.get("el"), rb.get("eh"))
                    return float(s_val), float(el_s or 0.0), float(eh_s or 0.0)
                return float(rb.get("sigma_eff_cdps", np.nan)), 0.0, 0.0

            y_rb, el_rb, eh_rb = _extract_series(_rb_err)
            y_mb, _, _ = _extract_series(lambda c: (
                fits.get(f"{c}_{sel}_dptrel+ds", {}).get("model_B", {}).get("nuisance_profiled", {}).get("rel_35pct", {}).get("sigma_eff_cdps", np.nan), 0.0, 0.0
            ))
            y_ma, _, _ = _extract_series(lambda c: (
                fits.get(f"{c}_{sel}_dptrel+ds", {}).get("model_A", {}).get("sigma_eff", np.nan), 0.0, 0.0
            ))
            y_m0, _, _ = _extract_series(lambda c: (
                fits.get(f"{c}_{sel}_dptrel+ds", {}).get("model_0", {}).get("sigma_eff", np.nan), 0.0, 0.0
            ))

            if np.any(np.isfinite(y_rb)):
                ax.errorbar(xs - 0.12, y_rb, yerr=[el_rb, eh_rb], fmt="o-", color="#111111", lw=2.0, ms=6.5, label=r"$\mathrm{rate\_B}$ (taxa+forma, nominal)")
            if np.any(np.isfinite(y_mb)):
                ax.plot(xs - 0.04, y_mb, "s--", color="#1f77b4", lw=1.7, ms=5.5, label="Modelo B (p35, só forma)")
            if np.any(np.isfinite(y_ma)):
                ax.plot(xs + 0.04, y_ma, "^-.", color="#d95f02", lw=1.7, ms=5.5, label="Modelo A (sps01, só forma)")
            if np.any(np.isfinite(y_m0)):
                ax.plot(xs + 0.12, y_m0, "v:", color="#d62728", lw=1.7, ms=5.5, label="Modelo 0 (OFF, só forma)")
            if truth_seff:
                yt = [truth_seff.get(c, np.nan) for c in cuts]
                ax.plot(xs, yt, "D-", color="#2ca02c", lw=2.0, ms=6.5, label=r"Verdade $\mathrm{truth\_v2}$ ($\sigma_{\mathrm{eff}}^{\mathrm{cDPS}}$)")

            ax.set_xticks(xs)
            ax.set_xticklabels([CUT_LABELS.get(c, c) for c in cuts])
            ax.set_ylabel(r"$\sigma_{\mathrm{eff}}^{\mathrm{cDPS}}\ [\mathrm{mb}]$", fontsize=11)
            ax.set_title(f"Comparação dos Modelos por Corte de $p_T^Z$ ({sel})", fontsize=12)
            ax.legend(frameon=False, fontsize=9, ncol=2)
            _style_axes(ax)
            saved.extend(_save_fig(fig, outdir, "inj_01_model_comparison_plateau"))

        # 2) Block 3 Layer 1: Varredura sigma_eff^true [10..30 mb]
        b3 = inj.get("block3_physical_injections", {})
        l1 = b3.get("layer1_stress_envelope", {})
        l2 = b3.get("layer2_plausible_systematics", {})
        if l1:
            fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.0), sharex=True, sharey=True, constrained_layout=True)
            for idx_c, (ax, c) in enumerate(zip(axes.ravel(), cuts)):
                rows_sc = l1.get(c, {}).get("sigma_eff_scan_all", [])
                if not rows_sc:
                    continue
                xt = np.array([r["sigma_eff_target"] for r in rows_sc], float)
                ax.axvspan(12.0, 25.0, color="#e6f5ea", alpha=0.75, label="Janela física (12–25 mb)" if idx_c == 0 else None)
                ax.axhspan(-2.0, 2.0, color="0.90", alpha=0.7, label="±2%" if idx_c == 0 else None)
                ax.axhline(0.0, color="0.35", ls="--", lw=0.9)
                for mkey, lbl, col, mk in (
                    ("rateB", "rate_B (taxa+forma)", "#111111", "o"),
                    ("modelB_prof35", "Modelo B (p35)", "#1f77b4", "s"),
                    ("modelA", "Modelo A (sps01)", "#d95f02", "^"),
                ):
                    ym = np.array([r[mkey]["g_bias_median_pct"] for r in rows_sc], float)
                    iqr = np.array([r[mkey]["g_bias_iqr_pct"] for r in rows_sc], float)
                    ax.errorbar(xt, ym, yerr=0.5 * iqr, fmt=f"{mk}-", color=col, lw=1.8, ms=5, capsize=2.5, label=lbl if idx_c == 0 else None)
                ax.set_title(CUT_LABELS.get(c, c), fontsize=11)
                ax.set_ylim(-25.0, 25.0)
                _style_axes(ax)
            for ax in axes[1, :]:
                ax.set_xlabel(r"$\sigma_{\mathrm{eff}}^{\mathrm{true}}\ [\mathrm{mb}]$", fontsize=11)
            for ax in axes[:, 0]:
                ax.set_ylabel(r"Viés mediano em $g = 1/\sigma_{\mathrm{eff}}$ [%]", fontsize=10.5)
            axes[0, 0].legend(frameon=False, fontsize=8.5, loc="upper right")
            saved.extend(_save_fig(fig, outdir, "inj_02_block3_seff_scan"))

            # 3a) Proxy R1 (f_rest 0..10%) e 3b) Proxy R3 (beta 0..1)
            for p_name, x_key, x_scale, xlabel, stem in (
                ("Proxy R1 (excesso rest)", "f_rest", 100.0, r"$f_{\mathrm{rest}}^{\mathrm{true}}$ [%]", "inj_03a_proxy_r1_rest"),
                ("Proxy R3 (mistura OFF/SPS)", "beta", 1.0, r"$\beta_{\mathrm{OFF/SPS}}$", "inj_03b_proxy_r3_beta"),
            ):
                fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.8), sharex=True, sharey=True, constrained_layout=True)
                has_any = False
                for idx_c, (ax, c) in enumerate(zip(axes.ravel(), cuts)):
                    if x_key == "f_rest":
                        pts = l2.get(c, {}).get("proxy_R1_plausible_0_2pct", []) + l1.get(c, {}).get("proxy_R1_stress_5_10pct", [])
                    else:
                        pts = l2.get(c, {}).get("proxy_R3_plausible_beta_025", []) + l1.get(c, {}).get("proxy_R3_stress_beta_ge_05", [])
                    pts = sorted(pts, key=lambda r: r[x_key])
                    if not pts:
                        continue
                    has_any = True
                    xp = np.array([r[x_key] * x_scale for r in pts], float)
                    ax.axhline(0.0, color="0.35", ls="--", lw=0.9)
                    for mkey, lbl, col, mk in (
                        ("rateB", "rate_B (taxa+forma)", "#111111", "o"),
                        ("modelB_prof35", "Modelo B (p35)", "#1f77b4", "s"),
                    ):
                        ym = np.array([r[mkey]["g_bias_median_pct"] for r in pts], float)
                        iqr = np.array([r[mkey]["g_bias_iqr_pct"] for r in pts], float)
                        ax.errorbar(xp, ym, yerr=0.5 * iqr, fmt=f"{mk}-", color=col, lw=1.8, ms=5, capsize=2.5, label=lbl if idx_c == 0 else None)
                    ax.set_title(f"{p_name} — {CUT_LABELS.get(c, c)}", fontsize=11)
                    _style_axes(ax)
                if has_any:
                    for ax in axes[1, :]:
                        ax.set_xlabel(xlabel, fontsize=11)
                    for ax in axes[:, 0]:
                        ax.set_ylabel(r"Viés mediano em $g$ [%]", fontsize=10.5)
                    axes[0, 0].legend(frameon=False, fontsize=9)
                    saved.extend(_save_fig(fig, outdir, stem))
                else:
                    plt.close(fig)

        # 4) Layer 2 Resumo Plausivel (barras agrupadas)
        if l2:
            fig, ax = plt.subplots(figsize=(9.2, 4.8), constrained_layout=True)
            xs = np.arange(len(cuts))
            w_bar = 0.18
            sources = [
                ("Scan 12–25 mb (max |viés|)", lambda c: max([abs(r["rateB"]["g_bias_median_pct"]) for r in l2.get(c, {}).get("sigma_eff_scan_12_25mb", [])] or [0.0])),
                ("Proxy R1 (f_rest=2%)", lambda c: abs(([r["rateB"]["g_bias_median_pct"] for r in l2.get(c, {}).get("proxy_R1_plausible_0_2pct", []) if abs(r["f_rest"] - 0.02) < 1e-6] or [0.0])[0])),
                ("Proxy R2 (dpstruth vs MIX)", lambda c: abs(l2.get(c, {}).get("proxy_R2_dpstruth_vs_mix", {}).get("rateB", {}).get("g_bias_median_pct", 0.0))),
                ("Proxy R3 (beta=0.25)", lambda c: abs(([r["rateB"]["g_bias_median_pct"] for r in l2.get(c, {}).get("proxy_R3_plausible_beta_025", []) if abs(r["beta"] - 0.25) < 1e-6] or [0.0])[0])),
            ]
            cols = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a"]
            for i_s, (slbl, sfn) in enumerate(sources):
                vals = [sfn(c) for c in cuts]
                ax.bar(xs + (i_s - 1.5) * w_bar, vals, width=w_bar, color=cols[i_s], alpha=0.88, label=slbl)
            ax.axhline(2.0, color="0.3", ls="--", lw=0.9, label="Patamar 2%")
            ax.set_xticks(xs)
            ax.set_xticklabels([CUT_LABELS.get(c, c) for c in cuts])
            ax.set_ylabel(r"$|\mathrm{Viés\ mediano\ em}\ g|\ [\%]$ (rate_B)", fontsize=11)
            ax.set_title("Resumo de Fechamento Físico — Sistemáticas Plausíveis (Camada 2, rate_B)", fontsize=11.5)
            ax.legend(frameon=False, fontsize=8.8, ncol=2)
            _style_axes(ax, grid_axis="y")
            saved.extend(_save_fig(fig, outdir, "inj_04_block3_plausible_summary"))

        # 7) Toys Gaussianos (Block 2)
        toys = inj.get("block2_stat_closure", {}).get("gaussian_toys", {})
        if toys:
            fts = ["0.1", "0.3", "0.5"]
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3), constrained_layout=True)
            xs = np.arange(len(cuts))
            for idx_f, ft in enumerate(fts):
                covs = [toys.get(f"{c}_{sel}", {}).get(ft, {}).get("cov68_f", np.nan) for c in cuts]
                pstd = [toys.get(f"{c}_{sel}", {}).get(ft, {}).get("pull_f_std", np.nan) for c in cuts]
                ax1.plot(xs, covs, "o-", lw=1.8, label=f"f_true = {ft}")
                ax2.plot(xs, pstd, "s-", lw=1.8, label=f"f_true = {ft}")
            ax1.axhline(0.683, color="0.25", ls="--", lw=1.0, label="Nominal (0.683)")
            ax2.axhline(1.0, color="0.25", ls="--", lw=1.0, label="Nominal (1.0)")
            for ax in (ax1, ax2):
                ax.set_xticks(xs)
                ax.set_xticklabels([c for c in cuts])
                _style_axes(ax)
                ax.legend(frameon=False, fontsize=8.8)
            ax1.set_ylabel("Cobertura 68%")
            ax1.set_title("Fechamento Estatístico (Toys Gaussianos)")
            ax2.set_ylabel("Desvio padrão do pull")
            ax2.set_title("Largura do pull em f_DPS")
            saved.extend(_save_fig(fig, outdir, "inj_07_stat_closure_toys"))

    if r2d is not None and r2d.get("available"):
        by_cut = r2d.get("by_cut", {})
        proxies = sorted({pname for c in cuts for pname in by_cut.get(c, {}).keys()})

        # 5) Scatter dos 50 sorteios aleatorios ON=SPS+DPS+rest + reta de regressao
        for pname in proxies:
            fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.2), sharex=True, constrained_layout=True)
            for idx_c, (ax, c) in enumerate(zip(axes.ravel(), cuts)):
                pv = by_cut.get(c, {}).get(pname, {})
                draws = pv.get("random_draws", [])
                sl_map = pv.get("linear_sensitivity", {})
                if not draws:
                    continue
                xr = np.array([r["f_rest_true"] * 100.0 for r in draws], float)
                xg = np.linspace(0.0, max(float(xr.max()), 10.0), 50)
                ax.axhline(0.0, color="0.4", ls="--", lw=0.8)
                for key, lbl, col, mk in (
                    ("rateB_g_bias_pct", "rate_B", "#111111", "o"),
                    ("modelB_g_bias_pct", "Modelo B", "#1f77b4", "s"),
                    ("modelA_g_bias_pct", "Modelo A", "#d95f02", "^"),
                ):
                    yr = np.array([r[key] for r in draws], float)
                    sl_info = sl_map.get(key, {})
                    sl = sl_info.get("slope_per_1pct_rest", np.nan)
                    ic = sl_info.get("intercept_pct", np.nan)
                    tag = f"{lbl} ({sl:+.2f}% / 1%)" if np.isfinite(sl) else lbl
                    ax.scatter(xr, yr, s=20, alpha=0.55, color=col, marker=mk)
                    if np.isfinite(sl) and np.isfinite(ic):
                        ax.plot(xg, sl * xg + ic, color=col, lw=1.9, label=tag)
                ax.set_title(f"{CUT_LABELS.get(c, c)} — {pname}", fontsize=10.5)
                ax.legend(frameon=False, fontsize=8.2, loc="best")
                _style_axes(ax)
            for ax in axes[1, :]:
                ax.set_xlabel(r"$f_{\mathrm{rest}}^{\mathrm{true}}\ [\%]$", fontsize=11)
            for ax in axes[:, 0]:
                ax.set_ylabel(r"Viés em $g = 1/\sigma_{\mathrm{eff}}\ [\%]$", fontsize=10.5)
            saved.extend(_save_fig(fig, outdir, f"inj_05_rest_2d_random_draws_{pname}"))

        # 6) Resumo das inclinacoes (%/1% rest)
        if proxies:
            fig, axes = plt.subplots(1, len(proxies), figsize=(6.2 * len(proxies), 4.6), sharey=True, constrained_layout=True)
            if len(proxies) == 1:
                axes = [axes]
            xs = np.arange(len(cuts))
            w_bar = 0.24
            for ax, pname in zip(axes, proxies):
                ax.axhline(0.0, color="0.3", ls="-", lw=0.8)
                for idx_m, (key, lbl, col) in enumerate((
                    ("rateB_g_bias_pct", "rate_B (taxa+forma)", "#111111"),
                    ("modelB_g_bias_pct", "Modelo B (só forma)", "#1f77b4"),
                    ("modelA_g_bias_pct", "Modelo A (sps01)", "#d95f02"),
                )):
                    vals = [
                        by_cut.get(c, {}).get(pname, {}).get("linear_sensitivity", {}).get(key, {}).get("slope_per_1pct_rest", 0.0)
                        for c in cuts
                    ]
                    ax.bar(xs + (idx_m - 1) * w_bar, vals, width=w_bar, color=col, alpha=0.88, label=lbl)
                ax.set_xticks(xs)
                ax.set_xticklabels([c for c in cuts])
                ax.set_title(pname, fontsize=11)
                ax.legend(frameon=False, fontsize=8.8)
                _style_axes(ax, grid_axis="y")
            axes[0].set_ylabel(r"Sensibilidade linear $\Delta g / g$ [% por 1% rest]", fontsize=10.5)
            saved.extend(_save_fig(fig, outdir, "inj_06_rest_2d_slopes_summary"))

    return saved


# ==============================================================================
# Familia 4: Histograma empilhado do ajuste nominal rate_B (SPS + sDPS + MIX)
# ==============================================================================
def plot_rate_b_stacked_fit(
    npz_path: str,
    outdir: str,
    cuts: Sequence[str] = ("cz2", "cz5", "cz10", "cz20"),
    sel: str = "eq2",
    obs: str = "dptrel",
) -> List[str]:
    """Gera plots do ajuste nominal rate_B (MPI ON vs SPS + sDPS + MIX empilhado) e salva rateB_fit_summary.json."""
    saved: List[str] = []
    os.makedirs(outdir, exist_ok=True)
    with np.load(npz_path) as d:
        req = ("on", "mix", "sps", "sdps", "dpstruth")
        if not all(any(k.startswith(l + "__") for k in d.files) for l in req):
            return saved
        on_jb, mx_jb = Jobs(d, "on"), Jobs(d, "mix")
        sp0_jb, sp1_jb, dpt_jb = Jobs(d, "sps"), Jobs(d, "sdps"), Jobs(d, "dpstruth")
        edges = np.asarray(d[f"edge_{obs}"], float) if f"edge_{obs}" in d.files else EDGES[obs]

    widths = np.diff(edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    meta = OBS_META[obs]
    summary: Dict[str, Any] = {}
    panel_cache: Dict[str, Dict[str, Any]] = {}

    for cut in cuts:
        nd_t = float(nsel(dpt_jb.tot, cut, sel))
        ns1_t = float(nsel(sp1_jb.tot, cut, sel))
        alpha_mc = float(ns1_t / (nd_t + ns1_t)) if (nd_t + ns1_t) > 0 else 0.15
        rb = fit_rate_b_direct(on_jb, sp0_jb, sp1_jb, mx_jb, obs, sel, cut, alpha_mc, rebin2=False)
        seff, el_s, eh_s = sig_from_g(rb["g"], rb["el"], rb["eh"])

        # Taxas por Z em cada bin (divididas pela largura dx)
        nz_on = float(on_jb.tot[f"nz_{cut}"][0])
        h_on = on_jb.tot[f"h_{obs}_{sel}_{cut}"][0, 1:-1]
        r_on_bin = h_on / (nz_on * widths)
        if on_jb.J >= 3:
            nz_jk = nz_on - on_jb.stk[f"nz_{cut}"][:, 0]
            h_jk = h_on[None, :] - on_jb.stk[f"h_{obs}_{sel}_{cut}"][:, 0, 1:-1]
            r_jk = h_jk / (nz_jk[:, None] * widths[None, :])
            dev = r_jk - r_jk.mean(0, keepdims=True)
            e_on_bin = np.sqrt((on_jb.J - 1.0) / on_jb.J * np.sum(dev * dev, axis=0))
        else:
            e_on_bin = np.sqrt(np.maximum(on_jb.tot[f"h_{obs}_{sel}_{cut}"][1, 1:-1], 0.0)) / (nz_on * widths)

        nz_tr = float(sp0_jb.tot[f"nz_{cut}"][0])
        r_sps = np.maximum(sp0_jb.tot[f"h_{obs}_{sel}_{cut}"][0, 1:-1], 0.0) / (nz_tr * widths)

        f0 = float(on_jb.tot[f"nj_{cut}"][0, 0] / nz_on)
        nz0_mx = float(mx_jb.tot[f"nz0_{cut}"][0])
        T_v = np.maximum(mx_jb.tot[f"h_{obs}_{sel}_{cut}"][0, 1:-1], 0.0) / nz0_mx
        T_tot = float(T_v.sum())
        h_s1 = np.maximum(sp1_jb.tot[f"h_{obs}_{sel}_{cut}"][0, 1:-1], 0.0)
        p_sdps = h_s1 / max(float(h_s1.sum()), 1e-30)

        g_opt = float(rb["g"])
        c_a = alpha_mc / max(1.0 - alpha_mc, 1e-6)
        r_cdps = (g_opt * f0 * T_v) / widths
        r_sdps = (g_opt * f0 * c_a * T_tot * p_sdps) / widths
        r_fit = r_sps + r_sdps + r_cdps

        tot_fit_rate = float(np.sum(r_fit * widths))
        f_cdps_fit = float(np.sum(r_cdps * widths) / tot_fit_rate) if tot_fit_rate > 0 else 0.0
        f_sdps_fit = float(np.sum(r_sdps * widths) / tot_fit_rate) if tot_fit_rate > 0 else 0.0

        summary[cut] = {
            "sigma_eff_mb": float(seff),
            "err_low_mb": float(el_s) if el_s is not None else None,
            "err_high_mb": float(eh_s) if eh_s is not None else None,
            "f_cdps_fit": f_cdps_fit,
            "f_sdps_fit": f_sdps_fit,
            "alpha_mc": alpha_mc,
            "chi2": float(rb["chi2"]),
            "ndof": int(rb["ndof"]),
            "p": float(rb["p"]),
        }
        panel_cache[cut] = {
            "r_on": r_on_bin, "e_on": e_on_bin, "r_sps": r_sps, "r_sdps": r_sdps,
            "r_cdps": r_cdps, "r_fit": r_fit, "seff": seff, "el": el_s, "eh": eh_s,
            "f_cdps": f_cdps_fit, "chi2": rb["chi2"], "ndof": rb["ndof"], "p": rb["p"],
        }

        # Plot individual 2 paineis
        fig, (ax, ax_r) = plt.subplots(
            2, 1, figsize=(6.6, 5.8), sharex=True,
            gridspec_kw={"height_ratios": [2.7, 1.0], "hspace": 0.06},
        )
        y1 = np.append(r_sps, r_sps[-1])
        y2 = np.append(r_sps + r_sdps, (r_sps + r_sdps)[-1])
        y3 = np.append(r_fit, r_fit[-1])
        ax.fill_between(edges, 0.0, y1, step="post", color="#8da0cb", alpha=0.75, label="SPS (cat=0)")
        ax.fill_between(edges, y1, y2, step="post", color="#fc8d62", alpha=0.80, label="sDPS (cat=1)")
        ax.fill_between(edges, y2, y3, step="post", color="#66c2a5", alpha=0.80, label="cDPS / Event Mixing")
        ax.step(edges, y3, where="post", color="#1b4f72", lw=2.0, label="Ajuste total (rate_B)")
        ax.errorbar(centers, r_on_bin, yerr=e_on_bin, fmt="o", color="#111111", ms=4.8, elinewidth=1.1, capsize=0, label="MPI ON (MiNNLO CP5)")

        el_txt = f"-{el_s:.2f}" if el_s is not None else "-?"
        eh_txt = f"+{eh_s:.2f}" if eh_s is not None else "+?"
        info_txt = (
            rf"$\sigma_{{\mathrm{{eff}}}}^{{\mathrm{{cDPS}}}} = {seff:.2f}^{{{eh_txt}}}_{{{el_txt}}}\ \mathrm{{mb}}$ (stat)" + "\n"
            rf"$f_{{\mathrm{{cDPS}}}} = {100*f_cdps_fit:.1f}\%$, $f_{{\mathrm{{sDPS}}}} = {100*f_sdps_fit:.1f}\%$" + "\n"
            rf"$\chi^2/\mathrm{{ndof}} = {rb['chi2']:.1f}/{rb['ndof']}$, $p = {rb['p']:.2f}$"
        )
        ax.text(0.04, 0.94, info_txt, transform=ax.transAxes, va="top", fontsize=9.0,
                bbox={"boxstyle": "round,pad=0.35", "fc": "white", "ec": "0.75", "alpha": 0.92})
        ax.set_ylabel(r"$(1/N_Z)\,\mathrm{d}N/\mathrm{d}x$", fontsize=11)
        ax.set_title(f"Ajuste rate_B — {meta['label']} — {CUT_LABELS.get(cut, cut)} ({sel})", fontsize=11.5)
        ax.set_ylim(0.0, max(float(np.max(r_on_bin + e_on_bin)), float(np.max(r_fit))) * 1.32)
        ax.legend(frameon=False, fontsize=8.5, loc="upper right")
        _style_axes(ax)

        with np.errstate(divide="ignore", invalid="ignore"):
            rat = np.where(r_fit > 0, r_on_bin / r_fit, np.nan)
            erat = np.where(r_fit > 0, e_on_bin / r_fit, np.nan)
        ax_r.axhline(1.0, color="0.3", ls="--", lw=0.9)
        ok = np.isfinite(rat)
        ax_r.errorbar(centers[ok], rat[ok], yerr=erat[ok], fmt="o", color="#111111", ms=4.2, elinewidth=1.0, capsize=0)
        ax_r.set_xlabel(meta["label"], fontsize=11)
        ax_r.set_ylabel("ON / Fit", fontsize=10)
        ax_r.set_xlim(meta["xlim"])
        ax_r.set_ylim(0.75, 1.25)
        _style_axes(ax_r)
        saved.extend(_save_fig(fig, outdir, f"rateB_fit_{obs}_{sel}_{cut}"))

    # Painel 2x2 com os 4 cortes
    if len(cuts) >= 2:
        ncols = 2
        nrows = (len(cuts) + 1) // 2
        fig, axes = plt.subplots(nrows, ncols, figsize=(11.4, 4.4 * nrows), sharex=True, constrained_layout=True)
        axes_flat = np.atleast_1d(axes).ravel()
        for idx_c, (ax, cut) in enumerate(zip(axes_flat, cuts)):
            pc = panel_cache[cut]
            y1 = np.append(pc["r_sps"], pc["r_sps"][-1])
            y2 = np.append(pc["r_sps"] + pc["r_sdps"], (pc["r_sps"] + pc["r_sdps"])[-1])
            y3 = np.append(pc["r_fit"], pc["r_fit"][-1])
            ax.fill_between(edges, 0.0, y1, step="post", color="#8da0cb", alpha=0.75, label="SPS (cat=0)" if idx_c == 0 else None)
            ax.fill_between(edges, y1, y2, step="post", color="#fc8d62", alpha=0.80, label="sDPS (cat=1)" if idx_c == 0 else None)
            ax.fill_between(edges, y2, y3, step="post", color="#66c2a5", alpha=0.80, label="cDPS / MIX" if idx_c == 0 else None)
            ax.step(edges, y3, where="post", color="#1b4f72", lw=1.9, label="Ajuste rate_B" if idx_c == 0 else None)
            ax.errorbar(centers, pc["r_on"], yerr=pc["e_on"], fmt="o", color="#111111", ms=4.2, elinewidth=1.0, capsize=0, label="MPI ON" if idx_c == 0 else None)
            el_t = f"-{pc['el']:.2f}" if pc["el"] is not None else "-?"
            eh_t = f"+{pc['eh']:.2f}" if pc["eh"] is not None else "+?"
            ax.text(0.04, 0.93, rf"$\sigma_{{\mathrm{{eff}}}}={pc['seff']:.2f}^{{{eh_t}}}_{{{el_t}}}\,\mathrm{{mb}}$, $\chi^2/\nu={pc['chi2']:.1f}/{pc['ndof']}$, $p={pc['p']:.2f}$",
                    transform=ax.transAxes, va="top", fontsize=8.4, bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "0.8", "alpha": 0.9})
            ax.set_title(f"{CUT_LABELS.get(cut, cut)} ({sel})", fontsize=11)
            ax.set_ylim(0.0, max(float(np.max(pc["r_on"] + pc["e_on"])), float(np.max(pc["r_fit"]))) * 1.28)
            ax.set_xlim(meta["xlim"])
            _style_axes(ax)
            if idx_c == 0:
                ax.legend(frameon=False, fontsize=8.2, loc="upper right")
        for ax in axes_flat[-ncols:]:
            ax.set_xlabel(meta["label"], fontsize=10.5)
        for ax in axes_flat[::ncols]:
            ax.set_ylabel(r"$(1/N_Z)\,\mathrm{d}N/\mathrm{d}x$", fontsize=10.5)
        saved.extend(_save_fig(fig, outdir, f"rateB_fit_{obs}_{sel}_panel_{len(cuts)}cuts"))

    with open(os.path.join(outdir, "rateB_fit_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return saved


def main() -> None:
    ap = argparse.ArgumentParser(description="Plots de publicacao/dissertacao da Campanha 009")
    ap.add_argument("--npz", default=None, help="Arquivo merged_v2_*.npz com on, off, mix, sps, sdps, dpstruth")
    ap.add_argument("--truth-dir", default=None, help="Diretorio truth_v2 com .cat.txt e .truth.json")
    ap.add_argument("--inj-json", default=None, help="Caminho para models_and_injections_results.json")
    ap.add_argument("--rest2d-json", default=None, help="Caminho para rest_2d_bias_scan.json")
    ap.add_argument("--outdir", required=True, help="Diretorio base de saida para os graficos")
    ap.add_argument("--sel", default="eq2", choices=["eq2", "ge2"])
    ap.add_argument("--branch", default="default", choices=list(BRANCH_SUFFIX.keys()))
    ap.add_argument("--cuts-obs", nargs="+", default=["cz2", "cz10", "incl"])
    ap.add_argument("--cuts-inj", nargs="+", default=["cz2", "cz5", "cz10", "cz20"])
    ap.add_argument("--fthrs", type=float, nargs="+", default=[0.2, 0.5, 0.7, 0.9])
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    manifest: Dict[str, List[str]] = {"family1_obs_cats": [], "family2_fthr": [], "family3_injections": [], "family4_rateB_fit": []}

    if args.npz:
        manifest["family1_obs_cats"] = plot_obs_cats_on_off(
            args.npz, os.path.join(args.outdir, "1_obs_cats_on_off"),
            cuts=args.cuts_obs, sel=args.sel,
        )
        manifest["family4_rateB_fit"] = plot_rate_b_stacked_fit(
            args.npz, os.path.join(args.outdir, "4_rateB_fit"),
            cuts=args.cuts_inj, sel=args.sel,
        )
    if args.truth_dir:
        manifest["family2_fthr"] = plot_obs_fthr_variation(
            args.truth_dir, os.path.join(args.outdir, "2_obs_fthr_variation"),
            branch=args.branch, cuts=args.cuts_obs, sel=args.sel, fthrs=args.fthrs,
        )
    if args.inj_json or args.rest2d_json:
        manifest["family3_injections"] = plot_injection_results(
            args.inj_json, args.rest2d_json, os.path.join(args.outdir, "3_injection_results"),
            npz_path=args.npz, cuts=args.cuts_inj, sel=args.sel,
        )

    man_path = os.path.join(args.outdir, "plots_manifest.json")
    with open(man_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    tot = sum(len(v) for v in manifest.values())
    print(f"Plots Campanha 009 gerados ({tot} arquivos) em: {args.outdir} (manifesto: {man_path})")


if __name__ == "__main__":
    main()
