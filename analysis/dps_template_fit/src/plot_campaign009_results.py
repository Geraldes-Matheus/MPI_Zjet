#!/usr/bin/env python3
"""
plot_campaign009_results.py -- Publication/thesis plots for Campaign 009 (CMS Work in Progress, English).

Four plot families:
  1. PRD observables (dptrel, ds, njets) + dphijj: MPI ON vs MPI OFF vs cat=0,1,2 for pT(Z) < 2, 10, inclusive.
  2. Threshold variation f_thr in {20%, 50%, 70%, 90%} for cat=0,1,2 in truth_v2 (pT(Z) < 2, 10, inclusive).
  3. Injection tests & model comparison (Block 1, Block 2 toys, Block 3 scans/proxies, 2D rest scan).
  4. Stacked rate_B fit (MPI ON vs SPS + sDPS + DPS): Event Mixing vs MC Truth cDPS comparison.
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

from analysis.common.io.onoff_common import CUTS, EDGES
from analysis.common.plotting.style import PAPER_DPI
from analysis.dps_template_fit.src.closure_test import StackJobs
from analysis.dps_template_fit.src.fit_fdps import Jobs, nsel, sig_from_g
from analysis.dps_template_fit.src.wave1_models_and_injections import fit_rate_b_direct
from analysis.dps_template_fit.src.wave1_truth_scan_and_clf import BRANCH_SUFFIX, load_truth_jobs

OBS_META: Dict[str, Dict[str, Any]] = {
    "dptrel": {"label": r"$\Delta p_T^{\mathrm{rel}}(j_1, j_2)$", "col": 9, "xlim": (0.0, 1.0)},
    "ds": {"label": r"$\Delta S(Z, \mathrm{dijet})\ [\mathrm{rad}]$", "col": 10, "xlim": (0.0, np.pi)},
    "dphijj": {"label": r"$\Delta\phi(j_1, j_2)\ [\mathrm{rad}]$", "col": 11, "xlim": (0.0, np.pi)},
    "njets": {"label": r"Jet multiplicity ($n_{\mathrm{jet}}$)", "col": 2, "xlim": (-0.5, 5.5)},
}

CUT_LABELS: Dict[str, str] = {
    "cz2": r"$p_T^Z < 2\ \mathrm{GeV}$",
    "cz5": r"$p_T^Z < 5\ \mathrm{GeV}$",
    "cz10": r"$p_T^Z < 10\ \mathrm{GeV}$",
    "cz20": r"$p_T^Z < 20\ \mathrm{GeV}$",
    "incl": r"$p_T^Z$ inclusive",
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


def _sel_label(sel: str) -> str:
    return r"$N_{\mathrm{jet}} = 2$" if sel == "eq2" else r"$N_{\mathrm{jet}} \geq 2$"


def _add_cms_header(ax_left: Any, ax_right: Optional[Any] = None, energy: str = r"$(13\ \mathrm{TeV})$") -> None:
    """Place standard CMS Work in Progress + center-of-mass energy header without a plot title."""
    if ax_right is None:
        ax_right = ax_left
    ax_left.text(0.0, 1.02, r"$\mathbf{CMS}\ \mathit{Work\ in\ Progress}$",
                 transform=ax_left.transAxes, ha="left", va="bottom", fontsize=11.0)
    ax_right.text(1.0, 1.02, energy,
                  transform=ax_right.transAxes, ha="right", va="bottom", fontsize=10.5)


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
    """Unit-area normalized density (1/N) dN/dx with delete-1-job jackknife uncertainty."""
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
    """Jet multiplicity normalized by N_Z (nz_<cut>[0]) with jackknife uncertainty."""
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


def _draw_ratio(
    ax_r: Any,
    edges: np.ndarray,
    y_num: np.ndarray,
    e_num: np.ndarray,
    y_den: np.ndarray,
    e_den: np.ndarray,
    style: Dict[str, Any],
    draw_band: bool = False,
) -> None:
    centers = 0.5 * (edges[:-1] + edges[1:])
    if draw_band:
        with np.errstate(divide="ignore", invalid="ignore"):
            rel_den = np.where(y_den > 0.0, e_den / y_den, 0.0)
        ax_r.fill_between(
            edges,
            np.append(1.0 - rel_den, 1.0 - rel_den[-1]),
            np.append(1.0 + rel_den, 1.0 + rel_den[-1]),
            step="post", color="0.82", alpha=0.75, label="Stat. unc. (ref.)",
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
# Family 1: PRD Observables + dphijj (cat=0,1,2 + MPI ON + MPI OFF)
# ==============================================================================
def plot_obs_cats_on_off(
    npz_path: str,
    outdir: str,
    cuts: Sequence[str] = ("cz2", "cz10", "incl"),
    sel: str = "eq2",
) -> List[str]:
    """Compare MPI ON, MPI OFF, cat=0 (SPS), cat=1 (sDPS), and cat=2 (cDPS) across 3 pT(Z) cuts."""
    saved: List[str] = []
    with np.load(npz_path) as d:
        avail = [l for l in ("on", "off", "sps", "sdps", "dpstruth") if any(k.startswith(l + "__") for k in d.files)]
        if "on" not in avail:
            raise KeyError("Input .npz must contain label 'on'")
        labs = {l: Jobs(d, l) for l in avail}
        edges_map = {o: np.asarray(d[f"edge_{o}"], float) if f"edge_{o}" in d.files else EDGES[o] for o in ("dptrel", "ds", "dphijj")}

    sel_txt = _sel_label(sel)

    # 1) Continuous observables: dptrel, ds, dphijj
    for obs in ("dptrel", "ds", "dphijj"):
        edges = edges_map[obs]
        centers = 0.5 * (edges[:-1] + edges[1:])
        meta = OBS_META[obs]

        for cut in cuts:
            fig, (ax, ax_r) = plt.subplots(
                2, 1, figsize=(6.5, 5.7), sharex=True,
                gridspec_kw={"height_ratios": [2.6, 1.0], "hspace": 0.06},
            )
            y_on, e_on = _norm_shape_and_jk_err(labs["on"], obs, sel, cut, edges)
            _draw_ratio(ax_r, edges, y_on, e_on, y_on, e_on, ONOFF_STYLES["on"], draw_band=True)

            ymax = 0.0
            for l in avail:
                st = ONOFF_STYLES[l]
                y, e = _norm_shape_and_jk_err(labs[l], obs, sel, cut, edges)
                ymax = max(ymax, float(np.max(y + e)))
                ax.step(edges, np.append(y, y[-1]), where="post", color=st["color"], ls=st["ls"], lw=st["lw"], label=st["label"])
                ax.errorbar(centers, y, yerr=e, fmt=st["marker"], ms=3.8, color=st["color"], elinewidth=1.0, capsize=0)
                if l != "on":
                    _draw_ratio(ax_r, edges, y, e, y_on, e_on, st)

            _add_cms_header(ax)
            ax.set_ylabel(r"$(1/N)\,\mathrm{d}N/\mathrm{d}x$", fontsize=11)
            ax.set_ylim(0.0, ymax * 1.30 if ymax > 0 else 1.0)
            ax.legend(frameon=False, fontsize=8.6, ncol=2, loc="upper left")
            ax.text(
                0.03, 0.77, f"{CUT_LABELS.get(cut, cut)}\n{sel_txt}",
                transform=ax.transAxes, va="top", fontsize=9.2,
                bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "0.80", "alpha": 0.90},
            )
            _style_axes(ax)

            ax_r.set_xlabel(meta["label"], fontsize=11)
            ax_r.set_ylabel("Ratio / ON", fontsize=10)
            ax_r.set_xlim(meta["xlim"])
            ax_r.set_ylim(0.0, 2.2)
            _style_axes(ax_r)
            saved.extend(_save_fig(fig, outdir, f"obs_{obs}_{sel}_{cut}"))

        # 1x3 overview panel across cuts
        fig, axes = plt.subplots(
            2, len(cuts), figsize=(5.2 * len(cuts), 5.7), sharex="col", sharey="row",
            gridspec_kw={"height_ratios": [2.6, 1.0], "hspace": 0.06, "wspace": 0.08},
        )
        if len(cuts) == 1:
            axes = axes[:, None]
        ymax_p = 0.0
        for j, cut in enumerate(cuts):
            ax, ax_r = axes[0, j], axes[1, j]
            y_on, e_on = _norm_shape_and_jk_err(labs["on"], obs, sel, cut, edges)
            _draw_ratio(ax_r, edges, y_on, e_on, y_on, e_on, ONOFF_STYLES["on"], draw_band=True)
            for l in avail:
                st = ONOFF_STYLES[l]
                y, e = _norm_shape_and_jk_err(labs[l], obs, sel, cut, edges)
                ymax_p = max(ymax_p, float(np.max(y + e)))
                ax.step(edges, np.append(y, y[-1]), where="post", color=st["color"], ls=st["ls"], lw=st["lw"], label=st["label"] if j == 0 else None)
                ax.errorbar(centers, y, yerr=e, fmt=st["marker"], ms=3.5, color=st["color"], elinewidth=0.9, capsize=0)
                if l != "on":
                    _draw_ratio(ax_r, edges, y, e, y_on, e_on, st)
            ax.text(
                0.04, 0.94 if j > 0 else 0.72, f"{CUT_LABELS.get(cut, cut)}\n{sel_txt}",
                transform=ax.transAxes, va="top", fontsize=9.0,
                bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "0.80", "alpha": 0.90},
            )
            _style_axes(ax)
            ax_r.set_xlabel(meta["label"], fontsize=10.5)
            ax_r.set_xlim(meta["xlim"])
            ax_r.set_ylim(0.0, 2.2)
            _style_axes(ax_r)
        for j in range(len(cuts)):
            axes[0, j].set_ylim(0.0, ymax_p * 1.30 if ymax_p > 0 else 1.0)
        _add_cms_header(axes[0, 0], axes[0, -1])
        axes[0, 0].set_ylabel(r"$(1/N)\,\mathrm{d}N/\mathrm{d}x$", fontsize=11)
        axes[1, 0].set_ylabel("Ratio / ON", fontsize=10)
        axes[0, 0].legend(frameon=False, fontsize=8.4, ncol=2, loc="upper left")
        saved.extend(_save_fig(fig, outdir, f"obs_{obs}_{sel}_panel_3cuts"))

    # 2) Jet multiplicity (njets, PRD)
    edges_nj = np.arange(-0.5, 6.5, 1.0)
    n_vals = np.arange(0, 6)
    for cut in cuts:
        fig, (ax, ax_r) = plt.subplots(
            2, 1, figsize=(6.5, 5.7), sharex=True,
            gridspec_kw={"height_ratios": [2.6, 1.0], "hspace": 0.06},
        )
        y_on, e_on = _njets_and_jk_err(labs["on"], cut, max_n=5)
        _draw_ratio(ax_r, edges_nj, y_on, e_on, y_on, e_on, ONOFF_STYLES["on"], draw_band=True)

        for l in avail:
            st = ONOFF_STYLES[l]
            y, e = _njets_and_jk_err(labs[l], cut, max_n=5)
            if l in ("sps", "sdps", "dpstruth"):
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

        _add_cms_header(ax)
        ax.set_yscale("log")
        ax.set_ylim(1e-5, 3.0)
        ax.set_ylabel(r"$(1/N_Z)\,\mathrm{d}N/\mathrm{d}n_{\mathrm{jet}}$", fontsize=11)
        ax.legend(frameon=False, fontsize=8.6, ncol=2, loc="upper right")
        ax.text(
            0.04, 0.22, f"{CUT_LABELS.get(cut, cut)}\n" + r"$n_{\mathrm{jet}} \geq 0$ (ON/OFF), $\geq 2$ (cat)",
            transform=ax.transAxes, va="top", fontsize=8.8,
            bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "0.80", "alpha": 0.90},
        )
        _style_axes(ax)

        ax_r.set_xlabel(OBS_META["njets"]["label"], fontsize=11)
        ax_r.set_ylabel("Ratio / ON", fontsize=10)
        ax_r.set_xticks(n_vals)
        ax_r.set_xlim(-0.5, 5.5)
        ax_r.set_ylim(0.0, 1.35)
        _style_axes(ax_r)
        saved.extend(_save_fig(fig, outdir, f"obs_njets_{cut}"))

    # 1x3 overview panel for njets
    fig, axes = plt.subplots(
        2, len(cuts), figsize=(5.2 * len(cuts), 5.7), sharex="col", sharey="row",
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
        ax.set_ylim(1e-5, 3.0)
        ax.text(
            0.04, 0.22, CUT_LABELS.get(cut, cut),
            transform=ax.transAxes, va="top", fontsize=9.2,
            bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "0.80", "alpha": 0.90},
        )
        _style_axes(ax)
        ax_r.set_xlabel(OBS_META["njets"]["label"], fontsize=10.5)
        ax_r.set_xticks(n_vals)
        ax_r.set_xlim(-0.5, 5.5)
        ax_r.set_ylim(0.0, 1.35)
        _style_axes(ax_r)
    _add_cms_header(axes[0, 0], axes[0, -1])
    axes[0, 0].set_ylabel(r"$(1/N_Z)\,\mathrm{d}N/\mathrm{d}n_{\mathrm{jet}}$", fontsize=11)
    axes[1, 0].set_ylabel("Ratio / ON", fontsize=10)
    axes[0, 0].legend(frameon=False, fontsize=8.4, ncol=2, loc="upper right")
    saved.extend(_save_fig(fig, outdir, "obs_njets_panel_3cuts"))
    return saved


# ==============================================================================
# Family 2: Threshold f_thr variation {20%, 50%, 70%, 90%} in truth_v2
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
    """Compare cat=0,1,2 shapes across f_thr in {20%, 50%, 70%, 90%}."""
    if branch not in BRANCH_SUFFIX:
        raise ValueError(f"Invalid branch: {branch}")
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
    sel_txt = _sel_label(sel)

    # 1) Weighted category fractions vs f_thr across cuts
    fig, axes = plt.subplots(1, len(cuts), figsize=(5.0 * len(cuts), 4.4), sharey=True, constrained_layout=True)
    if len(cuts) == 1:
        axes = [axes]
    for idx_c, (ax, cut) in enumerate(zip(axes, cuts)):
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
        ax.text(
            0.04, 0.78 if idx_c == 0 else 0.94, f"{CUT_LABELS.get(cut, cut)}\n{sel_txt}",
            transform=ax.transAxes, va="top", fontsize=9.0,
            bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "0.80", "alpha": 0.90},
        )
        ax.set_xlabel(r"Threshold $f_{\mathrm{thr}}$ [%]", fontsize=10.5)
        ax.set_xticks(xs)
        ax.set_ylim(0.0, 1.08)
        _style_axes(ax)
    _add_cms_header(axes[0], axes[-1])
    axes[0].set_ylabel("Weighted fraction", fontsize=11)
    axes[0].legend(frameon=False, fontsize=8.8, loc="upper right")
    saved.extend(_save_fig(fig, outdir, f"fthr_fractions_summary_{sel}"))

    # 2) Observables across thresholds
    for obs in ("dptrel", "ds", "dphijj", "njets"):
        meta = OBS_META[obs]
        if obs == "njets":
            edges = np.arange(1.5, 6.5, 1.0)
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

            # View A: 1x3 by category (overlay 20%, 50%, 70%, 90% + ratio to 50%)
            fig, axes = plt.subplots(
                2, 3, figsize=(15.0, 5.7), sharex="col", sharey="row",
                gridspec_kw={"height_ratios": [2.5, 1.0], "hspace": 0.06, "wspace": 0.08},
            )
            ymax_a = 0.0
            for c in (0, 1, 2):
                ax, ax_r = axes[0, c], axes[1, c]
                y_ref, e_ref = cache[(f_ref, c)]
                _draw_ratio(ax_r, edges, y_ref, e_ref, y_ref, e_ref, {"color": "0.3", "ls": "-", "lw": 1.0, "marker": "o"}, draw_band=True)
                for idx_f, ft in enumerate(fthrs):
                    y, e = cache[(ft, c)]
                    ymax_a = max(ymax_a, float(np.max(y + e)))
                    col_f, ls_f = FTHR_COLORS[idx_f % len(FTHR_COLORS)], FTHR_LS[idx_f % len(FTHR_LS)]
                    lbl = f"{int(round(ft * 100))}%" if c == 0 else None
                    ax.step(edges, np.append(y, y[-1]), where="post", color=col_f, ls=ls_f, lw=1.9, label=lbl)
                    ax.errorbar(centers, y, yerr=e, fmt=".", ms=4, color=col_f, elinewidth=0.9, capsize=0)
                    if ft != f_ref:
                        _draw_ratio(ax_r, edges, y, e, y_ref, e_ref, {"color": col_f, "ls": ls_f, "lw": 1.7, "marker": "."})
                ax.text(
                    0.04, 0.94 if c > 0 else 0.72, f"{CAT_STYLES[c]['label']}\n{CUT_LABELS.get(cut, cut)}",
                    transform=ax.transAxes, va="top", fontsize=9.0,
                    bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "0.80", "alpha": 0.90},
                )
                if obs == "njets":
                    ax.set_yscale("log")
                    ax.set_ylim(1e-3, 1.8)
                    ax_r.set_xticks([2, 3, 4, 5])
                _style_axes(ax)
                ax_r.set_xlabel(meta["label"], fontsize=10.5)
                ax_r.set_xlim(edges[0], edges[-1])
                ax_r.set_ylim(0.5, 1.5)
                _style_axes(ax_r)
            if obs != "njets":
                for c in (0, 1, 2):
                    axes[0, c].set_ylim(0.0, ymax_a * 1.30 if ymax_a > 0 else 1.0)
            _add_cms_header(axes[0, 0], axes[0, 2])
            axes[0, 0].set_ylabel("Fraction" if obs == "njets" else r"$(1/N)\,\mathrm{d}N/\mathrm{d}x$", fontsize=11)
            axes[1, 0].set_ylabel(f"Ratio to {int(round(f_ref * 100))}%", fontsize=10)
            axes[0, 0].legend(frameon=False, title=r"Threshold $f_{\mathrm{thr}}$", fontsize=8.8, ncol=2, loc="upper left")
            saved.extend(_save_fig(fig, outdir, f"fthr_by_cat_{obs}_{sel}_{cut}"))

            # View B: 2x2 by threshold (compare cat=0 vs cat=1 vs cat=2)
            fig, axes2 = plt.subplots(2, 2, figsize=(11.2, 8.2), sharex=True, sharey=True, constrained_layout=True)
            ymax_b = 0.0
            for idx_f, (ax, ft) in enumerate(zip(axes2.ravel(), fthrs)):
                for c in (0, 1, 2):
                    st = CAT_STYLES[c]
                    y, e = cache[(ft, c)]
                    ymax_b = max(ymax_b, float(np.max(y + e)))
                    ax.step(edges, np.append(y, y[-1]), where="post", color=st["color"], ls=st["ls"], lw=2.0, label=st["label"])
                    ax.errorbar(centers, y, yerr=e, fmt=st["marker"], ms=3.8, color=st["color"], elinewidth=0.9, capsize=0)
                ax.text(
                    0.04, 0.94 if idx_f > 0 else 0.72,
                    rf"$f_{{\mathrm{{thr}}}} = {int(round(ft * 100))}\%$" + f"\n{CUT_LABELS.get(cut, cut)}, {sel_txt}",
                    transform=ax.transAxes, va="top", fontsize=9.2,
                    bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "0.80", "alpha": 0.90},
                )
                if obs == "njets":
                    ax.set_yscale("log")
                    ax.set_ylim(1e-3, 1.8)
                    ax.set_xticks([2, 3, 4, 5])
                ax.set_xlim(edges[0], edges[-1])
                _style_axes(ax)
                if idx_f == 0:
                    ax.legend(frameon=False, fontsize=8.8, loc="upper left")
            if obs != "njets":
                for ax in axes2.ravel():
                    ax.set_ylim(0.0, ymax_b * 1.30 if ymax_b > 0 else 1.0)
            _add_cms_header(axes2[0, 0], axes2[0, 1])
            for ax in axes2[1, :]:
                ax.set_xlabel(meta["label"], fontsize=10.5)
            for ax in axes2[:, 0]:
                ax.set_ylabel("Fraction" if obs == "njets" else r"$(1/N)\,\mathrm{d}N/\mathrm{d}x$", fontsize=10.5)
            saved.extend(_save_fig(fig, outdir, f"fthr_by_thr_{obs}_{sel}_{cut}"))

    return saved


# ==============================================================================
# Family 3: Injection tests & model comparison
# ==============================================================================
def _truth_seff_from_npz(npz_path: Optional[str], cuts: Sequence[str], sel: str = "eq2") -> Dict[str, float]:
    if not npz_path or not os.path.exists(npz_path):
        return {}
    out: Dict[str, float] = {}
    with np.load(npz_path) as d:
        if not all(any(k.startswith(l + "__") for k in d.files) for l in ("on", "mix", "sps", "sdps", "dpstruth")):
            return {}
        on, mx = Jobs(d, "on"), Jobs(d, "mix")
        sps, dpt = Jobs(d, "sps"), Jobs(d, "dpstruth")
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
    """Generate model comparison, Block 2 toys, Block 3 physical injections, and 2D rest scan plots."""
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

    sel_txt = _sel_label(sel)

    if inj is not None:
        # 1) Block 1 model comparison plateau
        fits = inj.get("block1_models_comparison", {}).get("fits", {})
        if fits:
            truth_seff = _truth_seff_from_npz(npz_path, cuts, sel=sel)
            xs = np.arange(len(cuts))
            fig, ax = plt.subplots(figsize=(8.0, 4.9), constrained_layout=True)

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
                ax.errorbar(xs - 0.12, y_rb, yerr=[el_rb, eh_rb], fmt="o-", color="#111111", lw=2.0, ms=6.5, label=r"$\mathrm{rate\_B}$ (rate + shape, nominal)")
            if np.any(np.isfinite(y_mb)):
                ax.plot(xs - 0.04, y_mb, "s--", color="#1f77b4", lw=1.7, ms=5.5, label="Model B (p35, shape-only)")
            if np.any(np.isfinite(y_ma)):
                ax.plot(xs + 0.04, y_ma, "^-.", color="#d95f02", lw=1.7, ms=5.5, label="Model A (sps01, shape-only)")
            if np.any(np.isfinite(y_m0)):
                ax.plot(xs + 0.12, y_m0, "v:", color="#d62728", lw=1.7, ms=5.5, label="Model 0 (MPI OFF, shape-only)")
            if truth_seff:
                yt = [truth_seff.get(c, np.nan) for c in cuts]
                ax.plot(xs, yt, "D-", color="#2ca02c", lw=2.0, ms=6.5, label=r"MC Truth $\mathrm{truth\_v2}$ ($\sigma_{\mathrm{eff}}^{\mathrm{cDPS}}$)")

            _add_cms_header(ax)
            ax.set_xticks(xs)
            ax.set_xticklabels([CUT_LABELS.get(c, c) for c in cuts])
            ax.set_ylabel(r"$\sigma_{\mathrm{eff}}^{\mathrm{cDPS}}\ [\mathrm{mb}]$", fontsize=11)
            ax.legend(frameon=False, fontsize=8.8, ncol=2, loc="lower left")
            ax.text(0.03, 0.94, f"Model comparison ({sel_txt})", transform=ax.transAxes, va="top", fontsize=9.5,
                    bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "0.80", "alpha": 0.90})
            _style_axes(ax)
            saved.extend(_save_fig(fig, outdir, "inj_01_model_comparison_plateau"))

        # 2) Block 3 Layer 1: sigma_eff^true scan [10..30 mb]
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
                ax.axvspan(12.0, 25.0, color="#e6f5ea", alpha=0.75, label="Physical window (12–25 mb)" if idx_c == 0 else None)
                ax.axhspan(-2.0, 2.0, color="0.90", alpha=0.7, label="±2% band" if idx_c == 0 else None)
                ax.axhline(0.0, color="0.35", ls="--", lw=0.9)
                for mkey, lbl, col, mk in (
                    ("rateB", "rate_B (rate + shape)", "#111111", "o"),
                    ("modelB_prof35", "Model B (p35)", "#1f77b4", "s"),
                    ("modelA", "Model A (sps01)", "#d95f02", "^"),
                ):
                    ym = np.array([r[mkey]["g_bias_median_pct"] for r in rows_sc], float)
                    iqr = np.array([r[mkey]["g_bias_iqr_pct"] for r in rows_sc], float)
                    ax.errorbar(xt, ym, yerr=0.5 * iqr, fmt=f"{mk}-", color=col, lw=1.8, ms=5, capsize=2.5, label=lbl if idx_c == 0 else None)
                ax.text(0.04, 0.94, f"{CUT_LABELS.get(c, c)}, {sel_txt}", transform=ax.transAxes, va="top", fontsize=9.2,
                        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "0.80", "alpha": 0.90})
                ax.set_ylim(-25.0, 25.0)
                _style_axes(ax)
            _add_cms_header(axes[0, 0], axes[0, 1])
            for ax in axes[1, :]:
                ax.set_xlabel(r"$\sigma_{\mathrm{eff}}^{\mathrm{true}}\ [\mathrm{mb}]$", fontsize=11)
            for ax in axes[:, 0]:
                ax.set_ylabel(r"Median bias in $g = 1/\sigma_{\mathrm{eff}}$ [%]", fontsize=10.5)
            axes[0, 0].legend(frameon=False, fontsize=8.4, loc="upper right")
            saved.extend(_save_fig(fig, outdir, "inj_02_block3_seff_scan"))

            # 3a) Proxy R1 and 3b) Proxy R3
            for p_name, x_key, x_scale, xlabel, stem in (
                ("Proxy R1 (unmodeled rest)", "f_rest", 100.0, r"$f_{\mathrm{rest}}^{\mathrm{true}}$ [%]", "inj_03a_proxy_r1_rest"),
                ("Proxy R3 (OFF/SPS mixture)", "beta", 1.0, r"$\beta_{\mathrm{OFF/SPS}}$", "inj_03b_proxy_r3_beta"),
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
                        ("rateB", "rate_B (rate + shape)", "#111111", "o"),
                        ("modelB_prof35", "Model B (p35)", "#1f77b4", "s"),
                    ):
                        ym = np.array([r[mkey]["g_bias_median_pct"] for r in pts], float)
                        iqr = np.array([r[mkey]["g_bias_iqr_pct"] for r in pts], float)
                        ax.errorbar(xp, ym, yerr=0.5 * iqr, fmt=f"{mk}-", color=col, lw=1.8, ms=5, capsize=2.5, label=lbl if idx_c == 0 else None)
                    ax.text(0.04, 0.94, f"{p_name}\n{CUT_LABELS.get(c, c)}, {sel_txt}", transform=ax.transAxes, va="top", fontsize=8.8,
                            bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "0.80", "alpha": 0.90})
                    _style_axes(ax)
                if has_any:
                    _add_cms_header(axes[0, 0], axes[0, 1])
                    for ax in axes[1, :]:
                        ax.set_xlabel(xlabel, fontsize=11)
                    for ax in axes[:, 0]:
                        ax.set_ylabel(r"Median bias in $g$ [%]", fontsize=10.5)
                    axes[0, 0].legend(frameon=False, fontsize=8.8, loc="lower left")
                    saved.extend(_save_fig(fig, outdir, stem))
                else:
                    plt.close(fig)

        # 4) Layer 2 Plausible Systematics Summary
        if l2:
            fig, ax = plt.subplots(figsize=(9.2, 4.9), constrained_layout=True)
            xs = np.arange(len(cuts))
            w_bar = 0.18
            sources = [
                ("Scan 12–25 mb (max |bias|)", lambda c: max([abs(r["rateB"]["g_bias_median_pct"]) for r in l2.get(c, {}).get("sigma_eff_scan_12_25mb", [])] or [0.0])),
                ("Proxy R1 (f_rest = 2%)", lambda c: abs(([r["rateB"]["g_bias_median_pct"] for r in l2.get(c, {}).get("proxy_R1_plausible_0_2pct", []) if abs(r["f_rest"] - 0.02) < 1e-6] or [0.0])[0])),
                ("Proxy R2 (cDPS truth vs MIX)", lambda c: abs(l2.get(c, {}).get("proxy_R2_dpstruth_vs_mix", {}).get("rateB", {}).get("g_bias_median_pct", 0.0))),
                ("Proxy R3 (beta = 0.25)", lambda c: abs(([r["rateB"]["g_bias_median_pct"] for r in l2.get(c, {}).get("proxy_R3_plausible_beta_025", []) if abs(r["beta"] - 0.25) < 1e-6] or [0.0])[0])),
            ]
            cols = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a"]
            for i_s, (slbl, sfn) in enumerate(sources):
                vals = [sfn(c) for c in cuts]
                ax.bar(xs + (i_s - 1.5) * w_bar, vals, width=w_bar, color=cols[i_s], alpha=0.88, label=slbl)
            ax.axhline(2.0, color="0.3", ls="--", lw=0.9, label="2% reference")
            _add_cms_header(ax)
            ax.set_xticks(xs)
            ax.set_xticklabels([CUT_LABELS.get(c, c) for c in cuts])
            ax.set_ylabel(r"$|\mathrm{Median\ bias\ in}\ g|\ [\%]$ (rate_B)", fontsize=11)
            ax.legend(frameon=False, fontsize=8.8, ncol=2, loc="upper right")
            ax.text(0.03, 0.94, f"Physical closure summary (Layer 2, {sel_txt})", transform=ax.transAxes, va="top", fontsize=9.2,
                    bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "0.80", "alpha": 0.90})
            _style_axes(ax, grid_axis="y")
            saved.extend(_save_fig(fig, outdir, "inj_04_block3_plausible_summary"))

        # 7) Gaussian toys (Block 2)
        toys = inj.get("block2_stat_closure", {}).get("gaussian_toys", {})
        if toys:
            fts = ["0.1", "0.3", "0.5"]
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4), constrained_layout=True)
            xs = np.arange(len(cuts))
            for ft in fts:
                covs = [toys.get(f"{c}_{sel}", {}).get(ft, {}).get("cov68_f", np.nan) for c in cuts]
                pstd = [toys.get(f"{c}_{sel}", {}).get(ft, {}).get("pull_f_std", np.nan) for c in cuts]
                ax1.plot(xs, covs, "o-", lw=1.8, label=f"f_true = {ft}")
                ax2.plot(xs, pstd, "s-", lw=1.8, label=f"f_true = {ft}")
            ax1.axhline(0.683, color="0.25", ls="--", lw=1.0, label="Nominal (0.683)")
            ax2.axhline(1.0, color="0.25", ls="--", lw=1.0, label="Nominal (1.0)")
            for ax in (ax1, ax2):
                ax.set_xticks(xs)
                ax.set_xticklabels([CUT_LABELS.get(c, c) for c in cuts], fontsize=8.8)
                _style_axes(ax)
                ax.legend(frameon=False, fontsize=8.6)
            _add_cms_header(ax1, ax2)
            ax1.set_ylabel("68% coverage")
            ax1.text(0.04, 0.94, f"Gaussian toys coverage ({sel_txt})", transform=ax1.transAxes, va="top", fontsize=9.0,
                     bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "0.80", "alpha": 0.90})
            ax2.set_ylabel("Pull std. dev.")
            ax2.text(0.04, 0.94, f"Pull width in f_DPS ({sel_txt})", transform=ax2.transAxes, va="top", fontsize=9.0,
                     bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "0.80", "alpha": 0.90})
            saved.extend(_save_fig(fig, outdir, "inj_07_stat_closure_toys"))

    if r2d is not None and r2d.get("available"):
        by_cut = r2d.get("by_cut", {})
        proxies = sorted({pname for c in cuts for pname in by_cut.get(c, {}).keys()})

        # 5) 50 random draws ON = SPS + DPS + rest + linear regression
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
                    ("modelB_g_bias_pct", "Model B", "#1f77b4", "s"),
                    ("modelA_g_bias_pct", "Model A", "#d95f02", "^"),
                ):
                    yr = np.array([r[key] for r in draws], float)
                    sl_info = sl_map.get(key, {})
                    sl = sl_info.get("slope_per_1pct_rest", np.nan)
                    ic = sl_info.get("intercept_pct", np.nan)
                    tag = f"{lbl} ({sl:+.2f}% / 1%)" if np.isfinite(sl) else lbl
                    ax.scatter(xr, yr, s=20, alpha=0.55, color=col, marker=mk)
                    if np.isfinite(sl) and np.isfinite(ic):
                        ax.plot(xg, sl * xg + ic, color=col, lw=1.9, label=tag)
                ax.text(0.04, 0.94, f"{CUT_LABELS.get(c, c)} ({pname})", transform=ax.transAxes, va="top", fontsize=8.8,
                        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "0.80", "alpha": 0.90})
                ax.legend(frameon=False, fontsize=8.2, loc="lower left")
                _style_axes(ax)
            _add_cms_header(axes[0, 0], axes[0, 1])
            for ax in axes[1, :]:
                ax.set_xlabel(r"$f_{\mathrm{rest}}^{\mathrm{true}}\ [\%]$", fontsize=11)
            for ax in axes[:, 0]:
                ax.set_ylabel(r"Bias in $g = 1/\sigma_{\mathrm{eff}}\ [\%]$", fontsize=10.5)
            saved.extend(_save_fig(fig, outdir, f"inj_05_rest_2d_random_draws_{pname}"))

        # 6) Linear sensitivity slopes summary
        if proxies:
            fig, axes = plt.subplots(1, len(proxies), figsize=(6.2 * len(proxies), 4.6), sharey=True, constrained_layout=True)
            if len(proxies) == 1:
                axes = [axes]
            xs = np.arange(len(cuts))
            w_bar = 0.24
            for ax, pname in zip(axes, proxies):
                ax.axhline(0.0, color="0.3", ls="-", lw=0.8)
                for idx_m, (key, lbl, col) in enumerate((
                    ("rateB_g_bias_pct", "rate_B (rate + shape)", "#111111"),
                    ("modelB_g_bias_pct", "Model B (shape-only)", "#1f77b4"),
                    ("modelA_g_bias_pct", "Model A (sps01)", "#d95f02"),
                )):
                    vals = [
                        by_cut.get(c, {}).get(pname, {}).get("linear_sensitivity", {}).get(key, {}).get("slope_per_1pct_rest", 0.0)
                        for c in cuts
                    ]
                    ax.bar(xs + (idx_m - 1) * w_bar, vals, width=w_bar, color=col, alpha=0.88, label=lbl)
                ax.set_xticks(xs)
                ax.set_xticklabels([CUT_LABELS.get(c, c) for c in cuts], fontsize=8.8)
                ax.text(0.04, 0.94, pname, transform=ax.transAxes, va="top", fontsize=9.2,
                        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "0.80", "alpha": 0.90})
                ax.legend(frameon=False, fontsize=8.5, loc="lower left")
                _style_axes(ax, grid_axis="y")
            _add_cms_header(axes[0], axes[-1])
            axes[0].set_ylabel(r"Linear sensitivity $\Delta g / g$ [% per 1% rest]", fontsize=10.5)
            saved.extend(_save_fig(fig, outdir, "inj_06_rest_2d_slopes_summary"))

    return saved


# ==============================================================================
# Family 4: Stacked rate_B fit (Event Mixing vs MC Truth cDPS comparison)
# ==============================================================================
def _build_cdps_truth_as_mix(dpt_jb: Jobs, mx_jb: Jobs, obs: str, sel: str, cut: str) -> StackJobs:
    """Wrap MC Truth cDPS (cat=2) into a StackJobs normalized to Event Mixing's total cross section T_tot."""
    T_tot_mix = float(mx_jb.tot[f"h_{obs}_{sel}_{cut}"][0, 1:-1].sum() / mx_jb.tot[f"nz0_{cut}"][0])
    dpt_tot = float(dpt_jb.tot[f"h_{obs}_{sel}_{cut}"][0, 1:-1].sum())
    scale = (T_tot_mix / dpt_tot) if dpt_tot > 0.0 else 0.0
    stk: Dict[str, np.ndarray] = {}
    for k, arr in dpt_jb.stk.items():
        if k.startswith("h_"):
            out = arr.copy()
            out[:, 0] *= scale
            out[:, 1] *= scale * scale
            stk[k] = out
    stk[f"nz0_{cut}"] = np.full((dpt_jb.J, 3), 1.0 / dpt_jb.J, dtype=float)
    return StackJobs(stk)


def _run_rate_b_for_signal(
    on_jb: Jobs,
    sp0_jb: Jobs,
    sp1_jb: Jobs,
    sig_jb: Any,
    obs: str,
    sel: str,
    cut: str,
    alpha_mc: float,
    edges: np.ndarray,
) -> Dict[str, Any]:
    widths = np.diff(edges)
    rb = fit_rate_b_direct(on_jb, sp0_jb, sp1_jb, sig_jb, obs, sel, cut, alpha_mc, rebin2=False)
    seff, el_s, eh_s = sig_from_g(rb["g"], rb["el"], rb["eh"])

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
    nz0_sig = float(sig_jb.tot[f"nz0_{cut}"][0])
    T_v = np.maximum(sig_jb.tot[f"h_{obs}_{sel}_{cut}"][0, 1:-1], 0.0) / nz0_sig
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

    return {
        "r_on": r_on_bin, "e_on": e_on_bin, "r_sps": r_sps, "r_sdps": r_sdps,
        "r_cdps": r_cdps, "r_fit": r_fit,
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


def plot_rate_b_stacked_fit(
    npz_path: str,
    outdir: str,
    cuts: Sequence[str] = ("cz2", "cz5", "cz10", "cz20"),
    sel: str = "eq2",
    obs: str = "dptrel",
) -> List[str]:
    """Generate stacked rate_B fit plots for both Event Mixing and MC Truth cDPS, plus direct comparison."""
    saved: List[str] = []
    os.makedirs(outdir, exist_ok=True)
    with np.load(npz_path) as d:
        req = ("on", "mix", "sps", "sdps", "dpstruth")
        if not all(any(k.startswith(l + "__") for k in d.files) for l in req):
            return saved
        on_jb, mx_jb = Jobs(d, "on"), Jobs(d, "mix")
        sp0_jb, sp1_jb, dpt_jb = Jobs(d, "sps"), Jobs(d, "sdps"), Jobs(d, "dpstruth")
        edges = np.asarray(d[f"edge_{obs}"], float) if f"edge_{obs}" in d.files else EDGES[obs]

    centers = 0.5 * (edges[:-1] + edges[1:])
    meta = OBS_META[obs]
    sel_txt = _sel_label(sel)
    summary: Dict[str, Dict[str, Any]] = {"event_mixing": {}, "cdps_truth_shape": {}}
    truth_direct_seff = _truth_seff_from_npz(npz_path, cuts, sel=sel)

    for mode_key, sig_label, file_tag in (
        ("event_mixing", "DPS (Event Mixing)", "mix"),
        ("cdps_truth_shape", "DPS (MC Truth cDPS)", "cdps_truth"),
    ):
        panel_cache: Dict[str, Dict[str, Any]] = {}
        for cut in cuts:
            nd_t = float(nsel(dpt_jb.tot, cut, sel))
            ns1_t = float(nsel(sp1_jb.tot, cut, sel))
            alpha_mc = float(ns1_t / (nd_t + ns1_t)) if (nd_t + ns1_t) > 0 else 0.15
            sig_jb = mx_jb if mode_key == "event_mixing" else _build_cdps_truth_as_mix(dpt_jb, mx_jb, obs, sel, cut)
            pc = _run_rate_b_for_signal(on_jb, sp0_jb, sp1_jb, sig_jb, obs, sel, cut, alpha_mc, edges)
            panel_cache[cut] = pc
            summary[mode_key][cut] = {
                k: pc[k] for k in ("sigma_eff_mb", "err_low_mb", "err_high_mb", "f_cdps_fit", "f_sdps_fit", "alpha_mc", "chi2", "ndof", "p")
            }

            # Individual 2-panel stacked fit plot
            fig, (ax, ax_r) = plt.subplots(
                2, 1, figsize=(6.6, 5.8), sharex=True,
                gridspec_kw={"height_ratios": [2.7, 1.0], "hspace": 0.06},
            )
            y1 = np.append(pc["r_sps"], pc["r_sps"][-1])
            y2 = np.append(pc["r_sps"] + pc["r_sdps"], (pc["r_sps"] + pc["r_sdps"])[-1])
            y3 = np.append(pc["r_fit"], pc["r_fit"][-1])
            ax.fill_between(edges, 0.0, y1, step="post", color="#8da0cb", alpha=0.75, label="SPS (cat = 0)")
            ax.fill_between(edges, y1, y2, step="post", color="#fc8d62", alpha=0.80, label="sDPS (cat = 1)")
            ax.fill_between(edges, y2, y3, step="post", color="#66c2a5", alpha=0.80, label=sig_label)
            ax.step(edges, y3, where="post", color="#1b4f72", lw=2.0, label="Total fit (rate_B)")
            ax.errorbar(centers, pc["r_on"], yerr=pc["e_on"], fmt="o", color="#111111", ms=4.8, elinewidth=1.1, capsize=0, label="MPI ON (MiNNLO CP5)")

            el_txt = f"-{pc['err_low_mb']:.2f}" if pc["err_low_mb"] is not None else "-?"
            eh_txt = f"+{pc['err_high_mb']:.2f}" if pc["err_high_mb"] is not None else "+?"
            info_txt = (
                f"{CUT_LABELS.get(cut, cut)}, {sel_txt}\n"
                + rf"$\sigma_{{\mathrm{{eff}}}}^{{\mathrm{{cDPS}}}} = {pc['sigma_eff_mb']:.2f}^{{{eh_txt}}}_{{{el_txt}}}\ \mathrm{{mb}}$ (stat)" + "\n"
                + rf"$f_{{\mathrm{{cDPS}}}} = {100*pc['f_cdps_fit']:.1f}\%$, $f_{{\mathrm{{sDPS}}}} = {100*pc['f_sdps_fit']:.1f}\%$" + "\n"
                + rf"$\chi^2/\mathrm{{ndof}} = {pc['chi2']:.1f}/{pc['ndof']}$, $p = {pc['p']:.2f}$"
            )
            _add_cms_header(ax)
            ax.text(0.04, 0.94, info_txt, transform=ax.transAxes, va="top", fontsize=8.8,
                    bbox={"boxstyle": "round,pad=0.35", "fc": "white", "ec": "0.75", "alpha": 0.92})
            ax.set_ylabel(r"$(1/N_Z)\,\mathrm{d}N/\mathrm{d}x$", fontsize=11)
            ax.set_ylim(0.0, max(float(np.max(pc["r_on"] + pc["e_on"])), float(np.max(pc["r_fit"]))) * 1.36)
            ax.legend(frameon=False, fontsize=8.4, loc="upper right")
            _style_axes(ax)

            with np.errstate(divide="ignore", invalid="ignore"):
                rat = np.where(pc["r_fit"] > 0, pc["r_on"] / pc["r_fit"], np.nan)
                erat = np.where(pc["r_fit"] > 0, pc["e_on"] / pc["r_fit"], np.nan)
            ax_r.axhline(1.0, color="0.3", ls="--", lw=0.9)
            ok = np.isfinite(rat)
            ax_r.errorbar(centers[ok], rat[ok], yerr=erat[ok], fmt="o", color="#111111", ms=4.2, elinewidth=1.0, capsize=0)
            ax_r.set_xlabel(meta["label"], fontsize=11)
            ax_r.set_ylabel("MPI ON / Fit", fontsize=10)
            ax_r.set_xlim(meta["xlim"])
            ax_r.set_ylim(0.75, 1.25)
            _style_axes(ax_r)
            saved.extend(_save_fig(fig, outdir, f"rateB_fit_{file_tag}_{obs}_{sel}_{cut}"))

        # 2x2 panel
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
                ax.fill_between(edges, 0.0, y1, step="post", color="#8da0cb", alpha=0.75, label="SPS (cat = 0)" if idx_c == 0 else None)
                ax.fill_between(edges, y1, y2, step="post", color="#fc8d62", alpha=0.80, label="sDPS (cat = 1)" if idx_c == 0 else None)
                ax.fill_between(edges, y2, y3, step="post", color="#66c2a5", alpha=0.80, label=sig_label if idx_c == 0 else None)
                ax.step(edges, y3, where="post", color="#1b4f72", lw=1.9, label="Total fit (rate_B)" if idx_c == 0 else None)
                ax.errorbar(centers, pc["r_on"], yerr=pc["e_on"], fmt="o", color="#111111", ms=4.2, elinewidth=1.0, capsize=0, label="MPI ON" if idx_c == 0 else None)
                el_t = f"-{pc['err_low_mb']:.2f}" if pc["err_low_mb"] is not None else "-?"
                eh_t = f"+{pc['err_high_mb']:.2f}" if pc["err_high_mb"] is not None else "+?"
                box_txt = (
                    f"{CUT_LABELS.get(cut, cut)}, {sel_txt}\n"
                    + rf"$\sigma_{{\mathrm{{eff}}}}={pc['sigma_eff_mb']:.2f}^{{{eh_t}}}_{{{el_t}}}\,\mathrm{{mb}}$, $\chi^2/\nu={pc['chi2']:.1f}/{pc['ndof']}$, $p={pc['p']:.2f}$"
                )
                ax.text(0.04, 0.94, box_txt, transform=ax.transAxes, va="top", fontsize=8.4,
                        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "0.8", "alpha": 0.90})
                ax.set_ylim(0.0, max(float(np.max(pc["r_on"] + pc["e_on"])), float(np.max(pc["r_fit"]))) * 1.32)
                ax.set_xlim(meta["xlim"])
                _style_axes(ax)
                if idx_c == 0:
                    ax.legend(frameon=False, fontsize=8.0, loc="upper right")
            _add_cms_header(axes_flat[0], axes_flat[1])
            for ax in axes_flat[-ncols:]:
                ax.set_xlabel(meta["label"], fontsize=10.5)
            for ax in axes_flat[::ncols]:
                ax.set_ylabel(r"$(1/N_Z)\,\mathrm{d}N/\mathrm{d}x$", fontsize=10.5)
            saved.extend(_save_fig(fig, outdir, f"rateB_fit_{file_tag}_{obs}_{sel}_panel_{len(cuts)}cuts"))

    # Direct comparison plot: sigma_eff (Event Mixing vs MC Truth cDPS shape vs MC Truth direct)
    xs = np.arange(len(cuts))
    fig, ax = plt.subplots(figsize=(7.6, 4.7), constrained_layout=True)
    for mkey, dx, lbl, col, mk in (
        ("event_mixing", -0.08, "rate_B (Event Mixing signal)", "#111111", "o"),
        ("cdps_truth_shape", +0.08, "rate_B (MC Truth cDPS shape)", "#1f77b4", "s"),
    ):
        ys = np.array([summary[mkey][c]["sigma_eff_mb"] for c in cuts], float)
        els = np.array([summary[mkey][c]["err_low_mb"] or 0.0 for c in cuts], float)
        ehs = np.array([summary[mkey][c]["err_high_mb"] or 0.0 for c in cuts], float)
        ax.errorbar(xs + dx, ys, yerr=[els, ehs], fmt=f"{mk}-", color=col, lw=1.9, ms=6.2, capsize=3, label=lbl)
    if truth_direct_seff:
        yt = [truth_direct_seff.get(c, np.nan) for c in cuts]
        ax.plot(xs, yt, "D--", color="#2ca02c", lw=1.9, ms=6.2, label="MC Truth direct (cat = 2)")
    _add_cms_header(ax)
    ax.set_xticks(xs)
    ax.set_xticklabels([CUT_LABELS.get(c, c) for c in cuts])
    ax.set_ylabel(r"$\sigma_{\mathrm{eff}}^{\mathrm{cDPS}}\ [\mathrm{mb}]$", fontsize=11)
    ax.text(0.03, 0.94, f"Event Mixing vs MC Truth cDPS ({sel_txt})", transform=ax.transAxes, va="top", fontsize=9.2,
            bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "0.80", "alpha": 0.90})
    ax.legend(frameon=False, fontsize=8.8, loc="lower left")
    _style_axes(ax)
    saved.extend(_save_fig(fig, outdir, f"rateB_compare_mix_vs_cdps_truth_{obs}_{sel}"))

    # Normalized signal shape comparison: Event Mixing vs MC Truth cDPS (cat = 2)
    if len(cuts) >= 2:
        ncols = 2
        nrows = (len(cuts) + 1) // 2
        fig, axes = plt.subplots(nrows, ncols, figsize=(11.0, 4.2 * nrows), sharex=True, sharey=True, constrained_layout=True)
        axes_flat = np.atleast_1d(axes).ravel()
        ymax_s = 0.0
        for idx_c, (ax, cut) in enumerate(zip(axes_flat, cuts)):
            ym, em = _norm_shape_and_jk_err(mx_jb, obs, sel, cut, edges)
            yt, et = _norm_shape_and_jk_err(dpt_jb, obs, sel, cut, edges)
            ymax_s = max(ymax_s, float(np.max(ym + em)), float(np.max(yt + et)))
            ax.step(edges, np.append(ym, ym[-1]), where="post", color="#111111", lw=2.0, label="DPS (Event Mixing)" if idx_c == 0 else None)
            ax.errorbar(centers, ym, yerr=em, fmt="o", ms=4.0, color="#111111", elinewidth=1.0, capsize=0)
            ax.step(edges, np.append(yt, yt[-1]), where="post", color="#2ca02c", ls="--", lw=2.0, label="DPS (MC Truth cDPS, cat = 2)" if idx_c == 0 else None)
            ax.errorbar(centers, yt, yerr=et, fmt="v", ms=4.0, color="#2ca02c", elinewidth=1.0, capsize=0)
            ax.text(0.04, 0.94, f"{CUT_LABELS.get(cut, cut)}, {sel_txt}", transform=ax.transAxes, va="top", fontsize=9.0,
                    bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "0.80", "alpha": 0.90})
            ax.set_xlim(meta["xlim"])
            _style_axes(ax)
            if idx_c == 0:
                ax.legend(frameon=False, fontsize=8.4, loc="upper right")
        for ax in axes_flat:
            ax.set_ylim(0.0, ymax_s * 1.30 if ymax_s > 0 else 1.0)
        _add_cms_header(axes_flat[0], axes_flat[1])
        for ax in axes_flat[-ncols:]:
            ax.set_xlabel(meta["label"], fontsize=10.5)
        for ax in axes_flat[::ncols]:
            ax.set_ylabel(r"$(1/N)\,\mathrm{d}N/\mathrm{d}x$", fontsize=10.5)
        saved.extend(_save_fig(fig, outdir, f"rateB_signal_shape_mix_vs_cdps_{obs}_{sel}"))

    with open(os.path.join(outdir, "rateB_fit_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return saved


def main() -> None:
    ap = argparse.ArgumentParser(description="Campaign 009 publication/thesis plots (CMS Work in Progress)")
    ap.add_argument("--npz", default=None, help="Path to merged_v2_*.npz containing on, off, mix, sps, sdps, dpstruth")
    ap.add_argument("--truth-dir", default=None, help="Path to truth_v2 directory with .cat.txt and .truth.json")
    ap.add_argument("--inj-json", default=None, help="Path to models_and_injections_results.json")
    ap.add_argument("--rest2d-json", default=None, help="Path to rest_2d_bias_scan.json")
    ap.add_argument("--outdir", required=True, help="Base output directory for generated plots")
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
