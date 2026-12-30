#!/usr/bin/env python3
"""
plot_zjets_kinematic_control.py -- 1D kinematic control plots comparing CMS Run 2017H
Low-PU Data against Official 106X FullSim MC (with and without data-driven PU reweighting).

Produces CMS Work in Progress (219 pb^-1, 13 TeV) English plots:
  1. zjets_control_z_and_pu.png      : m_ll, pT^Z, y_Z, phi_Z
  2. zjets_control_muons.png         : pT(mu1), pT(mu2), eta(mu1), phi(mu1)
  3. zjets_control_jets_incl.png     : N_jet, pT(j1), y(j1), phi(j1)
  4. zjets_control_jets_cz10.png     : pT(j1), pT(j2), pT(jj), emf in pT^Z < 10 GeV, N_jet == 2
  5. zjets_control_cz10_dps_purew.png: dptrel and dphijj in pT^Z < 10 GeV, N_jet == 2
  6. zjets_kinematic_control_summary.json
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import multiprocessing as mp
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from analysis.data_das.src.das_to_onoff_npz import (
    clean_and_select_jets,
    compute_dps_observables,
    select_dimuon,
)

NPV_MAX = 20
NPV_SLOTS = NPV_MAX + 1  # slots 0..20 (slot 20 holds npv >= 20)

OBS_SPECS: dict[str, tuple[np.ndarray, str, bool, str]] = {
    # Z & PU (inclusive Z)
    "m_ll": (np.linspace(60.0, 120.0, 31), r"$M_{\mu\mu}$ [GeV]", False, r"Inclusive $Z$"),
    "pt_z": (np.array([0, 2, 5, 10, 15, 20, 30, 40, 55, 75, 100, 140, 200], dtype=float), r"$p_T^Z$ [GeV]", True, r"Inclusive $Z$"),
    "y_z": (np.linspace(-2.4, 2.4, 25), r"$y_Z$", False, r"Inclusive $Z$"),
    "phi_z": (np.linspace(-math.pi, math.pi, 17), r"$\phi_Z$ [rad]", False, r"Inclusive $Z$"),
    "npv": (np.arange(0.5, 15.6, 1.0), r"$N_{\mathrm{PV}}$", False, r"Inclusive $Z$"),
    # Muons (inclusive Z)
    "pt_mu1": (np.array([25, 30, 35, 40, 45, 50, 60, 75, 95, 120, 160], dtype=float), r"$p_T(\mu_1)$ [GeV]", True, r"Inclusive $Z$"),
    "pt_mu2": (np.array([25, 30, 35, 40, 45, 50, 60, 75, 100], dtype=float), r"$p_T(\mu_2)$ [GeV]", True, r"Inclusive $Z$"),
    "eta_mu1": (np.linspace(-2.4, 2.4, 25), r"$\eta(\mu_1)$", False, r"Inclusive $Z$"),
    "phi_mu1": (np.linspace(-math.pi, math.pi, 17), r"$\phi(\mu_1)$ [rad]", False, r"Inclusive $Z$"),
    # Jets (inclusive Z)
    "njet": (np.arange(-0.5, 5.6, 1.0), r"$N_{\mathrm{jet}}$ ($p_T > 20$ GeV, $|y| < 2.0$)", True, r"Inclusive $Z$"),
    "pt_j1": (np.array([20, 25, 30, 37, 45, 55, 70, 90, 120, 160, 220], dtype=float), r"$p_{T,j_1}$ [GeV]", True, r"Inclusive $Z$, $N_{\mathrm{jet}} \geq 1$"),
    "y_j1": (np.linspace(-2.0, 2.0, 21), r"$y_{j_1}$", False, r"Inclusive $Z$, $N_{\mathrm{jet}} \geq 1$"),
    "phi_j1": (np.linspace(-math.pi, math.pi, 17), r"$\phi_{j_1}$ [rad]", False, r"Inclusive $Z$, $N_{\mathrm{jet}} \geq 1$"),
    # Jets in cz10 (pT^Z < 10 GeV, N_jet == 2)
    "pt_j1_cz10": (np.array([20, 25, 30, 37, 45, 60, 85, 130], dtype=float), r"$p_{T,j_1}$ [GeV]", True, r"$p_T^Z < 10$ GeV, $N_{\mathrm{jet}} = 2$"),
    "pt_j2_cz10": (np.array([20, 25, 30, 37, 45, 60, 90], dtype=float), r"$p_{T,j_2}$ [GeV]", True, r"$p_T^Z < 10$ GeV, $N_{\mathrm{jet}} = 2$"),
    "pt_jj_cz10": (np.array([0, 5, 10, 15, 20, 30, 45, 70, 110], dtype=float), r"$p_{T,jj}$ [GeV]", True, r"$p_T^Z < 10$ GeV, $N_{\mathrm{jet}} = 2$"),
    "emf_cz10": (np.linspace(0.0, 1.0, 21), r"Jet EMF ($j_{1,2}$)", False, r"$p_T^Z < 10$ GeV, $N_{\mathrm{jet}} = 2$"),
    # DPS observables in cz10 (N_jet == 2)
    "dptrel_cz10": (np.linspace(0.0, 1.0, 6), r"$\Delta p_T^{\mathrm{rel}}(j_1, j_2)$", False, r"$p_T^Z < 10$ GeV, $N_{\mathrm{jet}} = 2$"),
    "dphijj_cz10": (np.linspace(0.0, math.pi, 6), r"$\Delta\phi(j_1, j_2)$ [rad]", False, r"$p_T^Z < 10$ GeV, $N_{\mathrm{jet}} = 2$"),
}

_SCALAR_KEYS = (
    "nz_incl_w",
    "nz_cz20_w",
    "nz_cz10_w",
    "n2_incl_w",
    "n2_cz20_w",
    "n2_cz10_w",
)


def make_empty_acc() -> dict[str, Any]:
    """Creates an empty 2D (NPV_SLOTS, nbins) accumulator for Z+jets control plots."""
    acc: dict[str, Any] = {
        "n_events_read": 0,
        "n_z_kept": 0,
        "n_eq2_cz10": 0,
        "intpu_sum_w": 0.0,
        "intpu_w_tot": 0.0,
    }
    for sk in _SCALAR_KEYS:
        acc[sk] = np.zeros(NPV_SLOTS, dtype=float)
    for key, (edges, _, _, _) in OBS_SPECS.items():
        nb = len(edges) - 1
        acc[f"{key}_w"] = np.zeros((NPV_SLOTS, nb), dtype=float)
        acc[f"{key}_w2"] = np.zeros((NPV_SLOTS, nb), dtype=float)
    return acc


def merge_accs(accs: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Sums a sequence of accumulators into a single combined accumulator."""
    out = make_empty_acc()
    for a in accs:
        out["n_events_read"] += int(a["n_events_read"])
        out["n_z_kept"] += int(a["n_z_kept"])
        out["n_eq2_cz10"] += int(a["n_eq2_cz10"])
        out["intpu_sum_w"] += float(a.get("intpu_sum_w", 0.0))
        out["intpu_w_tot"] += float(a.get("intpu_w_tot", 0.0))
        for sk in _SCALAR_KEYS:
            out[sk] += a[sk]
        for key in OBS_SPECS:
            out[f"{key}_w"] += a[f"{key}_w"]
            out[f"{key}_w2"] += a[f"{key}_w2"]
    return out


def _fill_2d(acc: dict[str, Any], key: str, npv_idx: int, val: float, w: float) -> None:
    edges = OBS_SPECS[key][0]
    b = int(np.searchsorted(edges, val, side="right")) - 1
    if 0 <= b < len(edges) - 1:
        acc[f"{key}_w"][npv_idx, b] += w
        acc[f"{key}_w2"][npv_idx, b] += w * w


def accumulate_zjets_events(
    events_iter: Iterable[dict[str, Any]],
    *,
    pt_min: float = 20.0,
    abs_y_max: float = 2.0,
    dr_mu_jet: float = 0.4,
) -> dict[str, Any]:
    """Accumulates 1D kinematic distributions stratified by N_PV from event dicts."""
    acc = make_empty_acc()
    for ev in events_iter:
        acc["n_events_read"] += 1
        z_info = select_dimuon(ev.get("muons", []))
        if z_info is None:
            continue
        w = float(ev.get("weight", 1.0)) * float(z_info.get("mu_sf", 1.0))
        if not math.isfinite(w) or w == 0.0 or abs(w) > 1e7:
            continue

        npv_raw = int(ev.get("npv", 1))
        npv_idx = max(0, min(NPV_MAX, npv_raw))
        ptz = float(z_info["ptz"])
        mu1, mu2 = z_info["mu1"], z_info["mu2"]

        _, sel_jets = clean_and_select_jets(
            ev.get("jets", []),
            mu1,
            mu2,
            pt_min=pt_min,
            abs_y_max=abs_y_max,
            dr_mu_jet=dr_mu_jet,
        )
        nj = len(sel_jets)

        acc["n_z_kept"] += 1
        if "intpu" in ev and ev["intpu"] is not None:
            acc["intpu_sum_w"] += w * float(ev["intpu"])
            acc["intpu_w_tot"] += w
        acc["nz_incl_w"][npv_idx] += w
        if ptz < 20.0:
            acc["nz_cz20_w"][npv_idx] += w
        if ptz < 10.0:
            acc["nz_cz10_w"][npv_idx] += w

        if nj == 2:
            acc["n2_incl_w"][npv_idx] += w
            if ptz < 20.0:
                acc["n2_cz20_w"][npv_idx] += w
            if ptz < 10.0:
                acc["n2_cz10_w"][npv_idx] += w

        # Exact dimuon rapidity y_z
        m_mu1 = float(mu1.get("m", 0.10566))
        m_mu2 = float(mu2.get("m", 0.10566))
        pz_z = mu1["pt"] * math.sinh(mu1["eta"]) + mu2["pt"] * math.sinh(mu2["eta"])
        e_z = math.hypot(mu1["pt"] * math.cosh(mu1["eta"]), m_mu1) + math.hypot(mu2["pt"] * math.cosh(mu2["eta"]), m_mu2)
        y_z = 0.5 * math.log(max(1e-12, e_z + pz_z) / max(1e-12, e_z - pz_z))

        # Z & PU histograms
        phi_z = math.atan2(float(z_info["py"]), float(z_info["px"]))
        _fill_2d(acc, "m_ll", npv_idx, float(z_info["m_ll"]), w)
        _fill_2d(acc, "pt_z", npv_idx, ptz, w)
        _fill_2d(acc, "y_z", npv_idx, y_z, w)
        _fill_2d(acc, "phi_z", npv_idx, phi_z, w)
        _fill_2d(acc, "npv", npv_idx, float(npv_raw), w)

        # Muon histograms
        _fill_2d(acc, "pt_mu1", npv_idx, float(mu1["pt"]), w)
        _fill_2d(acc, "pt_mu2", npv_idx, float(mu2["pt"]), w)
        _fill_2d(acc, "eta_mu1", npv_idx, float(mu1["eta"]), w)
        _fill_2d(acc, "phi_mu1", npv_idx, float(mu1["phi"]), w)

        # Inclusive jet histograms
        _fill_2d(acc, "njet", npv_idx, float(nj), w)
        if nj >= 1:
            j1 = sel_jets[0]
            _fill_2d(acc, "pt_j1", npv_idx, float(j1["pt"]), w)
            _fill_2d(acc, "y_j1", npv_idx, float(j1.get("y", j1["eta"])), w)
            _fill_2d(acc, "phi_j1", npv_idx, float(j1["phi"]), w)

        # cz10 (pT^Z < 10 GeV, N_jet == 2) histograms
        if ptz < 10.0 and nj == 2:
            acc["n_eq2_cz10"] += 1
            j1, j2 = sel_jets[0], sel_jets[1]
            jx = j1["pt"] * math.cos(j1["phi"]) + j2["pt"] * math.cos(j2["phi"])
            jy = j1["pt"] * math.sin(j1["phi"]) + j2["pt"] * math.sin(j2["phi"])
            pt_jj = math.hypot(jx, jy)

            _fill_2d(acc, "pt_j1_cz10", npv_idx, float(j1["pt"]), w)
            _fill_2d(acc, "pt_j2_cz10", npv_idx, float(j2["pt"]), w)
            _fill_2d(acc, "pt_jj_cz10", npv_idx, pt_jj, w)
            _fill_2d(acc, "emf_cz10", npv_idx, float(j1.get("emf", 0.0)), w)
            _fill_2d(acc, "emf_cz10", npv_idx, float(j2.get("emf", 0.0)), w)

            obs = compute_dps_observables(z_info, sel_jets)
            if obs is not None:
                _fill_2d(acc, "dptrel_cz10", npv_idx, float(obs["dptrel"]), w)
                _fill_2d(acc, "dphijj_cz10", npv_idx, float(obs["dphijj"]), w)

    return acc


def compute_npv_weights(data_acc: dict[str, Any], mc_acc: dict[str, Any]) -> np.ndarray:
    """Computes data-driven N_PV weights p_data(N_PV) / p_mc(N_PV) from inclusive Z yields."""
    d_nz = np.asarray(data_acc["nz_incl_w"], dtype=float)
    m_nz = np.asarray(mc_acc["nz_incl_w"], dtype=float)
    d_tot = float(np.sum(d_nz))
    m_tot = float(np.sum(m_nz))
    w_pu = np.zeros(NPV_SLOTS, dtype=float)
    if d_tot <= 0.0 or m_tot <= 0.0:
        return np.ones(NPV_SLOTS, dtype=float)
    p_d = d_nz / d_tot
    p_m = m_nz / m_tot
    mask = p_m > 0.0
    w_pu[mask] = p_d[mask] / p_m[mask]
    return w_pu


def project_hist(
    acc: dict[str, Any],
    key: str,
    npv_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Projects a 2D (NPV_SLOTS, nbins) histogram onto 1D (w, w2), optionally PU-reweighted."""
    hw = np.asarray(acc[f"{key}_w"], dtype=float)
    hw2 = np.asarray(acc[f"{key}_w2"], dtype=float)
    if npv_weights is None:
        return np.sum(hw, axis=0), np.sum(hw2, axis=0)
    wp = np.asarray(npv_weights, dtype=float)
    return np.tensordot(wp, hw, axes=(0, 0)), np.tensordot(wp * wp, hw2, axes=(0, 0))


def _to_unit_pdf(w: np.ndarray, w2: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    widths = np.diff(edges)
    tot = float(np.sum(w))
    if tot <= 0.0:
        return np.zeros_like(w), np.zeros_like(w)
    pdf = w / (tot * widths)
    err = np.sqrt(np.maximum(w2, 0.0)) / (tot * widths)
    return pdf, err


def _cms_header(ax: Any, lumi_text: str = r"219 pb$^{-1}$ (13 TeV)") -> None:
    ax.text(0.0, 1.02, r"$\mathbf{CMS}$ $\mathit{Work\ in\ Progress}$", transform=ax.transAxes, ha="left", fontsize=11)
    ax.text(1.0, 1.02, lumi_text, transform=ax.transAxes, ha="right", fontsize=10.5)


def _plot_panel_grid(
    keys: list[str],
    data_acc: dict[str, Any],
    mc_acc: dict[str, Any],
    w_pu: np.ndarray,
    out_png: str | Path,
    *,
    ncols: int = 2,
    pu_reweight_npv: bool = False,
) -> str:
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.gridspec as gridspec  # noqa: PLC0415
    import matplotlib.pyplot as plt  # noqa: PLC0415

    nrows = int(math.ceil(len(keys) / ncols))
    fig = plt.figure(figsize=(5.6 * ncols, 4.8 * nrows))
    outer = gridspec.GridSpec(nrows, ncols, wspace=0.28, hspace=0.32)

    for idx, key in enumerate(keys):
        edges, xlabel, logy, cut_note = OBS_SPECS[key]
        d_w, d_w2 = project_hist(data_acc, key, None)
        mr_w, mr_w2 = project_hist(mc_acc, key, None)
        mp_w, mp_w2 = project_hist(mc_acc, key, w_pu if pu_reweight_npv else None)

        d_pdf, d_err = _to_unit_pdf(d_w, d_w2, edges)
        mr_pdf, _ = _to_unit_pdf(mr_w, mr_w2, edges)
        mp_pdf, _ = _to_unit_pdf(mp_w, mp_w2, edges)

        inner = gridspec.GridSpecFromSubplotSpec(
            2, 1, subplot_spec=outer[idx // ncols, idx % ncols], height_ratios=[3.2, 1.1], hspace=0.06
        )
        ax = fig.add_subplot(inner[0])
        rax = fig.add_subplot(inner[1], sharex=ax)

        centers = 0.5 * (edges[:-1] + edges[1:])
        if pu_reweight_npv:
            ax.stairs(mr_pdf, edges, color="#ff7f0e", ls="--", lw=1.4, label="MC FullSim (raw)")
            ax.stairs(mp_pdf, edges, color="#1f77b4", ls="-", lw=1.8, label="MC FullSim (PU-rew)")
        else:
            ax.stairs(mr_pdf, edges, color="#1f77b4", ls="-", lw=1.8, label="MC FullSim (UL17 CP5)")
        ax.errorbar(centers, d_pdf, yerr=d_err, fmt="o", ms=3.5, lw=1.1, color="black", label="Data Run 2017H", zorder=5)

        if logy:
            pos_vals = np.concatenate([d_pdf[d_pdf > 0], mr_pdf[mr_pdf > 0], mp_pdf[mp_pdf > 0]])
            ymin = max(1e-5, float(np.min(pos_vals)) * 0.3) if pos_vals.size > 0 else 1e-4
            ymax = float(np.max(pos_vals)) * 3.0 if pos_vals.size > 0 else 1.0
            ax.set_yscale("log")
            ax.set_ylim(ymin, ymax)
        else:
            max_y = float(max(np.max(d_pdf), np.max(mr_pdf), np.max(mp_pdf), 1e-6))
            ax.set_ylim(0.0, max_y * 1.28)

        ax.set_ylabel(r"$(1/N)\,\mathrm{d}N/\mathrm{d}x$", fontsize=9.5)
        plt.setp(ax.get_xticklabels(), visible=False)
        ax.text(0.96, 0.92, cut_note, transform=ax.transAxes, ha="right", va="top", fontsize=8.5)
        if idx == 0:
            _cms_header(ax)
            ax.legend(frameon=False, loc="upper left", fontsize=8.0)

        # Ratio panel: Data / MC (safe division without warnings)
        r_raw = np.divide(d_pdf, mr_pdf, out=np.full_like(d_pdf, np.nan), where=(mr_pdf > 0))
        r_pu = np.divide(d_pdf, mp_pdf, out=np.full_like(d_pdf, np.nan), where=(mp_pdf > 0))
        r_err = np.divide(d_err, mp_pdf, out=np.full_like(d_err, np.nan), where=(mp_pdf > 0))

        rax.axhline(1.0, color="gray", ls="--", lw=1.0)
        if pu_reweight_npv:
            rax.plot(centers, r_raw, "o", ms=3.0, mfc="none", mec="#ff7f0e", alpha=0.8, label="Raw")
        rax.errorbar(centers, r_pu, yerr=r_err, fmt="o", ms=3.3, lw=1.0, color="black", label="PU-rew" if pu_reweight_npv else "Data/MC")
        rax.set_ylim(0.5, 1.5)
        rax.set_xlim(edges[0], edges[-1])
        rax.set_ylabel("Data / MC", fontsize=9.0)
        rax.set_xlabel(xlabel, fontsize=9.5)

    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(out_png)


def _scalar_summary(acc: dict[str, Any], npv_weights: np.ndarray | None = None) -> dict[str, float]:
    wp = np.ones(NPV_SLOTS, dtype=float) if npv_weights is None else np.asarray(npv_weights, dtype=float)
    npv_vals = np.arange(NPV_SLOTS, dtype=float)
    nz_incl = float(np.sum(acc["nz_incl_w"] * wp))
    mean_npv = float(np.sum(acc["nz_incl_w"] * wp * npv_vals) / nz_incl) if nz_incl > 0 else 0.0
    intpu_tot = float(acc.get("intpu_w_tot", 0.0))
    mean_intpu = float(acc.get("intpu_sum_w", 0.0) / intpu_tot) if intpu_tot > 0 else 0.0
    out: dict[str, float] = {"nz_incl": nz_incl, "mean_npv": mean_npv, "mean_intpu": mean_intpu}
    for c in ("incl", "cz20", "cz10"):
        nz = float(np.sum(acc[f"nz_{c}_w"] * wp))
        n2 = float(np.sum(acc[f"n2_{c}_w"] * wp))
        out[f"r_eq2_{c}"] = (n2 / nz) if nz > 0 else 0.0
    return out


def generate_all_kinematic_control_plots(
    data_acc: dict[str, Any],
    mc_acc: dict[str, Any],
    out_dir: str | Path,
    *,
    pu_reweight_npv: bool = False,
) -> dict[str, Any]:
    """Generates all 5 kinematic control plots + summary JSON comparing Data vs MC."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    w_pu = compute_npv_weights(data_acc, mc_acc)

    outputs = [
        _plot_panel_grid(["m_ll", "pt_z", "y_z", "phi_z"], data_acc, mc_acc, w_pu, out / "zjets_control_z_and_pu.png", ncols=2, pu_reweight_npv=pu_reweight_npv),
        _plot_panel_grid(["pt_mu1", "pt_mu2", "eta_mu1", "phi_mu1"], data_acc, mc_acc, w_pu, out / "zjets_control_muons.png", ncols=2, pu_reweight_npv=pu_reweight_npv),
        _plot_panel_grid(["njet", "pt_j1", "y_j1", "phi_j1"], data_acc, mc_acc, w_pu, out / "zjets_control_jets_incl.png", ncols=2, pu_reweight_npv=pu_reweight_npv),
        _plot_panel_grid(["pt_j1_cz10", "pt_j2_cz10", "pt_jj_cz10", "emf_cz10"], data_acc, mc_acc, w_pu, out / "zjets_control_jets_cz10.png", ncols=2, pu_reweight_npv=pu_reweight_npv),
        _plot_panel_grid(["dptrel_cz10", "dphijj_cz10"], data_acc, mc_acc, w_pu, out / "zjets_control_cz10_dps_purew.png", ncols=2, pu_reweight_npv=pu_reweight_npv),
    ]

    dps_pdfs: dict[str, dict[str, list[float]]] = {}
    for obs in ("dptrel_cz10", "dphijj_cz10"):
        edges = OBS_SPECS[obs][0]
        d_pdf, _ = _to_unit_pdf(*project_hist(data_acc, obs, None), edges)
        mr_pdf, _ = _to_unit_pdf(*project_hist(mc_acc, obs, None), edges)
        mp_pdf, _ = _to_unit_pdf(*project_hist(mc_acc, obs, w_pu), edges)
        dps_pdfs[obs] = {
            "data": [round(float(x), 4) for x in d_pdf],
            "mc_raw": [round(float(x), 4) for x in mr_pdf],
            "mc_pu_rew": [round(float(x), 4) for x in mp_pdf],
        }

    summary = {
        "data": _scalar_summary(data_acc, None),
        "mc_raw": _scalar_summary(mc_acc, None),
        "mc_pu_rew": _scalar_summary(mc_acc, w_pu),
        "pu_weights_by_npv": [round(float(x), 5) for x in w_pu],
        "cz10_dps_pdfs": dps_pdfs,
        "plots": outputs,
    }
    (out / "zjets_kinematic_control_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _iter_root_events(root_path: str, *, is_mc: bool, max_events: int | None) -> Iterable[dict[str, Any]]:
    import ROOT  # noqa: PLC0415

    ROOT.gROOT.SetBatch(True)
    ch = ROOT.TChain("events")
    ch.Add(root_path)
    if ch.GetEntries() == 0:
        ch = ROOT.TChain("ntupliser/events")
        ch.Add(root_path)

    n_tot = ch.GetEntries()
    if max_events is not None:
        n_tot = min(n_tot, int(max_events))

    for idx in range(n_tot):
        ch.GetEntry(idx)
        w = float(ch.recEvent.Weight())
        if is_mc and hasattr(ch, "genEvent"):
            w *= float(ch.genEvent.Weight())

        mus = []
        for m in ch.recMuons:
            m_w = float(m.Weight())
            if m_w <= 0.0:
                continue
            mus.append(
                {
                    "pt": float(m.CorrPt()),
                    "eta": float(m.p4.Eta()),
                    "y": float(m.p4.Rapidity()),
                    "phi": float(m.p4.Phi()),
                    "m": float(m.p4.M()),
                    "q": int(m.Q),
                    "w": m_w,
                }
            )
        jets = [
            {
                "pt": float(j.CorrPt()),
                "eta": float(j.p4.Eta()),
                "y": float(j.p4.Rapidity()),
                "phi": float(j.p4.Phi()),
                "m": float(j.p4.M()),
                "emf": float(getattr(j, "emf", 0.0)),
            }
            for j in ch.recJets
            if float(j.Weight()) > 0.0
        ]
        npv = len(ch.recPVs) if hasattr(ch, "recPVs") else 1
        intpu = float(ch.pileup.intpu) if (is_mc and hasattr(ch, "pileup")) else None
        yield {"weight": w, "npv": int(npv), "intpu": intpu, "muons": mus, "jets": jets}


def process_root_file_worker(args: tuple[str, bool, int | None]) -> dict[str, Any]:
    """Multiprocessing worker that accumulates one DAS ROOT file."""
    root_path, is_mc, max_events = args
    return accumulate_zjets_events(_iter_root_events(root_path, is_mc=is_mc, max_events=max_events))


def _run_dir(dir_path: str, *, is_mc: bool, workers: int, max_events: int | None) -> dict[str, Any]:
    files = sorted(glob.glob(str(Path(dir_path) / "*.root")))
    if not files:
        raise FileNotFoundError(f"No .root files found in {dir_path}")
    tasks = [(fp, is_mc, max_events) for fp in files]
    if workers <= 1 or len(tasks) == 1:
        return merge_accs(process_root_file_worker(t) for t in tasks)
    with mp.Pool(min(workers, len(tasks))) as pool:
        return merge_accs(pool.map(process_root_file_worker, tasks))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate 1D kinematic control plots (Data vs MC, raw & PU-reweighted).")
    ap.add_argument("--data-dir", required=True, help="Directory with Data DAS ROOT files (e.g. D7_z_all)")
    ap.add_argument("--mc-dir", required=True, help="Directory with MC DAS ROOT files (e.g. M6_jer)")
    ap.add_argument("--out-dir", required=True, help="Output directory for PNG plots and summary JSON")
    ap.add_argument("--workers", type=int, default=8, help="Number of parallel worker processes")
    ap.add_argument("--max-events-per-file", type=int, default=None, help="Optional cap per ROOT file")
    ap.add_argument("--pu-reweight-npv", action="store_true", help="Overlay experimental N_PV-reweighted MC curve")
    args = ap.parse_args(argv)

    print(f"[control] Reading Data from {args.data_dir} ...")
    data_acc = _run_dir(args.data_dir, is_mc=False, workers=args.workers, max_events=args.max_events_per_file)
    print(f"[control] Data Z={data_acc['n_z_kept']} (cz10 eq2={data_acc['n_eq2_cz10']})")

    print(f"[control] Reading MC from {args.mc_dir} ...")
    mc_acc = _run_dir(args.mc_dir, is_mc=True, workers=args.workers, max_events=args.max_events_per_file)
    print(f"[control] MC   Z={mc_acc['n_z_kept']} (cz10 eq2={mc_acc['n_eq2_cz10']})")

    summary = generate_all_kinematic_control_plots(
        data_acc, mc_acc, args.out_dir, pu_reweight_npv=args.pu_reweight_npv
    )
    print(
        f"[control] <N_PV> Data={summary['data']['mean_npv']:.2f} | "
        f"MC_raw={summary['mc_raw']['mean_npv']:.2f} | MC_PUrew={summary['mc_pu_rew']['mean_npv']:.2f}"
    )
    print(f"[control] cz10 dptrel Data  : {summary['cz10_dps_pdfs']['dptrel_cz10']['data']}")
    print(f"[control] cz10 dptrel MC_raw: {summary['cz10_dps_pdfs']['dptrel_cz10']['mc_raw']}")
    print(f"[control] cz10 dptrel MC_PU : {summary['cz10_dps_pdfs']['dptrel_cz10']['mc_pu_rew']}")
    print(f"[control] Plots written to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
