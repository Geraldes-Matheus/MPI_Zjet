#!/usr/bin/env python3
"""
das_to_onoff_npz.py -- Ponte quantitativa entre ntuples DAS (Run 2017H Low-PU e
MC 106X UL17 FullSim) e o ajustador validado `rate_B` (`analysis/dps_template_fit/`).

Funcoes puras (testaveis sem ROOT):
  - select_dimuon(...)            : selecao e ordenacao pT de muons (pT>25, |y|<2.4, 60<=M<=120)
  - clean_and_select_jets(...)    : limpeza dR(mu, jet) > 0.4 + corte pT>20, |y|<2.0
  - compute_dps_observables(...)  : dptrel, ds (com clamp [-1, 1]), dphijj
  - is_cms_veto_sps(...)          : veto de partons MPI status 31..39 (pT >= 20, |eta| < 2.0)
  - fill_onoff_from_events(...)   : preenche Acc -> partial_onoffmix_<label>_<job_id>.npz
  - run_quantitative_data_mixing(...): Event Mixing K-fold com peso exato em mb (T = sigma_sel)
  - plot_data_vs_mc_control(...)  : graficos de controle Data vs MC (CMS Work in Progress 13 TeV)

Modos CLI:
  python3 -m analysis.data_das.src.das_to_onoff_npz --mode data ...
  python3 -m analysis.data_das.src.das_to_onoff_npz --mode mc ...
  python3 -m analysis.data_das.src.das_to_onoff_npz --mode data_mix ...
  python3 -m analysis.data_das.src.das_to_onoff_npz --mode control_plots ...
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import glob
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Iterable

import numpy as np

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from analysis.common.io.onoff_common import Acc, CUTS, EDGES, OBS, THR  # noqa: E402

PB_TO_MB = 1e-9


def _wrap_dphi(phi1: float, phi2: float) -> float:
    dphi = (phi1 - phi2 + math.pi) % (2.0 * math.pi) - math.pi
    return abs(dphi)


def delta_r(eta1: float, phi1: float, eta2: float, phi2: float) -> float:
    deta = eta1 - eta2
    dphi = _wrap_dphi(phi1, phi2)
    return math.hypot(deta, dphi)


def _pt_eta_phi_m_to_p4(pt: float, eta: float, phi: float, m: float) -> tuple[float, float, float, float]:
    px = pt * math.cos(phi)
    py = pt * math.sin(phi)
    pz = pt * math.sinh(eta)
    e = math.sqrt(px * px + py * py + pz * pz + m * m)
    return px, py, pz, e


def select_dimuon(
    muons: list[dict[str, float]],
    pt_min: float = 25.0,
    abs_y_max: float = 2.4,
    m_min: float = 60.0,
    m_max: float = 120.0,
) -> dict[str, Any] | None:
    """Selects opposite-sign dimuon from leading-pT passing muons (w > 0) passing pT, |y| and mass cuts."""
    passing = [m for m in muons if float(m.get("w", 1.0)) > 0.0]
    if len(passing) < 2:
        return None
    ordered = sorted(passing, key=lambda m: m["pt"], reverse=True)
    mu1, mu2 = ordered[0], ordered[1]
    if mu1["q"] * mu2["q"] >= 0:
        return None
    if mu1["pt"] <= pt_min or mu2["pt"] <= pt_min:
        return None
    if abs(mu1.get("y", mu1["eta"])) >= abs_y_max or abs(mu2.get("y", mu2["eta"])) >= abs_y_max:
        return None

    px1, py1, pz1, e1 = _pt_eta_phi_m_to_p4(mu1["pt"], mu1["eta"], mu1["phi"], mu1.get("m", 0.10566))
    px2, py2, pz2, e2 = _pt_eta_phi_m_to_p4(mu2["pt"], mu2["eta"], mu2["phi"], mu2.get("m", 0.10566))
    px = px1 + px2
    py = py1 + py2
    pz = pz1 + pz2
    e = e1 + e2
    m2 = e * e - (px * px + py * py + pz * pz)
    if m2 <= 0.0:
        return None
    m_ll = math.sqrt(m2)
    if not (m_min <= m_ll <= m_max):
        return None
    ptz = math.hypot(px, py)
    mu_sf = float(mu1.get("w", 1.0)) * float(mu2.get("w", 1.0))
    return {
        "ptz": ptz,
        "px": px,
        "py": py,
        "m_ll": m_ll,
        "mu1": mu1,
        "mu2": mu2,
        "mu_sf": mu_sf,
    }


def clean_and_select_jets(
    jets: list[dict[str, float]],
    mu1: dict[str, float] | None,
    mu2: dict[str, float] | None,
    pt_min: float = 20.0,
    abs_y_max: float = 2.0,
    dr_mu_jet: float = 0.4,
) -> tuple[list[dict[str, float]], list[dict[str, float]]]:
    """Removes jets within dR < dr_mu_jet of mu1/mu2; returns (all_cleaned, selected_pt_y)."""
    cleaned = []
    for j in jets:
        if float(j.get("w", 1.0)) <= 0.0:
            continue
        if mu1 is not None and delta_r(j["eta"], j["phi"], mu1["eta"], mu1["phi"]) < dr_mu_jet:
            continue
        if mu2 is not None and delta_r(j["eta"], j["phi"], mu2["eta"], mu2["phi"]) < dr_mu_jet:
            continue
        cleaned.append(j)
    cleaned.sort(key=lambda j: j["pt"], reverse=True)
    selected = [j for j in cleaned if j["pt"] > pt_min and abs(j.get("y", j["eta"])) < abs_y_max]
    return cleaned, selected


def compute_dps_observables(z_info: dict[str, Any], sel_jets: list[dict[str, float]]) -> dict[str, float] | None:
    """Computes dptrel, ds (with cosine clamped to [-1, 1]) and dphijj from leading 2 jets."""
    if len(sel_jets) < 2:
        return None
    j1, j2 = sel_jets[0], sel_jets[1]
    jx1, jy1 = j1["pt"] * math.cos(j1["phi"]), j1["pt"] * math.sin(j1["phi"])
    jx2, jy2 = j2["pt"] * math.cos(j2["phi"]), j2["pt"] * math.sin(j2["phi"])
    jpx, jpy = jx1 + jx2, jy1 + jy2
    pt_jj = math.hypot(jpx, jpy)
    denom_pt = j1["pt"] + j2["pt"]
    dptrel = pt_jj / denom_pt if denom_pt > 0.0 else 0.0
    dphijj = _wrap_dphi(j1["phi"], j2["phi"])

    ptz = z_info["ptz"]
    if pt_jj > 0.0 and ptz > 0.0:
        cos_ds = (z_info["px"] * jpx + z_info["py"] * jpy) / (ptz * pt_jj)
        cos_ds = float(np.clip(cos_ds, -1.0, 1.0))
        ds = math.acos(cos_ds)
    else:
        ds = 0.0

    return {"dptrel": dptrel, "ds": ds, "dphijj": dphijj}


def is_cms_veto_sps(
    gen_particles: list[dict[str, float]] | None,
    pt_thr: float = 20.0,
    abs_eta_max: float = 2.0,
) -> bool:
    """Returns True if NO MPI parton (status 31..39) has pT >= pt_thr within |eta| < abs_eta_max."""
    if not gen_particles:
        return True
    for gp in gen_particles:
        st = int(gp.get("status", 0))
        if 31 <= st <= 39:
            if gp["pt"] >= pt_thr and abs(gp["eta"]) < abs_eta_max:
                return False
    return True


def _n_above_grid(cleaned_jets: list[dict[str, float]], abs_y_max: float = 2.0) -> np.ndarray:
    pts = [j["pt"] for j in cleaned_jets if abs(j.get("y", j["eta"])) < abs_y_max]
    if not pts:
        return np.zeros(len(THR), dtype=float)
    arr = np.asarray(pts, dtype=float)[:, None]
    return np.sum(arr >= THR[None, :], axis=0).astype(float)


def fill_onoff_from_events(
    events_iter: Iterable[dict[str, Any]],
    out_path: str | Path,
    *,
    job_id: int = 0,
    label: str = "data",
    pt_min: float = 20.0,
    abs_y_max: float = 2.0,
    dr_mu_jet: float = 0.4,
    only_npv1: bool = False,
    cms_veto_pt: float | None = None,
    sps_out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Processes pre-parsed event dicts into `onoff_common` `.npz` file(s)."""
    acc = Acc()
    acc_sps = Acc() if (cms_veto_pt is not None and sps_out_path is not None) else None
    n_z_kept = 0
    n_eq2 = 0
    n_sps_kept = 0

    for ev in events_iter:
        if only_npv1 and int(ev.get("npv", 1)) != 1:
            continue
        z_info = select_dimuon(ev.get("muons", []))
        if z_info is None:
            continue
        w = float(ev.get("weight", 1.0)) * float(z_info.get("mu_sf", 1.0))
        if not math.isfinite(w) or abs(w) > 1e7:
            continue

        cleaned, sel_jets = clean_and_select_jets(
            ev.get("jets", []),
            z_info["mu1"],
            z_info["mu2"],
            pt_min=pt_min,
            abs_y_max=abs_y_max,
            dr_mu_jet=dr_mu_jet,
        )
        nj = len(sel_jets)
        obs = compute_dps_observables(z_info, sel_jets)
        n_above = _n_above_grid(cleaned, abs_y_max=abs_y_max)

        acc.fill(w, z_info["ptz"], nj, obs=obs, n_above=n_above, count_z=True)
        n_z_kept += 1
        if nj == 2:
            n_eq2 += 1

        if acc_sps is not None and is_cms_veto_sps(
            ev.get("gen_particles"), pt_thr=float(cms_veto_pt), abs_eta_max=abs_y_max
        ):
            acc_sps.fill(w, z_info["ptz"], nj, obs=obs, n_above=n_above, count_z=True)
            n_sps_kept += 1

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    acc.save(out_path, extra={"job_id": np.array([job_id]), "label": np.array([label])})
    if acc_sps is not None and sps_out_path is not None:
        Path(sps_out_path).parent.mkdir(parents=True, exist_ok=True)
        acc_sps.save(sps_out_path, extra={"job_id": np.array([job_id]), "label": np.array(["sps"])})

    return {"n_z_kept": n_z_kept, "n_eq2": n_eq2, "n_sps_kept": n_sps_kept}


def run_quantitative_data_mixing(
    z0_events: list[dict[str, Any]],
    dijet_events: list[dict[str, Any]],
    out_dir: str | Path,
    *,
    k_reuse: int = 20,
    n_blocks: int = 20,
    pt_min: float = 20.0,
    abs_y_max: float = 2.0,
    dr_mu_jet: float = 0.4,
    dr_jet_jet: float = 0.4,
    match_run: bool = True,
    seed: int = 42,
    weight_in_pb: bool = True,
    only_npv1: bool = False,
) -> dict[str, Any]:
    """
    Performs K-fold unbiased Event Mixing between Z+0j and dijet events, partitioned
    into `n_blocks` disjoint jackknife blocks for exact covariance in `fit_fdps.py` / `rate_B`.

    Weight convention:
      sigma_sel_block_mb = sum(w_dijet_pb) * PB_TO_MB (or sum(w_dijet) if weight_in_pb=False)
      Per Z+0j seed: nz_<cut> accumulates `w_Z * sigma_sel_block_mb` (count_z=True once).
      Per accepted pair (no retry on veto): nj / h_* accumulate
        `w_pair = w_Z * w_donor_mb * (N_pool / n_attempt)` (count_z=False).
      Thus `nz0 = nz / sigma_sel_mb = sum(w_Z)` and `T = sum(S_X) / sum(nz0)` [mb] is exact.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Filter Z+0j events
    valid_z0 = []
    for ev in z0_events:
        if only_npv1 and int(ev.get("npv", 1)) != 1:
            continue
        z_info = select_dimuon(ev.get("muons", []))
        if z_info is None:
            continue
        w_z = float(ev.get("weight", 1.0)) * float(z_info.get("mu_sf", 1.0))
        if not math.isfinite(w_z) or w_z <= 0.0:
            continue
        _, sel_j = clean_and_select_jets(
            ev.get("jets", []),
            z_info["mu1"],
            z_info["mu2"],
            pt_min=pt_min,
            abs_y_max=abs_y_max,
            dr_mu_jet=dr_mu_jet,
        )
        if len(sel_j) != 0:
            continue
        valid_z0.append({"z_info": z_info, "w": w_z, "run": int(ev.get("run", 0))})

    # Filter dijet donors (==2 or >=2 selected jets; clean of >=20 GeV muons already upstream)
    unit_scale = PB_TO_MB if weight_in_pb else 1.0
    valid_dj = []
    for ev in dijet_events:
        if only_npv1 and int(ev.get("npv", 1)) != 1:
            continue
        w_dj = float(ev.get("weight", 1.0)) * unit_scale
        if not math.isfinite(w_dj) or w_dj <= 0.0:
            continue
        sel_j = sorted(
            [j for j in ev.get("jets", []) if j["pt"] > pt_min and abs(j.get("y", j["eta"])) < abs_y_max],
            key=lambda j: j["pt"],
            reverse=True,
        )
        if len(sel_j) < 2:
            continue
        valid_dj.append({"jets": sel_j, "w_mb": w_dj, "run": int(ev.get("run", 0))})

    if not valid_z0 or not valid_dj:
        raise ValueError(f"Insufficient events for mixing: Z+0j={len(valid_z0)}, dijet={len(valid_dj)}")

    n_dj_tot = len(valid_dj)
    n_b = max(1, min(int(n_blocks), len(valid_z0), n_dj_tot))
    rng = np.random.default_rng(seed)

    # Shuffle deterministically before partitioning into disjoint jackknife blocks
    z_idx = rng.permutation(len(valid_z0))
    d_idx = rng.permutation(n_dj_tot)
    z_blocks = np.array_split(z_idx, n_b)
    d_blocks = np.array_split(d_idx, n_b)

    tot_attempted = 0
    tot_accepted = 0
    tot_veto_mu = 0
    tot_veto_jj = 0

    for b in range(n_b):
        zb = [valid_z0[i] for i in z_blocks[b]]
        db = [valid_dj[i] for i in d_blocks[b]]
        w_dj_arr = np.array([d["w_mb"] for d in db], dtype=float)
        sum_w = float(np.sum(w_dj_arr))
        sum_w2 = float(np.sum(w_dj_arr * w_dj_arr))
        # Scale block sum by N_tot / N_b so every block estimates the total selected cross section
        sigma_sel_mb = sum_w * (float(n_dj_tot) / float(len(db)))
        neff_partners = (sum_w * sum_w / sum_w2) if sum_w2 > 0.0 else 0.0

        run_to_dj: dict[int, list[int]] = defaultdict(list)
        for idx_d, d in enumerate(db):
            run_to_dj[d["run"]].append(idx_d)
        run_sum_w = {r: sum(db[i]["w_mb"] for i in idxs) for r, idxs in run_to_dj.items()}
        all_dj_indices = list(range(len(db)))

        acc = Acc()
        b_veto_mu = 0
        b_veto_jj = 0

        for zev in zb:
            z_info = zev["z_info"]
            w_z = zev["w"]
            # Count Z+0j once with exact block sigma_sel_mb so nz0 = nz / sigma_sel_mb = sum(w_Z)
            w_z_scaled = w_z * sigma_sel_mb
            for c, cut in CUTS.items():
                if z_info["ptz"] < cut:
                    acc.d[f"nz_{c}"] += (w_z_scaled, w_z_scaled * w_z_scaled, 1.0)

            use_run = bool(match_run and run_to_dj.get(zev["run"]) and run_sum_w.get(zev["run"], 0.0) > 0.0)
            pool = run_to_dj[zev["run"]] if use_run else all_dj_indices
            sigma_pool_mb = run_sum_w[zev["run"]] if use_run else sum_w
            n_pool = len(pool)
            n_attempt = min(int(k_reuse), n_pool)
            chosen_pos = rng.choice(n_pool, size=n_attempt, replace=False)

            for pos in chosen_pos:
                tot_attempted += 1
                donor = db[pool[int(pos)]]
                dj_jets = donor["jets"]

                # Veto 1: muon-jet overlap between Z muons and dijet jets
                mu1, mu2 = z_info["mu1"], z_info["mu2"]
                mu_overlap = any(
                    delta_r(j["eta"], j["phi"], mu["eta"], mu["phi"]) < dr_mu_jet
                    for j in dj_jets
                    for mu in (mu1, mu2)
                )
                if mu_overlap:
                    b_veto_mu += 1
                    tot_veto_mu += 1
                    continue

                # Veto 2: jet-jet overlap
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
                w_pair = w_z * sigma_sel_mb * (donor["w_mb"] / sigma_pool_mb) * (float(n_pool) / float(n_attempt))
                obs = compute_dps_observables(z_info, dj_jets)
                n_above = _n_above_grid(dj_jets, abs_y_max=abs_y_max)
                acc.fill(w_pair, z_info["ptz"], len(dj_jets), obs=obs, n_above=n_above, count_z=False)

        out_fp = out_path / f"partial_onoffmix_mix_{b:04d}.npz"
        acc.save(
            out_fp,
            extra={
                "mix_N": np.array([1]),
                "mix_sigma_sel_mb": np.array([sigma_sel_mb]),
                "mix_neff_partners": np.array([neff_partners]),
                "mix_veto_mu_jet": np.array([b_veto_mu]),
                "mix_veto_jet_jet": np.array([b_veto_jj]),
            },
        )

    return {
        "n_blocks": n_b,
        "n_z0": len(valid_z0),
        "n_dijet": len(valid_dj),
        "attempted": tot_attempted,
        "accepted": tot_accepted,
        "veto_mu_jet": tot_veto_mu,
        "veto_jet_jet": tot_veto_jj,
    }


def read_das_root_files(
    root_paths: list[str],
    *,
    is_mc: bool = False,
    max_events: int | None = None,
    read_gen_particles: bool = False,
) -> Iterable[dict[str, Any]]:
    """Streams Core!262 DAS ROOT ntuple events as light Python dicts (lazy ROOT import)."""
    import ROOT  # noqa: PLC0415

    ROOT.gROOT.SetBatch(True)
    ch = ROOT.TChain("ntupliser/events")
    for fp in root_paths:
        ch.Add(fp)
    if ch.GetEntries() == 0:
        ch = ROOT.TChain("events")
        for fp in root_paths:
            ch.Add(fp)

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
                "w": float(j.Weight()),
            }
            for j in ch.recJets
            if float(j.Weight()) > 0.0
        ]
        gps = None
        if is_mc and read_gen_particles and hasattr(ch, "genParticles"):
            gps = [
                {"pt": float(g.p4.Pt()), "eta": float(g.p4.Eta()), "status": int(g.status)}
                for g in ch.genParticles
            ]
        npv = len(ch.recPVs) if hasattr(ch, "recPVs") else 1
        yield {
            "weight": w,
            "run": int(ch.recEvent.runNo),
            "npv": int(npv),
            "muons": mus,
            "jets": jets,
            "gen_particles": gps,
        }


def plot_data_vs_mc_control(
    merged_npz: str | Path,
    outdir: str | Path,
    *,
    data_label: str = "on",
    mc_label: str = "off",
    sel: str = "eq2",
    cuts: tuple[str, ...] = ("incl", "cz20", "cz10", "cz5"),
) -> list[str]:
    """Generates CMS Work in Progress (13 TeV) English control plots comparing Data vs MC."""
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    cut_txt = {
        "incl": r"$p_{T}^{Z}$ inclusive",
        "cz20": r"$p_{T}^{Z} < 20\ \mathrm{GeV}$",
        "cz10": r"$p_{T}^{Z} < 10\ \mathrm{GeV}$",
        "cz5": r"$p_{T}^{Z} < 5\ \mathrm{GeV}$",
        "cz2": r"$p_{T}^{Z} < 2\ \mathrm{GeV}$",
    }
    obs_xlabel = {
        "dptrel": r"$\Delta p_{T}^{\mathrm{rel}}(j_1, j_2)$",
        "ds": r"$\Delta S(Z, \mathrm{dijet})$ [rad]",
        "dphijj": r"$\Delta\phi(j_1, j_2)$ [rad]",
    }

    created = []
    with np.load(merged_npz) as z:
        for cut in cuts:
            for obs in OBS:
                kd = f"{data_label}__h_{obs}_{sel}_{cut}"
                km = f"{mc_label}__h_{obs}_{sel}_{cut}"
                if kd not in z.files or km not in z.files:
                    continue
                edges = z[f"edge_{obs}"]
                widths = np.diff(edges)
                d_w = np.sum(z[kd][:, 0, 1:-1], axis=0)
                d_e = np.sqrt(np.sum(z[kd][:, 1, 1:-1], axis=0))
                m_w = np.sum(z[km][:, 0, 1:-1], axis=0)
                m_e = np.sqrt(np.sum(z[km][:, 1, 1:-1], axis=0))

                d_tot = float(np.sum(d_w))
                m_tot = float(np.sum(m_w))
                if d_tot <= 0 or m_tot <= 0:
                    continue

                d_pdf = d_w / (d_tot * widths)
                d_pdf_e = d_e / (d_tot * widths)
                m_pdf = m_w / (m_tot * widths)
                m_pdf_e = m_e / (m_tot * widths)

                fig, (ax, rax) = plt.subplots(
                    2, 1, figsize=(7.2, 6.2), sharex=True, gridspec_kw={"height_ratios": [3, 1], "hspace": 0.06}
                )
                ax.step(edges, np.r_[m_pdf, m_pdf[-1]], where="post", color="#1f77b4", lw=2.0, label="MC FullSim (UL17 CP5)")
                centers = 0.5 * (edges[:-1] + edges[1:])
                ax.errorbar(centers, d_pdf, yerr=d_pdf_e, fmt="o", color="black", ms=4, lw=1.2, label="Data Run 2017H")
                ax.set_ylabel(r"$(1/N)\,\mathrm{d}N/\mathrm{d}x$", fontsize=11)
                ax.legend(frameon=False, loc="upper left", fontsize=9.5)
                ax.text(0.0, 1.02, r"$\mathbf{CMS}\ \mathit{Work\ in\ Progress}$", transform=ax.transAxes, fontsize=11.5)
                ax.text(1.0, 1.02, r"219 pb$^{-1}$ (13 TeV)", transform=ax.transAxes, ha="right", fontsize=10.5)
                ax.text(0.96, 0.88, f"{cut_txt.get(cut, cut)}\n" + (r"$N_{\mathrm{jet}} = 2$" if sel == "eq2" else r"$N_{\mathrm{jet}} \geq 2$"),
                        transform=ax.transAxes, ha="right", va="top", fontsize=9.5)

                ratio = np.where(m_pdf > 0, d_pdf / m_pdf, np.nan)
                ratio_e = np.where(m_pdf > 0, ratio * np.hypot(np.where(d_pdf > 0, d_pdf_e / d_pdf, 0.0), m_pdf_e / m_pdf), np.nan)
                rax.axhline(1.0, color="gray", ls="--", lw=1.0)
                rax.errorbar(centers, ratio, yerr=ratio_e, fmt="o", color="black", ms=3.5, lw=1.0)
                rax.set_ylim(0.5, 1.5)
                rax.set_ylabel("Data / MC", fontsize=10)
                rax.set_xlabel(obs_xlabel.get(obs, obs), fontsize=11)

                fp = out / f"ctrl_{obs}_{sel}_{cut}.png"
                fig.savefig(fp, dpi=150, bbox_inches="tight")
                plt.close(fig)
                created.append(str(fp))
    return created


def main(argv=None):
    ap = argparse.ArgumentParser(description="Convert DAS ROOT ntuples to onoff_common .npz and run Data mixing.")
    ap.add_argument("--mode", required=True, choices=["data", "mc", "data_mix", "control_plots"])
    ap.add_argument("--inputs", nargs="+", default=[], help="Input ROOT file(s) or glob pattern(s)")
    ap.add_argument("--z0-inputs", nargs="+", default=[], help="Z+0j ROOT files/globs for data_mix")
    ap.add_argument("--dijet-inputs", nargs="+", default=[], help="Dijet ROOT files/globs for data_mix")
    ap.add_argument("--out", required=True, help="Output .npz path (or directory for data_mix/control_plots)")
    ap.add_argument("--sps-out", default=None, help="Optional output .npz path for cms_veto SPS in mc mode")
    ap.add_argument("--cms-veto-pt", type=float, default=20.0, help="MPI veto threshold in GeV for MC")
    ap.add_argument("--label", default=None, help="Override label (default: on for data/mc)")
    ap.add_argument("--job-id", type=int, default=0)
    ap.add_argument("--k-reuse", type=int, default=20)
    ap.add_argument("--n-blocks", type=int, default=20)
    ap.add_argument("--only-npv1", action="store_true")
    ap.add_argument("--max-events", type=int, default=None)
    args = ap.parse_args(argv)

    def _expand(pats):
        out = []
        for p in pats:
            out.extend(sorted(glob.glob(p)) or [p])
        return out

    if args.mode in ("data", "mc"):
        files = _expand(args.inputs)
        is_mc = args.mode == "mc"
        lab = args.label or ("on" if is_mc else "on")
        ev_iter = read_das_root_files(files, is_mc=is_mc, max_events=args.max_events, read_gen_particles=is_mc)
        stats = fill_onoff_from_events(
            ev_iter,
            args.out,
            job_id=args.job_id,
            label=lab,
            only_npv1=args.only_npv1,
            cms_veto_pt=args.cms_veto_pt if (is_mc and args.sps_out) else None,
            sps_out_path=args.sps_out,
        )
        print(json.dumps(stats))
    elif args.mode == "data_mix":
        z_files = _expand(args.z0_inputs)
        d_files = _expand(args.dijet_inputs)
        z_evs = list(read_das_root_files(z_files, is_mc=False, max_events=args.max_events))
        d_evs = list(read_das_root_files(d_files, is_mc=False, max_events=args.max_events))
        stats = run_quantitative_data_mixing(
            z_evs, d_evs, args.out, k_reuse=args.k_reuse, n_blocks=args.n_blocks, only_npv1=args.only_npv1
        )
        print(json.dumps(stats))
    elif args.mode == "control_plots":
        created = plot_data_vs_mc_control(args.inputs[0], args.out)
        print(f"Generated {len(created)} control plots in {args.out}")


if __name__ == "__main__":
    main()
