#!/usr/bin/env python3
"""
run_data_sps_fit_and_r152.py -- Detector-level SPS (MPI-OFF FullSim) integration,
real-data rate_B fit (f_DPS & sigma_eff) and SPS-subtracted PRL Fig. 3 / r_{15/2}.

Pure-Python core functions (unit-testable without ROOT):
  - build_sps_off_partials_from_events(...)
  - merge_data_mix_with_sps_off(...)
  - compute_prl_fig3_and_r152(...)
  - run_fit_fdps_suite(...)
  - generate_data_sps_plots(...)
"""
from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any, Iterable, Sequence

import numpy as np

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from analysis.common.io.onoff_common import Acc, CUTS, EDGES, OBS, THR  # noqa: E402
from analysis.data_das.src.das_to_onoff_npz import (  # noqa: E402
    _n_above_grid,
    clean_and_select_jets,
    compute_dps_observables,
    select_dimuon,
)

CUTS_EXTENDED: tuple[tuple[str, float], ...] = (
    ("incl", np.inf),
    ("cz20", 20.0),
    ("cz15", 15.0),
    ("cz10", 10.0),
    ("cz5", 5.0),
    ("cz2", 2.0),
)
PRL_PT_GRID = np.array([20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 60.0], dtype=float)
JES_Y_BINS: tuple[tuple[float, float], ...] = ((0.0, 1.3), (1.3, 2.0))
JES_PT_BINS: tuple[tuple[float, float], ...] = ((20.0, 30.0), (30.0, 45.0), (45.0, 70.0), (70.0, 200.0))

_CMS_CUTS_TEXT = (
    r"$\mathrm{anti}\text{-}k_T\ R=0.4,\ |y_j|<2.0,\ p_T^j>20\ \mathrm{GeV}$" + "\n"
    r"$60 < M_{\mu\mu} < 120\ \mathrm{GeV},\ p_T^\mu>25\ \mathrm{GeV},\ |y_\mu|<2.4$"
)


def _delta_r(eta1: float, phi1: float, eta2: float, phi2: float) -> float:
    dphi = (phi1 - phi2 + math.pi) % (2.0 * math.pi) - math.pi
    return math.hypot(eta1 - eta2, dphi)


def measure_sps_jes_closure(
    mc_on_dir: str | Path,
    sps_dir: str | Path,
    max_events_mc: int = 300000,
    max_events_sps: int = 250000,
) -> dict[str, Any]:
    """Measures 2D (|y|, pT_gen) MC-truth JES closure c_JES = med_MC / med_SPS."""
    import ROOT

    ROOT.gROOT.SetBatch(True)
    resps: dict[str, dict[tuple[tuple[float, float], tuple[float, float]], list[float]]] = {}
    for label, root_dir, max_ev in (("mc", mc_on_dir, max_events_mc), ("sps", sps_dir, max_events_sps)):
        files = sorted(glob.glob(f"{root_dir}/*.root"))
        if not files:
            raise FileNotFoundError(f"No ROOT files found in {root_dir}")
        ch = ROOT.TChain("events")
        for fp in files:
            ch.Add(fp)
        d2: dict[tuple[tuple[float, float], tuple[float, float]], list[float]] = {
            (yb, pb): [] for yb in JES_Y_BINS for pb in JES_PT_BINS
        }
        n_run = min(int(max_ev), ch.GetEntries()) if max_ev > 0 else ch.GetEntries()
        for i in range(n_run):
            ch.GetEntry(i)
            for j in ch.recJets:
                if float(j.Weight()) <= 0.0 or float(j.CorrPt()) < 15.0:
                    continue
                ay = abs(float(j.p4.Rapidity()))
                if ay >= 2.0:
                    continue
                best_g = None
                for gj in ch.genJets:
                    if float(gj.p4.Pt()) >= 20.0 and _delta_r(float(j.p4.Eta()), float(j.p4.Phi()), float(gj.p4.Eta()), float(gj.p4.Phi())) < 0.2:
                        if best_g is None or float(gj.p4.Pt()) > float(best_g.p4.Pt()):
                            best_g = gj
                if best_g is None:
                    continue
                gpt = float(best_g.p4.Pt())
                cpt = float(j.CorrPt())
                for yb in JES_Y_BINS:
                    if yb[0] <= ay < yb[1]:
                        for pb in JES_PT_BINS:
                            if pb[0] <= gpt < pb[1]:
                                d2[(yb, pb)].append(cpt / gpt)
                                break
                        break
        resps[label] = d2

    bins_out: list[dict[str, float | int]] = []
    for yb in JES_Y_BINS:
        for pb in JES_PT_BINS:
            vm = resps["mc"][(yb, pb)]
            vs = resps["sps"][(yb, pb)]
            med_mc = float(np.median(vm)) if vm else 1.0
            med_sps = float(np.median(vs)) if vs else 1.0
            c_jes = (med_mc / med_sps) if (med_mc > 0.0 and med_sps > 0.0) else 1.0
            bins_out.append(
                {
                    "y_lo": float(yb[0]),
                    "y_hi": float(yb[1]),
                    "pt_lo": float(pb[0]),
                    "pt_hi": float(pb[1]),
                    "med_mc": med_mc,
                    "med_sps": med_sps,
                    "c_jes": float(c_jes),
                    "n_mc": int(len(vm)),
                    "n_sps": int(len(vs)),
                }
            )
    return {
        "y_bins": [[float(a), float(b)] for a, b in JES_Y_BINS],
        "pt_bins": [[float(a), float(b)] for a, b in JES_PT_BINS],
        "bins": bins_out,
    }


def lookup_jes_closure(pt: float, abs_y: float, closure: dict[str, Any] | None) -> float:
    """Looks up 2D (|y|, pT) c_JES factor, clamping to edge bins cleanly."""
    if not closure:
        return 1.0
    bins = closure.get("bins") or []
    if not bins:
        return 1.0

    y_vals = sorted({(float(b["y_lo"]), float(b["y_hi"])) for b in bins})
    pt_vals = sorted({(float(b["pt_lo"]), float(b["pt_hi"])) for b in bins})
    ay = min(max(abs(float(abs_y)), y_vals[0][0]), y_vals[-1][1] - 1e-9)
    p = min(max(float(pt), pt_vals[0][0]), pt_vals[-1][1] - 1e-9)

    for b in bins:
        if float(b["y_lo"]) <= ay < float(b["y_hi"]) and float(b["pt_lo"]) <= p < float(b["pt_hi"]):
            val = float(b.get("c_jes", 1.0))
            return val if math.isfinite(val) and val > 0.0 else 1.0
    return 1.0


def apply_jes_closure_to_jets(
    jets: Sequence[dict[str, float]],
    closure: dict[str, Any] | None,
) -> list[dict[str, float]]:
    """Scales jet pt and mass by 2D MC-truth closure c_JES(|y|, pT)."""
    if not closure:
        return [dict(j) for j in jets]
    out: list[dict[str, float]] = []
    for j in jets:
        j_new = dict(j)
        ay = abs(float(j.get("y", j.get("eta", 0.0))))
        cf = lookup_jes_closure(float(j["pt"]), ay, closure)
        j_new["pt"] = float(j["pt"]) * cf
        if "m" in j_new:
            j_new["m"] = float(j_new["m"]) * cf
        out.append(j_new)
    return out


def _extract_muons_from_tree(tree: Any, is_gen: bool = False) -> list[dict[str, float]]:
    coll = tree.genMuons if is_gen else tree.recMuons
    out = []
    for m in coll:
        pt = float(m.p4.Pt()) if is_gen else float(m.CorrPt())
        eta = float(m.p4.Eta())
        y = float(m.p4.Rapidity())
        phi = float(m.p4.Phi())
        mass = float(m.p4.M())
        w = 1.0 if is_gen else float(m.Weight())
        out.append({"pt": pt, "eta": eta, "y": y, "phi": phi, "m": mass, "q": int(m.Q), "w": w})
    return out


def _extract_jets_from_tree(tree: Any) -> list[dict[str, float]]:
    out = []
    for j in tree.recJets:
        out.append(
            {
                "pt": float(j.CorrPt()),
                "eta": float(j.p4.Eta()),
                "y": float(j.p4.Rapidity()),
                "phi": float(j.p4.Phi()),
                "m": float(j.p4.M()),
                "w": float(j.Weight()),
            }
        )
    return out


def measure_z_reco_gen_efficiency(
    mc_dir: str | Path,
    max_files: int = 0,
    max_weight: float = 1e7,
) -> dict[str, dict[str, float]]:
    """Measures Z->mumu RECO/GEN efficiency eps_Z(C_Z) directly from M6_jer."""
    import ROOT

    ROOT.gROOT.SetBatch(True)
    files = sorted(glob.glob(f"{mc_dir}/*.root"))
    if max_files > 0:
        files = files[:max_files]
    if not files:
        raise FileNotFoundError(f"No ROOT files found in {mc_dir}")

    sum_gen = {c: 0.0 for c, _ in CUTS_EXTENDED}
    sum_gen2 = {c: 0.0 for c, _ in CUTS_EXTENDED}
    sum_rec = {c: 0.0 for c, _ in CUTS_EXTENDED}
    sum_rec2 = {c: 0.0 for c, _ in CUTS_EXTENDED}

    ch = ROOT.TChain("events")
    for fp in files:
        ch.Add(fp)

    for i in range(ch.GetEntries()):
        ch.GetEntry(i)
        gen_w = float(ch.genEvent.Weight())
        if not math.isfinite(gen_w) or abs(gen_w) >= max_weight:
            continue

        z_gen = select_dimuon(_extract_muons_from_tree(ch, is_gen=True))
        if z_gen is not None:
            for cname, cmax in CUTS_EXTENDED:
                if z_gen["ptz"] < cmax:
                    sum_gen[cname] += gen_w
                    sum_gen2[cname] += gen_w * gen_w

        rec_ev_w = float(ch.recEvent.Weight())
        if not math.isfinite(rec_ev_w) or rec_ev_w <= 0.0:
            continue
        z_rec = select_dimuon(_extract_muons_from_tree(ch, is_gen=False))
        if z_rec is not None:
            w_rec = rec_ev_w * gen_w * float(z_rec["mu_sf"])
            if not math.isfinite(w_rec) or abs(w_rec) >= max_weight:
                continue
            for cname, cmax in CUTS_EXTENDED:
                if z_rec["ptz"] < cmax:
                    sum_rec[cname] += w_rec
                    sum_rec2[cname] += w_rec * w_rec

    out: dict[str, dict[str, float]] = {}
    for cname, _ in CUTS_EXTENDED:
        sg, sg2 = sum_gen[cname], sum_gen2[cname]
        sr, sr2 = sum_rec[cname], sum_rec2[cname]
        eps = (sr / sg) if sg > 0.0 else 0.0
        # Approximate binomial/ratio statistical uncertainty using sumw2
        err = math.sqrt(max(0.0, sr2 + (eps * eps) * sg2)) / sg if sg > 0.0 else 0.0
        out[cname] = {
            "eps_z": float(eps),
            "eps_z_err": float(err),
            "sum_w_gen": float(sg),
            "sum_w_rec": float(sr),
        }
    return out


def iter_das_reco_events(
    root_dir: str | Path,
    max_files: int = 0,
    max_weight: float = 1e7,
    is_mc: bool = True,
) -> Iterable[dict[str, Any]]:
    """Streams calibrated DAS TTree events as plain Python dicts."""
    import ROOT

    ROOT.gROOT.SetBatch(True)
    files = sorted(glob.glob(f"{root_dir}/*.root"))
    if max_files > 0:
        files = files[:max_files]
    if not files:
        raise FileNotFoundError(f"No ROOT files found in {root_dir}")

    ch = ROOT.TChain("events")
    for fp in files:
        ch.Add(fp)

    for i in range(ch.GetEntries()):
        ch.GetEntry(i)
        w = float(ch.recEvent.Weight())
        if is_mc:
            w *= float(ch.genEvent.Weight())
        if not math.isfinite(w) or abs(w) >= max_weight or w == 0.0:
            continue
        yield {
            "w": w,
            "muons": _extract_muons_from_tree(ch, is_gen=False),
            "jets": _extract_jets_from_tree(ch),
        }


def build_sps_off_partials_from_events(
    events_iter: Iterable[dict[str, Any]],
    prefilter_totals: dict[str, Any],
    eps_z_by_cut: dict[str, dict[str, float]],
    n_blocks: int = 32,
    jes_closure: dict[str, Any] | None = None,
) -> tuple[list[dict[str, np.ndarray]], dict[str, Any]]:
    """
    Fills `n_blocks` Acc() blocks for detector-level SPS (MPI-OFF) events,
    setting nz_<cut> from exact GEN denominators * eps_Z(cut).
    """
    if n_blocks < 3:
        raise ValueError("n_blocks must be >= 3 for jackknife covariance.")

    accs = [Acc() for _ in range(n_blocks)]
    n_z_rec = 0
    n_ge2_rec = 0

    for idx, ev in enumerate(events_iter):
        z = select_dimuon(ev["muons"])
        if z is None:
            continue
        w = float(ev["w"]) * float(z["mu_sf"])
        if not math.isfinite(w) or w == 0.0:
            continue

        jets_in = apply_jes_closure_to_jets(ev["jets"], jes_closure) if jes_closure else ev["jets"]
        cleaned_jets, sel_jets = clean_and_select_jets(jets_in, z["mu1"], z["mu2"])
        nj = len(sel_jets)
        obs = compute_dps_observables(z, sel_jets) if nj >= 2 else None
        n_above = _n_above_grid(cleaned_jets)

        accs[idx % n_blocks].fill(w, z["ptz"], nj, obs=obs, n_above=n_above, count_z=False)
        n_z_rec += 1
        if nj >= 2:
            n_ge2_rec += 1

    fid_by_cut = prefilter_totals["fid_by_cut"]
    for acc in accs:
        for cname in CUTS:
            slot = fid_by_cut[cname]
            eps = float(eps_z_by_cut[cname]["eps_z"])
            sw = float(slot["sum_w_gen_z_fid"]) * eps / float(n_blocks)
            sw2 = float(slot["sum_w2_gen_z_fid"]) * (eps * eps) / float(n_blocks)
            n_raw = float(slot["n_gen_z_fid"]) * eps / float(n_blocks)
            acc.d[f"nz_{cname}"] = np.array([sw, sw2, n_raw], dtype=float)

    summary = {
        "n_blocks": n_blocks,
        "n_z_rec_in_prefiltered": n_z_rec,
        "n_ge2_rec": n_ge2_rec,
    }
    return [a.d for a in accs], summary


def merge_data_mix_with_sps_off(
    data_mix_npz_path: str | Path,
    sps_off_blocks: Sequence[dict[str, np.ndarray]],
    out_merged_npz_path: str | Path,
) -> Path:
    """Combines Data (on__) & 3-tier Mix (mix__) with detector-level SPS (off__)."""
    src = np.load(str(data_mix_npz_path))
    payload: dict[str, np.ndarray] = {}

    for k in src.files:
        if k.startswith("on__") or k.startswith("mix__") or k.startswith("edge_") or k in ("thr_grid", "cuts_names"):
            payload[k] = src[k]

    sample_keys = sorted(sps_off_blocks[0].keys())
    for k in sample_keys:
        payload[f"off__{k}"] = np.stack([b[k] for b in sps_off_blocks], axis=0)

    out_path = Path(out_merged_npz_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(out_path), **payload)
    return out_path


def accumulate_prl_cumulative(
    events_iter: Iterable[dict[str, Any]],
    pt_grid: Sequence[float] = PRL_PT_GRID,
    cuts: Sequence[tuple[str, float]] = (("cz2", 2.0), ("cz15", 15.0), ("cz10", 10.0), ("incl", np.inf)),
    jes_closure: dict[str, Any] | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """Accumulates cumulative sumw(pT > thr) and sumw2 for PRL Fig. 3 and r_{15/2}."""
    grid = np.asarray(pt_grid, dtype=float)
    acc: dict[str, dict[str, np.ndarray]] = {
        cname: {
            "nz_sumw": np.array([0.0]),
            "nz_sumw2": np.array([0.0]),
            "cum_sumw": np.zeros(len(grid), dtype=float),
            "cum_sumw2": np.zeros(len(grid), dtype=float),
        }
        for cname, _ in cuts
    }
    for ev in events_iter:
        z = select_dimuon(ev["muons"])
        if z is None:
            continue
        w = float(ev["w"]) * float(z["mu_sf"])
        if not math.isfinite(w) or w == 0.0:
            continue
        jets_in = apply_jes_closure_to_jets(ev["jets"], jes_closure) if jes_closure else ev["jets"]
        _, sel_jets = clean_and_select_jets(jets_in, z["mu1"], z["mu2"])
        pts = np.array([float(j["pt"]) for j in sel_jets], dtype=float)
        n_above = np.array([float(np.sum(pts > thr)) for thr in grid], dtype=float)
        w2 = w * w
        for cname, cmax in cuts:
            if z["ptz"] < cmax:
                acc[cname]["nz_sumw"][0] += w
                acc[cname]["nz_sumw2"][0] += w2
                acc[cname]["cum_sumw"] += w * n_above
                acc[cname]["cum_sumw2"] += w2 * (n_above ** 2)
    return acc


def compute_prl_fig3_and_r152(
    data_cum: dict[str, dict[str, np.ndarray]],
    sps_cum: dict[str, dict[str, np.ndarray]],
    eps_z_by_cut: dict[str, dict[str, float]],
    prefilter_totals_1j: dict[str, Any],
    pt_grid: Sequence[float] = PRL_PT_GRID,
) -> dict[str, Any]:
    """Computes <n_jet(pT > pT_min)> for Data, SPS, Pure MPI (Data - SPS), and r_{15/2}."""
    grid = np.asarray(pt_grid, dtype=float)
    fid_1j = prefilter_totals_1j["fid_by_cut"]
    per_cut: dict[str, dict[str, list[float]]] = {}

    for cname in ("cz2", "cz15", "cz10", "incl"):
        if cname not in data_cum or cname not in sps_cum:
            continue
        nz_d = float(data_cum[cname]["nz_sumw"][0])
        nz_d2 = float(data_cum[cname]["nz_sumw2"][0])
        y_d = data_cum[cname]["cum_sumw"] / nz_d if nz_d > 0 else np.zeros_like(grid)
        e_d = np.sqrt(np.clip(data_cum[cname]["cum_sumw2"], 0.0, None)) / nz_d if nz_d > 0 else np.zeros_like(grid)

        eps = float(eps_z_by_cut[cname]["eps_z"])
        nz_s = float(fid_1j[cname]["sum_w_gen_z_fid"]) * eps
        y_s = sps_cum[cname]["cum_sumw"] / nz_s if nz_s > 0 else np.zeros_like(grid)
        e_s = np.sqrt(np.clip(sps_cum[cname]["cum_sumw2"], 0.0, None)) / nz_s if nz_s > 0 else np.zeros_like(grid)

        y_pure = y_d - y_s
        e_pure = np.sqrt(e_d ** 2 + e_s ** 2)
        per_cut[cname] = {
            "nz_data": float(nz_d),
            "nz_data_err": float(math.sqrt(max(0.0, nz_d2))),
            "nz_sps_eff": float(nz_s),
            "y_data": [float(v) for v in y_d],
            "e_data": [float(v) for v in e_d],
            "y_sps": [float(v) for v in y_s],
            "e_sps": [float(v) for v in e_s],
            "y_pure": [float(v) for v in y_pure],
            "e_pure": [float(v) for v in e_pure],
        }

    p2 = np.asarray(per_cut["cz2"]["y_pure"], dtype=float)
    ep2 = np.asarray(per_cut["cz2"]["e_pure"], dtype=float)
    p15 = np.asarray(per_cut["cz15"]["y_pure"], dtype=float)
    ep15 = np.asarray(per_cut["cz15"]["e_pure"], dtype=float)

    r152 = np.full_like(grid, np.nan, dtype=float)
    er152 = np.full_like(grid, np.nan, dtype=float)
    valid = (p15 > 0.0) & (p2 > 0.0)
    r152[valid] = p2[valid] / p15[valid]
    er152[valid] = r152[valid] * np.sqrt((ep2[valid] / p2[valid]) ** 2 + (ep15[valid] / p15[valid]) ** 2)

    fit_mask = valid & (grid >= 20.0) & (grid <= 45.0) & np.isfinite(er152) & (er152 > 0.0)
    if np.any(fit_mask):
        wts = 1.0 / (er152[fit_mask] ** 2)
        r_avg = float(np.sum(wts * r152[fit_mask]) / np.sum(wts))
        er_avg = float(math.sqrt(1.0 / np.sum(wts)))
    else:
        r_avg, er_avg = float("nan"), float("nan")

    return {
        "pt_grid": [float(v) for v in grid],
        "per_cut": per_cut,
        "r152": [None if not math.isfinite(v) else float(v) for v in r152],
        "er152": [None if not math.isfinite(v) else float(v) for v in er152],
        "r152_avg_20_45": None if not math.isfinite(r_avg) else float(r_avg),
        "er152_avg_20_45": None if not math.isfinite(er_avg) else float(er_avg),
    }


def fit_model_a_2param(
    merged_npz: str | Path,
    cuts: Sequence[str] = ("cz20", "cz10", "cz5"),
    sels: Sequence[str] = ("eq2", "ge2"),
    obs_list: Sequence[str] = ("dptrel", "ds", "dphijj"),
) -> dict[str, dict[str, Any]]:
    """2-parameter Model A fit: r_Data(bin) = A * r_SPS(bin) + g * f0 * T(bin)."""
    from scipy.optimize import minimize
    from scipy.stats import chi2 as chi2dist
    from analysis.dps_template_fit.src.fit_fdps import (
        Jobs,
        get_cov,
        mk_rate,
        mk_rate_with_f0,
        solve_chi2,
    )

    d = np.load(str(merged_npz))
    on, sp, mx = Jobs(d, "on"), Jobs(d, "off"), Jobs(d, "mix")
    out: dict[str, dict[str, Any]] = {}

    for sel in sels:
        for cut in cuts:
            for obs in obs_list:
                fr_j, fbr_j = mk_rate_with_f0([obs], sel, cut)
                zon, cz_on = get_cov(on, fr_j, fbr_j, "on")
                ron, f0 = zon[:-1], float(zon[-1])
                fr, fbr = mk_rate([obs], sel, cut)
                rsp, cr_sp = get_cov(sp, fr, fbr, "off")
                ft, fbt = mk_rate([obs], sel, cut, norm="nz0")
                tv, ct = get_cov(mx, ft, fbt, "mix")

                nb = len(ron)
                eye_nb = np.eye(nb, dtype=float)
                ndof = max(1, nb - 2)

                def chi2_ag(par: Sequence[float]) -> float:
                    a_val, g_val = float(par[0]), float(par[1])
                    if a_val < 0.0 or g_val < 0.0:
                        return 1e30
                    res = ron - a_val * rsp - g_val * f0 * tv
                    j_on = np.hstack([eye_nb, (-g_val * tv)[:, None]])
                    c_tot = j_on @ cz_on @ j_on.T + (a_val * a_val) * cr_sp + ((g_val * f0) ** 2) * ct
                    return solve_chi2(res, c_tot)

                u_sum = float(f0 * tv.sum())
                g0 = max(1e-4, float((ron.sum() - 0.85 * rsp.sum()) / u_sum)) if u_sum > 0.0 else 0.05
                opt = minimize(chi2_ag, [0.85, g0], bounds=[(0.0, 2.5), (0.0, 2.0)], method="L-BFGS-B")
                a0, g_opt = float(opt.x[0]), float(opt.x[1])
                c2_min = float(opt.fun)

                ha = 1e-4
                hg = max(1e-6, 1e-3 * max(g_opt, 1e-3))
                ea, eg = 0.0, float("nan")
                if a0 > 1e-4:
                    hess = np.zeros((2, 2), dtype=float)
                    hess[0, 0] = (chi2_ag([a0 + ha, g_opt]) - 2.0 * c2_min + chi2_ag([a0 - ha, g_opt])) / (ha * ha)
                    hess[1, 1] = (chi2_ag([a0, g_opt + hg]) - 2.0 * c2_min + chi2_ag([a0, g_opt - hg])) / (hg * hg)
                    hess[0, 1] = hess[1, 0] = (
                        chi2_ag([a0 + ha, g_opt + hg])
                        - chi2_ag([a0 + ha, g_opt - hg])
                        - chi2_ag([a0 - ha, g_opt + hg])
                        + chi2_ag([a0 - ha, g_opt - hg])
                    ) / (4.0 * ha * hg)
                    try:
                        cov = np.linalg.inv(0.5 * hess)
                        ea = float(np.sqrt(max(0.0, cov[0, 0])))
                        eg = float(np.sqrt(max(0.0, cov[1, 1])))
                    except np.linalg.LinAlgError:
                        ea, eg = 0.0, float("nan")
                if not math.isfinite(eg):
                    d2g = (chi2_ag([a0, g_opt + hg]) - 2.0 * c2_min + chi2_ag([a0, max(0.0, g_opt - hg)])) / (hg * hg)
                    eg = float(math.sqrt(2.0 / d2g)) if d2g > 0.0 else 0.0

                seff = (1.0 / g_opt) if g_opt > 0.0 else float("inf")
                seff_err = (eg / (g_opt * g_opt)) if (g_opt > 0.0 and math.isfinite(eg)) else 0.0
                ron_sum = float(ron.sum())
                fdps = (g_opt * u_sum / ron_sum) if ron_sum > 0.0 else 0.0

                out[f"{cut}_{sel}_{obs}"] = {
                    "A": float(a0),
                    "A_err": float(ea),
                    "g": float(g_opt),
                    "g_err": float(eg),
                    "sigma_eff": float(seff),
                    "sigma_eff_err": float(seff_err),
                    "f_dps": float(fdps),
                    "chi2": float(c2_min),
                    "ndof": int(ndof),
                    "p": float(chi2dist.sf(c2_min, ndof)),
                }
    return out


def run_fit_fdps_suite(
    merged_npz: str | Path,
    outdir: str | Path,
    cuts: Sequence[str] = ("cz20", "cz10", "cz5"),
    sels: Sequence[str] = ("eq2", "ge2"),
) -> dict[str, Any]:
    """Runs fit_fdps.py on `merged_npz` across cuts and selections, plus Model A 2-param fit."""
    out_path = Path(outdir)
    fit_dir = out_path / "fits"
    fit_dir.mkdir(parents=True, exist_ok=True)
    fit_script = str(Path(_REPO_ROOT) / "analysis" / "dps_template_fit" / "src" / "fit_fdps.py")

    results: dict[str, Any] = {}
    for sel in sels:
        for cut in cuts:
            for obs in ("dptrel", "ds", "dphijj"):
                sub = fit_dir / f"{cut}_{sel}_{obs}"
                sub.mkdir(parents=True, exist_ok=True)
                cmd = [
                    sys.executable,
                    fit_script,
                    str(merged_npz),
                    "--cut",
                    cut,
                    "--sel",
                    sel,
                    "--obs",
                    obs,
                    "--outdir",
                    str(sub),
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                if proc.returncode != 0:
                    raise RuntimeError(f"fit_fdps.py failed ({cut}/{sel}/{obs}):\n{proc.stderr}\n{proc.stdout}")
                res_json = sub / f"fit_v3_results_{cut}_{sel}.json"
                results[f"{cut}_{sel}_{obs}"] = json.loads(res_json.read_text(encoding="utf-8"))[0]

        # Combined shape fit using all 3 observables
        sub_all = fit_dir / f"all3_{sel}"
        sub_all.mkdir(parents=True, exist_ok=True)
        for cut in cuts:
            cmd = [
                sys.executable,
                fit_script,
                str(merged_npz),
                "--cut",
                cut,
                "--sel",
                sel,
                "--obs",
                "dptrel",
                "ds",
                "dphijj",
                "--outdir",
                str(sub_all),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode == 0:
                res_json = sub_all / f"fit_v3_results_{cut}_{sel}.json"
                results[f"{cut}_{sel}_all3"] = json.loads(res_json.read_text(encoding="utf-8"))[0]

    model_a_res = fit_model_a_2param(merged_npz, cuts=cuts, sels=sels)
    for k, ma in model_a_res.items():
        if k in results:
            results[k]["model_a"] = ma

    (out_path / "data_sps_fit_summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


def _fval(x: Any, default: float = float("nan")) -> float:
    if x is None:
        return default
    v = float(x)
    return v if math.isfinite(v) else default


def _sigma_eff_and_errs(slot: dict[str, Any], method: str) -> tuple[float, float, float]:
    """Extracts (sigma_eff_mb, err_lo_mb, err_hi_mb) from fit_fdps.py JSON slot."""
    if not slot:
        if method == "model_a":
        s = _fval(slot.get("sigma_eff"))
        e = _fval(slot.get("sigma_eff_err"), 0.0)
        return s, max(0.0, e), max(0.0, e)
    return float("nan"), 0.0, 0.0
    if method == "integral":
        s = _fval(slot.get("sigma_eff"))
        e = _fval(slot.get("err"), 0.0)
        return s, e, e
    if method == "rate_fit":
        g = _fval(slot.get("g"))
        el = _fval(slot.get("el"), 0.0)
        eh = _fval(slot.get("eh"), 0.0)
        if not math.isfinite(g) or g <= 0.0:
            if method == "model_a":
        s = _fval(slot.get("sigma_eff"))
        e = _fval(slot.get("sigma_eff_err"), 0.0)
        return s, max(0.0, e), max(0.0, e)
    return float("nan"), 0.0, 0.0
        s = 1.0 / g
        sdn = (s - 1.0 / (g + eh)) if (math.isfinite(eh) and eh > 0.0) else 0.0
        sup = (1.0 / (g - el) - s) if (math.isfinite(el) and 0.0 < el < g) else 0.0
        return s, max(0.0, sdn), max(0.0, sup)
    if method == "shape_fit":
        s = _fval(slot.get("sigma_eff_approx"))
        f = _fval(slot.get("f"))
        el = _fval(slot.get("el"), 0.0)
        eh = _fval(slot.get("eh"), 0.0)
        if not math.isfinite(s) or not math.isfinite(f) or f <= 0.0:
            if method == "model_a":
        s = _fval(slot.get("sigma_eff"))
        e = _fval(slot.get("sigma_eff_err"), 0.0)
        return s, max(0.0, e), max(0.0, e)
    return float("nan"), 0.0, 0.0
        sdn = s * eh / f if math.isfinite(eh) and eh > 0.0 else 0.0
        sup = s * el / f if math.isfinite(el) and el > 0.0 else 0.0
        return s, max(0.0, sdn), max(0.0, sup)
    if method == "model_a":
        s = _fval(slot.get("sigma_eff"))
        e = _fval(slot.get("sigma_eff_err"), 0.0)
        return s, max(0.0, e), max(0.0, e)
    return float("nan"), 0.0, 0.0


def _cms_header(ax: Any, lumi_label: str = r"219 $\mathrm{pb}^{-1}$ (13 TeV)") -> None:
    ax.text(0.0, 1.02, r"$\mathbf{CMS}\ \mathit{Work\ in\ Progress}$", transform=ax.transAxes, fontsize=11, va="bottom", ha="left")
    ax.text(1.0, 1.02, lumi_label, transform=ax.transAxes, fontsize=10, va="bottom", ha="right")


def generate_data_sps_plots(
    merged_npz: str | Path,
    fit_summary: dict[str, Any],
    prl_res: dict[str, Any],
    outdir: str | Path,
    jes_closure: dict[str, Any] | None = None,
) -> list[Path]:
    """Generates CMS Work in Progress plots for post-fit rates, sigma_eff, Fig. 3, and r_{15/2}."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_dir = Path(outdir) / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    d = np.load(str(merged_npz))
    nz_on = {c: float(np.sum(d[f"on__nz_{c}"][:, 0])) for c in ("cz20", "cz10", "cz5")}
    nz_sps = {c: float(np.sum(d[f"off__nz_{c}"][:, 0])) for c in ("cz20", "cz10", "cz5")}
    nz0_on = {c: float(np.sum(d[f"on__nj_{c}"][:, 0, 0])) for c in ("cz20", "cz10", "cz5")}
    nz0_mix = {c: float(np.sum(d[f"mix__nz0_{c}"][:, 0])) for c in ("cz20", "cz10", "cz5")}

    obs_labels = {
        "dptrel": r"$\Delta p_T^{\mathrm{rel}}$",
        "ds": r"$\Delta S$ [rad]",
        "dphijj": r"$\Delta\phi_{jj}$ [rad]",
    }

    # 1) Post-fit rate_B plots for cz10 (eq2 & ge2) across observables
    for sel in ("eq2", "ge2"):
        for obs in ("dptrel", "ds", "dphijj"):
            key = f"cz10_{sel}_{obs}"
            if key not in fit_summary:
                continue
            rf = fit_summary[key]["rate_fit"]
            g = float(rf["g"])
            seff, sdn, sup = _sigma_eff_and_errs(rf, "rate_fit")
            fdps = float(rf["f_dps"])
            chi2_val = _fval(rf.get("chi2"), 0.0)
            ndof_val = int(rf.get("ndof", 0) or 0)
            edges = np.asarray(d[f"edge_{obs}"], dtype=float)
            ctr = 0.5 * (edges[:-1] + edges[1:])

            h_on = np.sum(d[f"on__h_{obs}_{sel}_cz10"][:, 0, 1:-1], axis=0) / nz_on["cz10"]
            e_on = np.sqrt(np.clip(np.sum(d[f"on__h_{obs}_{sel}_cz10"][:, 1, 1:-1], axis=0), 0.0, None)) / nz_on["cz10"]
            h_sps = np.sum(d[f"off__h_{obs}_{sel}_cz10"][:, 0, 1:-1], axis=0) / nz_sps["cz10"]
            f0 = nz0_on["cz10"] / nz_on["cz10"]
            h_mix_u = np.sum(d[f"mix__h_{obs}_{sel}_cz10"][:, 0, 1:-1], axis=0) / nz0_mix["cz10"]
            h_dps = g * f0 * h_mix_u
            h_tot = h_sps + h_dps

            fig, (ax, axr) = plt.subplots(2, 1, figsize=(6.8, 6.2), sharex=True, gridspec_kw={"height_ratios": [3, 1]}, constrained_layout=True)
            _cms_header(ax)
            ax.bar(ctr, h_sps, width=np.diff(edges), align="center", alpha=0.45, color="C0", label="SPS FullSim (MPI-OFF)")
            ax.bar(ctr, h_dps, width=np.diff(edges), bottom=h_sps, align="center", alpha=0.45, color="C4", label=r"DPS 3-tier Mix ($g\cdot f_0 T$)")
            ax.step(edges, np.append(h_tot, h_tot[-1]), where="post", color="C3", lw=1.8, label="Post-fit Total (SPS + DPS)")
            ax.errorbar(ctr, h_on, yerr=e_on, fmt="ko", ms=4.5, label="Data Run 2017H")
            ax.set_ylabel("Event rate per $Z$ boson")
            ax.set_ylim(0.0, max(float(np.max(h_on + e_on)), float(np.max(h_tot))) * 1.45)
            ax.legend(frameon=False, fontsize=8.5, loc="upper left")
            ax.text(
                0.97, 0.95,
                f"$p_T^Z < 10$ GeV, {sel}\n" + _CMS_CUTS_TEXT + f"\n$\\sigma_{{\\mathrm{{eff}}}} = {seff:.1f}^{{+{sup:.1f}}}_{{-{sdn:.1f}}}\\ \\mathrm{{mb}},\\ f_{{\\mathrm{{DPS}}}} = {100.0*fdps:.1f}\\%$\n$\\chi^2/\\mathrm{{ndof}} = {chi2_val:.1f}/{ndof_val}$",
                transform=ax.transAxes, ha="right", va="top", fontsize=8.0,
            )

            with np.errstate(divide="ignore", invalid="ignore"):
                rat = np.where(h_tot > 0, h_on / h_tot, np.nan)
                erat = np.where(h_tot > 0, e_on / h_tot, np.nan)
            axr.errorbar(ctr, rat, yerr=erat, fmt="ko", ms=4.0)
            axr.axhline(1.0, color="gray", ls="--", lw=1.0)
            axr.set_ylim(0.4, 1.6)
            axr.set_ylabel("Data / Fit")
            axr.set_xlabel(obs_labels[obs])

            out_png = plot_dir / f"data_sps_postfit_{obs}_{sel}_cz10.png"
            fig.savefig(str(out_png), dpi=150)
            plt.close(fig)
            saved.append(out_png)

    # 2) Summary of extracted sigma_eff across cuts & methods
    fig, ax = plt.subplots(figsize=(7.4, 4.9), constrained_layout=True)
    _cms_header(ax)
    cuts_plot = ["cz20", "cz10", "cz5"]
    x_base = np.arange(len(cuts_plot), dtype=float)
    methods = [
        ("integral", "Integral (total rate)", -0.24, "C0", "s"),
        ("rate_fit", r"rate_B ($\Delta S$, $A=1$)", -0.08, "C3", "o"),
        ("model_a", r"Model A ($\Delta S$, $A$ free)", 0.08, "C1", "D"),
        ("shape_fit", "Shape (3 obs.)", 0.24, "C2", "^"),
    ]
    for mkey, mlab, dx, col, mk in methods:
        ys_list, el_list, eh_list = [], [], []
        for c in cuts_plot:
            k = f"{c}_eq2_all3" if mkey == "shape_fit" else f"{c}_eq2_ds"
            slot = fit_summary.get(k, {}).get(mkey, {})
            val, sdn, sup = _sigma_eff_and_errs(slot, mkey)
            ys_list.append(val)
            el_list.append(sdn)
            eh_list.append(sup)
        ys_arr = np.asarray(ys_list, dtype=float)
        el_arr = np.asarray(el_list, dtype=float)
        eh_arr = np.asarray(eh_list, dtype=float)
        ok = np.isfinite(ys_arr)
        if np.any(ok):
            ax.errorbar(x_base[ok] + dx, ys_arr[ok], yerr=[el_arr[ok], eh_arr[ok]], fmt=mk, color=col, ms=6.2, capsize=3, label=mlab)
    ax.axhspan(10.0, 20.0, color="gray", alpha=0.15, label="CMS/ATLAS typical (10–20 mb)")
    ax.set_xticks(x_base)
    ax.set_xticklabels([r"$p_T^Z < 20$", r"$p_T^Z < 10$", r"$p_T^Z < 5$"])
    ax.set_ylabel(r"$\sigma_{\mathrm{eff}}$ [mb]")
    ax.set_ylim(0.0, 40.0)
    ax.legend(frameon=False, fontsize=8.3, loc="upper right")
    cjes_note = "\n" + r"SPS corrected by $c_{\mathrm{JES}}(|y|,p_T)$" if (jes_closure and jes_closure.get("bins")) else ""
    ax.text(0.03, 0.95, "==2 jets selection\n" + _CMS_CUTS_TEXT + cjes_note, transform=ax.transAxes, va="top", fontsize=8.0)
    out_seff = plot_dir / "data_sigma_eff_summary.png"
    fig.savefig(str(out_seff), dpi=150)
    plt.close(fig)
    saved.append(out_seff)

    # 2b) 2D MC-truth JES closure validation plot (when closure table is present)
    if jes_closure and jes_closure.get("bins"):
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True, constrained_layout=True)
        ybins_plot = [(0.0, 1.3, r"Barrel ($|y_j| < 1.3$)"), (1.3, 2.0, r"Endcap ($1.3 \leq |y_j| < 2.0$)")]
        for ax, (ylo, yhi, ytitle) in zip(axes, ybins_plot):
            _cms_header(ax)
            sub_bins = sorted(
                [b for b in jes_closure["bins"] if abs(float(b["y_lo"]) - ylo) < 1e-6 and abs(float(b["y_hi"]) - yhi) < 1e-6],
                key=lambda b: float(b["pt_lo"]),
            )
            if not sub_bins:
                continue
            pt_ctr = np.array([0.5 * (float(b["pt_lo"]) + min(float(b["pt_hi"]), 120.0)) for b in sub_bins])
            r_mc = np.array([float(b["med_mc"]) for b in sub_bins])
            r_sp_raw = np.array([float(b["med_sps"]) for b in sub_bins])
            c_vals = np.array([float(b["c_jes"]) for b in sub_bins])
            r_sp_cls = r_sp_raw * c_vals
            ax.plot(pt_ctr, r_mc, "ko-", ms=5.5, label=r"MC ON (`M6_jer`)")
            ax.plot(pt_ctr, r_sp_raw, "C3s--", ms=5.0, label="SPS raw (before $c_{\\mathrm{JES}}$)")
            ax.plot(pt_ctr, r_sp_cls, "C0^:", ms=5.5, label="SPS closed (after $c_{\\mathrm{JES}}$)")
            for xv, yv, cv in zip(pt_ctr, r_sp_raw, c_vals):
                ax.text(xv, yv + 0.008, f"{cv:.3f}", ha="center", va="bottom", fontsize=7.5, color="C3")
            ax.axhline(1.0, color="gray", ls="--", lw=1.0)
            ax.set_xlabel(r"$p_{T}^{\mathrm{gen}}$ [GeV]")
            ax.set_ylim(0.92, 1.13)
            ax.text(0.04, 0.94, ytitle, transform=ax.transAxes, va="top", fontsize=9.0, fontweight="bold")
            ax.legend(frameon=False, fontsize=8.0, loc="lower left")
        axes[0].set_ylabel(r"Median $p_T^{\mathrm{reco}} / p_T^{\mathrm{gen}}$")
        out_jes = plot_dir / "data_sps_jes_closure.png"
        fig.savefig(str(out_jes), dpi=150)
        plt.close(fig)
        saved.append(out_jes)

    # 3) PRL Fig. 3 cumulative <n_jet> with SPS subtraction (cz2 and cz15)
    grid = np.asarray(prl_res["pt_grid"], dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.8), sharey=True, constrained_layout=True)
    for idx, (cname, title_lbl) in enumerate([("cz2", r"$p_T^Z < 2\ \mathrm{GeV}$"), ("cz15", r"$p_T^Z < 15\ \mathrm{GeV}$")]):
        ax = axes[idx]
        _cms_header(ax)
        pc = prl_res["per_cut"][cname]
        yd = np.asarray(pc["y_data"], dtype=float)
        ed = np.asarray(pc["e_data"], dtype=float)
        ys_sps = np.asarray(pc["y_sps"], dtype=float)
        yp = np.asarray(pc["y_pure"], dtype=float)
        ep = np.asarray(pc["e_pure"], dtype=float)
        ax.errorbar(grid[yd > 0], yd[yd > 0], yerr=ed[yd > 0], fmt="ko", ms=4.5, label="Data Run 2017H")
        ax.step(grid, np.where(ys_sps > 0, ys_sps, np.nan), where="mid", color="C0", lw=2.0, ls="--", label="SPS FullSim (MPI-OFF)")
        pos_p = yp > 0
        if np.any(pos_p):
            ax.errorbar(grid[pos_p], yp[pos_p], yerr=ep[pos_p], fmt="rs", ms=4.2, label="Data - SPS (Pure MPI)")
        ax.set_yscale("log")
        ax.set_xlabel(r"$p_{T,j}^{\min}$ [GeV]")
        if idx == 0:
            ax.set_ylabel(r"$\langle n_{\mathrm{jet}}(p_T > p_T^{\min}, |y|<2.0)\rangle$")
        ax.text(0.96, 0.95, title_lbl + "\n" + _CMS_CUTS_TEXT, transform=ax.transAxes, ha="right", va="top", fontsize=7.8)
        ax.legend(frameon=False, fontsize=8.0, loc="lower left")
    out_fig3 = plot_dir / "data_prl_fig3_sps_subtraction.png"
    fig.savefig(str(out_fig3), dpi=150)
    plt.close(fig)
    saved.append(out_fig3)

    # 4) True SPS-subtracted r_{15/2}
    r_vals = np.array([np.nan if v is None else float(v) for v in prl_res["r152"]], dtype=float)
    r_errs = np.array([np.nan if v is None else float(v) for v in prl_res["er152"]], dtype=float)
    fig, ax = plt.subplots(figsize=(6.8, 4.8), constrained_layout=True)
    _cms_header(ax)
    mask = np.isfinite(r_vals)
    ax.errorbar(grid[mask], r_vals[mask], yerr=r_errs[mask], fmt="ko", ms=5.0, label=r"$(n_{\mathrm{Data}}-n_{\mathrm{SPS}})_{p_T^Z<2} / (n_{\mathrm{Data}}-n_{\mathrm{SPS}})_{p_T^Z<15}$")
    ax.axhline(1.0, color="C4", ls="--", lw=1.6, label="Pure DPS expectation ($r_{15/2}=1$)")
    r_avg = prl_res.get("r152_avg_20_45")
    er_avg = prl_res.get("er152_avg_20_45")
    if r_avg is not None and er_avg is not None:
        ax.axhspan(r_avg - er_avg, r_avg + er_avg, color="C3", alpha=0.18, label=rf"GLS [20,45] GeV: ${r_avg:.2f} \pm {er_avg:.2f}$")
    ax.set_xlabel(r"$p_{T,j}^{\min}$ [GeV]")
    ax.set_ylabel(r"$r_{15/2}(p_T^{\min})$ (SPS-subtracted)")
    ax.set_ylim(0.0, 2.0)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.text(0.97, 0.95, _CMS_CUTS_TEXT, transform=ax.transAxes, ha="right", va="top", fontsize=8.0)
    out_r152 = plot_dir / "data_prl_r152_sps_subtracted.png"
    fig.savefig(str(out_r152), dpi=150)
    plt.close(fig)
    saved.append(out_r152)

    return saved


def print_measurement_summary(outdir: str | Path) -> None:
    """Prints full measurement summary from saved JSON/NPZ outputs."""
    out = Path(outdir)
    jes_path = out / "sps_jes_closure.json"
    if jes_path.exists():
        jes = json.loads(jes_path.read_text(encoding="utf-8"))
        print("=== 0) MC-truth JES closure c_JES (M6_jer / SPS) ===")
        for b in jes.get("bins", []):
            print(
                f"  |y|=[{b['y_lo']:.1f},{b['y_hi']:.1f}) pT=[{b['pt_lo']:.0f},{b['pt_hi']:.0f}): "
                f"MC={b['med_mc']:.4f} SPS={b['med_sps']:.4f} -> c_JES={b['c_jes']:.4f}"
            )
        print("")

    eps = json.loads((out / "eps_z_reco_gen.json").read_text(encoding="utf-8"))
    print("=== 1) eps_Z (RECO/GEN) in M6_jer ===")
    for c, v in eps.items():
        print(f"  {c:4s}: eps_Z = {v['eps_z']:.4f} +/- {v['eps_z_err']:.4f}")

    z = np.load(str(out / "merged_data_sps_fit.npz"))
    print("\n=== 2) Per-Z rates: Data vs SPS FullSim (MPI-OFF) vs Mix ===")
    for c in ("cz20", "cz10", "cz5", "cz2"):
        dnz = float(np.sum(z[f"on__nz_{c}"][:, 0]))
        snz = float(np.sum(z[f"off__nz_{c}"][:, 0]))
        mnz0 = float(np.sum(z[f"mix__nz0_{c}"][:, 0]))
        f0 = float(np.sum(z[f"on__nj_{c}"][:, 0, 0])) / dnz if dnz > 0 else 0.0
        for sel, sl in (("eq2", slice(2, 3)), ("ge2", slice(2, None))):
            r_on = float(np.sum(z[f"on__nj_{c}"][:, 0, sl])) / dnz if dnz > 0 else 0.0
            r_sp = float(np.sum(z[f"off__nj_{c}"][:, 0, sl])) / snz if snz > 0 else 0.0
            t_mb = float(np.sum(z[f"mix__nj_{c}"][:, 0, sl])) / mnz0 if mnz0 > 0 else 0.0
            frac = 100.0 * (r_on - r_sp) / r_on if r_on > 0 else 0.0
            print(f"  {c:4s} {sel}: r_Data={r_on:.5f} | r_SPS={r_sp:.5f} | (Data-SPS)/Data={frac:5.1f}% | f0={f0:.3f} | T={t_mb:.4f} mb")

    def _fmt(v: Any, scale: float = 1.0) -> str:
        if v is None:
            return "nan"
        fv = float(v) * scale
        return f"{fv:.2f}" if math.isfinite(fv) else "nan"

    fs = json.loads((out / "data_sps_fit_summary.json").read_text(encoding="utf-8"))
    print("\n=== 3) fit_fdps.py results (Real Run 2017H Data) ===")
    for k in sorted(fs.keys()):
        r = fs[k]
        rf, it, sf, ma = r.get("rate_fit", {}), r.get("integral", {}), r.get("shape_fit", {}), r.get("model_a", {})
        rs, rdn, rup = _sigma_eff_and_errs(rf, "rate_fit")
        is_, idn, _ = _sigma_eff_and_errs(it, "integral")
        ss, sdn, sup = _sigma_eff_and_errs(sf, "shape_fit")
        ms, mdn, _ = _sigma_eff_and_errs(ma, "model_a")
        ma_str = (
            f" | modA: A={_fmt(ma.get('A'))}+/-{_fmt(ma.get('A_err'))} f={_fmt(ma.get('f_dps'), 100)}% "
            f"seff={_fmt(ms)}+/-{_fmt(mdn)} chi2={_fmt(ma.get('chi2'))}/{ma.get('ndof', 0)}"
            if ma
            else ""
        )
        print(
            f"  {k:16s} | rate_B: f={_fmt(rf.get('f_dps'), 100)}% seff={_fmt(rs)} (-{_fmt(rdn)}/+{_fmt(rup)}) chi2={_fmt(rf.get('chi2'))}/{rf.get('ndof', 0)} | "
            f"int: seff={_fmt(is_)}+/-{_fmt(idn)} | "
            f"shape: f={_fmt(sf.get('f'), 100)}% seff={_fmt(ss)} (-{_fmt(sdn)}/+{_fmt(sup)}) chi2={_fmt(sf.get('chi2'))}/{sf.get('ndof', 0)}{ma_str}"
        )

    prl = json.loads((out / "prl_r152_sps_subtracted.json").read_text(encoding="utf-8"))
    print("\n=== 4) PRL Fig. 3 & SPS-subtracted r_{15/2} ===")
    print(f"  GLS [20..45 GeV]: r_15/2 = {prl['r152_avg_20_45']} +/- {prl['er152_avg_20_45']}")
    for pt, r, er, y2d, y2s, y15d, y15s in zip(
        prl["pt_grid"], prl["r152"], prl["er152"],
        prl["per_cut"]["cz2"]["y_data"], prl["per_cut"]["cz2"]["y_sps"],
        prl["per_cut"]["cz15"]["y_data"], prl["per_cut"]["cz15"]["y_sps"],
    ):
        rs = f"{r:.3f} +/- {er:.3f}" if (r is not None and er is not None) else "N/A"
        print(f"  pT>{pt:4.0f} | cz2: Data={y2d:.4f} SPS={y2s:.4f} pure={y2d-y2s:.4f} | cz15: Data={y15d:.4f} SPS={y15s:.4f} pure={y15d-y15s:.4f} | r15/2={rs}")


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Real-data detector-level SPS fit & r_{15/2} extraction.")
    ap.add_argument("--data-mix-npz", default=None, help="merged_data_3tier_mix.npz")
    ap.add_argument("--data-z-dir", default=None, help="D7_z_all ROOT directory (for PRL Fig. 3 / r_{15/2})")
    ap.add_argument("--mc-on-dir", default=None, help="M6_jer ROOT directory (for eps_Z)")
    ap.add_argument("--sps-2j-dir", default=None, help="SPS_sps_2j/S7_jer ROOT directory")
    ap.add_argument("--sps-2j-meta", default=None, help="SPS_sps_2j/sps_prefilter_totals_matched.json")
    ap.add_argument("--sps-1j-dir", default=None, help="SPS_sps_1j/S7_jer ROOT directory")
    ap.add_argument("--sps-1j-meta", default=None, help="SPS_sps_1j/sps_prefilter_totals_matched.json")
    ap.add_argument("--outdir", required=True, help="Output directory for merged .npz, JSON fits, and plots")
    ap.add_argument("--n-blocks", type=int, default=32, help="Number of jackknife blocks for SPS off__")
    ap.add_argument("--max-weight", type=float, default=1e7, help="DECISION-007 weight guard")
    ap.add_argument("--eps-z-json", default="", help="Optional cached eps_Z JSON path")
    ap.add_argument("--jes-closure-json", default="", help="Optional cached sps_jes_closure.json path")
    ap.add_argument("--no-jes-closure", action="store_true", help="Disable 2D MC-truth JES closure on SPS jets")
    ap.add_argument("--replot-only", action="store_true", help="Regenerate plots and print summary from --outdir")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    if args.replot_only:
        merged_npz = outdir / "merged_data_sps_fit.npz"
        fit_summary_path = outdir / "data_sps_fit_summary.json"
        fit_summary = json.loads(fit_summary_path.read_text(encoding="utf-8"))
        if any("model_a" not in v for k, v in fit_summary.items() if not k.endswith("_all3")):
            ma_res = fit_model_a_2param(merged_npz)
            for k, ma in ma_res.items():
                if k in fit_summary:
                    fit_summary[k]["model_a"] = ma
            fit_summary_path.write_text(json.dumps(fit_summary, indent=2) + "\n", encoding="utf-8")
        prl_res = json.loads((outdir / "prl_r152_sps_subtracted.json").read_text(encoding="utf-8"))
        jes_cache = Path(args.jes_closure_json) if args.jes_closure_json else (outdir / "sps_jes_closure.json")
        jes_closure = json.loads(jes_cache.read_text(encoding="utf-8")) if (not args.no_jes_closure and jes_cache.exists()) else None
        saved_plots = generate_data_sps_plots(merged_npz, fit_summary, prl_res, outdir, jes_closure=jes_closure)
        print(f"Replotted {len(saved_plots)} plots to {outdir / 'plots'}")
        print_measurement_summary(outdir)
        return 0

    for req_arg in ("data_mix_npz", "data_z_dir", "mc_on_dir", "sps_2j_dir", "sps_2j_meta", "sps_1j_dir", "sps_1j_meta"):
        if not getattr(args, req_arg):
            raise SystemExit(f"ERRO: --{req_arg.replace('_', '-')} e obrigatorio sem --replot-only.")

    eps_cache = Path(args.eps_z_json) if args.eps_z_json else (outdir / "eps_z_reco_gen.json")
    if eps_cache.exists():
        eps_z = json.loads(eps_cache.read_text(encoding="utf-8"))
        print(f"Loaded cached eps_Z from {eps_cache}")
    else:
        print(f"Measuring eps_Z(RECO/GEN) from {args.mc_on_dir} ...")
        eps_z = measure_z_reco_gen_efficiency(args.mc_on_dir, max_weight=args.max_weight)
        eps_cache.write_text(json.dumps(eps_z, indent=2) + "\n", encoding="utf-8")

    jes_closure: dict[str, Any] | None = None
    if not args.no_jes_closure:
        jes_cache = Path(args.jes_closure_json) if args.jes_closure_json else (outdir / "sps_jes_closure.json")
        if jes_cache.exists():
            jes_closure = json.loads(jes_cache.read_text(encoding="utf-8"))
            print(f"Loaded cached c_JES closure from {jes_cache}")
        else:
            print(f"Measuring 2D MC-truth JES closure c_JES ({args.mc_on_dir} vs {args.sps_2j_dir}) ...")
            jes_closure = measure_sps_jes_closure(args.mc_on_dir, args.sps_2j_dir)
            jes_cache.write_text(json.dumps(jes_closure, indent=2) + "\n", encoding="utf-8")

    meta_2j = json.loads(Path(args.sps_2j_meta).read_text(encoding="utf-8"))
    meta_1j = json.loads(Path(args.sps_1j_meta).read_text(encoding="utf-8"))

    print(f"Building SPS off__ blocks from {args.sps_2j_dir} ...")
    sps_blocks, sps_summary = build_sps_off_partials_from_events(
        iter_das_reco_events(args.sps_2j_dir, max_weight=args.max_weight, is_mc=True),
        prefilter_totals=meta_2j,
        eps_z_by_cut=eps_z,
        n_blocks=args.n_blocks,
        jes_closure=jes_closure,
    )
    print(f"  SPS off__ built: {sps_summary}")

    merged_npz = merge_data_mix_with_sps_off(
        args.data_mix_npz,
        sps_blocks,
        outdir / "merged_data_sps_fit.npz",
    )
    print("Running fit_fdps.py suite + Model A ...")
    fit_summary = run_fit_fdps_suite(merged_npz, outdir)

    print("Computing PRL Fig. 3 & SPS-subtracted r_{15/2} ...")
    data_cum = accumulate_prl_cumulative(iter_das_reco_events(args.data_z_dir, max_weight=args.max_weight, is_mc=False))
    sps_cum = accumulate_prl_cumulative(
        iter_das_reco_events(args.sps_1j_dir, max_weight=args.max_weight, is_mc=True),
        jes_closure=jes_closure,
    )
    prl_res = compute_prl_fig3_and_r152(data_cum, sps_cum, eps_z, meta_1j)
    (outdir / "prl_r152_sps_subtracted.json").write_text(json.dumps(prl_res, indent=2) + "\n", encoding="utf-8")

    saved_plots = generate_data_sps_plots(merged_npz, fit_summary, prl_res, outdir, jes_closure=jes_closure)
    print(f"Saved {len(saved_plots)} plots to {outdir / 'plots'}")
    print_measurement_summary(outdir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
