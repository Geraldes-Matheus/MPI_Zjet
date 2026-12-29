#!/usr/bin/env python3
"""
plot_dijet_trigger_control.py -- Control plots for LowEGJet + HighEGJet dijet triggers
and quantitative proof of the ZeroBias requirement below the HLT15 turn-on (pT_j1 < 43 GeV).

Produces CMS Work in Progress (219 pb^-1, 13 TeV) English plots:
  1. dijet_pt1_spectrum_zerobias_need.png  : dsigma/dpT_j1 (20-500 GeV) + power-law fit & 10x drop < 43 GeV
  2. dijet_trigger_turnon_curves.png       : HLT15..140 efficiency vs pT in |y| bins
  3. dijet_kinematics_control.png          : pT_j1, pT_j2, |y_j1|, N_jet (LowEGJet vs HighEGJet vs Combined)
  4. dijet_dps_vars_turnon_bias.png        : dptrel and dphijj distortion for 20<pT1<43 vs pT1>=43 GeV
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import multiprocessing as mp
from pathlib import Path
import re
from typing import Any, Iterable

import numpy as np

PT1_EDGES = np.array(
    [20, 25, 30, 35, 37, 40, 43, 50, 60, 74, 84, 97, 114, 133, 153, 174, 196, 220, 272, 330, 400, 500],
    dtype=float,
)
PT2_EDGES = np.array([20, 25, 30, 37, 43, 50, 60, 80, 100, 133, 200, 350], dtype=float)
Y1_EDGES = np.linspace(0.0, 2.0, 11, dtype=float)
NJET_EDGES = np.arange(1.5, 9.5, 1.0, dtype=float)
DPTREL_EDGES = np.linspace(0.0, 1.0, 11, dtype=float)
DPHIJJ_EDGES = np.linspace(0.0, math.pi, 11, dtype=float)

_HIST_SPECS = {
    "pt1": PT1_EDGES,
    "pt2": PT2_EDGES,
    "abs_y1": Y1_EDGES,
    "njet": NJET_EDGES,
    "dptrel_all": DPTREL_EDGES,
    "dptrel_below43": DPTREL_EDGES,
    "dptrel_above43": DPTREL_EDGES,
    "dphijj_all": DPHIJJ_EDGES,
    "dphijj_below43": DPHIJJ_EDGES,
    "dphijj_above43": DPHIJJ_EDGES,
}


def _wrap_dphi(phi1: float, phi2: float) -> float:
    return abs((phi1 - phi2 + math.pi) % (2.0 * math.pi) - math.pi)


def make_empty_histograms() -> dict[str, Any]:
    acc: dict[str, Any] = {
        "n_entries_read": 0,
        "n_wpos": 0,
        "n_dijet_sel": 0,
        "n_lead_outside_y2": 0,
        "sigma_tot_pb": 0.0,
        "sigma_below43_pb": 0.0,
        "sigma_43_133_pb": 0.0,
        "sigma_above133_pb": 0.0,
    }
    for name, edges in _HIST_SPECS.items():
        nb = len(edges) - 1
        acc[f"{name}_w"] = np.zeros(nb, dtype=float)
        acc[f"{name}_w2"] = np.zeros(nb, dtype=float)
    return acc


def _fill_bin(acc: dict[str, Any], name: str, val: float, w: float, edges: np.ndarray) -> None:
    b = int(np.searchsorted(edges, val, side="right")) - 1
    if 0 <= b < len(edges) - 1:
        acc[f"{name}_w"][b] += w
        acc[f"{name}_w2"][b] += w * w


def accumulate_dijet_events(
    events_iter: Iterable[dict[str, Any]],
    *,
    pt_min: float = 20.0,
    abs_y_max: float = 2.0,
) -> dict[str, Any]:
    """Accumulates weighted dijet histograms and cross-section summaries from event dicts."""
    acc = make_empty_histograms()
    for ev in events_iter:
        acc["n_entries_read"] += 1
        w = float(ev.get("weight", 0.0))
        if not math.isfinite(w) or w <= 0.0:
            continue
        acc["n_wpos"] += 1

        raw_jets = ev.get("jets", [])
        sel = [j for j in raw_jets if j["pt"] > pt_min and abs(j.get("y", j["eta"])) < abs_y_max]
        if len(sel) < 2:
            continue
        sel.sort(key=lambda j: j["pt"], reverse=True)
        if raw_jets and abs(raw_jets[0].get("y", raw_jets[0]["eta"])) >= abs_y_max:
            acc["n_lead_outside_y2"] += 1

        acc["n_dijet_sel"] += 1
        j1, j2 = sel[0], sel[1]
        pt1, pt2 = float(j1["pt"]), float(j2["pt"])
        y1 = abs(float(j1.get("y", j1["eta"])))
        nj = float(len(sel))

        jx1, jy1 = pt1 * math.cos(j1["phi"]), pt1 * math.sin(j1["phi"])
        jx2, jy2 = pt2 * math.cos(j2["phi"]), pt2 * math.sin(j2["phi"])
        dptrel = math.hypot(jx1 + jx2, jy1 + jy2) / (pt1 + pt2)
        dphijj = _wrap_dphi(j1["phi"], j2["phi"])

        acc["sigma_tot_pb"] += w
        if pt1 < 43.0:
            acc["sigma_below43_pb"] += w
        elif pt1 < 133.0:
            acc["sigma_43_133_pb"] += w
        else:
            acc["sigma_above133_pb"] += w

        _fill_bin(acc, "pt1", pt1, w, PT1_EDGES)
        _fill_bin(acc, "pt2", pt2, w, PT2_EDGES)
        _fill_bin(acc, "abs_y1", y1, w, Y1_EDGES)
        _fill_bin(acc, "njet", nj, w, NJET_EDGES)
        _fill_bin(acc, "dptrel_all", dptrel, w, DPTREL_EDGES)
        _fill_bin(acc, "dphijj_all", dphijj, w, DPHIJJ_EDGES)
        if pt1 < 43.0:
            _fill_bin(acc, "dptrel_below43", dptrel, w, DPTREL_EDGES)
            _fill_bin(acc, "dphijj_below43", dphijj, w, DPHIJJ_EDGES)
        else:
            _fill_bin(acc, "dptrel_above43", dptrel, w, DPTREL_EDGES)
            _fill_bin(acc, "dphijj_above43", dphijj, w, DPHIJJ_EDGES)
    return acc


def merge_accumulators(acc_list: list[dict[str, Any]]) -> dict[str, Any]:
    out = make_empty_histograms()
    int_keys = ("n_entries_read", "n_wpos", "n_dijet_sel", "n_lead_outside_y2")
    flt_keys = ("sigma_tot_pb", "sigma_below43_pb", "sigma_43_133_pb", "sigma_above133_pb")
    for a in acc_list:
        for k in int_keys:
            out[k] += int(a[k])
        for k in flt_keys:
            out[k] += float(a[k])
        for name in _HIST_SPECS:
            out[f"{name}_w"] += a[f"{name}_w"]
            out[f"{name}_w2"] += a[f"{name}_w2"]
    return out


def scale_accumulator(acc: dict[str, Any], factor: float) -> dict[str, Any]:
    """Returns a scaled copy of a dijet accumulator (w *= factor, w2 *= factor^2)."""
    out = make_empty_histograms()
    for k in ("n_entries_read", "n_wpos", "n_dijet_sel", "n_lead_outside_y2"):
        out[k] = int(acc[k])
    for k in ("sigma_tot_pb", "sigma_below43_pb", "sigma_43_133_pb", "sigma_above133_pb"):
        out[k] = float(acc[k]) * float(factor)
    f2 = float(factor) * float(factor)
    for name in _HIST_SPECS:
        out[f"{name}_w"] = np.asarray(acc[f"{name}_w"], dtype=float) * float(factor)
        out[f"{name}_w2"] = np.asarray(acc[f"{name}_w2"], dtype=float) * f2
    return out


def stitch_zerobias_to_lowegjet(
    zb_acc: dict[str, Any],
    low_acc: dict[str, Any],
    pt_min: float = 43.0,
    pt_max: float = 84.0,
) -> dict[str, Any]:
    """Normalizes unweighted ZeroBias counts to LowEGJet cross section in the trigger plateau."""
    mask = (PT1_EDGES[:-1] >= pt_min) & (PT1_EDGES[1:] <= pt_max)
    sigma_low_ov = float(np.sum(np.asarray(low_acc["pt1_w"], dtype=float)[mask]))
    n_zb_ov = float(np.sum(np.asarray(zb_acc["pt1_w"], dtype=float)[mask]))
    w_zb_pb = (sigma_low_ov / n_zb_ov) if n_zb_ov > 0.0 else 0.0
    scaled_zb = scale_accumulator(zb_acc, w_zb_pb)
    return {
        "w_zb_pb": w_zb_pb,
        "l_eff_zb_pb": (1.0 / w_zb_pb if w_zb_pb > 0.0 else 0.0),
        "sigma_low_overlap_pb": sigma_low_ov,
        "n_zb_overlap": n_zb_ov,
        "sigma_zb_20_43_pb": float(scaled_zb["sigma_below43_pb"]),
        "scaled_zb_acc": scaled_zb,
    }


def fit_power_law_plateau(
    edges: np.ndarray,
    dsigma: np.ndarray,
    dsigma_err: np.ndarray,
    pt_min: float = 43.0,
    pt_max: float = 300.0,
) -> dict[str, float]:
    """Weighted log-log fit dsigma/dpT = A * (pT / 100)^(-n) on the trigger plateau."""
    centers = 0.5 * (edges[:-1] + edges[1:])
    mask = (centers >= pt_min) & (centers <= pt_max) & (dsigma > 0.0) & np.isfinite(dsigma)
    if np.sum(mask) < 2:
        return {"A": 0.0, "n": 0.0, "extrap_sigma_low_pb": 0.0}
    x = np.log(centers[mask] / 100.0)
    y = np.log(dsigma[mask])
    rel_err = np.where((dsigma_err[mask] > 0) & (dsigma[mask] > 0), dsigma_err[mask] / dsigma[mask], 0.2)
    rel_err = np.clip(rel_err, 0.02, 1.0)
    w = 1.0 / (rel_err * rel_err)
    slope, intercept = np.polyfit(x, y, 1, w=w)
    n_pow = float(-slope)
    amp = float(math.exp(intercept))
    # Analytical integral over [20, 43] GeV
    if abs(1.0 - n_pow) > 1e-6:
        extrap_low = amp * (100.0 ** n_pow) * (43.0 ** (1.0 - n_pow) - 20.0 ** (1.0 - n_pow)) / (1.0 - n_pow)
    else:
        extrap_low = amp * 100.0 * math.log(43.0 / 20.0)
    return {"A": amp, "n": n_pow, "extrap_sigma_low_pb": float(extrap_low)}


def parse_turnons_csv(path: str | Path) -> dict[int, dict[str, float]]:
    """Parses getTriggerTurnons CSV output (`HLT,0.0-0.5,...`) into {hlt: {ybin: pt}}."""
    txt = Path(path).read_text(encoding="utf-8").strip().splitlines()
    if not txt:
        return {}
    header = [h.strip() for h in txt[0].split(",")][1:]
    out: dict[int, dict[str, float]] = {}
    for line in txt[1:]:
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        hlt = int(float(parts[0]))
        out[hlt] = {yb: float(val) for yb, val in zip(header, parts[1:])}
    return out


def _scan_single_root_file(args: tuple[str, int, float, float, bool]) -> dict[str, Any]:
    fp, max_events, pt_min, abs_y_max, use_unit_weight = args
    import ROOT  # noqa: PLC0415

    ROOT.gROOT.SetBatch(True)
    f = ROOT.TFile.Open(fp)
    t = f.Get("events") or f.Get("ntupliser/events")
    n_tot = int(t.GetEntries())
    n_read = n_tot if max_events <= 0 else min(n_tot, int(max_events))
    scale = (float(n_tot) / float(n_read)) if n_read > 0 else 1.0

    def _iter():
        for i in range(n_read):
            t.GetEntry(i)
            w = 1.0 if use_unit_weight else float(t.recEvent.Weight())
            if w <= 0.0 or not math.isfinite(w):
                yield {"weight": 0.0, "jets": []}
                continue
            jets = [
                {
                    "pt": float(j.CorrPt()),
                    "eta": float(j.p4.Eta()),
                    "y": float(j.p4.Rapidity()),
                    "phi": float(j.p4.Phi()),
                }
                for j in t.recJets
                if float(j.Weight()) > 0.0
            ]
            yield {"weight": w, "jets": jets}

    acc = accumulate_dijet_events(_iter(), pt_min=pt_min, abs_y_max=abs_y_max)
    f.Close()

    if scale != 1.0:
        for k in ("sigma_tot_pb", "sigma_below43_pb", "sigma_43_133_pb", "sigma_above133_pb"):
            acc[k] *= scale
        for name in _HIST_SPECS:
            acc[f"{name}_w"] *= scale
            acc[f"{name}_w2"] *= scale * scale
    return acc


def scan_dijet_root_dir(
    root_dir: str | Path,
    *,
    max_events_per_file: int = 500000,
    workers: int = 8,
    pt_min: float = 20.0,
    abs_y_max: float = 2.0,
    use_unit_weight: bool = False,
) -> dict[str, Any]:
    files = sorted(glob.glob(str(Path(root_dir) / "*.root")))
    if not files:
        raise FileNotFoundError(f"No .root files found in {root_dir}")
    tasks = [(fp, int(max_events_per_file), float(pt_min), float(abs_y_max), bool(use_unit_weight)) for fp in files]
    if workers > 1 and len(tasks) > 1:
        with mp.Pool(processes=min(workers, len(tasks))) as pool:
            accs = pool.map(_scan_single_root_file, tasks)
    else:
        accs = [_scan_single_root_file(t) for t in tasks]
    return merge_accumulators(accs)


def _extract_curve_obj(obj: Any) -> dict[str, np.ndarray] | None:
    cls = obj.ClassName()
    if "TEfficiency" in cls:
        h_tot = obj.GetTotalHistogram()
        nb = h_tot.GetNbinsX()
        xs, ys, elo, ehi = [], [], [], []
        for b in range(1, nb + 1):
            xs.append(float(h_tot.GetBinCenter(b)))
            ys.append(float(obj.GetEfficiency(b)))
            elo.append(float(obj.GetEfficiencyErrorLow(b)))
            ehi.append(float(obj.GetEfficiencyErrorUp(b)))
        return {"x": np.array(xs), "y": np.array(ys), "yerr_lo": np.array(elo), "yerr_hi": np.array(ehi)}
    if "TGraph" in cls:
        n = int(obj.GetN())
        xs = np.array([float(obj.GetPointX(i)) for i in range(n)])
        ys = np.array([float(obj.GetPointY(i)) for i in range(n)])
        elo = np.array([float(obj.GetErrorYlow(i)) for i in range(n)])
        ehi = np.array([float(obj.GetErrorYhigh(i)) for i in range(n)])
        return {"x": xs, "y": ys, "yerr_lo": elo, "yerr_hi": ehi}
    if cls.startswith("TH1"):
        nb = int(obj.GetNbinsX())
        xs = np.array([float(obj.GetBinCenter(b)) for b in range(1, nb + 1)])
        ys = np.array([float(obj.GetBinContent(b)) for b in range(1, nb + 1)])
        es = np.array([float(obj.GetBinError(b)) for b in range(1, nb + 1)])
        return {"x": xs, "y": ys, "yerr_lo": es, "yerr_hi": es}
    return None


def read_trigger_efficiency_root(root_path: str | Path) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    """Reads efficiency curves from getTriggerTurnons ROOT file into {method/hlt: {ybin: arrays}}."""
    import ROOT  # noqa: PLC0415

    ROOT.gROOT.SetBatch(True)
    f = ROOT.TFile.Open(str(root_path))
    curves: dict[str, dict[str, dict[str, np.ndarray]]] = {}

    def _walk(d: Any, prefix: str = "") -> None:
        for key in d.GetListOfKeys():
            name = key.GetName()
            obj = d.Get(name)
            if not obj:
                continue
            full = f"{prefix}/{name}" if prefix else name
            if obj.InheritsFrom("TDirectory"):
                _walk(obj, full)
            else:
                ext = _extract_curve_obj(obj)
                if ext is not None and ext["x"].size > 0:
                    parent = prefix or "root"
                    curves.setdefault(parent, {})[name] = ext

    _walk(f)
    f.Close()
    return curves


def _cms_header(ax: Any, lumi_text: str = r"219 pb$^{-1}$ (13 TeV)") -> None:
    ax.text(0.0, 1.02, r"$\mathbf{CMS}\ \mathit{Work\ in\ Progress}$", transform=ax.transAxes, fontsize=11.5)
    ax.text(1.0, 1.02, lumi_text, transform=ax.transAxes, ha="right", fontsize=10.5)


def plot_pt1_spectrum_and_zerobias_need(
    low_acc: dict[str, Any],
    high_acc: dict[str, Any],
    out_png: str | Path,
) -> dict[str, Any]:
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    widths = np.diff(PT1_EDGES)
    centers = 0.5 * (PT1_EDGES[:-1] + PT1_EDGES[1:])
    low_ds = low_acc["pt1_w"] / widths
    low_err = np.sqrt(low_acc["pt1_w2"]) / widths
    high_ds = high_acc["pt1_w"] / widths
    high_err = np.sqrt(high_acc["pt1_w2"]) / widths
    tot_ds = low_ds + high_ds
    tot_err = np.hypot(low_err, high_err)

    fit = fit_power_law_plateau(PT1_EDGES, tot_ds, tot_err, pt_min=43.0, pt_max=300.0)
    x_grid = np.geomspace(20.0, 480.0, 200)
    y_fit = fit["A"] * (x_grid / 100.0) ** (-fit["n"]) if fit["A"] > 0 else np.zeros_like(x_grid)
    y_fit_bins = fit["A"] * (centers / 100.0) ** (-fit["n"]) if fit["A"] > 0 else np.ones_like(centers)

    fig, (ax, rax) = plt.subplots(
        2, 1, figsize=(7.8, 6.6), sharex=True, gridspec_kw={"height_ratios": [3, 1], "hspace": 0.06}
    )
    ax.axvspan(20.0, 43.0, color="#ffcccc", alpha=0.38, label=r"HLT15 turn-on ($<43$ GeV): ZeroBias needed")
    ax.step(PT1_EDGES, np.r_[low_ds, low_ds[-1]], where="post", color="#1f77b4", lw=1.8, label=r"LowEGJet ($p_{T,j1} < 133$ GeV)")
    ax.step(PT1_EDGES, np.r_[high_ds, high_ds[-1]], where="post", color="#ff7f0e", lw=1.8, label=r"HighEGJet ($p_{T,j1} \geq 133$ GeV)")
    ax.errorbar(centers, tot_ds, yerr=tot_err, fmt="o", color="black", ms=3.8, lw=1.1, label="Combined (Low + High)")
    if fit["A"] > 0:
        ax.plot(x_grid, y_fit, "--", color="#2ca02c", lw=1.8, label=rf"Power-law fit ($p_T \geq 43$ GeV, $n={fit['n']:.2f}$)")
    ax.axvline(43.0, color="#d62728", ls=":", lw=1.4)
    ax.axvline(133.0, color="gray", ls="--", lw=1.3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(20.0, 500.0)
    pos_vals = tot_ds[tot_ds > 0]
    if pos_vals.size > 0:
        ax.set_ylim(max(1e-5, float(np.min(pos_vals)) * 0.3), max(float(np.max(y_fit)), float(np.max(pos_vals))) * 3.0)
    ax.set_ylabel(r"$\mathrm{d}\sigma/\mathrm{d}p_{T,j_1}$ [pb / GeV]", fontsize=11)
    ax.legend(frameon=False, loc="lower left", fontsize=8.8)
    _cms_header(ax)
    ax.text(0.97, 0.94, r"AK4PFchs, $N_{\mathrm{jet}} \geq 2$, $p_{T,j} > 20$ GeV, $|y_j| < 2.0$", transform=ax.transAxes, ha="right", va="top", fontsize=9)
    obs_low = low_acc["sigma_below43_pb"] + high_acc["sigma_below43_pb"]
    exp_low = max(1e-9, fit["extrap_sigma_low_pb"])
    ax.text(0.97, 0.84, rf"Observed $\sigma(20\text{{–}}43) / \mathrm{{Extrap}} = {obs_low/exp_low:.2f}$", transform=ax.transAxes, ha="right", va="top", fontsize=9, color="#b22222")

    ratio = np.where(y_fit_bins > 0, tot_ds / y_fit_bins, np.nan)
    ratio_e = np.where(y_fit_bins > 0, tot_err / y_fit_bins, np.nan)
    rax.axvspan(20.0, 43.0, color="#ffcccc", alpha=0.38)
    rax.axhline(1.0, color="gray", ls="--", lw=1.0)
    rax.axvline(43.0, color="#d62728", ls=":", lw=1.4)
    rax.axvline(133.0, color="gray", ls="--", lw=1.3)
    rax.errorbar(centers, ratio, yerr=ratio_e, fmt="o", color="black", ms=3.5, lw=1.0)
    rax.set_ylim(0.0, 1.8)
    rax.set_ylabel("Data / Fit", fontsize=10)
    rax.set_xlabel(r"Leading jet $p_{T,j_1}$ [GeV]", fontsize=11)

    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return {"power_law": fit, "obs_below43_pb": float(obs_low), "obs_over_extrap_below43": float(obs_low / exp_low)}


def plot_trigger_turnon_curves(
    curves: dict[str, dict[str, dict[str, np.ndarray]]],
    turnons: dict[int, dict[str, float]],
    out_png: str | Path,
    *,
    dataset_label: str = "LowEGJet",
) -> str:
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    ybins = ["0.0-0.5", "0.5-1.0", "1.0-1.5", "1.5-2.0"]
    hlt_list = [15, 25, 40, 60, 80, 140]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]

    # Prefer emulation curves, fallback to TnP or first available
    pref_keys = sorted(curves.keys())
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.6), sharex=True, sharey=True)
    for idx, yb in enumerate(ybins):
        ax = axes[idx // 2, idx % 2]
        ax.axvspan(20.0, 43.0, color="#ffcccc", alpha=0.35)
        ax.axhline(0.99, color="gray", ls="--", lw=1.0)
        ax.axvline(43.0, color="#d62728", ls=":", lw=1.2)
        ax.axvline(133.0, color="gray", ls=":", lw=1.2)
        for hlt, col in zip(hlt_list, colors):
            matched = None
            for pk in pref_keys:
                if f"HLT{hlt}" in pk or f"/{hlt}" in pk:
                    if "emulationShift" in pk:
                        continue
                    for cname, cdata in curves[pk].items():
                        if yb in cname or f"y{idx}" in cname.lower() or f"bin{idx}" in cname.lower():
                            matched = cdata
                            break
                    if matched is None and curves[pk]:
                        # Fallback by index if bin names use integer labels
                        ckeys = sorted(curves[pk].keys())
                        if idx < len(ckeys):
                            matched = curves[pk][ckeys[idx]]
                    if matched is not None and "emulation" in pk:
                        break
            if matched is not None:
                ax.errorbar(
                    matched["x"], matched["y"],
                    yerr=[matched["yerr_lo"], matched["yerr_hi"]],
                    fmt="o-", ms=3.0, lw=1.2, color=col, label=f"HLT{hlt}"
                )
        t15 = turnons.get(15, {}).get(yb)
        t80 = turnons.get(80, {}).get(yb)
        note = rf"$|y| \in [{yb.replace('-', ', ')})$"
        if t15 is not None:
            note += f"\nHLT15 plateau: {t15:.0f} GeV"
        if t80 is not None:
            note += f"\nHLT80 plateau: {t80:.0f} GeV"
        ax.text(0.96, 0.14, note, transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.8, edgecolor="none"))
        ax.set_xscale("log")
        ax.set_xlim(15.0, 400.0)
        ax.set_ylim(0.0, 1.12)
        if idx // 2 == 1:
            ax.set_xlabel(r"Leading jet $p_{T,j_1}$ [GeV]", fontsize=10.5)
        if idx % 2 == 0:
            ax.set_ylabel("Trigger efficiency", fontsize=10.5)
        if idx == 0:
            _cms_header(ax)
            ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=8.0)
        if idx == 1:
            ax.text(1.0, 1.02, f"{dataset_label} (Run 2017H)", transform=ax.transAxes, ha="right", fontsize=10.5)

    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(out_png)


def plot_dijet_kinematics_control(
    low_acc: dict[str, Any],
    high_acc: dict[str, Any],
    out_png: str | Path,
) -> str:
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    panels = [
        ("pt1", PT1_EDGES, r"$p_{T,j_1}$ [GeV]", True),
        ("pt2", PT2_EDGES, r"$p_{T,j_2}$ [GeV]", True),
        ("abs_y1", Y1_EDGES, r"$|y_{j_1}|$", False),
        ("njet", NJET_EDGES, r"Jet multiplicity $N_{\mathrm{jet}}$", False),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.6))
    for idx, (key, edges, xlabel, logx) in enumerate(panels):
        ax = axes[idx // 2, idx % 2]
        widths = np.diff(edges)
        low_y = low_acc[f"{key}_w"] / widths
        high_y = high_acc[f"{key}_w"] / widths
        tot_y = low_y + high_y
        ax.step(edges, np.r_[tot_y, tot_y[-1]], where="post", color="black", lw=2.0, label="Combined")
        ax.step(edges, np.r_[low_y, low_y[-1]], where="post", color="#1f77b4", lw=1.6, ls="--", label="LowEGJet (<133)")
        ax.step(edges, np.r_[high_y, high_y[-1]], where="post", color="#ff7f0e", lw=1.6, ls=":", label="HighEGJet (>=133)")
        if logx:
            ax.set_xscale("log")
        if key in ("pt1", "pt2", "njet"):
            ax.set_yscale("log")
        ax.set_xlabel(xlabel, fontsize=10.5)
        ax.set_ylabel(r"$\mathrm{d}\sigma/\mathrm{d}x$ [pb / unit]", fontsize=10.5)
        if idx == 0:
            _cms_header(ax)
            ax.legend(frameon=False, loc="upper right", fontsize=8.5)
        if idx == 1:
            ax.text(0.96, 0.94, r"$N_{\mathrm{jet}} \geq 2$, $p_T > 20$ GeV, $|y| < 2.0$", transform=ax.transAxes, ha="right", va="top", fontsize=8.8)

    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(out_png)


def plot_dps_vars_turnon_bias(
    low_acc: dict[str, Any],
    high_acc: dict[str, Any],
    out_png: str | Path,
) -> str:
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    comb = merge_accumulators([low_acc, high_acc])
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    for idx, (obs, edges, xlabel) in enumerate([
        ("dptrel", DPTREL_EDGES, r"$\Delta p_{T}^{\mathrm{rel}}(j_1, j_2)$"),
        ("dphijj", DPHIJJ_EDGES, r"$\Delta\phi(j_1, j_2)$ [rad]"),
    ]):
        ax = axes[idx]
        widths = np.diff(edges)
        for tag, col, ls, lab in [
            ("above43", "#1f77b4", "-", r"Plateau ($p_{T,j_1} \geq 43$ GeV)"),
            ("below43", "#d62728", "--", r"Turn-on ($20 < p_{T,j_1} < 43$ GeV)"),
        ]:
            w = comb[f"{obs}_{tag}_w"]
            w2 = comb[f"{obs}_{tag}_w2"]
            tot = float(np.sum(w))
            if tot <= 0:
                continue
            pdf = w / (tot * widths)
            err = np.sqrt(w2) / (tot * widths)
            centers = 0.5 * (edges[:-1] + edges[1:])
            ax.step(edges, np.r_[pdf, pdf[-1]], where="post", color=col, ls=ls, lw=1.8, label=lab)
            ax.errorbar(centers, pdf, yerr=err, fmt="none", ecolor=col, lw=1.0)
        ax.set_xlabel(xlabel, fontsize=10.5)
        ax.set_ylabel(r"$(1/\sigma)\,\mathrm{d}\sigma/\mathrm{d}x$", fontsize=10.5)
        if idx == 0:
            _cms_header(ax)
            ax.legend(frameon=False, loc="upper left", fontsize=8.5)
        else:
            ax.text(1.0, 1.02, "LowEGJet + HighEGJet (Run 2017H)", transform=ax.transAxes, ha="right", fontsize=10)

    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(out_png)


def plot_pt1_spectrum_3tier(
    zb_scaled_acc: dict[str, Any],
    low_acc: dict[str, Any],
    high_acc: dict[str, Any],
    out_png: str | Path,
) -> dict[str, Any]:
    """Plots the complete 3-tier QCD spectrum (ZeroBias + LowEGJet + HighEGJet) over 20-500 GeV."""
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    widths = np.diff(PT1_EDGES)
    centers = 0.5 * (PT1_EDGES[:-1] + PT1_EDGES[1:])
    zb_ds = zb_scaled_acc["pt1_w"] / widths
    zb_err = np.sqrt(zb_scaled_acc["pt1_w2"]) / widths
    low_ds = low_acc["pt1_w"] / widths
    low_err = np.sqrt(low_acc["pt1_w2"]) / widths
    high_ds = high_acc["pt1_w"] / widths
    high_err = np.sqrt(high_acc["pt1_w2"]) / widths

    tot_ds = np.where(centers < 43.0, zb_ds, np.where(centers < 133.0, low_ds, high_ds))
    tot_err = np.where(centers < 43.0, zb_err, np.where(centers < 133.0, low_err, high_err))

    fit = fit_power_law_plateau(PT1_EDGES, tot_ds, tot_err, pt_min=43.0, pt_max=300.0)
    x_grid = np.geomspace(20.0, 480.0, 200)
    y_fit = fit["A"] * (x_grid / 100.0) ** (-fit["n"]) if fit["A"] > 0 else np.zeros_like(x_grid)
    y_fit_bins = fit["A"] * (centers / 100.0) ** (-fit["n"]) if fit["A"] > 0 else np.ones_like(centers)

    fig, (ax, rax) = plt.subplots(
        2, 1, figsize=(7.8, 6.6), sharex=True, gridspec_kw={"height_ratios": [3, 1], "hspace": 0.06}
    )
    ax.step(PT1_EDGES, np.r_[zb_ds, zb_ds[-1]], where="post", color="#9467bd", lw=1.8, label=r"ZeroBias ($20\text{–}43$ GeV + overlap)")
    ax.step(PT1_EDGES, np.r_[low_ds, low_ds[-1]], where="post", color="#1f77b4", lw=1.8, label=r"LowEGJet ($43\text{–}133$ GeV)")
    ax.step(PT1_EDGES, np.r_[high_ds, high_ds[-1]], where="post", color="#ff7f0e", lw=1.8, label=r"HighEGJet ($p_{T,j1} \geq 133$ GeV)")
    ax.errorbar(centers, tot_ds, yerr=tot_err, fmt="o", color="black", ms=3.8, lw=1.1, label="Combined 3-tier")
    if fit["A"] > 0:
        ax.plot(x_grid, y_fit, "--", color="#2ca02c", lw=1.8, label=rf"Power-law fit ($p_T \geq 43$ GeV, $n={fit['n']:.2f}$)")
    ax.axvline(43.0, color="#9467bd", ls=":", lw=1.4)
    ax.axvline(133.0, color="gray", ls="--", lw=1.3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(20.0, 500.0)
    pos_vals = tot_ds[tot_ds > 0]
    if pos_vals.size > 0:
        ax.set_ylim(max(1e-5, float(np.min(pos_vals)) * 0.3), max(float(np.max(y_fit)), float(np.max(pos_vals))) * 3.0)
    ax.set_ylabel(r"$\mathrm{d}\sigma/\mathrm{d}p_{T,j_1}$ [pb / GeV]", fontsize=11)
    ax.legend(frameon=False, loc="lower left", fontsize=8.8)
    _cms_header(ax)
    ax.text(0.97, 0.94, r"AK4PFchs, $N_{\mathrm{jet}} \geq 2$, $p_{T,j} > 20$ GeV, $|y_j| < 2.0$", transform=ax.transAxes, ha="right", va="top", fontsize=9)
    obs_low = float(zb_scaled_acc["sigma_below43_pb"])
    exp_low = max(1e-9, fit["extrap_sigma_low_pb"])
    ax.text(0.97, 0.84, rf"Observed $\sigma(20\text{{–}}43) / \mathrm{{Extrap}} = {obs_low/exp_low:.2f}$", transform=ax.transAxes, ha="right", va="top", fontsize=9, color="#4b0082")

    ratio = np.divide(tot_ds, y_fit_bins, out=np.full_like(tot_ds, np.nan), where=(y_fit_bins > 0))
    ratio_e = np.divide(tot_err, y_fit_bins, out=np.full_like(tot_err, np.nan), where=(y_fit_bins > 0))
    rax.axhline(1.0, color="gray", ls="--", lw=1.0)
    rax.axvline(43.0, color="#9467bd", ls=":", lw=1.4)
    rax.axvline(133.0, color="gray", ls="--", lw=1.3)
    rax.errorbar(centers, ratio, yerr=ratio_e, fmt="o", color="black", ms=3.5, lw=1.0)
    rax.set_ylim(0.0, 1.8)
    rax.set_ylabel("Data / Fit", fontsize=10)
    rax.set_xlabel(r"Leading jet $p_{T,j_1}$ [GeV]", fontsize=11)

    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return {"power_law": fit, "obs_below43_pb": obs_low, "obs_over_extrap_below43": float(obs_low / exp_low)}


def plot_dps_vars_zb_vs_plateau(
    zb_scaled_acc: dict[str, Any],
    low_acc: dict[str, Any],
    high_acc: dict[str, Any],
    out_png: str | Path,
) -> str:
    """Compares dptrel and dphijj shapes across Plateau, LowEGJet turn-on, and unbiased ZeroBias."""
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    comb = merge_accumulators([low_acc, high_acc])
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    for idx, (obs, edges, xlabel) in enumerate([
        ("dptrel", DPTREL_EDGES, r"$\Delta p_{T}^{\mathrm{rel}}(j_1, j_2)$"),
        ("dphijj", DPHIJJ_EDGES, r"$\Delta\phi(j_1, j_2)$ [rad]"),
    ]):
        ax = axes[idx]
        widths = np.diff(edges)
        centers = 0.5 * (edges[:-1] + edges[1:])
        for src, tag, col, ls, lab in [
            (comb, "above43", "#1f77b4", "-", r"Plateau ($p_{T,j_1} \geq 43$ GeV)"),
            (comb, "below43", "#d62728", "--", r"LowEGJet turn-on ($20\text{–}43$ GeV)"),
            (zb_scaled_acc, "below43", "#9467bd", "-", r"ZeroBias unbiased ($20\text{–}43$ GeV)"),
        ]:
            w = src[f"{obs}_{tag}_w"]
            w2 = src[f"{obs}_{tag}_w2"]
            tot = float(np.sum(w))
            if tot <= 0:
                continue
            pdf = w / (tot * widths)
            err = np.sqrt(w2) / (tot * widths)
            ax.step(edges, np.r_[pdf, pdf[-1]], where="post", color=col, ls=ls, lw=1.8, label=lab)
            ax.errorbar(centers, pdf, yerr=err, fmt="none", ecolor=col, lw=1.0)
        ax.set_xlabel(xlabel, fontsize=10.5)
        ax.set_ylabel(r"$(1/\sigma)\,\mathrm{d}\sigma/\mathrm{d}x$", fontsize=10.5)
        if idx == 0:
            _cms_header(ax)
            ax.legend(frameon=False, loc="upper left", fontsize=8.3)
        else:
            ax.text(1.0, 1.02, "ZeroBias + LowEGJet + HighEGJet (Run 2017H)", transform=ax.transAxes, ha="right", fontsize=9.8)

    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(out_png)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Generate dijet trigger & ZeroBias-need control plots.")
    ap.add_argument("--low-dir", required=True, help="Directory with J_low_clean/*.root")
    ap.add_argument("--high-dir", required=True, help="Directory with J_high_clean/*.root")
    ap.add_argument("--zerobias-dir", default=None, help="Optional directory with J_zb_clean/*.root for 3-tier plots")
    ap.add_argument("--zb-stitch-max", type=float, default=84.0, help="Upper pT_j1 edge [GeV] for ZeroBias-LowEGJet stitching")
    ap.add_argument("--low-eff", default=None, help="Path to J_low_efficiency.root")
    ap.add_argument("--high-eff", default=None, help="Path to J_high_efficiency.root")
    ap.add_argument("--low-turnons", default=None, help="Path to J_low_turnons.txt")
    ap.add_argument("--high-turnons", default=None, help="Path to J_high_turnons.txt")
    ap.add_argument("--outdir", required=True, help="Output directory for PNGs & JSON summary")
    ap.add_argument("--max-events-per-file", type=int, default=500000, help="Max events per file (0 = all)")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    low_acc = scan_dijet_root_dir(args.low_dir, max_events_per_file=args.max_events_per_file, workers=args.workers)
    high_acc = scan_dijet_root_dir(args.high_dir, max_events_per_file=args.max_events_per_file, workers=args.workers)

    spec_res = plot_pt1_spectrum_and_zerobias_need(low_acc, high_acc, outdir / "dijet_pt1_spectrum_zerobias_need.png")
    plot_dijet_kinematics_control(low_acc, high_acc, outdir / "dijet_kinematics_control.png")
    plot_dps_vars_turnon_bias(low_acc, high_acc, outdir / "dijet_dps_vars_turnon_bias.png")

    if args.low_eff and Path(args.low_eff).exists():
        l_curves = read_trigger_efficiency_root(args.low_eff)
        l_turn = parse_turnons_csv(args.low_turnons) if (args.low_turnons and Path(args.low_turnons).exists()) else {}
        plot_trigger_turnon_curves(l_curves, l_turn, outdir / "dijet_trigger_turnon_lowegjet.png", dataset_label="LowEGJet")
    if args.high_eff and Path(args.high_eff).exists():
        h_curves = read_trigger_efficiency_root(args.high_eff)
        h_turn = parse_turnons_csv(args.high_turnons) if (args.high_turnons and Path(args.high_turnons).exists()) else {}
        plot_trigger_turnon_curves(h_curves, h_turn, outdir / "dijet_trigger_turnon_highegjet.png", dataset_label="HighEGJet")

    summary: dict[str, Any] = {
        "low_sigma_tot_pb": low_acc["sigma_tot_pb"],
        "low_sigma_below43_pb": low_acc["sigma_below43_pb"],
        "low_sigma_43_133_pb": low_acc["sigma_43_133_pb"],
        "high_sigma_tot_pb": high_acc["sigma_tot_pb"],
        "high_sigma_above133_pb": high_acc["sigma_above133_pb"],
        "spectrum_analysis": spec_res,
    }

    if args.zerobias_dir:
        zb_acc = scan_dijet_root_dir(
            args.zerobias_dir,
            max_events_per_file=0,
            workers=args.workers,
            use_unit_weight=True,
        )
        stitch = stitch_zerobias_to_lowegjet(zb_acc, low_acc, pt_min=43.0, pt_max=args.zb_stitch_max)
        spec_3tier = plot_pt1_spectrum_3tier(stitch["scaled_zb_acc"], low_acc, high_acc, outdir / "dijet_pt1_spectrum_3tier.png")
        plot_dps_vars_zb_vs_plateau(stitch["scaled_zb_acc"], low_acc, high_acc, outdir / "dijet_dps_vars_zb_vs_plateau.png")
        summary["zerobias_3tier"] = {
            "n_zb_dijet_sel": int(zb_acc["n_dijet_sel"]),
            "w_zb_pb": float(stitch["w_zb_pb"]),
            "l_eff_zb_pb": float(stitch["l_eff_zb_pb"]),
            "sigma_low_overlap_pb": float(stitch["sigma_low_overlap_pb"]),
            "n_zb_overlap": float(stitch["n_zb_overlap"]),
            "sigma_zb_20_43_pb": float(stitch["sigma_zb_20_43_pb"]),
            "spectrum_3tier": spec_3tier,
        }

    (outdir / "dijet_trigger_control_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
