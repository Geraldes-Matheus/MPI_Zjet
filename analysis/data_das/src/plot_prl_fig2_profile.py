#!/usr/bin/env python3
"""
plot_prl_fig2_profile.py -- PRL 132 (2024) Fig. 2 profile plots:
Average leading jet transverse momentum <p_{T,j}^{lead}> vs p_T^Z (0-35 GeV)
comparing CMS Run 2017H Data, Official 106X FullSim MC (UL17 CP5), and
3-tier Real-Data DPS Event Mixing (ZeroBias + LowEGJet + HighEGJet).

Produces two CMS Work in Progress (219 pb^-1, 13 TeV) figures:
  1. prl_fig2_leadpt_vs_ptz_incl.png    : inclusive over all Z events (lead pT = 0 if N_jet == 0)
  2. prl_fig2_leadpt_vs_ptz_njetge1.png : conditional on N_jet >= 1 (sigma_eff-free Mix baseline)
Plus prl_fig2_profile.npz and prl_fig2_profile_summary.json.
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
    PB_TO_MB,
    clean_and_select_jets,
    select_dimuon,
)
from analysis.data_das.src.run_3tier_data_mixing import (
    _CMS_CUTS_TEXT,
    _dynamic_ratio_ylim,
    _extract_dijet_file_worker,
    build_3tier_donor_pool,
    stitch_zb_weight_from_donors,
)

BINS_PTZ_FIG2 = np.linspace(0.0, 35.0, 18)
_MODES = ("incl", "ge1")
_ACC_FIELDS = ("sum_w", "sum_w2", "sum_wpt", "sum_wpt2", "sum_w2pt", "sum_w2pt2")


def make_empty_fig2_acc(bins_ptz: np.ndarray = BINS_PTZ_FIG2) -> dict[str, Any]:
    """Creates an empty profile accumulator for both inclusive and N_jet >= 1 modes."""
    nb = len(bins_ptz) - 1
    acc: dict[str, Any] = {"bins_ptz": np.asarray(bins_ptz, dtype=float), "n_z_kept": 0, "n_ge1": 0}
    for mode in _MODES:
        for fld in _ACC_FIELDS:
            acc[f"{mode}_{fld}"] = np.zeros(nb, dtype=float)
    return acc


def merge_fig2_accs(accs: Iterable[dict[str, Any]], bins_ptz: np.ndarray = BINS_PTZ_FIG2) -> dict[str, Any]:
    """Combines multiple Fig. 2 profile accumulators."""
    out = make_empty_fig2_acc(bins_ptz)
    for a in accs:
        out["n_z_kept"] += int(a["n_z_kept"])
        out["n_ge1"] += int(a["n_ge1"])
        for mode in _MODES:
            for fld in _ACC_FIELDS:
                out[f"{mode}_{fld}"] += np.asarray(a[f"{mode}_{fld}"], dtype=float)
    return out


def _fill_mode(acc: dict[str, Any], mode: str, b: int, w: float, lead_pt: float) -> None:
    w2 = w * w
    acc[f"{mode}_sum_w"][b] += w
    acc[f"{mode}_sum_w2"][b] += w2
    acc[f"{mode}_sum_wpt"][b] += w * lead_pt
    acc[f"{mode}_sum_wpt2"][b] += w * lead_pt * lead_pt
    acc[f"{mode}_sum_w2pt"][b] += w2 * lead_pt
    acc[f"{mode}_sum_w2pt2"][b] += w2 * lead_pt * lead_pt


def accumulate_fig2_events(
    events_iter: Iterable[dict[str, Any]],
    *,
    bins_ptz: np.ndarray = BINS_PTZ_FIG2,
    pt_min: float = 20.0,
    abs_y_max: float = 2.0,
    dr_mu_jet: float = 0.4,
) -> dict[str, Any]:
    """Accumulates <p_{T,j}^{lead}> vs p_T^Z for inclusive Z and N_jet >= 1."""
    edges = np.asarray(bins_ptz, dtype=float)
    nb = len(edges) - 1
    acc = make_empty_fig2_acc(edges)
    for ev in events_iter:
        z_info = select_dimuon(ev.get("muons", []))
        if z_info is None:
            continue
        w = float(ev.get("weight", 1.0)) * float(z_info.get("mu_sf", 1.0))
        if not math.isfinite(w) or w == 0.0 or abs(w) > 1e7:
            continue

        ptz = float(z_info["ptz"])
        b = int(np.searchsorted(edges, ptz, side="right")) - 1
        _, sel_jets = clean_and_select_jets(
            ev.get("jets", []),
            z_info["mu1"],
            z_info["mu2"],
            pt_min=pt_min,
            abs_y_max=abs_y_max,
            dr_mu_jet=dr_mu_jet,
        )
        acc["n_z_kept"] += 1
        if len(sel_jets) >= 1:
            acc["n_ge1"] += 1
        if not (0 <= b < nb):
            continue

        lead_pt = float(sel_jets[0]["pt"]) if len(sel_jets) >= 1 else 0.0
        _fill_mode(acc, "incl", b, w, lead_pt)
        if len(sel_jets) >= 1:
            _fill_mode(acc, "ge1", b, w, lead_pt)
    return acc


def compute_profile_from_acc(acc: dict[str, Any], mode: str = "incl") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (bin_centers, mean, weighted_sem) for the requested mode ('incl' or 'ge1')."""
    edges = np.asarray(acc["bins_ptz"], dtype=float)
    centers = 0.5 * (edges[:-1] + edges[1:])
    sw = np.asarray(acc[f"{mode}_sum_w"], dtype=float)
    sw2 = np.asarray(acc[f"{mode}_sum_w2"], dtype=float)
    swpt = np.asarray(acc[f"{mode}_sum_wpt"], dtype=float)
    sw2pt = np.asarray(acc[f"{mode}_sum_w2pt"], dtype=float)
    sw2pt2 = np.asarray(acc[f"{mode}_sum_w2pt2"], dtype=float)

    mean = np.full_like(centers, np.nan)
    err = np.full_like(centers, np.nan)
    ok = sw > 0.0
    mean[ok] = swpt[ok] / sw[ok]
    var_num = sw2pt2[ok] - 2.0 * mean[ok] * sw2pt[ok] + (mean[ok] ** 2) * sw2[ok]
    err[ok] = np.sqrt(np.maximum(var_num, 0.0)) / sw[ok]
    return centers, mean, err


def compute_mix_fig2_baseline(
    donors_mb: list[dict[str, Any]],
    *,
    p_acc: float = 0.914,
    sigma_eff_ref_mb: float = 15.0,
) -> dict[str, float]:
    """Computes flat DPS Mix baselines for <p_{T,j}^{lead}> (both inclusive and N_jet >= 1)."""
    if not donors_mb:
        return {
            "cond_mean": 0.0,
            "cond_err": 0.0,
            "incl_mean": 0.0,
            "incl_err": 0.0,
            "sigma_tot_mb": 0.0,
            "p_acc": float(p_acc),
            "sigma_eff_ref_mb": float(sigma_eff_ref_mb),
        }

    ws = np.array([float(d["w_mb"]) for d in donors_mb], dtype=float)
    pts = np.array([float(d["jets"][0]["pt"]) for d in donors_mb], dtype=float)
    sum_w = float(np.sum(ws))
    cond_mean = float(np.sum(ws * pts) / sum_w) if sum_w > 0.0 else 0.0
    cond_var = float(np.sum((ws ** 2) * ((pts - cond_mean) ** 2)) / (sum_w ** 2)) if sum_w > 0.0 else 0.0
    cond_err = math.sqrt(max(0.0, cond_var))

    scale_incl = float(p_acc) / float(sigma_eff_ref_mb)
    incl_mean = scale_incl * float(np.sum(ws * pts))
    incl_err = scale_incl * math.sqrt(max(0.0, float(np.sum((ws * pts) ** 2))))
    return {
        "cond_mean": cond_mean,
        "cond_err": cond_err,
        "incl_mean": incl_mean,
        "incl_err": incl_err,
        "sigma_tot_mb": sum_w,
        "p_acc": float(p_acc),
        "sigma_eff_ref_mb": float(sigma_eff_ref_mb),
    }


def _save_fig2_npz(
    out_npz: Path,
    data_acc: dict[str, Any],
    mc_acc: dict[str, Any] | None,
    mix_stats: dict[str, float],
) -> None:
    payload: dict[str, Any] = {"bins_ptz": data_acc["bins_ptz"], "mix_stats_json": np.array([json.dumps(mix_stats)])}
    for mode in _MODES:
        for fld in _ACC_FIELDS:
            payload[f"data_{mode}_{fld}"] = data_acc[f"{mode}_{fld}"]
            if mc_acc is not None:
                payload[f"mc_{mode}_{fld}"] = mc_acc[f"{mode}_{fld}"]
    np.savez_compressed(out_npz, **payload)


def _load_fig2_npz(in_npz: str | Path) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, float]]:
    with np.load(in_npz) as z:
        bins = np.asarray(z["bins_ptz"], dtype=float)
        data_acc = make_empty_fig2_acc(bins)
        has_mc = "mc_incl_sum_w" in z.files
        mc_acc = make_empty_fig2_acc(bins) if has_mc else None
        for mode in _MODES:
            for fld in _ACC_FIELDS:
                data_acc[f"{mode}_{fld}"] = np.asarray(z[f"data_{mode}_{fld}"], dtype=float)
                if mc_acc is not None:
                    mc_acc[f"{mode}_{fld}"] = np.asarray(z[f"mc_{mode}_{fld}"], dtype=float)
        mix_stats = json.loads(str(z["mix_stats_json"][0]))
    return data_acc, mc_acc, mix_stats


def plot_prl_fig2_profiles(
    data_acc: dict[str, Any],
    mc_acc: dict[str, Any] | None,
    mix_stats: dict[str, float],
    out_dir: str | Path,
    *,
    sigma_eff_ref_mb: float = 15.0,
) -> dict[str, Any]:
    """Generates both PRL Fig. 2 profile plots, .npz cache, and summary JSON."""
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _save_fig2_npz(out / "prl_fig2_profile.npz", data_acc, mc_acc, mix_stats)

    created: list[str] = []
    mode_cfg = [
        (
            "incl",
            "prl_fig2_leadpt_vs_ptz_incl.png",
            r"$\langle p_{T,j}^{\ell}\rangle$ [GeV] (all $Z$, $0$ if $N_{\mathrm{jet}}=0$)",
            float(mix_stats.get("incl_mean", 0.0)),
            float(mix_stats.get("incl_err", 0.0)),
            rf"Data DPS Mix (3-tier, $\sigma_{{\mathrm{{eff}}}}={sigma_eff_ref_mb:g}$ mb)",
            r"Inclusive $Z$ (PRL Fig. 2 definition)",
        ),
        (
            "ge1",
            "prl_fig2_leadpt_vs_ptz_njetge1.png",
            r"$\langle p_{T,j}^{\ell}\mid N_{\mathrm{jet}}\geq 1\rangle$ [GeV]",
            float(mix_stats.get("cond_mean", 0.0)),
            float(mix_stats.get("cond_err", 0.0)),
            r"Data DPS Mix (3-tier, $\sigma_{\mathrm{eff}}$-free)",
            r"$N_{\mathrm{jet}} \geq 1$ ($p_{T,j} > 20$ GeV)",
        ),
    ]

    summary_profiles: dict[str, Any] = {}
    for mode, fname, ylabel, mix_y, mix_e, mix_lab, mode_note in mode_cfg:
        centers, dm, de = compute_profile_from_acc(data_acc, mode=mode)
        fig, (ax, rax) = plt.subplots(
            2, 1, figsize=(7.6, 6.4), sharex=True, gridspec_kw={"height_ratios": [3, 1], "hspace": 0.06}
        )
        ax.plot([0.0, 35.0], [0.0, 35.0], color="gray", ls=":", lw=1.0, alpha=0.6, label=r"$p_{T,j}^{\ell} = p_T^Z$")

        mm = None
        if mc_acc is not None:
            _, mm, me = compute_profile_from_acc(mc_acc, mode=mode)
            ok_m = np.isfinite(mm)
            if np.any(ok_m):
                ax.plot(centers[ok_m], mm[ok_m], "--", lw=1.9, color="#1f77b4", label="MC FullSim (UL17 CP5)")
                ax.fill_between(centers[ok_m], (mm - me)[ok_m], (mm + me)[ok_m], color="#1f77b4", alpha=0.15)

        if mix_y > 0.0:
            ax.axhline(mix_y, color="#9467bd", ls="-", lw=2.0, label=mix_lab)
            ax.axhspan(max(0.0, mix_y - mix_e), mix_y + mix_e, color="#9467bd", alpha=0.20)

        ok_d = np.isfinite(dm)
        if np.any(ok_d):
            ax.errorbar(centers[ok_d], dm[ok_d], yerr=de[ok_d], fmt="o", ms=4.5, lw=1.2, color="black", label="Data Run 2017H", zorder=5)

        vals_top = [dm[ok_d]] if np.any(ok_d) else [np.array([1.0])]
        if mm is not None and np.any(np.isfinite(mm)):
            vals_top.append(mm[np.isfinite(mm)])
        if mode == "incl":
            ax.set_ylim(0.0, max(12.0, float(np.nanmax(np.concatenate(vals_top))) * 1.35))
        else:
            ax.set_ylim(18.0, max(40.0, float(np.nanmax(np.concatenate(vals_top))) * 1.18))

        ax.set_xlim(0.0, 35.0)
        ax.set_ylabel(ylabel, fontsize=10.5)
        ax.legend(frameon=False, loc="upper left", fontsize=8.3)
        ax.text(0.0, 1.02, r"$\mathbf{CMS}\ \mathit{Work\ in\ Progress}$", transform=ax.transAxes, fontsize=11.5)
        ax.text(1.0, 1.02, r"219 pb$^{-1}$ (13 TeV)", transform=ax.transAxes, ha="right", fontsize=10.5)
        ax.text(0.97, 0.95, f"{mode_note}\n{_CMS_CUTS_TEXT}", transform=ax.transAxes, ha="right", va="top", fontsize=7.8)

        rax.axhline(1.0, color="gray", ls="--", lw=1.0)
        r_vals, r_errs = [], []
        if mm is not None:
            r_mc = np.divide(dm, mm, out=np.full_like(dm, np.nan), where=np.isfinite(mm) & (mm > 0))
            re_mc = np.divide(de, mm, out=np.full_like(de, np.nan), where=np.isfinite(mm) & (mm > 0))
            r_vals.append(r_mc)
            r_errs.append(re_mc)
            rax.errorbar(centers, r_mc, yerr=re_mc, fmt="o", ms=3.8, lw=1.0, color="#1f77b4", label="Data / MC")
        if mix_y > 0.0:
            r_mx = dm / mix_y
            re_mx = de / mix_y
            r_vals.append(r_mx)
            r_errs.append(re_mx)
            rax.plot(centers[ok_d], r_mx[ok_d], "s", ms=3.4, mfc="none", mec="#9467bd", alpha=0.85, label="Data / Mix")
        lo_r, hi_r = _dynamic_ratio_ylim(r_vals, r_errs, default_lo=0.5, default_hi=1.6, hard_lo=0.0, hard_hi=4.0)
        rax.set_ylim(lo_r, hi_r)
        rax.set_ylabel("Data / Model", fontsize=9.8)
        rax.set_xlabel(r"$p_T^Z$ [GeV]", fontsize=11)
        rax.legend(frameon=False, loc="upper left", ncol=2, fontsize=8.0)

        fp = out / fname
        fig.savefig(fp, dpi=150, bbox_inches="tight")
        plt.close(fig)
        created.append(str(fp))
        summary_profiles[mode] = {
            "ptz_centers": [round(float(x), 2) for x in centers],
            "data_mean": [round(float(x), 4) if np.isfinite(x) else None for x in dm],
            "mc_mean": [round(float(x), 4) if np.isfinite(x) else None for x in mm] if mm is not None else [],
            "mix_baseline": round(float(mix_y), 4),
        }

    summary = {"mix_stats": mix_stats, "profiles": summary_profiles, "plots": created}
    (out / "prl_fig2_profile_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _extract_fig2_z_worker(args: tuple[str, bool]) -> dict[str, Any]:
    fp, is_mc = args
    import ROOT  # noqa: PLC0415

    ROOT.gROOT.SetBatch(True)
    f = ROOT.TFile.Open(fp)
    t = f.Get("events") or f.Get("ntupliser/events")
    n_tot = int(t.GetEntries())

    def _iter():
        for i in range(n_tot):
            t.GetEntry(i)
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
            yield {"weight": w, "muons": mus, "jets": jets}

    acc = accumulate_fig2_events(_iter())
    f.Close()
    return acc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate PRL 132 Fig. 2 <p_{T,j}^{lead}> vs p_T^Z plots.")
    ap.add_argument("--data-z-dir", default=None, help="Directory with Data Z ROOT files (D7_z_all)")
    ap.add_argument("--mc-z-dir", default=None, help="Directory with MC Z ROOT files (M6_jer)")
    ap.add_argument("--zb-dir", default=None, help="Directory with ZeroBias dijet ROOT files (J_zb_clean)")
    ap.add_argument("--low-dir", default=None, help="Directory with LowEGJet dijet ROOT files (J_low_clean)")
    ap.add_argument("--high-dir", default=None, help="Directory with HighEGJet dijet ROOT files (J_high_clean)")
    ap.add_argument("--out-dir", required=True, help="Output directory for Fig. 2 plots and cache")
    ap.add_argument("--summary-json", default=None, help="Optional mixing_3tier_summary.json for w_zb_pb and p_acc")
    ap.add_argument("--sigma-eff-ref", type=float, default=15.0, help="Reference sigma_eff [mb] for inclusive Mix scale")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-events-per-file-dijet", type=int, default=250000)
    ap.add_argument("--replot-only", default=None, help="Replot directly from existing prl_fig2_profile.npz")
    args = ap.parse_args(argv)

    if args.replot_only:
        data_acc, mc_acc, mix_stats = _load_fig2_npz(args.replot_only)
        res = plot_prl_fig2_profiles(data_acc, mc_acc, mix_stats, args.out_dir, sigma_eff_ref_mb=args.sigma_eff_ref)
        print(f"[fig2] Replotted {len(res['plots'])} figures into {args.out_dir}")
        return 0

    if not all([args.data_z_dir, args.zb_dir, args.low_dir, args.high_dir]):
        ap.error("--data-z-dir, --zb-dir, --low-dir, and --high-dir are required unless --replot-only is set")

    p_acc = 0.9136
    w_zb_pb_override = None
    if args.summary_json and Path(args.summary_json).exists():
        sj = json.loads(Path(args.summary_json).read_text(encoding="utf-8"))
        p_acc = float(sj.get("mixing", {}).get("p_acc", p_acc))
        w_zb_pb_override = float(sj.get("stitch", {}).get("w_zb_pb", 0.0)) or None

    data_files = sorted(glob.glob(str(Path(args.data_z_dir) / "*.root")))
    mc_files = sorted(glob.glob(str(Path(args.mc_z_dir) / "*.root"))) if args.mc_z_dir else []
    zb_files = sorted(glob.glob(str(Path(args.zb_dir) / "*.root")))
    low_files = sorted(glob.glob(str(Path(args.low_dir) / "*.root")))
    high_files = sorted(glob.glob(str(Path(args.high_dir) / "*.root")))

    with mp.Pool(processes=args.workers) as pool:
        data_acc = merge_fig2_accs(pool.map(_extract_fig2_z_worker, [(fp, False) for fp in data_files]))
        mc_acc = merge_fig2_accs(pool.map(_extract_fig2_z_worker, [(fp, True) for fp in mc_files])) if mc_files else None
        zb_donors = [d for sub in pool.map(_extract_dijet_file_worker, [(fp, True, 20.0, 2.0, 20.0, 1e9, 0, False) for fp in zb_files]) for d in sub]
        low_donors = [d for sub in pool.map(_extract_dijet_file_worker, [(fp, False, 20.0, 2.0, 43.0, 133.0, args.max_events_per_file_dijet, False) for fp in low_files]) for d in sub]
        high_donors = [d for sub in pool.map(_extract_dijet_file_worker, [(fp, False, 20.0, 2.0, 133.0, 1e9, args.max_events_per_file_dijet, False) for fp in high_files]) for d in sub]

    w_zb_pb = w_zb_pb_override if w_zb_pb_override is not None else stitch_zb_weight_from_donors(zb_donors, low_donors)["w_zb_pb"]
    pool_mb, _ = build_3tier_donor_pool(zb_donors, low_donors, high_donors, w_zb_pb=w_zb_pb)
    mix_stats = compute_mix_fig2_baseline(pool_mb, p_acc=p_acc, sigma_eff_ref_mb=args.sigma_eff_ref)
    res = plot_prl_fig2_profiles(data_acc, mc_acc, mix_stats, args.out_dir, sigma_eff_ref_mb=args.sigma_eff_ref)
    print(json.dumps(res["mix_stats"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
