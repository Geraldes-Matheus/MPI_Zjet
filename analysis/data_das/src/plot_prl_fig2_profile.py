#!/usr/bin/env python3
"""
plot_prl_fig2_profile.py -- PRL 132 (2024) Fig. 2 profile plot:
Average leading jet transverse momentum <p_{T,j}^{lead}> vs p_T^Z (0-35 GeV)
comparing CMS Run 2017H Data, Official 106X FullSim MC (UL17 CP5), and
unbiased ZeroBias Event Mixing (Z (+) ZeroBias, no EGJet trigger bias or
pT > 20 GeV jet threshold).

Produces CMS Work in Progress (219 pb^-1, 13 TeV) figure:
  - prl_fig2_leadpt_vs_ptz.png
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

from analysis.data_das.src.das_to_onoff_npz import delta_r, select_dimuon
from analysis.data_das.src.run_3tier_data_mixing import _dynamic_ratio_ylim

BINS_PTZ_FIG2 = np.linspace(0.0, 35.0, 36)
_ACC_FIELDS = ("sum_w", "sum_w2", "sum_wpt", "sum_wpt2", "sum_w2pt", "sum_w2pt2")


def make_empty_fig2_acc(bins_ptz: np.ndarray = BINS_PTZ_FIG2) -> dict[str, Any]:
    """Creates an empty Fig. 2 profile accumulator."""
    nb = len(bins_ptz) - 1
    acc: dict[str, Any] = {"bins_ptz": np.asarray(bins_ptz, dtype=float), "n_z_kept": 0}
    for fld in _ACC_FIELDS:
        acc[fld] = np.zeros(nb, dtype=float)
    return acc


def merge_fig2_accs(accs: Iterable[dict[str, Any]], bins_ptz: np.ndarray = BINS_PTZ_FIG2) -> dict[str, Any]:
    """Combines multiple Fig. 2 profile accumulators."""
    out = make_empty_fig2_acc(bins_ptz)
    for a in accs:
        out["n_z_kept"] += int(a["n_z_kept"])
        for fld in _ACC_FIELDS:
            out[fld] += np.asarray(a[fld], dtype=float)
    return out


def accumulate_fig2_events(
    events_iter: Iterable[dict[str, Any]],
    *,
    bins_ptz: np.ndarray = BINS_PTZ_FIG2,
    dr_mu_jet: float = 0.4,
    collect_muon_pairs: bool = False,
) -> dict[str, Any]:
    """Accumulates <p_{T,j}^{lead}> vs p_T^Z over all cleaned recJets (no pT>20 GeV cut)."""
    edges = np.asarray(bins_ptz, dtype=float)
    nb = len(edges) - 1
    acc = make_empty_fig2_acc(edges)
    muon_pairs: list[tuple[dict[str, float], dict[str, float]]] = []

    for ev in events_iter:
        z_info = select_dimuon(ev.get("muons", []))
        if z_info is None:
            continue
        w = float(ev.get("weight", 1.0)) * float(z_info.get("mu_sf", 1.0))
        if not math.isfinite(w) or w == 0.0 or abs(w) > 1e7:
            continue

        acc["n_z_kept"] += 1
        mu1, mu2 = z_info["mu1"], z_info["mu2"]
        if collect_muon_pairs:
            muon_pairs.append(
                (
                    {"eta": float(mu1["eta"]), "phi": float(mu1["phi"])},
                    {"eta": float(mu2["eta"]), "phi": float(mu2["phi"])},
                )
            )

        ptz = float(z_info["ptz"])
        b = int(np.searchsorted(edges, ptz, side="right")) - 1
        if not (0 <= b < nb):
            continue

        lead_pt = 0.0
        for j in ev.get("jets", []):
            if float(j.get("w", 1.0)) <= 0.0:
                continue
            jpt = float(j["pt"])
            if jpt <= 0.0:
                continue
            if delta_r(float(j["eta"]), float(j["phi"]), float(mu1["eta"]), float(mu1["phi"])) <= dr_mu_jet:
                continue
            if delta_r(float(j["eta"]), float(j["phi"]), float(mu2["eta"]), float(mu2["phi"])) <= dr_mu_jet:
                continue
            if jpt > lead_pt:
                lead_pt = jpt

        w2 = w * w
        acc["sum_w"][b] += w
        acc["sum_w2"][b] += w2
        acc["sum_wpt"][b] += w * lead_pt
        acc["sum_wpt2"][b] += w * lead_pt * lead_pt
        acc["sum_w2pt"][b] += w2 * lead_pt
        acc["sum_w2pt2"][b] += w2 * lead_pt * lead_pt

    if collect_muon_pairs:
        acc["muon_pairs"] = muon_pairs
    return acc


def compute_profile_from_acc(acc: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (bin_centers, mean, weighted_sem)."""
    edges = np.asarray(acc["bins_ptz"], dtype=float)
    centers = 0.5 * (edges[:-1] + edges[1:])
    sw = np.asarray(acc["sum_w"], dtype=float)
    sw2 = np.asarray(acc["sum_w2"], dtype=float)
    swpt = np.asarray(acc["sum_wpt"], dtype=float)
    sw2pt = np.asarray(acc["sum_w2pt"], dtype=float)
    sw2pt2 = np.asarray(acc["sum_w2pt2"], dtype=float)

    mean = np.full_like(centers, np.nan)
    err = np.full_like(centers, np.nan)
    ok = sw > 0.0
    mean[ok] = swpt[ok] / sw[ok]
    var_num = sw2pt2[ok] - 2.0 * mean[ok] * sw2pt[ok] + (mean[ok] ** 2) * sw2[ok]
    err[ok] = np.sqrt(np.maximum(var_num, 0.0)) / sw[ok]
    return centers, mean, err


def compute_zb_mix_fig2_baseline(
    zb_events_jets: list[list[dict[str, float]]],
    muon_pairs: list[tuple[dict[str, float], dict[str, float]]] | None = None,
    *,
    dr_mu_jet: float = 0.4,
    seed: int = 42,
) -> dict[str, float]:
    """Computes unbiased ZeroBias <p_{T,j}^{lead}> baseline (including 0-jet crossings)."""
    n_ev = len(zb_events_jets)
    if n_ev == 0:
        return {"mean": 0.0, "err": 0.0, "frac_ge1": 0.0, "n_events": 0}

    rng = np.random.default_rng(seed)
    n_mu = len(muon_pairs) if muon_pairs else 0
    leads = np.zeros(n_ev, dtype=float)
    for idx, jets in enumerate(zb_events_jets):
        if not jets:
            continue
        mu_pair = muon_pairs[int(rng.integers(0, n_mu))] if n_mu > 0 else None
        best = 0.0
        for j in jets:
            if float(j.get("w", 1.0)) <= 0.0:
                continue
            jpt = float(j["pt"])
            if jpt <= 0.0:
                continue
            if mu_pair is not None:
                m1, m2 = mu_pair
                if delta_r(float(j["eta"]), float(j["phi"]), float(m1["eta"]), float(m1["phi"])) <= dr_mu_jet:
                    continue
                if delta_r(float(j["eta"]), float(j["phi"]), float(m2["eta"]), float(m2["phi"])) <= dr_mu_jet:
                    continue
            if jpt > best:
                best = jpt
        leads[idx] = best

    mean = float(np.mean(leads))
    err = float(np.std(leads, ddof=1) / math.sqrt(n_ev)) if n_ev > 1 else 0.0
    frac_ge1 = float(np.mean(leads > 0.0))
    return {"mean": mean, "err": err, "frac_ge1": frac_ge1, "n_events": int(n_ev)}


def _save_fig2_npz(
    out_npz: Path,
    data_acc: dict[str, Any],
    mc_acc: dict[str, Any] | None,
    mix_stats: dict[str, float],
) -> None:
    payload: dict[str, Any] = {"bins_ptz": data_acc["bins_ptz"], "mix_stats_json": np.array([json.dumps(mix_stats)])}
    for fld in _ACC_FIELDS:
        payload[f"data_{fld}"] = data_acc[fld]
        if mc_acc is not None:
            payload[f"mc_{fld}"] = mc_acc[fld]
    np.savez_compressed(out_npz, **payload)


def _load_fig2_npz(in_npz: str | Path) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, float]]:
    with np.load(in_npz) as z:
        bins = np.asarray(z["bins_ptz"], dtype=float)
        data_acc = make_empty_fig2_acc(bins)
        has_mc = "mc_sum_w" in z.files
        mc_acc = make_empty_fig2_acc(bins) if has_mc else None
        for fld in _ACC_FIELDS:
            data_acc[fld] = np.asarray(z[f"data_{fld}"], dtype=float)
            if mc_acc is not None:
                mc_acc[fld] = np.asarray(z[f"mc_{fld}"], dtype=float)
        mix_stats = json.loads(str(z["mix_stats_json"][0]))
    return data_acc, mc_acc, mix_stats


def plot_prl_fig2_profile(
    data_acc: dict[str, Any],
    mc_acc: dict[str, Any] | None,
    mix_stats: dict[str, float],
    out_dir: str | Path,
) -> dict[str, Any]:
    """Generates the single PRL Fig. 2 <p_{T,j}^{lead}> vs p_T^Z plot, cache, and JSON."""
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _save_fig2_npz(out / "prl_fig2_profile.npz", data_acc, mc_acc, mix_stats)

    centers, dm, de = compute_profile_from_acc(data_acc)
    fig, (ax, rax) = plt.subplots(
        2, 1, figsize=(7.6, 6.4), sharex=True, gridspec_kw={"height_ratios": [3, 1], "hspace": 0.06}
    )
    ax.plot([0.0, 35.0], [0.0, 35.0], color="gray", ls=":", lw=1.0, alpha=0.6, label=r"$p_{T,j}^{\ell} = p_T^Z$")

    mm = None
    if mc_acc is not None:
        _, mm, me = compute_profile_from_acc(mc_acc)
        ok_m = np.isfinite(mm)
        if np.any(ok_m):
            ax.plot(centers[ok_m], mm[ok_m], "--", lw=1.9, color="#1f77b4", label="MC FullSim (UL17 CP5)")
            ax.fill_between(centers[ok_m], (mm - me)[ok_m], (mm + me)[ok_m], color="#1f77b4", alpha=0.15)

    mix_y = float(mix_stats.get("mean", 0.0))
    mix_e = float(mix_stats.get("err", 0.0))
    if mix_y > 0.0:
        ax.axhline(mix_y, color="#9467bd", ls="-", lw=2.0, label=r"Data Mix ($Z \oplus$ ZeroBias, unbiased)")
        ax.axhspan(max(0.0, mix_y - mix_e), mix_y + mix_e, color="#9467bd", alpha=0.22)

    ok_d = np.isfinite(dm)
    if np.any(ok_d):
        ax.errorbar(centers[ok_d], dm[ok_d], yerr=de[ok_d], fmt="o", ms=4.3, lw=1.1, color="black", label="Data Run 2017H", zorder=5)

    ax.set_xlim(0.0, 35.0)
    ax.set_ylim(0.0, 35.0)
    ax.set_ylabel(r"$\langle p_{T,j}^{\ell}\rangle$ [GeV]", fontsize=11)
    ax.legend(frameon=False, loc="upper left", fontsize=8.8)
    ax.text(0.0, 1.02, r"$\mathbf{CMS}\ \mathit{Work\ in\ Progress}$", transform=ax.transAxes, fontsize=11.5)
    ax.text(1.0, 1.02, r"219 pb$^{-1}$ (13 TeV)", transform=ax.transAxes, ha="right", fontsize=10.5)
    cuts_txt = (
        r"$\mathrm{anti}\text{-}k_T\ R=0.4\ (\mathrm{all\ recJets,\ Tight\ ID}),\ \Delta R(\mu,j)>0.4$" + "\n"
        r"$60 < M_{\mu\mu} < 120\ \mathrm{GeV},\ p_T^\mu>25\ \mathrm{GeV},\ |y_\mu|<2.4$"
    )
    ax.text(0.97, 0.06, cuts_txt, transform=ax.transAxes, ha="right", va="bottom", fontsize=7.8)

    rax.axhline(1.0, color="gray", ls="--", lw=1.0)
    if mm is not None:
        r_mc = np.divide(dm, mm, out=np.full_like(dm, np.nan), where=np.isfinite(mm) & (mm > 0))
        re_mc = np.divide(de, mm, out=np.full_like(de, np.nan), where=np.isfinite(mm) & (mm > 0))
        rax.errorbar(centers, r_mc, yerr=re_mc, fmt="o", ms=3.8, lw=1.0, color="black", label="Data / MC")
        lo_r, hi_r = _dynamic_ratio_ylim([r_mc], [re_mc], default_lo=0.75, default_hi=1.35, hard_lo=0.4, hard_hi=2.0)
    else:
        lo_r, hi_r = 0.75, 1.35
    rax.set_ylim(lo_r, hi_r)
    rax.set_ylabel("Data / MC", fontsize=10)
    rax.set_xlabel(r"$p_T^Z$ [GeV]", fontsize=11)

    fp = out / "prl_fig2_leadpt_vs_ptz.png"
    fig.savefig(fp, dpi=150, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "mix_stats": mix_stats,
        "ptz_centers": [round(float(x), 2) for x in centers],
        "data_mean": [round(float(x), 4) if np.isfinite(x) else None for x in dm],
        "mc_mean": [round(float(x), 4) if np.isfinite(x) else None for x in mm] if mm is not None else [],
        "plots": [str(fp)],
    }
    (out / "prl_fig2_profile_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _extract_fig2_z_worker(args: tuple[str, bool, bool]) -> dict[str, Any]:
    fp, is_mc, collect_mu = args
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
                    "phi": float(j.p4.Phi()),
                    "w": float(j.Weight()),
                }
                for j in t.recJets
                if float(j.Weight()) > 0.0
            ]
            yield {"weight": w, "muons": mus, "jets": jets}

    acc = accumulate_fig2_events(_iter(), collect_muon_pairs=collect_mu)
    f.Close()
    return acc


def _extract_zb_fig2_worker(args: tuple[str, int]) -> list[list[dict[str, float]]]:
    fp, max_events = args
    import ROOT  # noqa: PLC0415

    ROOT.gROOT.SetBatch(True)
    f = ROOT.TFile.Open(fp)
    t = f.Get("events") or f.Get("ntupliser/events")
    n_tot = int(t.GetEntries())
    n_read = n_tot if max_events <= 0 else min(n_tot, int(max_events))
    has_zb_trig = bool(t.GetBranch("zbTrigger"))

    out_events: list[list[dict[str, float]]] = []
    for i in range(n_read):
        t.GetEntry(i)
        if has_zb_trig and len(t.zbTrigger.Bit) > 0 and not bool(t.zbTrigger.Bit[0]):
            continue
        jets = [
            {"pt": float(j.CorrPt()), "eta": float(j.p4.Eta()), "phi": float(j.p4.Phi()), "w": float(j.Weight())}
            for j in t.recJets
            if float(j.Weight()) > 0.0 and float(j.CorrPt()) > 0.0
        ]
        out_events.append(jets)
    f.Close()
    return out_events


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate PRL 132 Fig. 2 <p_{T,j}^{lead}> vs p_T^Z plot.")
    ap.add_argument("--data-z-dir", default=None, help="Directory with Data Z ROOT files (D7_z_all)")
    ap.add_argument("--mc-z-dir", default=None, help="Directory with MC Z ROOT files (M6_jer)")
    ap.add_argument("--zb-raw-dir", default=None, help="Directory with unbiased ZeroBias ROOT files")
    ap.add_argument("--out-dir", required=True, help="Output directory for Fig. 2 plot and cache")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-events-zb-per-file", type=int, default=200000)
    ap.add_argument("--replot-only", default=None, help="Replot directly from existing prl_fig2_profile.npz")
    args = ap.parse_args(argv)

    if args.replot_only:
        data_acc, mc_acc, mix_stats = _load_fig2_npz(args.replot_only)
        res = plot_prl_fig2_profile(data_acc, mc_acc, mix_stats, args.out_dir)
        print(f"[fig2] Replotted {len(res['plots'])} figure into {args.out_dir}")
        return 0

    if not args.data_z_dir or not args.zb_raw_dir:
        ap.error("--data-z-dir and --zb-raw-dir are required unless --replot-only is set")

    data_files = sorted(glob.glob(str(Path(args.data_z_dir) / "*.root")))
    mc_files = sorted(glob.glob(str(Path(args.mc_z_dir) / "*.root"))) if args.mc_z_dir else []
    zb_files = sorted(glob.glob(str(Path(args.zb_raw_dir) / "*.root")))
    if not data_files or not zb_files:
        raise FileNotFoundError("Missing .root files in --data-z-dir or --zb-raw-dir")

    with mp.Pool(processes=args.workers) as pool:
        d_parts = pool.map(_extract_fig2_z_worker, [(fp, False, True) for fp in data_files])
        muon_pairs = [mpair for p in d_parts for mpair in p.get("muon_pairs", [])]
        data_acc = merge_fig2_accs(d_parts)
        mc_acc = merge_fig2_accs(pool.map(_extract_fig2_z_worker, [(fp, True, False) for fp in mc_files])) if mc_files else None
        zb_events = [ev for sub in pool.map(_extract_zb_fig2_worker, [(fp, args.max_events_zb_per_file) for fp in zb_files]) for ev in sub]

    mix_stats = compute_zb_mix_fig2_baseline(zb_events, muon_pairs=muon_pairs)
    res = plot_prl_fig2_profile(data_acc, mc_acc, mix_stats, args.out_dir)
    print(json.dumps(res["mix_stats"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
