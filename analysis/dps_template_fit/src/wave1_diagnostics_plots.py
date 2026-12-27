#!/usr/bin/env python3
"""
wave1_diagnostics_plots.py

Executa as 5 checagens read-only da Onda 1 sobre os arquivos ja existentes da
Campanha 008 e gera os graficos diagnosticos comparando:
  ON vs OFF vs cat=0 (SPS) vs cat=0+1 (sps01) vs cat=1 (sDPS) vs cat=2 (dpstruth) vs MIX cDPS.

Uso:
  python3 -m analysis.dps_template_fit.src.wave1_diagnostics_plots \
      --npz <merged_v2.npz> \
      [--truth-dir <dir_cat_txt>] \
      [--list-mix <file_list_mixing.txt>] \
      [--list-onoff <file_list_onoffmix.txt>] \
      [--camp007-json <fit_v3_results_cz2_eq2.json>] \
      --outdir results/campaigns/campaign_009_model_validation/diagnostics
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
from scipy.stats import chi2 as chi2dist

from analysis.common.io.onoff_common import CUTS, EDGES
from analysis.dps_template_fit.src.fit_fdps import Jobs, inner, mk_shape, nsel, rate_fit_joint, mk_rate, mk_rate_with_f0, get_cov, sig_from_g, shape_fit

MAX_ABS_WEIGHT = 1.0e7
ALL_LABELS = ("on", "off", "mix", "sps", "sdps", "sps01", "dpstruth")
PLOT_COLORS = {
    "on": "#111111",
    "off": "#1f77b4",
    "sps": "#2ca02c",
    "sps01": "#17becf",
    "sdps": "#ff7f0e",
    "dpstruth": "#9467bd",
    "mix": "#d62728",
}
PLOT_NAMES = {
    "on": "MPI ON",
    "off": "MPI OFF",
    "sps": "cat=0 (SPS)",
    "sps01": "cat=0+1 (sps01)",
    "sdps": "cat=1 (sDPS)",
    "dpstruth": "cat=2 (dpstruth)",
    "mix": "MIX cDPS",
}
XL = {"dptrel": r"$\Delta p_T^{\mathrm{rel}}$", "ds": r"$\Delta S$ [rad]", "dphijj": r"$\Delta\phi_{jj}$ [rad]"}


def _neff(sw: np.ndarray, sw2: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(sw2 > 0, (sw ** 2) / sw2, 0.0)


BRANCH_SUFFIX = {"default": ".cat.txt", "common_prl": ".prl.cat.txt", "ak4_full": ".ak4full.cat.txt"}


def _load_truth_rows(truth_dir: str, branch: str = "default") -> Tuple[np.ndarray, int]:
    suffix = BRANCH_SUFFIX.get(branch, ".cat.txt")
    files = sorted(glob.glob(os.path.join(truth_dir, f"*{suffix}")))
    rows = []
    n_spikes = 0
    for fp in files:
        if branch == "default" and (fp.endswith(".prl.cat.txt") or fp.endswith(".ak4full.cat.txt")):
            continue
        if os.path.getsize(fp) <= 40:
            continue
        arr = np.loadtxt(fp, ndmin=2)
        if arr.size == 0 or arr.shape[1] not in (12, 22):
            continue
        mask = np.isfinite(arr[:, 0]) & (np.abs(arr[:, 0]) <= MAX_ABS_WEIGHT)
        n_spikes += int(np.sum(~mask))
        if np.any(mask):
            rows.append(arr[mask])
    if not rows:
        return np.zeros((0, 12)), n_spikes
    return np.vstack(rows), n_spikes


def check_neff_and_neg_weights(
    labs: Dict[str, Jobs],
    cuts: Sequence[str],
    sels: Sequence[str],
    obs_list: Sequence[str],
    truth_rows: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {"by_label": {}, "truth_event_neg_fraction": {}}
    all_cuts = list(dict.fromkeys(list(cuts) + ["incl"]))
    for lab, jb in labs.items():
        tot = jb.tot
        lres: Dict[str, Any] = {}
        for c in all_cuts:
            if f"nz_{c}" not in tot:
                continue
            nz_w, nz_w2, nz_raw = float(tot[f"nz_{c}"][0]), float(tot[f"nz_{c}"][1]), float(tot[f"nz_{c}"][2])
            cres: Dict[str, Any] = {
                "nz_w": nz_w,
                "nz_neff": float((nz_w ** 2) / nz_w2) if nz_w2 > 0 else 0.0,
                "nz_raw": nz_raw,
                "obs": {},
            }
            for s in sels:
                for o in obs_list:
                    key = f"h_{o}_{s}_{c}"
                    if key not in tot:
                        continue
                    h = inner(tot, o, s, c)
                    sw, sw2 = h[0], h[1]
                    ne_bins = _neff(sw, sw2)
                    tot_w, tot_w2 = float(sw.sum()), float(sw2.sum())
                    cres["obs"][f"{o}_{s}"] = {
                        "sum_w": tot_w,
                        "neff_tot": float((tot_w ** 2) / tot_w2) if tot_w2 > 0 else 0.0,
                        "neff_min_bin": float(np.min(ne_bins)),
                        "neff_bins": [float(x) for x in ne_bins],
                        "n_nonpos_bins": int(np.sum(sw <= 0.0)),
                    }
            lres[c] = cres
        out["by_label"][lab] = lres

    if truth_rows is not None and len(truth_rows) > 0:
        w = truth_rows[:, 0]
        ptz = truth_rows[:, 1]
        nj = truth_rows[:, 2].astype(int)
        for c in all_cuts:
            cut_val = CUTS[c]
            for s in sels:
                m = (ptz < cut_val) & ((nj >= 2) if s == "ge2" else (nj == 2))
                ws = w[m]
                out["truth_event_neg_fraction"][f"{c}_{s}"] = {
                    "n_events": int(len(ws)),
                    "f_neg_count": float(np.mean(ws < 0)) if len(ws) else 0.0,
                    "sum_w": float(np.sum(ws)),
                    "sum_abs_w": float(np.sum(np.abs(ws))),
                }
    return out


def check_truth_eq2_vs_ge2_and_spikes(
    truth_rows: Optional[np.ndarray],
    n_spikes: int,
    labs: Dict[str, Jobs],
) -> Dict[str, Any]:
    if truth_rows is None or len(truth_rows) == 0:
        return {"available": False, "n_spikes_gt_1e7": int(n_spikes)}
    w, ptz, nj = truth_rows[:, 0], truth_rows[:, 1], truth_rows[:, 2].astype(int)
    cat_gen = (truth_rows[:, 5] > 0.5).astype(int) + (truth_rows[:, 6] > 0.5).astype(int)
    cat_dr = (truth_rows[:, 3] > 0.5).astype(int) + (truth_rows[:, 4] > 0.5).astype(int)

    res: Dict[str, Any] = {
        "available": True,
        "n_ge2j_kept": int(len(truth_rows)),
        "n_eq2j_kept": int(np.sum(nj == 2)),
        "n_spikes_gt_1e7": int(n_spikes),
        "by_cut": {},
    }
    for c, cut_val in CUTS.items():
        cres: Dict[str, Any] = {}
        for s in ("eq2", "ge2"):
            m = (ptz < cut_val) & ((nj == 2) if s == "eq2" else (nj >= 2))
            for meth, cat in (("gen", cat_gen), ("dr", cat_dr)):
                wc = np.array([np.sum(w[m & (cat == k)]) for k in (0, 1, 2)], float)
                wt = float(wc.sum())
                fr = (wc / wt).tolist() if wt != 0 else [0.0, 0.0, 0.0]
                cres[f"{s}_{meth}"] = {"f_sps": fr[0], "f_sdps": fr[1], "f_cdps": fr[2], "w_tot": wt}
            if truth_rows.shape[1] == 22:
                same_col = truth_rows[:, 13].astype(int)
                m2 = m & (cat_gen == 2)
                w_same = float(np.sum(w[m2 & (same_col == 1)]))
                w_diff = float(np.sum(w[m2 & (same_col == 0)]))
                cres[f"{s}_same_mpi"] = {
                    "n_same": int(np.sum(same_col[m2] == 1)),
                    "n_diff": int(np.sum(same_col[m2] == 0)),
                    "same_frac_w": float(w_same / (w_same + w_diff)) if (w_same + w_diff) > 0 else float("nan"),
                }
        if all(k in labs for k in ("sps", "sdps", "dpstruth")):
            for s in ("eq2", "ge2"):
                w_npz = np.array([nsel(labs[k].tot, c, s) for k in ("sps", "sdps", "dpstruth")], float)
                wt = float(w_npz.sum())
                cres[f"{s}_npz"] = (w_npz / wt).tolist() if wt != 0 else [0.0, 0.0, 0.0]
        res["by_cut"][c] = cres
    return res


def check_z_plus_1j_and_mix_sdps_readiness(labs: Dict[str, Jobs], cuts: Sequence[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if "off" not in labs or "on" not in labs:
        return {"available": False}
    off_tot, on_tot = labs["off"].tot, labs["on"].tot
    for c in list(dict.fromkeys(list(cuts) + ["incl"])):
        if f"nj_{c}" not in off_tot:
            continue
        nj_off_w, nj_off_w2 = off_tot[f"nj_{c}"][0], off_tot[f"nj_{c}"][1]
        nj_on_w, nj_on_w2 = on_tot[f"nj_{c}"][0], on_tot[f"nj_{c}"][1]
        nz_off, nz_on = float(off_tot[f"nz_{c}"][0]), float(on_tot[f"nz_{c}"][0])
        r1_off = float(nj_off_w[1] / nz_off) if nz_off > 0 else 0.0
        r1_on = float(nj_on_w[1] / nz_on) if nz_on > 0 else 0.0
        f0_off = float(nj_off_w[0] / nz_off) if nz_off > 0 else 0.0
        f0_on = float(nj_on_w[0] / nz_on) if nz_on > 0 else 0.0
        out[c] = {
            "off_nj_0_1_2": [float(nj_off_w[0]), float(nj_off_w[1]), float(nj_off_w[2])],
            "on_nj_0_1_2": [float(nj_on_w[0]), float(nj_on_w[1]), float(nj_on_w[2])],
            "neff_off_1j": float((nj_off_w[1] ** 2) / nj_off_w2[1]) if nj_off_w2[1] > 0 else 0.0,
            "neff_on_1j": float((nj_on_w[1] ** 2) / nj_on_w2[1]) if nj_on_w2[1] > 0 else 0.0,
            "r1_off": r1_off,
            "r1_on": r1_on,
            "mpi_frac_in_z1j_est": float((r1_on - r1_off) / r1_on) if r1_on > 0 else 0.0,
            "ratio_nj1_nj0_off": float(nj_off_w[1] / nj_off_w[0]) if nj_off_w[0] > 0 else 0.0,
            "ratio_nj1_nj0_on": float(nj_on_w[1] / nj_on_w[0]) if nj_on_w[0] > 0 else 0.0,
            "f0_off": f0_off,
            "f0_on": f0_on,
            "f0_on_over_f0_off": float(f0_on / f0_off) if f0_off > 0 else 0.0,
        }
    return out


def _extract_off_mix_summary(labs: Dict[str, Jobs], cut: str = "cz2", sel: str = "eq2", obs: Sequence[str] = ("dptrel", "ds")) -> Optional[Dict[str, Any]]:
    if not all(k in labs for k in ("on", "off", "mix")):
        return None
    on, sp, mx = labs["on"], labs["off"], labs["mix"]
    von, _ = on.jk(lambda t: np.array([nsel(t, cut, sel) / t[f"nz_{cut}"][0], t[f"nj_{cut}"][0][0] / t[f"nz_{cut}"][0]]))
    vs, _ = sp.jk(lambda t: np.array([nsel(t, cut, sel) / t[f"nz_{cut}"][0]]))
    vm, _ = mx.jk(lambda t: np.array([nsel(t, cut, sel) / t[f"nz0_{cut}"][0]]))
    r_on, f0 = float(von[0]), float(von[1])
    r_off, T = float(vs[0]), float(vm[0])

    o1 = [obs[0]]
    fr, fbr = mk_rate(o1, sel, cut)
    ft, fbt = mk_rate(o1, sel, cut, norm="nz0")
    rsp_v, CRsp = get_cov(sp, fr, fbr, "off(taxa)")
    T_v, CT = get_cov(mx, ft, fbt, "mix(T)")
    fr_j, fbr_j = mk_rate_with_f0(o1, sel, cut)
    zon_v, Cz_on = get_cov(on, fr_j, fbr_j, "on(taxa+f0)")
    rf = rate_fit_joint(zon_v[:-1], rsp_v, T_v, f0, Cz_on, CRsp, CT)
    s_rate, _, _ = sig_from_g(rf["g"], rf["el"], rf["eh"])
    f_rate = float(rf["g"] * (f0 * T_v).sum() / zon_v[:-1].sum()) if zon_v[:-1].sum() > 0 else float("nan")

    fs, fbs = mk_shape(list(obs), sel, cut)
    pon, Cpon = get_cov(on, fs, fbs, "on(forma)")
    ps, Cps = get_cov(sp, fs, fbs, "off(forma)")
    pm, Cpm = get_cov(mx, fs, fbs, "mix(forma)")
    nb = len(pon) // len(obs)
    sf = shape_fit(pon, Cpon, ps, Cps, pm, Cpm, [(k * nb, (k + 1) * nb) for k in range(len(obs))])
    s_shape = float(f0 * T / (sf["f"] * r_on)) if sf["f"] > 0 and r_on > 0 else float("nan")
    return {
        "f0": f0, "T": T, "r_on": r_on, "r_off": r_off,
        "f_rate": f_rate, "sigma_eff_rate": float(s_rate),
        "f_shape": float(sf["f"]), "sigma_eff_shape": s_shape,
        "sigma_eff_integral": float(f0 * T / (r_on - r_off)) if r_on > r_off else float("nan"),
    }


def check_camp007_vs_camp008_drift(labs: Dict[str, Jobs], camp007_json: Optional[str]) -> Dict[str, Any]:
    cur = _extract_off_mix_summary(labs, cut="cz2", sel="eq2", obs=("dptrel", "ds"))
    out: Dict[str, Any] = {"current_cz2_eq2": cur}
    if camp007_json and os.path.exists(camp007_json) and cur is not None:
        with open(camp007_json, encoding="utf-8") as fh:
            j7 = json.load(fh)
        if isinstance(j7, list):
            matches = [r for r in j7 if isinstance(r, dict) and r.get("cut") == "cz2"]
            rec = matches[0] if matches else None
        else:
            rec = j7 if j7.get("cut", "cz2") == "cz2" else None
        if rec is None:
            out["camp007_match_error"] = "cut=='cz2' nao encontrado no camp007_json"
            return out
        seff7 = float(rec.get("rate_fit", {}).get("sigma_eff", np.nan))
        f7 = float(rec.get("rate_fit", {}).get("f_dps", np.nan))
        out["camp007_rate_sigma_eff"] = seff7
        out["camp007_rate_f_dps"] = f7
        if np.isfinite(seff7) and seff7 > 0 and np.isfinite(cur["sigma_eff_rate"]):
            out["rel_change_sigma_eff_pct"] = float((cur["sigma_eff_rate"] / seff7 - 1.0) * 100.0)
            out["rel_change_f_dps_pct"] = float((cur["f_rate"] / f7 - 1.0) * 100.0) if f7 > 0 else float("nan")
    return out


def check_mix_vs_onoff_file_overlap(
    list_mix: Optional[str],
    list_onoff: Optional[str],
    off_dir: Optional[str] = None,
) -> Dict[str, Any]:
    if not list_mix or not os.path.exists(list_mix):
        return {"available": False}
    z_mix = set()
    with open(list_mix, encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            tok = s.split()[0]
            z_mix.add(os.path.basename(tok))
    z_off = set()
    off_source = "file_list"
    if list_onoff and os.path.exists(list_onoff):
        with open(list_onoff, encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                parts = s.replace(",", " ").split()
                if "off" in parts:
                    for p in parts:
                        if p.endswith(".hepmc.gz") or p.endswith(".hepmc"):
                            z_off.add(os.path.basename(p))
    if not z_off and off_dir and os.path.isdir(off_dir):
        off_source = "off_dir"
        for fp in glob.glob(os.path.join(off_dir, "*.hepmc*")):
            if not fp.endswith(".xsec.json"):
                z_off.add(os.path.basename(fp))
    if not z_off:
        return {"available": False, "n_mix_z_files": len(z_mix), "n_onoff_off_files": 0}
    inter = sorted(z_mix & z_off)
    return {
        "available": True,
        "off_source": off_source,
        "n_mix_z_files": len(z_mix),
        "n_onoff_off_files": len(z_off),
        "n_overlap": len(inter),
        "overlap_frac_of_mix": float(len(inter) / len(z_mix)) if z_mix else 0.0,
        "overlap_frac_of_off": float(len(inter) / len(z_off)) if z_off else 0.0,
        "sample_overlap_files": inter[:10],
    }


def compute_diagnostics(
    npz_path: str,
    truth_dir: Optional[str] = None,
    list_mix: Optional[str] = None,
    list_onoff: Optional[str] = None,
    off_dir: Optional[str] = None,
    camp007_json: Optional[str] = None,
    cuts: Sequence[str] = ("cz2", "cz5", "cz10", "cz20"),
    sels: Sequence[str] = ("eq2", "ge2"),
    obs_list: Sequence[str] = ("dptrel", "ds", "dphijj"),
) -> Tuple[Dict[str, Any], np.lib.npyio.NpzFile, Dict[str, Jobs]]:
    d = np.load(npz_path)
    labs = {l: Jobs(d, l) for l in ALL_LABELS if any(k.startswith(l + "__") for k in d.files)}
    truth_rows, n_spikes = _load_truth_rows(truth_dir) if truth_dir else (None, 0)

    summary = {
        "npz": npz_path,
        "labels_present": sorted(labs.keys()),
        "jobs_per_label": {k: v.J for k, v in labs.items()},
        "checks": {
            "1_neff_and_neg_weights": check_neff_and_neg_weights(labs, cuts, sels, obs_list, truth_rows),
            "2_truth_eq2_vs_ge2_and_spikes": check_truth_eq2_vs_ge2_and_spikes(truth_rows, n_spikes, labs),
            "3_z_plus_1j_and_mix_sdps_readiness": check_z_plus_1j_and_mix_sdps_readiness(labs, cuts),
            "4_camp007_vs_camp008_drift": check_camp007_vs_camp008_drift(labs, camp007_json),
            "5_mix_vs_onoff_file_overlap": check_mix_vs_onoff_file_overlap(list_mix, list_onoff, off_dir=off_dir),
        },
    }
    return summary, d, labs


def _shape_with_err(jb: Jobs, obs: str, sel: str, cut: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    fs, fbs = mk_shape([obs], sel, cut)
    p, cov = get_cov(jb, fs, fbs, f"{obs}_{sel}_{cut}")
    return p, np.sqrt(np.clip(np.diag(cov), 0.0, None)), cov


def make_diagnostic_plots(
    d: Any,
    labs: Dict[str, Jobs],
    outdir: str,
    cuts: Sequence[str] = ("cz2", "cz5", "cz10", "cz20"),
    sels: Sequence[str] = ("eq2", "ge2"),
    obs_list: Sequence[str] = ("dptrel", "ds", "dphijj"),
) -> List[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(outdir, exist_ok=True)
    saved: List[str] = []
    st = lambda y: np.append(y, y[-1])

    for cut in cuts:
        # Plot D: multiplicidade nj = 0..5 normalizada por N_Z (ON vs OFF)
        if "on" in labs and "off" in labs and f"nj_{cut}" in labs["on"].tot:
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.2, 5.2), sharex=True, gridspec_kw={"height_ratios": [2.4, 1]}, constrained_layout=True)
            js = np.arange(6)
            for lab in ("on", "off"):
                val, cov = labs[lab].jk(lambda t: t[f"nj_{cut}"][0][:6] / t[f"nz_{cut}"][0])
                err = np.sqrt(np.clip(np.diag(cov), 0.0, None)) if cov is not None else np.zeros(6)
                ax1.errorbar(js + (0.06 if lab == "off" else -0.06), val, yerr=err, fmt="o-", color=PLOT_COLORS[lab], label=PLOT_NAMES[lab])
            on_r, _ = labs["on"].jk(lambda t: t[f"nj_{cut}"][0][:6] / t[f"nz_{cut}"][0])
            off_r, _ = labs["off"].jk(lambda t: t[f"nj_{cut}"][0][:6] / t[f"nz_{cut}"][0])
            with np.errstate(divide="ignore", invalid="ignore"):
                ax2.plot(js, np.where(off_r > 0, on_r / off_r, np.nan), "ko-")
            ax2.axhline(1.0, color="0.4", ls="--", lw=1)
            ax1.set_yscale("log")
            ax1.set_ylabel(r"$N(Z + n_{\mathrm{jets}}) / N_Z$")
            ax1.set_title(f"Multiplicidade de Jatos Normalizada [{cut}]")
            ax1.legend(frameon=False)
            ax1.grid(alpha=0.25)
            ax2.set_xlabel(r"$n_{\mathrm{jets}}$ (charged anti-$k_T$, $R=0.5$)")
            ax2.set_ylabel("ON / OFF")
            ax2.grid(alpha=0.25)
            for ext in ("png", "pdf"):
                p = os.path.join(outdir, f"plotD_nj_multiplicity_{cut}.{ext}")
                fig.savefig(p, dpi=140)
                saved.append(p)
            plt.close(fig)

        for sel in sels:
            for obs in obs_list:
                e = np.asarray(d[f"edge_{obs}"], float) if f"edge_{obs}" in d.files else EDGES[obs]
                ctr = 0.5 * (e[:-1] + e[1:])
                shapes = {}
                for lab in ALL_LABELS:
                    if lab in labs and f"h_{obs}_{sel}_{cut}" in labs[lab].tot:
                        shapes[lab] = _shape_with_err(labs[lab], obs, sel, cut)

                if "on" not in shapes:
                    continue

                # Plot A: todas as formas normalizadas + razao vs ON
                fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.8, 5.6), sharex=True, gridspec_kw={"height_ratios": [2.5, 1]}, constrained_layout=True)
                p_on, e_on, _ = shapes["on"]
                for lab in ALL_LABELS:
                    if lab not in shapes:
                        continue
                    p, err, _ = shapes[lab]
                    ax1.step(e, st(p), where="post", color=PLOT_COLORS[lab], lw=1.6, label=PLOT_NAMES[lab])
                    ax1.fill_between(e, st(p - err), st(p + err), step="post", color=PLOT_COLORS[lab], alpha=0.14)
                    if lab != "on":
                        with np.errstate(divide="ignore", invalid="ignore"):
                            ax2.step(e, st(np.where(p_on > 0, p / p_on, np.nan)), where="post", color=PLOT_COLORS[lab], lw=1.3)
                ax2.axhline(1.0, color="k", ls="--", lw=1)
                ax1.set_yscale("log")
                ax1.set_ylabel("Forma normalizada")
                ax1.set_title(f"Comparacao de Formas [{obs}, {sel}, {cut}]")
                ax1.legend(frameon=False, fontsize=8, ncol=2)
                ax1.grid(alpha=0.25)
                ax2.set_xlabel(XL.get(obs, obs))
                ax2.set_ylabel("Ratio / ON")
                ax2.set_ylim(0.2, 2.2)
                ax2.grid(alpha=0.25)
                for ext in ("png", "pdf"):
                    p = os.path.join(outdir, f"plotA_all_shapes_{obs}_{sel}_{cut}.{ext}")
                    fig.savefig(p, dpi=140)
                    saved.append(p)
                plt.close(fig)

                # Plot B: OFF vs cat=0 (SPS) vs cat=0+1 (sps01)
                if "off" in shapes and "sps" in shapes:
                    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.4, 5.2), sharex=True, gridspec_kw={"height_ratios": [2.4, 1]}, constrained_layout=True)
                    p_off, e_off, _ = shapes["off"]
                    for lab in ("off", "sps", "sps01"):
                        if lab not in shapes:
                            continue
                        p, err, _ = shapes[lab]
                        ax1.step(e, st(p), where="post", color=PLOT_COLORS[lab], lw=1.7, label=PLOT_NAMES[lab])
                        ax1.fill_between(e, st(p - err), st(p + err), step="post", color=PLOT_COLORS[lab], alpha=0.16)
                        if lab != "off":
                            with np.errstate(divide="ignore", invalid="ignore"):
                                ax2.errorbar(ctr, np.where(p_off > 0, p / p_off, np.nan), yerr=np.where(p_off > 0, err / p_off, np.nan), fmt="o", ms=3.5, color=PLOT_COLORS[lab], label=f"{lab}/OFF")
                    ax2.axhline(1.0, color="k", ls="--", lw=1)
                    ax1.set_yscale("log")
                    ax1.set_ylabel("Forma normalizada")
                    ax1.set_title(f"Fundos: OFF vs SPS vs sps01 [{obs}, {sel}, {cut}]")
                    ax1.legend(frameon=False, fontsize=9)
                    ax1.grid(alpha=0.25)
                    ax2.set_xlabel(XL.get(obs, obs))
                    ax2.set_ylabel("Ratio / OFF")
                    ax2.legend(frameon=False, fontsize=8)
                    ax2.grid(alpha=0.25)
                    for ext in ("png", "pdf"):
                        p = os.path.join(outdir, f"plotB_backgrounds_{obs}_{sel}_{cut}.{ext}")
                        fig.savefig(p, dpi=140)
                        saved.append(p)
                    plt.close(fig)

                # Plot C: cat=2 (dpstruth) vs MIX cDPS + chi2 JK
                if "dpstruth" in shapes and "mix" in shapes:
                    p_d, e_d, C_d = shapes["dpstruth"]
                    p_m, e_m, C_m = shapes["mix"]
                    keep = [i for i in range(len(p_d)) if p_d[i] + p_m[i] > 0][:-1]
                    chi2_val, ndof = float("nan"), len(keep)
                    if len(keep) > 0:
                        diff = (p_d - p_m)[keep]
                        Csum = (C_d + C_m)[np.ix_(keep, keep)]
                        try:
                            chi2_val = float(diff @ np.linalg.solve(Csum, diff))
                        except np.linalg.LinAlgError:
                            chi2_val = float("nan")
                    pval = float(chi2dist.sf(chi2_val, ndof)) if np.isfinite(chi2_val) and ndof > 0 else float("nan")

                    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.4, 5.2), sharex=True, gridspec_kw={"height_ratios": [2.4, 1]}, constrained_layout=True)
                    for lab in ("dpstruth", "mix"):
                        p, err, _ = shapes[lab]
                        ax1.errorbar(ctr, p, yerr=err, fmt="o-", ms=4, color=PLOT_COLORS[lab], label=PLOT_NAMES[lab])
                    with np.errstate(divide="ignore", invalid="ignore"):
                        r_dm = np.where(p_m > 0, p_d / p_m, np.nan)
                        er_dm = np.where(p_m > 0, np.sqrt((e_d / p_m) ** 2 + (p_d * e_m / (p_m ** 2)) ** 2), np.nan)
                    ax2.errorbar(ctr, r_dm, yerr=er_dm, fmt="ko", ms=4)
                    ax2.axhline(1.0, color="k", ls="--", lw=1)
                    ax1.set_yscale("log")
                    ax1.set_ylabel("Forma normalizada")
                    ax1.set_title(f"Sinal: dpstruth vs MIX [{obs}, {sel}, {cut}]  (chi2/ndof={chi2_val:.1f}/{ndof}, p={pval:.2g})")
                    ax1.legend(frameon=False, fontsize=9)
                    ax1.grid(alpha=0.25)
                    ax2.set_xlabel(XL.get(obs, obs))
                    ax2.set_ylabel("dpstruth / MIX")
                    ax2.grid(alpha=0.25)
                    for ext in ("png", "pdf"):
                        p = os.path.join(outdir, f"plotC_signal_dpstruth_vs_mix_{obs}_{sel}_{cut}.{ext}")
                        fig.savefig(p, dpi=140)
                        saved.append(p)
                    plt.close(fig)
    return saved


def run_wave1_diagnostics(
    npz_path: str,
    outdir: str,
    truth_dir: Optional[str] = None,
    list_mix: Optional[str] = None,
    list_onoff: Optional[str] = None,
    off_dir: Optional[str] = None,
    camp007_json: Optional[str] = None,
    cuts: Sequence[str] = ("cz2", "cz5", "cz10", "cz20"),
    sels: Sequence[str] = ("eq2", "ge2"),
    obs_list: Sequence[str] = ("dptrel", "ds", "dphijj"),
    make_plots: bool = True,
) -> Dict[str, Any]:
    os.makedirs(outdir, exist_ok=True)
    summary, d, labs = compute_diagnostics(
        npz_path, truth_dir=truth_dir, list_mix=list_mix, list_onoff=list_onoff, off_dir=off_dir,
        camp007_json=camp007_json, cuts=cuts, sels=sels, obs_list=obs_list,
    )
    try:
        if make_plots:
            summary["plots_generated"] = make_diagnostic_plots(d, labs, outdir, cuts=cuts, sels=sels, obs_list=obs_list)
        else:
            summary["plots_generated"] = []
    finally:
        d.close()

    out_json = os.path.join(outdir, "diagnostics_summary.json")
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=float)
    print(f"Diagnosticos salvos em: {out_json} (plots={len(summary['plots_generated'])})")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Checagens read-only e plots comparativos da Onda 1")
    ap.add_argument("--npz", required=True)
    ap.add_argument("--truth-dir", default=None)
    ap.add_argument("--list-mix", default=None)
    ap.add_argument("--list-onoff", default=None)
    ap.add_argument("--off-dir", default=None)
    ap.add_argument("--camp007-json", default=None)
    ap.add_argument("--cuts", nargs="+", default=["cz2", "cz5", "cz10", "cz20"])
    ap.add_argument("--sels", nargs="+", default=["eq2", "ge2"])
    ap.add_argument("--obs", nargs="+", default=["dptrel", "ds", "dphijj"])
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--outdir", default="results/campaigns/campaign_009_model_validation/diagnostics")
    args = ap.parse_args()
    run_wave1_diagnostics(
        args.npz, args.outdir,
        truth_dir=args.truth_dir, list_mix=args.list_mix, list_onoff=args.list_onoff, off_dir=args.off_dir,
        camp007_json=args.camp007_json, cuts=args.cuts, sels=args.sels,
        obs_list=args.obs, make_plots=(not args.no_plots),
    )


if __name__ == "__main__":
    main()
