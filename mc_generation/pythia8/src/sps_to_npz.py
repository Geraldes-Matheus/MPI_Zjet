#!/usr/bin/env python3
"""
sps_to_npz.py <out_prefix_do_gerador> <outdir> <tag> [--fthr 0.5] [--method gen|dr|cms_veto] [--cms-pt-cut 0.0] [--branch default|common_prl|ak4_full]

Le <prefix>.cat.txt (ou .prl.cat.txt / .ak4full.cat.txt no formato v2) e <prefix>.truth.json
(suporta formatos 7, 12 e 22 colunas com pesos NLO e guarda |w| <= 1e7) e escreve:
  partial_onoffmix_sps_<tag>.npz       cat == 0 (SPS puro)
  partial_onoffmix_sdps_<tag>.npz      cat == 1 (sDPS)
  partial_onoffmix_dpstruth_<tag>.npz  cat == 2 (cDPS)
  partial_onoffmix_sps01_<tag>.npz     cat <= 1 (uniao SPS + sDPS)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
from analysis.common.io.onoff_common import Acc, CUTS

MAX_ABS_WEIGHT = 1.0e7
BRANCH_SUFFIX = {"default": ".cat.txt", "common_prl": ".prl.cat.txt", "ak4_full": ".ak4full.cat.txt"}


def convert_truth_to_npz(
    prefix: str,
    outdir: str,
    tag: str,
    fthr: float = 0.5,
    method: str = "gen",
    cms_pt_cut: float = 0.0,
    branch: str = "default",
) -> dict:
    if branch not in BRANCH_SUFFIX:
        raise ValueError(f"branch desconhecido: {branch}")

    os.makedirs(outdir, exist_ok=True)
    with open(prefix + ".truth.json", encoding="utf-8") as jf:
        tj_root = json.load(jf)

    if branch != "default" and "branches" in tj_root and branch in tj_root["branches"]:
        tj = tj_root["branches"][branch]
    else:
        tj = tj_root

    names = list(tj["cuts"])
    if names != list(CUTS):
        raise ValueError(f"cortes do gerador {names} != onoff_common {list(CUTS)}")

    cat_path = prefix + BRANCH_SUFFIX[branch]
    data = np.loadtxt(cat_path, ndmin=2) if os.path.exists(cat_path) and os.path.getsize(cat_path) > 40 else np.zeros((0, 12))
    if data.size == 0:
        data = np.zeros((0, 12))

    ncol = data.shape[1]
    if ncol not in (7, 12, 22):
        raise ValueError(f"Formato inesperado em {cat_path}: {ncol} colunas (esperado 7, 12 ou 22)")
    if ncol == 7 and method != "dr":
        method = "dr"

    acc = {lab: Acc() for lab in ("sps", "sdps", "dpstruth", "sps01")}
    nz_w = tj["nz_w"] if "nz_w" in tj else tj["nz"]
    nz_w2 = tj["nz_w2"] if "nz_w2" in tj else tj["nz"]
    nz_n = tj["nz_n"] if "nz_n" in tj else tj["nz"]
    n0_w = tj["n0_w"] if "n0_w" in tj else tj["n0"]
    n0_w2 = tj["n0_w2"] if "n0_w2" in tj else tj["n0"]
    n1_w = tj["n1_w"] if "n1_w" in tj else tj["n1"]
    n1_w2 = tj["n1_w2"] if "n1_w2" in tj else tj["n1"]

    for k, c in enumerate(names):
        for lab in acc:
            acc[lab].d[f"nz_{c}"][:] = (nz_w[k], nz_w2[k], nz_n[k])
        for lab_sps in ("sps", "sps01"):
            acc[lab_sps].d[f"nj_{c}"][:, 0] = (n0_w[k], n0_w2[k])
            acc[lab_sps].d[f"nj_{c}"][:, 1] = (n1_w[k], n1_w2[k])

    ncat = np.zeros(3, dtype=int)
    wcat = np.zeros(3, dtype=float)
    wcat_ge2 = {c: np.zeros(3, dtype=float) for c in CUTS}
    wcat_eq2 = {c: np.zeros(3, dtype=float) for c in CUTS}
    n_agree = 0
    n_spikes = 0
    n_kept = 0

    for row in data:
        if ncol == 22:
            w, ptz, nj, f1_dr, f2_dr, f1_gen, f2_gen, n_mpi_eta2, _max_pt_mpi, dpt, ds, dphi, pt2_mpi_eta2 = row[:13]
        elif ncol == 12:
            w, ptz, nj, f1_dr, f2_dr, f1_gen, f2_gen, n_mpi_eta2, max_pt_mpi, dpt, ds, dphi = row
            pt2_mpi_eta2 = max_pt_mpi
        else:
            ptz, nj, f1_dr, f2_dr, dpt, ds, dphi = row
            w = 1.0
            f1_gen, f2_gen = f1_dr, f2_dr
            n_mpi_eta2, pt2_mpi_eta2 = 0.0, 0.0

        if not np.isfinite(w) or abs(w) > MAX_ABS_WEIGHT:
            n_spikes += 1
            continue
        n_kept += 1

        cat_gen = int(f1_gen > fthr) + int(f2_gen > fthr)
        cat_dr = int(f1_dr > fthr) + int(f2_dr > fthr)
        if cat_gen == cat_dr:
            n_agree += 1

        if method == "gen":
            cat = cat_gen
        elif method == "dr":
            cat = cat_dr
        elif method == "cms_veto":
            # Veto estilo CMS W+2j: exige >=2 partons MPI em |eta|<2.0 com 2o maior pT >= cms_pt_cut
            vetoed = (n_mpi_eta2 >= 2) and (pt2_mpi_eta2 >= cms_pt_cut)
            cat = 2 if vetoed else 0
        else:
            raise ValueError(f"Metodo desconhecido: {method}")

        ncat[cat] += 1
        wcat[cat] += w
        nj_int = int(nj)
        for c, cut in CUTS.items():
            if ptz < cut:
                wcat_ge2[c][cat] += w
                if nj_int == 2:
                    wcat_eq2[c][cat] += w

        obs = {"dptrel": dpt, "ds": (ds if ds >= 0 else None), "dphijj": dphi}
        if cat == 0:
            acc["sps"].fill(w, ptz, nj_int, obs, None, count_z=False)
            acc["sps01"].fill(w, ptz, nj_int, obs, None, count_z=False)
        elif cat == 1:
            acc["sdps"].fill(w, ptz, nj_int, obs, None, count_z=False)
            acc["sps01"].fill(w, ptz, nj_int, obs, None, count_z=False)
        else:
            acc["dpstruth"].fill(w, ptz, nj_int, obs, None, count_z=False)

    extra = {
        "fthr": np.array([fthr]),
        "truth_method": np.array([method]),
        "cms_pt_cut": np.array([cms_pt_cut]),
        "truth_branch": np.array([branch]),
    }
    for lab, a in acc.items():
        a.save(os.path.join(outdir, f"partial_onoffmix_{lab}_{tag}.npz"), extra)

    summary = {
        "branch": branch,
        "ncol": int(ncol),
        "n_ge2j": int(n_kept),
        "n_spikes_gt_1e7": int(n_spikes),
        "ncat": ncat.tolist(),
        "wcat": wcat.tolist(),
        "agree_gen_vs_dr": (n_agree / n_kept) if n_kept else 1.0,
        "by_cut": {},
        "by_cut_eq2": {},
    }
    print(f"{prefix} [{branch}, {ncol}col]: >=2j={n_kept} (spikes={n_spikes}) | cat0/1/2={ncat.tolist()} | method={method} fthr={fthr}")
    if ncol in (12, 22) and n_kept:
        print(f"  concordancia gen/sys vs dR = {n_agree / n_kept:.2%}")
    for c in CUTS:
        for dst, wdict in ((summary["by_cut"], wcat_ge2), (summary["by_cut_eq2"], wcat_eq2)):
            wc = wdict[c]
            wtot = float(wc.sum())
            if wtot != 0:
                dst[c] = {"f_sps": wc[0] / wtot, "f_sdps": wc[1] / wtot, "f_cdps": wc[2] / wtot}
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Converte .cat.txt + .truth.json em partial_onoffmix_*.npz (SPS/sDPS/cDPS)")
    ap.add_argument("prefix")
    ap.add_argument("outdir")
    ap.add_argument("tag")
    ap.add_argument("--fthr", type=float, default=0.5)
    ap.add_argument("--method", default="gen", choices=["gen", "dr", "cms_veto"])
    ap.add_argument("--cms-pt-cut", type=float, default=0.0)
    ap.add_argument("--branch", default="default", choices=list(BRANCH_SUFFIX.keys()))
    args = ap.parse_args()
    convert_truth_to_npz(
        args.prefix, args.outdir, args.tag,
        fthr=args.fthr, method=args.method, cms_pt_cut=args.cms_pt_cut, branch=args.branch,
    )


if __name__ == "__main__":
    main()
