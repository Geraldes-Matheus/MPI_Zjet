#!/usr/bin/env python3
"""
sps_to_npz.py <out_prefix_do_gerador> <outdir> <tag> [--fthr 0.5] [--method gen|dr|cms_veto] [--cms-pt-cut 0.0]

Le <prefix>.cat.txt e <prefix>.truth.json (suporta tanto o formato 12 colunas de
shower_minnlo_cp5_truth.cc com pesos NLO quanto o formato legado 7 colunas de gen_zj_sps.cc)
e escreve, no formato padrao de ana_onoffmix_merge_v2.py:
  partial_onoffmix_sps_<tag>.npz       cat == 0 (SPS puro: 0 jatos lideres de MPI)
  partial_onoffmix_sdps_<tag>.npz      cat == 1 (sDPS: exatamente 1 jato lider de MPI)
  partial_onoffmix_dpstruth_<tag>.npz  cat == 2 (cDPS: 2 jatos lideres de MPI)
  partial_onoffmix_sps01_<tag>.npz     cat <= 1 (uniao SPS + sDPS, para comparacao)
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


def convert_truth_to_npz(
    prefix: str,
    outdir: str,
    tag: str,
    fthr: float = 0.5,
    method: str = "gen",
    cms_pt_cut: float = 0.0,
) -> dict:
    os.makedirs(outdir, exist_ok=True)
    with open(prefix + ".truth.json", encoding="utf-8") as jf:
        tj = json.load(jf)

    names = list(tj["cuts"])
    if names != list(CUTS):
        raise ValueError(f"cortes do gerador {names} != onoff_common {list(CUTS)}")

    cat_path = prefix + ".cat.txt"
    data = np.loadtxt(cat_path, ndmin=2) if os.path.exists(cat_path) and os.path.getsize(cat_path) > 40 else np.zeros((0, 12))
    if data.size == 0:
        data = np.zeros((0, 12))

    ncol = data.shape[1]
    if ncol not in (7, 12):
        raise ValueError(f"Formato inesperado em {cat_path}: {ncol} colunas (esperado 7 ou 12)")
    if ncol == 7 and method != "dr":
        method = "dr"

    acc = {lab: Acc() for lab in ("sps", "sdps", "dpstruth", "sps01")}
    # Preenche nz_<c> e nj_<c>[0, 1] a partir dos contadores totais do truth.json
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
    wcat_by_cut = {c: np.zeros(3, dtype=float) for c in CUTS}
    n_agree = 0

    for row in data:
        if ncol == 12:
            w, ptz, nj, f1_dr, f2_dr, f1_gen, f2_gen, n_mpi_eta2, max_pt_mpi, dpt, ds, dphi = row
        else:
            ptz, nj, f1_dr, f2_dr, dpt, ds, dphi = row
            w = 1.0
            f1_gen, f2_gen = f1_dr, f2_dr
            n_mpi_eta2, max_pt_mpi = 0.0, 0.0

        cat_gen = int(f1_gen > fthr) + int(f2_gen > fthr)
        cat_dr = int(f1_dr > fthr) + int(f2_dr > fthr)
        if cat_gen == cat_dr:
            n_agree += 1

        if method == "gen":
            cat = cat_gen
        elif method == "dr":
            cat = cat_dr
        elif method == "cms_veto":
            # Veto estilo CMS W+2j: evento com >=2 partons MPI em |eta|<2.0 acima de cms_pt_cut e' removido do SPS
            vetoed = (n_mpi_eta2 >= 2) and (max_pt_mpi >= cms_pt_cut)
            cat = 2 if vetoed else 0
        else:
            raise ValueError(f"Metodo desconhecido: {method}")

        ncat[cat] += 1
        wcat[cat] += w
        for c, cut in CUTS.items():
            if ptz < cut:
                wcat_by_cut[c][cat] += w

        obs = {"dptrel": dpt, "ds": (ds if ds >= 0 else None), "dphijj": dphi}
        if cat == 0:
            acc["sps"].fill(w, ptz, int(nj), obs, None, count_z=False)
            acc["sps01"].fill(w, ptz, int(nj), obs, None, count_z=False)
        elif cat == 1:
            acc["sdps"].fill(w, ptz, int(nj), obs, None, count_z=False)
            acc["sps01"].fill(w, ptz, int(nj), obs, None, count_z=False)
        else:
            acc["dpstruth"].fill(w, ptz, int(nj), obs, None, count_z=False)

    extra = {
        "fthr": np.array([fthr]),
        "truth_method": np.array([method]),
        "cms_pt_cut": np.array([cms_pt_cut]),
    }
    for lab, a in acc.items():
        a.save(os.path.join(outdir, f"partial_onoffmix_{lab}_{tag}.npz"), extra)

    summary = {
        "n_ge2j": int(len(data)),
        "ncat": ncat.tolist(),
        "wcat": wcat.tolist(),
        "agree_gen_vs_dr": (n_agree / len(data)) if len(data) else 1.0,
        "by_cut": {},
    }
    print(f"{prefix}: >=2j = {len(data)} | cat0/1/2 = {ncat.tolist()} | method={method} fthr={fthr}")
    if ncol == 12 and len(data):
        print(f"  concordancia gen vs dR = {n_agree / len(data):.2%}")
    for c in CUTS:
        wc = wcat_by_cut[c]
        wtot = float(wc.sum())
        if wtot != 0:
            f0, f1, f2 = wc[0] / wtot, wc[1] / wtot, wc[2] / wtot
            summary["by_cut"][c] = {"f_sps": f0, "f_sdps": f1, "f_cdps": f2}
            print(f"  [{c:4s}] f_SPS={f0:.3f}  f_sDPS={f1:.3f}  f_cDPS={f2:.3f}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Converte .cat.txt + .truth.json em partial_onoffmix_*.npz (SPS/sDPS/cDPS)")
    ap.add_argument("prefix")
    ap.add_argument("outdir")
    ap.add_argument("tag")
    ap.add_argument("--fthr", type=float, default=0.5)
    ap.add_argument("--method", default="gen", choices=["gen", "dr", "cms_veto"])
    ap.add_argument("--cms-pt-cut", type=float, default=0.0)
    args = ap.parse_args()
    convert_truth_to_npz(args.prefix, args.outdir, args.tag, fthr=args.fthr, method=args.method, cms_pt_cut=args.cms_pt_cut)


if __name__ == "__main__":
    main()
