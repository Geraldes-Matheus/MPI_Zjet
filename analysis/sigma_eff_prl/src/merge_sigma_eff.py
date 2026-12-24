#!/usr/bin/env python3
"""
merge_sigma_eff.py (migrado para analysis/sigma_eff_prl)

Junta partial_sigeff_{on,off}_*.npz em UM npz, validando grade, meta_* e GLOBAL_ID.
Uso: python3 -m analysis.sigma_eff_prl.src.merge_sigma_eff <partials_dir> <outfile.npz> [--file-list file_list_all.txt]
"""

import argparse
import glob
import os
import re
import sys

import numpy as np

PREFIX = "partial_sigeff_"
REQ_CZS = ("cz2", "cz15")
ALL_CZS = ("cz2", "cz2_10", "cz10_15", "cz15")
SFX = ("", "_ally")
META = (
    "jet_r",
    "jet_y_max",
    "use_rap",
    "track_pt_min",
    "track_eta_max",
    "area_sub",
    "raw_margin",
    "muon_pt_min",
    "muon_eta_max",
    "mz_lo",
    "mz_hi",
    "cz_tight",
    "cz_loose",
)
META_OPT = {"raw_margin": 0.0}


def gm(d, m):
    k = f"meta_{m}"
    return float(d[k][0]) if k in d.files else META_OPT[m]


def collect(part_dir, label):
    files = sorted(glob.glob(os.path.join(part_dir, f"{PREFIX}{label}_*.npz")))
    if not files:
        sys.exit(f"ERRO: nenhum {PREFIX}{label}_*.npz em {part_dir}")
    return files


def _load_file_list_map(file_list_path):
    """Mapeia (label, process_id) -> global_id a partir do file_list_all.txt do Condor."""
    if not file_list_path:
        return {}, None
    mapping = {}
    first_valid = None
    proc_id = 0
    with open(file_list_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.replace(",", " ").split()
            if len(parts) < 2:
                continue
            if first_valid is None:
                first_valid = line
            lbl, path = parts[0], parts[1]
            m = re.search(r"(?:_p|_seed\d+_p|_)(\d+)(?:\.hepmc|\.npz|$)", os.path.basename(path))
            if m:
                mapping[(lbl, proc_id)] = int(m.group(1))
            proc_id += 1
    return mapping, first_valid


def _extract_global_id(fp, d, label, file_list_map):
    if "meta_global_id" in d.files:
        gid = int(np.asarray(d["meta_global_id"]).ravel()[0])
        if gid >= 0:
            return gid
    base = os.path.basename(fp)
    m_p = re.search(r"_p(\d+)(?:\.npz|$)", base)
    if m_p:
        return int(m_p.group(1))
    m_proc = re.search(r"_(\d+)_(\d+)\.npz$", base)
    if m_proc and file_list_map:
        proc_id = int(m_proc.group(2))
        if (label, proc_id) in file_list_map:
            return file_list_map[(label, proc_id)]
    m_single = re.search(r"_(?:on|off)_(\d+)\.npz$", base)
    if m_single and file_list_map:
        proc_id = int(m_single.group(1))
        if (label, proc_id) in file_list_map:
            return file_list_map[(label, proc_id)]
    return -1


def merge_label(label, files, ref_meta, ref_grid, file_list_map=None):
    with np.load(files[0]) as first:
        czs = tuple(c for c in ALL_CZS if f"ptz_{c}_norm" in first.files)
        for req in REQ_CZS:
            if req not in czs:
                sys.exit(f"ERRO: janela obrigatoria '{req}' ausente em {os.path.basename(files[0])}")
        need = (
            [f"njets_above_{cz}{s}_sumw" for cz in czs for s in SFX]
            + [f"ptz_{cz}_norm" for cz in czs]
            + [f"meta_{m}" for m in META if m not in META_OPT]
        )
        miss = [k for k in need if k not in first.files]
        if miss:
            sys.exit(
                f"ERRO: {os.path.basename(files[0])} nao tem {miss[:3]}...: partial gerado por worker antigo? "
                f"Rode o ana_sigma_eff_worker.py v2."
            )
        grid = np.asarray(first["bins_njets_above"], float)
        if ref_grid is not None and not (len(grid) == len(ref_grid) and np.allclose(grid, ref_grid)):
            sys.exit(f"ERRO: grade de {label} difere da grade do outro label")
        meta = {m: gm(first, m) for m in META}
        if ref_meta is not None and any(not np.isclose(meta[m], ref_meta[m]) for m in META):
            diff = {m: (meta[m], ref_meta[m]) for m in META if not np.isclose(meta[m], ref_meta[m])}
            sys.exit(f"ERRO: ON e OFF com cortes diferentes: {diff}")
        bins_hist = np.asarray(first["bins_ptz_hist"], float)

    n = len(grid)
    acc = {f"njets_above_{cz}{s}_{t}": np.zeros(n) for cz in czs for s in SFX for t in ("sumw", "sumw2")}
    scal = {
        k: 0.0
        for k in [f"ptz_{cz}_{t}" for cz in czs for t in ("norm", "norm2")]
        + [f"n_{cz}" for cz in czs]
        + ["n_events_total"]
    }
    hist_w = hist_n = None
    jobs_S = {f"{cz}{s}": [] for cz in czs for s in SFX}
    jobs_N = {cz: [] for cz in czs}
    job_gids = []
    for fp in files:
        with np.load(fp) as d:
            g = np.asarray(d["bins_njets_above"], float)
            if len(g) != n or not np.allclose(g, grid):
                sys.exit(f"ERRO: grade de {os.path.basename(fp)} difere da do primeiro arquivo")
            for m in META:
                if not np.isclose(gm(d, m), meta[m]):
                    sys.exit(f"ERRO: {os.path.basename(fp)}: meta_{m}={gm(d, m)} != {meta[m]}")
            for k in acc:
                acc[k] += d[k]
            for k in scal:
                scal[k] += float(np.asarray(d[k]).ravel()[0])
            hw, hn = np.asarray(d["ptz_hist_sumw"], float), np.asarray(d["ptz_hist_n"], float)
            hist_w = hw if hist_w is None else hist_w + hw
            hist_n = hn if hist_n is None else hist_n + hn
            for cz in czs:
                for s in SFX:
                    jobs_S[f"{cz}{s}"].append(np.asarray(d[f"njets_above_{cz}{s}_sumw"], float))
                jobs_N[cz].append(float(np.asarray(d[f"ptz_{cz}_norm"]).ravel()[0]))
            job_gids.append(_extract_global_id(fp, d, label, file_list_map))
    return grid, meta, czs, acc, scal, hist_w, hist_n, bins_hist, jobs_S, jobs_N, np.array(job_gids, dtype=np.int64)


def main() -> None:
    ap = argparse.ArgumentParser(description="Merge dos parciais de ana_sigma_eff_worker.py")
    ap.add_argument("part_dir", nargs="?", default=".", help="diretorio com partial_sigeff_*.npz")
    ap.add_argument("out", nargs="?", default="merged_sigeff.npz", help="arquivo .npz de saida")
    ap.add_argument("--file-list", default=None, help="file_list_all.txt opcional para recuperar GLOBAL_ID")
    args = ap.parse_args()

    print(f"Lendo de {args.part_dir}")
    f_on, f_off = collect(args.part_dir, "on"), collect(args.part_dir, "off")
    print(f"  on : {len(f_on)} jobs\n  off: {len(f_off)} jobs")
    fl_map, fl_first = _load_file_list_map(args.file_list)

    grid, meta, czs_on, acc_on, sc_on, hw_on, hn_on, bh, jS_on, jN_on, gids_on = merge_label(
        "on", f_on, None, None, fl_map
    )
    _, _, czs_off, acc_off, sc_off, hw_off, hn_off, _, jS_off, jN_off, gids_off = merge_label(
        "off", f_off, meta, grid, fl_map
    )
    if czs_on != czs_off:
        sys.exit(f"ERRO: janelas cz diferem entre ON ({czs_on}) e OFF ({czs_off})")

    save = {"bins_njets_above": grid, "bins_ptz_hist": bh, "cz_windows": np.array(list(czs_on))}
    for lab, acc, sc, hw, hn, jS, jN, gids in (
        ("on", acc_on, sc_on, hw_on, hn_on, jS_on, jN_on, gids_on),
        ("off", acc_off, sc_off, hw_off, hn_off, jS_off, jN_off, gids_off),
    ):
        for k, v in acc.items():
            save[f"{lab}_{k}"] = v
        for k, v in sc.items():
            save[f"{lab}_{k}"] = np.array([v])
        save[f"{lab}_ptz_hist_sumw"], save[f"{lab}_ptz_hist_n"] = hw, hn
        for k, v in jS.items():
            save[f"{lab}_jobs_njets_above_{k}_sumw"] = np.array(v)
        for cz, v in jN.items():
            save[f"{lab}_jobs_ptz_{cz}_norm"] = np.array(v)
        save[f"{lab}_jobs_global_id"] = gids
    for m, v in meta.items():
        save[f"meta_{m}"] = np.array([v])
    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    np.savez(args.out, **save)

    valid_on = gids_on[gids_on >= 0]
    valid_off = gids_off[gids_off >= 0]
    n_common = len(set(valid_on.tolist()) & set(valid_off.tolist())) if len(valid_on) and len(valid_off) else 0
    print(f"\nSalvo: {args.out}")
    print(f"  janelas pT_Z = {list(czs_on)}")
    print(f"  GLOBAL_IDs validos: ON={len(valid_on)}/{len(gids_on)}, OFF={len(valid_off)}/{len(gids_off)}, pares comuns={n_common}")
    if args.file_list and (len(valid_on) == 0 or len(valid_off) == 0):
        print(f"  [DIAGNOSTICO GLOBAL_ID] exemplo parcial ON: {os.path.basename(f_on[0])}")
        print(f"  [DIAGNOSTICO GLOBAL_ID] entradas mapeadas de {args.file_list}: {len(fl_map)} | 1a linha: {fl_first}")
    print(f"  grade = {grid.tolist()}")
    print(
        f"  cortes: R={meta['jet_r']}  {'|y|' if meta['use_rap'] else '|eta|'}<{meta['jet_y_max']}  "
        f"tracos pT>{meta['track_pt_min']} |eta|<{meta['track_eta_max']}  area_sub={bool(meta['area_sub'])}"
        + (f" (raw_margin={meta['raw_margin']:g})" if meta["area_sub"] else "")
    )
    print(
        f"  {'':5s} {'Z(todo pTZ)':>12s} {'N cz2':>10s} {'N cz15':>10s} {'frac cz2':>9s} {'frac cz15':>10s} "
        f"{'Neff cz2':>10s}"
    )
    for lab, sc in (("on", sc_on), ("off", sc_off)):
        nt = sc["n_events_total"]
        neff = sc["ptz_cz2_norm"] ** 2 / sc["ptz_cz2_norm2"] if sc["ptz_cz2_norm2"] > 0 else 0
        print(
            f"  {lab:5s} {nt:12.0f} {sc['n_cz2']:10.0f} {sc['n_cz15']:10.0f} "
            f"{sc['n_cz2'] / nt:9.2%} {sc['n_cz15'] / nt:10.2%} {neff:10.4g}"
        )
    print("  (PRL: C_Z = 2 GeV seleciona ~4-5% dos Z que passam os cortes dos muons)")


if __name__ == "__main__":
    main()
