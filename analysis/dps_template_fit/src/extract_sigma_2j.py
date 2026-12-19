#!/usr/bin/env python3
"""
extract_sigma_2j.py (migrado para analysis/dps_template_fit)

Calcula sigma_2j INCLUSIVO (E2) e EXCLUSIVO (E2_excl) por bin de pTHat a partir
de partial_sjet_*.npz e sidecars *.hepmc.gz.xsec.json.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
import sys

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np

import config.paths as cfg_paths

SUFFIX_NPZ = ".npz"
SUFFIX_JSON = ".hepmc.gz.xsec.json"
SUFFIX_SJET = "partial_sjet_"


def _default_sjet_dir() -> str:
    out_base = cfg_paths.get_path("OUTPUT_BASE") or "./output"
    return os.path.join(out_base, "partial_sjet")


def _default_json_dir() -> str:
    eos_base = cfg_paths.get_path("EOS_BASE") or ""
    return os.path.join(eos_base, "Data", "MC_MPI", "Pythia8", "mixing", "HardQCD") if eos_base else "."


def base_from_sjet(p: str):
    b = os.path.basename(p)
    if b.startswith(SUFFIX_SJET) and b.endswith(SUFFIX_NPZ):
        return b[len(SUFFIX_SJET) : -len(SUFFIX_NPZ)]
    return None


def load_json_index(d: str):
    idx = {}
    for jf in glob.glob(os.path.join(d, "*" + SUFFIX_JSON)):
        b = os.path.basename(jf)
        if b.endswith(SUFFIX_JSON):
            b = b[: -len(SUFFIX_JSON)]
        idx[b] = jf
    return idx


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sjet-dir", default=_default_sjet_dir())
    ap.add_argument("--json-dir", default=_default_json_dir())
    ap.add_argument("--threshold", type=float, default=20.0)
    args = ap.parse_args()

    sjet_files = sorted(glob.glob(os.path.join(args.sjet_dir, SUFFIX_SJET + "*" + SUFFIX_NPZ)))
    if not sjet_files:
        raise SystemExit(f"ERRO: nenhum {SUFFIX_SJET}*{SUFFIX_NPZ} em {args.sjet_dir}")

    json_index = load_json_index(args.json_dir)
    print(f"Amostras encontradas: {len(sjet_files)}")
    print(f"Sidecars indexados:   {len(json_index)}")

    per_bin = {}
    grid_ref = None
    n_missing = 0

    for sf in sjet_files:
        base = base_from_sjet(sf)
        if base is None or base not in json_index:
            n_missing += 1
            continue

        with np.load(sf) as d:
            grid = np.asarray(d["grid"], dtype=float)
            if grid_ref is None:
                grid_ref = grid.copy()
            elif not np.array_equal(grid_ref, grid):
                print(f"AVISO: grade diferente em {sf}, ignorando.")
                continue

            if "E2" not in d.files or "E2_excl" not in d.files:
                raise SystemExit(f"ERRO: {sf} nao contem E2 e E2_excl.")

            n_events = int(np.asarray(d["n_events"]).ravel()[0])
            e2_incl = np.asarray(d["E2"], dtype=float)
            e2_excl = np.asarray(d["E2_excl"], dtype=float)

        with open(json_index[base], encoding="utf-8") as jf:
            meta = json.load(jf)
        pmin = float(meta["pthat_min"])
        pmax = float(meta["pthat_max"])
        sigma_gen = float(meta["sigma_gen_mb"])

        bkey = (pmin, pmax)
        if bkey not in per_bin:
            per_bin[bkey] = {
                "sigmas": [],
                "N_total": 0,
                "E2_incl": np.zeros_like(grid_ref),
                "E2_excl": np.zeros_like(grid_ref),
                "n_files": 0,
            }
        per_bin[bkey]["sigmas"].append(sigma_gen)
        per_bin[bkey]["N_total"] += n_events
        per_bin[bkey]["E2_incl"] += e2_incl
        per_bin[bkey]["E2_excl"] += e2_excl
        per_bin[bkey]["n_files"] += 1

    if not per_bin or grid_ref is None:
        raise SystemExit("ERRO: nenhum arquivo valido casado.")

    print(f"Arquivos ignorados (sem JSON): {n_missing}")
    print(f"Bins de pTHat encontrados:     {len(per_bin)}")

    sigma_incl = np.zeros_like(grid_ref)
    sigma_excl = np.zeros_like(grid_ref)

    print("\n--- Por bin de pTHat ---")
    for (pmin, pmax) in sorted(per_bin.keys()):
        b = per_bin[(pmin, pmax)]
        sigmas = np.asarray(b["sigmas"], dtype=float)
        if sigmas.max() - sigmas.min() > 5e-2 * sigmas.mean():
            raise ValueError(f"sigma_gen inconsistente no bin [{pmin},{pmax}]: {sigmas}")
        sg = float(sigmas.mean())
        w_evt = sg / b["N_total"]
        s_incl_bin = w_evt * b["E2_incl"]
        s_excl_bin = w_evt * b["E2_excl"]
        sigma_incl += s_incl_bin
        sigma_excl += s_excl_bin
        idx_ref = np.flatnonzero(np.isclose(grid_ref, args.threshold, atol=1e-9))
        val_str = f"sigma_2j_excl({args.threshold:g})={s_excl_bin[idx_ref[0]]:.4e} mb" if len(idx_ref) == 1 else ""
        print(
            f"  [{pmin:6.1f}, {pmax:6.1f}]  files={b['n_files']:3d}  N={b['N_total']:9d}  "
            f"sigma_gen={sg:.4e} mb  {val_str}"
        )

    print("\n=== sigma_2j(pT_min) [mb] ===")
    print(f"  {'pT_min':>8s} {'incl (>=2j)':>14s} {'excl (==2j)':>14s} {'excl/incl':>10s}")
    for t, si, se in zip(grid_ref, sigma_incl, sigma_excl):
        rat = (se / si) if si > 0 else float("nan")
        print(f"  {t:8.1f} {si:14.6e} {se:14.6e} {rat:10.4f}")


if __name__ == "__main__":
    main()
