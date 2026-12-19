#!/usr/bin/env python3
"""
extract_sigma_eff.py (migrado para analysis/dps_template_fit)

Calcula sigma_eff pela formula pocket com consistencia estrita de multiplicidade
(eq2 vs ge2) entre R, sigma_B e f_DPS:

    sigma_eff = (R / f_DPS) * sigma_B

Convencao padrao (--r-num z0j, consistente com f0*T em fit_fdps.py):
    R = N_{Z+0j} / N_{Z+sel}
Alternativa (--r-num zall):
    R = N_Z / N_{Z+sel}

Propagacao de incertezas via matriz de covariancia (Var = grad^T C grad)
para x = [sigma_B, f_DPS, R].
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, Optional, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np

from analysis.common.statistics.uncertainties import pocket_sigma_eff
import config.paths as cfg_paths

SUFFIX_SJET = "partial_sjet_"
SUFFIX_NPZ = ".npz"
SUFFIX_JSON = ".hepmc.gz.xsec.json"


def _default_sjet_dir() -> Optional[str]:
    out_base = cfg_paths.get_path("OUTPUT_BASE")
    return os.path.join(out_base, "partial_sjet") if out_base else None


def _default_json_dir() -> Optional[str]:
    eos_base = cfg_paths.get_path("EOS_BASE")
    return os.path.join(eos_base, "Data", "MC_MPI", "Pythia8", "mixing", "HardQCD") if eos_base else None


def _default_onoff_npz() -> Optional[str]:
    out_base = cfg_paths.get_path("OUTPUT_BASE")
    return os.path.join(out_base, "partial_onoffmix", "merged_v2.npz") if out_base else None


def base_from_sjet(path: str) -> Optional[str]:
    name = os.path.basename(path)
    if name.startswith(SUFFIX_SJET) and name.endswith(SUFFIX_NPZ):
        return name[len(SUFFIX_SJET) : -len(SUFFIX_NPZ)]
    return None


def load_json_index(directory: str) -> Dict[str, str]:
    index: Dict[str, str] = {}
    for path in glob.glob(os.path.join(directory, "*" + SUFFIX_JSON)):
        name = os.path.basename(path)
        index[name[: -len(SUFFIX_JSON)]] = path
    return index


def get_fdps_from_json(json_path: str, cut: str, method: str, sel: Optional[str] = None) -> Tuple[float, Optional[float], str]:
    """Le f_DPS e sua incerteza do JSON gerado por fit_fdps.py, validando `sel`."""
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)
    for entry in data:
        if entry.get("cut") != cut:
            continue
        entry_sel = entry.get("sel")
        if sel is not None and entry_sel is not None and entry_sel != sel:
            raise ValueError(
                f"Inconsistencia eq2/ge2: --sel {sel}, mas JSON '{json_path}' tem sel='{entry_sel}' para cut='{cut}'."
            )
        resolved_sel = sel or entry_sel
        if resolved_sel not in ("eq2", "ge2"):
            raise ValueError(f"Selecao 'sel' ausente/invalida no JSON para cut={cut}: {resolved_sel}")

        if method == "integral":
            blk = entry["integral"]
            return float(blk["f_dps"]), None, resolved_sel
        if method == "rate_fit":
            blk = entry["rate_fit"]
            f_val = float(blk["f_dps"])
            g_val = float(blk["g"])
            errs = [e for e in (blk.get("el"), blk.get("eh")) if e is not None]
            df = (f_val * float(np.mean(errs)) / g_val) if (errs and g_val > 0) else None
            return f_val, df, resolved_sel
        if method == "shape_fit":
            blk = entry["shape_fit"]
            f_val = float(blk["f"])
            errs = [e for e in (blk.get("el"), blk.get("eh")) if e is not None]
            df = float(np.mean(errs)) if errs else None
            return f_val, df, resolved_sel
    raise ValueError(f"Combinacao cut={cut}, method={method} nao encontrada em {json_path}.")


def calculate_R(onoff_path: str, cut: str, sel: str, r_num: str = "z0j") -> Tuple[float, float]:
    """Calcula R = N_num / N_sel com variancia ponderada (sum w^2)."""
    with np.load(onoff_path) as d:
        nj = np.asarray(d[f"on__nj_{cut}"], dtype=float)
        # nj shape: (J, 2, NJMAX+1) -> eixo 1: 0=sum_w, 1=sum_w2
        w_per_bin = nj[:, 0, :].sum(axis=0)
        w2_per_bin = nj[:, 1, :].sum(axis=0)

    if sel == "eq2":
        n_sel = float(w_per_bin[2])
        v_sel = float(w2_per_bin[2])
    elif sel == "ge2":
        n_sel = float(w_per_bin[2:].sum())
        v_sel = float(w2_per_bin[2:].sum())
    else:
        raise ValueError(f"sel invalido: {sel}")

    if n_sel <= 0.0:
        raise ValueError(f"N_sel <= 0 para cut={cut}, sel={sel}: {n_sel}")

    if r_num == "z0j":
        n_num = float(w_per_bin[0])
        v_num = float(w2_per_bin[0])
        if n_num <= 0.0:
            raise ValueError(f"N_0 <= 0 para cut={cut}: {n_num}")
        r_val = n_num / n_sel
        # Bins nj==0 e nj>=2 sao disjuntos
        dr = r_val * float(np.sqrt(v_num / (n_num ** 2) + v_sel / (n_sel ** 2)))
        return r_val, dr

    if r_num == "zall":
        # N_Z = N_sel + N_other (disjuntos => R = 1 + N_other / N_sel)
        n_tot = float(w_per_bin.sum())
        n_other = n_tot - n_sel
        v_other = float(w2_per_bin.sum()) - v_sel
        r_val = n_tot / n_sel
        dr = float(np.sqrt(max(v_other, 0.0) / (n_sel ** 2) + ((n_other ** 2) * v_sel) / (n_sel ** 4)))
        return r_val, dr

    raise ValueError(f"r_num invalido: {r_num}")


def collect_files(npz_dir: str, json_index: Dict[str, str], sel: str):
    key_e2 = "E2_excl" if sel == "eq2" else "E2"
    files = sorted(glob.glob(os.path.join(npz_dir, SUFFIX_SJET + "*" + SUFFIX_NPZ)))
    data = []
    grid_ref = None
    for fp in files:
        base = base_from_sjet(fp)
        if base is None or base not in json_index:
            continue
        with np.load(fp) as sub:
            if key_e2 not in sub.files:
                raise KeyError(
                    f"Arquivo '{fp}' nao contem '{key_e2}' (necessario para sel='{sel}'). "
                    "Nao e' seguro substituir por outra definicao de multiplicidade."
                )
            e2 = np.asarray(sub[key_e2], dtype=float)
            grid = np.asarray(sub["grid"], dtype=float)
            n_events = int(np.asarray(sub["n_events"]).ravel()[0])
        if grid_ref is None:
            grid_ref = grid.copy()
        elif not np.array_equal(grid_ref, grid):
            continue
        if n_events <= 0:
            continue
        with open(json_index[base], encoding="utf-8") as jf:
            meta = json.load(jf)
        data.append(
            {
                "base": base,
                "E2": e2,
                "N": n_events,
                "sigma_gen": float(meta["sigma_gen_mb"]),
                "pthat_min": meta.get("pthat_min"),
                "pthat_max": meta.get("pthat_max"),
            }
        )
    return data, grid_ref


def group_by_bin(data):
    grouped = {}
    for d in data:
        if d["pthat_min"] is not None:
            key = (float(d["pthat_min"]), float(d["pthat_max"]) if d["pthat_max"] is not None else None)
        else:
            key = ("arquivo", d["base"])
        grouped.setdefault(key, []).append(d)
    return grouped


def contribution_same(files, idx: int) -> Tuple[float, float, float]:
    sigmas = np.array([f["sigma_gen"] for f in files])
    if sigmas.max() - sigmas.min() > 5e-2 * sigmas.mean():
        raise ValueError(f"sigma_gen inconsistente no bin: {sigmas}")
    sigma_gen = float(sigmas.mean())
    n_total = sum(f["N"] for f in files)
    e2_total = sum(float(f["E2"][idx]) for f in files)
    w = sigma_gen / n_total
    return w * e2_total, (w ** 2) * e2_total, sigma_gen


def contribution_independent(files, idx: int) -> Tuple[float, float, float]:
    total = 0.0
    var_total = 0.0
    sigma_sum = 0.0
    for f in files:
        w = f["sigma_gen"] / f["N"]
        e2 = float(f["E2"][idx])
        total += w * e2
        var_total += (w ** 2) * e2
        sigma_sum += f["sigma_gen"]
    return total, var_total, sigma_sum


def calculate_sigma_B(
    sjet_dir: str,
    json_dir: str,
    sel: str,
    threshold: float = 20.0,
    group_mode: str = "auto",
) -> Tuple[float, float, float]:
    json_index = load_json_index(json_dir)
    data, grid = collect_files(sjet_dir, json_index, sel=sel)
    if not data:
        raise RuntimeError(f"Nenhum arquivo valido em {sjet_dir} casado com {json_dir}.")
    matches = np.flatnonzero(np.isclose(grid, threshold, rtol=0.0, atol=1e-9))
    if len(matches) != 1:
        raise ValueError(f"Threshold {threshold} nao esta unico na grid {grid.tolist()}.")
    idx = int(matches[0])
    grouped = group_by_bin(data)
    sigma_b_total = 0.0
    var_b_total = 0.0
    sigma_gen_sum = 0.0
    for _key, files in sorted(
        grouped.items(),
        key=lambda kv: kv[0][0] if isinstance(kv[0][0], (int, float)) else -np.inf,
    ):
        sigmas = np.array([f["sigma_gen"] for f in files])
        if group_mode in ("same", "independent"):
            mode = group_mode
        else:
            mode = "same" if (sigmas.max() - sigmas.min() <= 5e-2 * sigmas.mean()) else "independent"
        if mode == "same":
            contrib, var_c, sgen = contribution_same(files, idx)
        else:
            contrib, var_c, sgen = contribution_independent(files, idx)
        sigma_b_total += contrib
        var_b_total += var_c
        sigma_gen_sum += sgen
    return sigma_b_total, float(np.sqrt(var_b_total)), sigma_gen_sum


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cut", default="cz10", choices=["incl", "cz20", "cz10", "cz5", "cz2"])
    ap.add_argument("--sel", default=None, choices=["eq2", "ge2"], help="multiplicidade de jatos (obrigatoria se --f-dps manual)")
    ap.add_argument("--r-num", default="z0j", choices=["z0j", "zall"], help="numerador de R: N_{Z+0j} ou N_Z")
    ap.add_argument("--fit-json", default=None, help="JSON gerado por fit_fdps.py")
    ap.add_argument("--fit-method", default="rate_fit", choices=["integral", "rate_fit", "shape_fit"])
    ap.add_argument("--f-dps", type=float, default=None, help="f_DPS manual (se --fit-json nao for dado)")
    ap.add_argument("--f-dps-err", type=float, default=0.0, help="incerteza de f_DPS no modo manual")
    ap.add_argument("--sjet-dir", default=_default_sjet_dir(), help="diretorio com partial_sjet_*.npz")
    ap.add_argument("--json-dir", default=_default_json_dir(), help="diretorio com HardQCD *.xsec.json")
    ap.add_argument("--onoff-npz", default=_default_onoff_npz(), help="caminho para merged_v2.npz")
    ap.add_argument("--cov-json", default=None, help="JSON com matriz 3x3 'cov' para [sigma_B, f_DPS, R]")
    ap.add_argument("--out-json", default=None, help="arquivo JSON de saida com selecao e incertezas")
    ap.add_argument("--group-mode", default="auto", choices=["same", "independent", "auto"])
    ap.add_argument("--threshold", type=float, default=20.0)
    args = ap.parse_args()

    if not args.sjet_dir or not args.json_dir or not args.onoff_npz:
        ap.error("Defina --sjet-dir, --json-dir e --onoff-npz (ou configure config/cern.env).")

    if args.fit_json:
        f_dps, df_dps, sel = get_fdps_from_json(args.fit_json, args.cut, args.fit_method, sel=args.sel)
        if df_dps is None:
            df_dps = args.f_dps_err
        print(f"f_DPS lido do JSON: {f_dps:.6f} +/- {df_dps:.4g} (metodo={args.fit_method}, cut={args.cut}, sel={sel})")
    elif args.f_dps is not None:
        if args.sel is None:
            ap.error("--sel {eq2,ge2} e' obrigatorio quando --f-dps e' fornecido manualmente.")
        f_dps = args.f_dps
        df_dps = args.f_dps_err
        sel = args.sel
        print(f"f_DPS manual: {f_dps:.6f} +/- {df_dps:.4g} (sel={sel})")
    else:
        ap.error("Forneca --fit-json ou --f-dps")

    r_val, dr = calculate_R(args.onoff_npz, args.cut, sel=sel, r_num=args.r_num)
    print(f"R ({args.r_num}/{sel}) = {r_val:.5f} +/- {dr:.5f}")

    sigma_b, dsigma_b, sigma_gen_sum = calculate_sigma_B(
        args.sjet_dir, args.json_dir, sel=sel, threshold=args.threshold, group_mode=args.group_mode
    )
    print(f"sigma_B ({sel}, t={args.threshold}) = {sigma_b:.8g} +/- {dsigma_b:.4g} mb")
    print(f"Sum(sigma_gen) = {sigma_gen_sum:.6g} mb")

    cov_mat = None
    if args.cov_json:
        with open(args.cov_json, encoding="utf-8") as cf:
            cov_mat = np.asarray(json.load(cf)["cov"], dtype=float)
        sigma_eff, dsigma_eff = pocket_sigma_eff(sigma_b, f_dps, r_val, cov=cov_mat)
        cov_mode = "full_covariance"
    else:
        sigma_eff, dsigma_eff = pocket_sigma_eff(sigma_b, f_dps, r_val, errors=(dsigma_b, df_dps, dr))
        cov_mode = "diagonal_independent_approx"

    print("\n=== RESULTADO ===")
    print(f"  cut         = {args.cut}")
    print(f"  sel         = {sel}")
    print(f"  r_num       = {args.r_num}")
    print(f"  f_DPS       = {f_dps:.6f} +/- {df_dps:.4g}")
    print(f"  R           = {r_val:.5f} +/- {dr:.5f}")
    print(f"  sigma_B     = {sigma_b:.8g} +/- {dsigma_b:.4g} mb")
    print(f"  sigma_eff   = {sigma_eff:.8g} +/- {dsigma_eff:.4g} mb  ({cov_mode})")

    if args.out_json:
        payload: Dict[str, Any] = {
            "cut": args.cut,
            "sel": sel,
            "r_num": args.r_num,
            "threshold": args.threshold,
            "fit_method": args.fit_method if args.fit_json else "manual",
            "uncertainty_mode": cov_mode,
            "f_dps": f_dps,
            "f_dps_err": df_dps,
            "R": r_val,
            "R_err": dr,
            "sigma_B_mb": sigma_b,
            "sigma_B_err_mb": dsigma_b,
            "sigma_eff_mb": sigma_eff,
            "sigma_eff_err_mb": dsigma_eff,
        }
        out_dir = os.path.dirname(args.out_json)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as of:
            json.dump(payload, of, indent=2)


if __name__ == "__main__":
    main()
