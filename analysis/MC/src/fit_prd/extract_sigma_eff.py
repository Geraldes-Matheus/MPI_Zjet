#!/usr/bin/env python3
"""
extract_sigma_eff.py (v4)

Le f_DPS do JSON gerado por fit_fdps_v3.py e calcula sigma_eff.

Uso:
  python3 extract_sigma_eff.py --cut cz10 --fit-json fit_v3_results_all_ge2.json --fit-method rate_fit
  python3 extract_sigma_eff.py --cut cz10 --f-dps 0.05  # modo antigo (manual)
"""
import os, glob, json, argparse
import numpy as np

NPZ_DIR  = "/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/analysis/mix/output/partial_sjet"
JSON_DIR = "/eos/cms/store/group/phys_smp/ec/mgeralde/MPI/Data/MC_MPI/Pythia8/mixing/HardQCD"
SUFFIX_SJET = "partial_sjet_"
SUFFIX_NPZ  = ".npz"
SUFFIX_JSON = ".hepmc.gz.xsec.json"
ONOFF_PATH = ("/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/analysis/MC/"
              "output/partial_onoffmix/merged_v2.npz")

# ============================================================
# Helpers
# ============================================================
def base_from_sjet(path):
    name = os.path.basename(path)
    if name.startswith(SUFFIX_SJET) and name.endswith(SUFFIX_NPZ):
        return name[len(SUFFIX_SJET):-len(SUFFIX_NPZ)]
    return None

def load_json_index(directory):
    index = {}
    for path in glob.glob(os.path.join(directory, "*" + SUFFIX_JSON)):
        name = os.path.basename(path)
        index[name[:-len(SUFFIX_JSON)]] = path
    return index

def get_fdps_from_json(json_path, cut, method):
    """Le o f_DPS do JSON para o corte e metodo especificados."""
    with open(json_path) as f:
        data = json.load(f)
    for entry in data:
        if entry.get("cut") != cut:
            continue
        if method == "integral":
            return entry["integral"]["f_dps"], entry["integral"]["sigma_eff"]
        elif method == "rate_fit":
            return entry["rate_fit"]["f_dps"], entry["rate_fit"]["sigma_eff"]
        elif method == "shape_fit":
            return entry["shape_fit"]["f"], entry["shape_fit"]["sigma_eff_approx"]
    raise ValueError(f"Combinacao cut={cut}, method={method} nao encontrada no JSON.")

# ============================================================
# 1. Calcular R = N_{Z+0j} / N_{Z+2j} (exclusivo)
# ============================================================
def calculate_R(cut="cz10"):
    with np.load(ONOFF_PATH) as d:
        nj = d[f"on__nj_{cut}"]
        N0 = float(nj[:, 0, 0].sum())
        N2 = float(nj[:, 0, 2].sum())
    if N0 <= 0 or N2 <= 0:
        raise ValueError(f"Valores invalidos: N0={N0}, N2={N2}")
    R = N0 / N2
    dR = R * np.sqrt(1.0 / N0 + 1.0 / N2)
    return R, dR

# ============================================================
# 2. Calcular sigma_B (exclusivo) com agrupamento
# ============================================================
def collect_files(npz_dir, json_index):
    files = sorted(glob.glob(os.path.join(npz_dir, SUFFIX_SJET + "*" + SUFFIX_NPZ)))
    data = []
    grid_ref = None
    for fp in files:
        base = base_from_sjet(fp)
        if base is None or base not in json_index:
            continue
        with np.load(fp) as sub:
            E2 = np.asarray(sub.get("E2_excl", sub.get("E2")), dtype=float)
            grid = np.asarray(sub["grid"], dtype=float)
            n_events = int(sub["n_events"])
        if grid_ref is None:
            grid_ref = grid.copy()
        elif not np.array_equal(grid_ref, grid):
            continue
        if n_events <= 0:
            continue
        with open(json_index[base]) as jf:
            meta = json.load(jf)
        data.append({
            "base": base, "E2": E2, "N": n_events,
            "sigma_gen": float(meta["sigma_gen_mb"]),
            "pthat_min": meta.get("pthat_min"),
            "pthat_max": meta.get("pthat_max"),
        })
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

def contribution_same(files, idx):
    sigmas = np.array([f["sigma_gen"] for f in files])
    if sigmas.max() - sigmas.min() > 5e-2 * sigmas.mean():  # tolerância 5%
        raise ValueError(f"sigma_gen inconsistente: {sigmas}")
    sigma_gen = float(sigmas.mean())
    N_total = sum(f["N"] for f in files)
    E2_total = sum(float(f["E2"][idx]) for f in files)
    return (sigma_gen / N_total) * E2_total, sigma_gen

def contribution_independent(files, idx):
    total = 0.0
    sigma_sum = 0.0
    for f in files:
        w = f["sigma_gen"] / f["N"]
        total += w * float(f["E2"][idx])
        sigma_sum += f["sigma_gen"]
    return total, sigma_sum

def calculate_sigma_B(threshold=20.0, group_mode="same"):
    json_index = load_json_index(JSON_DIR)
    data, grid = collect_files(NPZ_DIR, json_index)
    if not data:
        raise RuntimeError("Nenhum arquivo valido.")
    matches = np.flatnonzero(np.isclose(grid, threshold, rtol=0.0, atol=1e-9))
    if len(matches) != 1:
        raise ValueError(f"Threshold {threshold} nao esta unico na grid.")
    idx = int(matches[0])
    grouped = group_by_bin(data)
    sigma_B_total = 0.0
    sigma_gen_sum = 0.0
    for key, files in sorted(grouped.items(),
                             key=lambda kv: kv[0][0] if isinstance(kv[0][0], (int, float)) else -np.inf):
        sigmas = np.array([f["sigma_gen"] for f in files])
        if group_mode == "same":
            mode = "same"
        elif group_mode == "independent":
            mode = "independent"
        else:  # auto
            mode = "same" if (sigmas.max() - sigmas.min() <= 5e-2 * sigmas.mean()) else "independent"
        if mode == "same":
            contrib, sgen = contribution_same(files, idx)
        else:
            contrib, sgen = contribution_independent(files, idx)
        sigma_B_total += contrib
        sigma_gen_sum += sgen
    return sigma_B_total, sigma_gen_sum

# ============================================================
# 3. Main
# ============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cut", default="cz10", choices=["incl", "cz20", "cz10", "cz5", "cz2"])
    ap.add_argument("--fit-json", default=None,
                    help="Caminho para fit_v3_results_all_ge2.json")
    ap.add_argument("--fit-method", default="rate_fit",
                    choices=["integral", "rate_fit", "shape_fit"],
                    help="Qual estimativa do JSON usar")
    ap.add_argument("--f-dps", type=float, default=None,
                    help="f_DPS manual (se --fit-json nao for dado)")
    ap.add_argument("--group-mode", default="auto",
                    choices=["same", "independent", "auto"])
    ap.add_argument("--threshold", type=float, default=20.0)
    args = ap.parse_args()

    # 1. f_DPS
    if args.fit_json:
        f_dps, _ = get_fdps_from_json(args.fit_json, args.cut, args.fit_method)
        print(f"f_DPS lido do JSON: {f_dps:.6f} (metodo: {args.fit_method}, cut: {args.cut})")
    elif args.f_dps is not None:
        f_dps = args.f_dps
        print(f"f_DPS manual: {f_dps:.6f}")
    else:
        ap.error("Forneca --fit-json ou --f-dps")

    # 2. R
    R, dR = calculate_R(args.cut)
    print(f"R = {R:.5f} +- {dR:.5f}")

    # 3. sigma_B
    sigma_B, sigma_gen_sum = calculate_sigma_B(args.threshold, args.group_mode)
    print(f"sigma_B (t={args.threshold}) = {sigma_B:.8g} mb")
    print(f"Sum(sigma_gen) = {sigma_gen_sum:.6g} mb")

    # 4. sigma_eff
    sigma_eff = (R / f_dps) * sigma_B
    dsigma_eff = sigma_eff * (dR / R)  # erro estatistico dominante
    print("\n=== RESULTADO ===")
    print(f"  cut         = {args.cut}")
    print(f"  f_DPS       = {f_dps:.6f}")
    print(f"  R           = {R:.5f} +- {dR:.5f}")
    print(f"  sigma_B     = {sigma_B:.8g} mb")
    print(f"  sigma_eff   = {sigma_eff:.8g} +- {dsigma_eff:.4g} mb")

if __name__ == "__main__":
    main()