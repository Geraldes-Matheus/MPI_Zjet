#!/usr/bin/env python3
"""
extract_sigma_2j.py (v2) -- calcula sigma_2j INCLUSIVO e EXCLUSIVO com
normalizacao correta quando ha varios arquivos por bin de pTHat.

Correcao principal:
    O peso por evento e  w_evt = sigma_gen / N_total
    onde N_total e o numero de eventos somando TODOS os arquivos do bin.
    A versao anterior usava w_evt = sigma_gen / n_gen_por_arquivo e somava
    sobre arquivos, multiplicando a secao de choque por n_files.
"""
import os, glob, json
import numpy as np

NPZ_DIR  = "/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/analysis/mix/output/partial_sjet"
JSON_DIR = "/eos/cms/store/group/phys_smp/ec/mgeralde/MPI/Data/MC_MPI/Pythia8/mixing/HardQCD"

SUFFIX_NPZ   = ".npz"
SUFFIX_JSON  = ".hepmc.gz.xsec.json"
SUFFIX_SJET  = "partial_sjet_"


def base_from_sjet(p):
    b = os.path.basename(p)
    if b.startswith(SUFFIX_SJET) and b.endswith(SUFFIX_NPZ):
        return b[len(SUFFIX_SJET):-len(SUFFIX_NPZ)]
    return None


def load_json_index(d):
    idx = {}
    for jf in glob.glob(os.path.join(d, "*" + SUFFIX_JSON)):
        b = os.path.basename(jf)
        if b.endswith(SUFFIX_JSON):
            b = b[:-len(SUFFIX_JSON)]
        idx[b] = jf
    return idx


def main():
    sjet_files = sorted(glob.glob(os.path.join(NPZ_DIR, SUFFIX_SJET + "*" + SUFFIX_NPZ)))
    if not sjet_files:
        raise SystemExit(f"ERRO: nenhum {SUFFIX_SJET}*{SUFFIX_NPZ} em {NPZ_DIR}")

    json_index = load_json_index(JSON_DIR)
    print(f"Amostras encontradas: {len(sjet_files)}")
    print(f"Sidecars indexados:   {len(json_index)}")

    # Acumuladores: contagens BRUTAS (nao ponderadas) por bin de pTHat
    per_bin = {}
    grid_ref = None
    n_missing = 0

    for sf in sjet_files:
        base = base_from_sjet(sf)
        if base is None or base not in json_index:
            n_missing += 1
            continue

        d = np.load(sf)
        j = json.load(open(json_index[base]))

        grid = np.asarray(d["grid"], dtype=float)
        if grid_ref is None:
            grid_ref = grid
        elif not np.array_equal(grid_ref, grid):
            print(f"  [WARN] grid diferente em {base}; ignorando.")
            continue

        if "E2" not in d.files:
            print(f"  [skip] {base}: sem E2")
            continue

        E2      = np.asarray(d["E2"], dtype=float)
        E2_excl = np.asarray(d["E2_excl"], dtype=float) if "E2_excl" in d.files else E2.copy()
        n_gen   = int(d["n_events"])
        if n_gen <= 0:
            continue
        sigma_gen = float(j["sigma_gen_mb"])

        pthat_min = float(j["pthat_min"]) if "pthat_min" in j else None
        pthat_max = float(j["pthat_max"]) if "pthat_max" in j else None
        key = (pthat_min, pthat_max) if pthat_min is not None else ("arquivo", base)

        if key not in per_bin:
            per_bin[key] = {
                "grid": grid,
                "sigma_gen": sigma_gen,       # assume igual para todos os arquivos do bin
                "E2_tot":      np.zeros_like(grid),
                "E2_excl_tot": np.zeros_like(grid),
                "N_total": 0,
                "n_files": 0,
            }
        b = per_bin[key]
        b["E2_tot"]      += E2          # CONTAGEM BRUTA (sem peso)
        b["E2_excl_tot"] += E2_excl
        b["N_total"]     += n_gen
        b["n_files"]     += 1

    if not per_bin:
        raise SystemExit("ERRO: nenhum arquivo valido.")

    grid = grid_ref
    sigma_incl = np.zeros_like(grid)
    sigma_excl = np.zeros_like(grid)

    print("\n=== Contribuicao por bin de pTHat ===")
    for key, b in sorted(per_bin.items(), key=lambda kv: (kv[0][0] if isinstance(kv[0][0], (int, float)) else 0)):
        if isinstance(key[0], (int, float)):
            label = f"[{key[0]:>6.1f}, {key[1] if key[1] else 'inf':>6}]"
        else:
            label = str(key)
        w_evt = b["sigma_gen"] / b["N_total"]
        print(f"  {label}: {b['n_files']} arquivo(s), "
              f"N_total={b['N_total']}, sigma_gen={b['sigma_gen']:.6g} mb, "
              f"w_evt={w_evt:.3e} mb/evt")
        sigma_incl += w_evt * b["E2_tot"]
        sigma_excl += w_evt * b["E2_excl_tot"]

    # Soma total de sigma_gen (deve ser >= sigma_excl para qualquer threshold)
    sigma_total_gen = sum(b["sigma_gen"] for b in per_bin.values())

    print("\n=== Sanity check ===")
    print(f"  Sum(sigma_gen) sobre bins     = {sigma_total_gen:.6g} mb")
    print(f"  sigma_incl [pT>20 GeV]        = {sigma_incl[grid == 20.0][0]:.6g} mb")
    print(f"  sigma_excl [pT>20 GeV]        = {sigma_excl[grid == 20.0][0]:.6g} mb")
    if sigma_excl[grid == 20.0][0] > sigma_total_gen:
        print("  [ALERTA] sigma_excl > Sum(sigma_gen). Ainda ha bug.")

    print("\n=== sigma_2j (inclusivo vs exclusivo) ===")
    print(f"{'pT_min':>8s}  {'sigma_incl [mb]':>18s}  {'sigma_excl [mb]':>18s}  {'excl/incl':>10s}")
    for i, t in enumerate(grid):
        r = sigma_excl[i] / sigma_incl[i] if sigma_incl[i] > 0 else float("nan")
        print(f"{t:8.1f}  {sigma_incl[i]:18.8g}  {sigma_excl[i]:18.8g}  {r:10.4f}")


if __name__ == "__main__":
    main()
