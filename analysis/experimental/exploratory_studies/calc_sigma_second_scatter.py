#!/usr/bin/env python3

"""
calc_sigma_second_scatter.py

Calcula a seção de choque fiducial do SEGUNDO SCATTER (HardQCD)
usando exatamente a seleção de jatos da análise MPI/DPS.

Definição:

    sigma_2nd_fid =
        sum_b [ sigma_gen_b * N_fid_b / N_gen_b ]

onde b são os bins disjuntos de pTHat.

Seleção:
    anti-kt R = 0.5
    partículas carregadas estáveis
    |eta(partícula)| < 2
    pT(jet) > 20 GeV
    |eta(jet)| < 2
    Njets >= 2

Input:
    /eos/.../mixing/HardQCD

Cada arquivo deve possuir:
    <arquivo>.xsec.json

com pelo menos:
    sigma_gen_mb
    n_written

Output:
    sigma_second_scatter.json
    sigma_second_scatter.txt
"""

import argparse
import os
import glob
import json
import math
from pathlib import Path
import re
import sys

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pyhepmc
import fastjet as fj
import config.paths as cfg_paths


def _parse_mpi_flag(val):
    if isinstance(val, bool):
        return "on" if val else "off"
    s = str(val).strip().lower()
    if s in ("on", "true", "1"):
        return "on"
    if s in ("off", "false", "0"):
        return "off"
    raise ValueError(f"Valor de 'mpi' invalido no sidecar: {val!r}")


# =============================================================================
# CONFIGURACAO E ARGUMENTOS
# =============================================================================

_EOS_BASE = cfg_paths.get_path("EOS_BASE")
_DEFAULT_INPUT = (
    os.path.join(_EOS_BASE, "Data", "MC_MPI", "Pythia8", "mixing", "HardQCD")
    if _EOS_BASE
    else None
)

ap = argparse.ArgumentParser(
    description="Calcula secao de choque fiducial do segundo scatter (HardQCD) exigindo --mpi on|off."
)
ap.add_argument("--mpi", required=True, choices=["on", "off"], help="Configuracao de MPI exigida nos sidecars .xsec.json")
ap.add_argument("--input-dir", default=_DEFAULT_INPUT, help="Diretorio com .hepmc.gz e .xsec.json")
ap.add_argument("--output-json", default="sigma_second_scatter.json")
ap.add_argument("--output-txt", default="sigma_second_scatter.txt")
args = ap.parse_args()

if not args.input_dir:
    ap.error("Defina --input-dir ou configure EOS_BASE em config/cern.env.")

INPUT_DIR = args.input_dir
OUTPUT_JSON = args.output_json
OUTPUT_TXT = args.output_txt

JET_R       = 0.5
JET_PT_MIN  = 20.0
JET_ETA_MAX = 2.0


# Mesma definição usada na sua análise
CHARGED_STABLE_ABS_PIDS = {
    11,      # e
    13,      # mu
    211,     # pi
    321,     # K
    2212,    # proton

    3222,    # Sigma+
    3112,    # Sigma-
    3312,    # Xi-
    3334,    # Omega-
}


# Os bins que você possui
EXPECTED_BINS = [
    (15,   20),
    (20,   30),
    (30,   50),
    (50,   80),
    (80,   120),
    (120,  170),
    (170,  250),
    (250,  350),
    (350,  500),
    (500,  700),
    (700,  1000),
    (1000, 1000),
]


# =============================================================================
# HELPERS
# =============================================================================

def is_charged_stable(pid):
    return abs(int(pid)) in CHARGED_STABLE_ABS_PIDS


def particle_eta(px, py, pz):
    pt = math.hypot(px, py)

    if pt <= 0:
        return np.inf

    return np.arcsinh(pz / pt)


def get_pthat_bin(filename):
    """
    Extrai pthatMIN_pthatMAX do nome.

    Exemplos:
      ..._pthat15_20_...
      ..._pthat1000_1000_...
    """

    m = re.search(r"_pthat(\d+)_(\d+)", os.path.basename(filename))

    if m is None:
        return None

    lo = int(m.group(1))
    hi = int(m.group(2))

    return (lo, hi)


def load_xsec(filename):
    sidecar = filename + ".xsec.json"

    if not os.path.exists(sidecar):
        raise RuntimeError(
            f"Sidecar ausente:\n  {sidecar}"
        )

    with open(sidecar) as f:
        data = json.load(f)

    required = ["sigma_gen_mb", "n_written"]

    for key in required:
        if key not in data:
            raise RuntimeError(
                f"{sidecar}: chave '{key}' ausente"
            )

    return data


def passes_selection(event, jet_def):
    """
    Aplica exatamente a seleção do lado HardQCD.

    Retorna True se houver >= 2 jets:
        anti-kt R=0.5
        charged stable
        |eta| < 2 para partículas
        pT(jet) > 20
        |eta(jet)| < 2
    """

    particles = []

    for p in event.particles:

        if p.status != 1:
            continue

        if not is_charged_stable(p.pid):
            continue

        eta = particle_eta(
            p.momentum.px,
            p.momentum.py,
            p.momentum.pz
        )

        if abs(eta) >= JET_ETA_MAX:
            continue

        particles.append(
            fj.PseudoJet(
                float(p.momentum.px),
                float(p.momentum.py),
                float(p.momentum.pz),
                float(p.momentum.e)
            )
        )

    if not particles:
        return False

    cluster = fj.ClusterSequence(
        particles,
        jet_def
    )

    jets = [
        j for j in cluster.inclusive_jets(JET_PT_MIN)
        if abs(j.eta()) < JET_ETA_MAX
    ]

    return len(jets) >= 2


# =============================================================================
# MAIN
# =============================================================================

print("=" * 80)
print(" CALCULO DA SECAO DE CHOQUE DO SEGUNDO SCATTER")
print("=" * 80)

print(f"\nInput : {INPUT_DIR}")

print("\nSelecao:")
print(f"  anti-kt R        = {JET_R}")
print(f"  pT(jet)          > {JET_PT_MIN} GeV")
print(f"  |eta(jet)|       < {JET_ETA_MAX}")
print("  N jets            >= 2")
print("  particulas        = charged stable")
print("  |eta(particula)|  < 2")
print()


# =============================================================================
# ENCONTRA ARQUIVOS
# =============================================================================

files = sorted(
    glob.glob(
        os.path.join(
            INPUT_DIR,
            "*.hepmc.gz"
        )
    )
)

if not files:
    raise RuntimeError(
        f"Nenhum .hepmc.gz encontrado em {INPUT_DIR}"
    )


# =============================================================================
# AGRUPA POR BIN DE PTHAT
# =============================================================================

groups = {}
n_skipped_mpi = 0

for filename in files:
    xsec_meta = load_xsec(filename)
    if "mpi" not in xsec_meta:
        raise KeyError(
            f"Metadado obrigatorio 'mpi' ausente no sidecar de '{filename}'. "
            "Nao e' seguro inferir MPI apenas pelo nome do arquivo."
        )
    file_mpi = _parse_mpi_flag(xsec_meta["mpi"])
    if file_mpi != args.mpi:
        n_skipped_mpi += 1
        continue

    pthat_bin = get_pthat_bin(filename)

    if pthat_bin is None:
        print(
            f"[WARNING] Não consegui identificar pthat em:\n"
            f"          {filename}"
        )
        continue

    groups.setdefault(pthat_bin, []).append(filename)

print(f"Filtro MPI='--mpi {args.mpi}': {n_skipped_mpi} arquivo(s) de outro estado MPI ignorado(s).")
if not groups:
    raise RuntimeError(f"Nenhum arquivo correspondente a --mpi {args.mpi} encontrado em {INPUT_DIR}")


# Verificação dos bins
found_bins = sorted(groups.keys())

print("Bins encontrados:")
for b in found_bins:
    print(f"  pthat {b[0]} - {b[1]}")


# =============================================================================
# VERIFICA SOBREPOSIÇÃO / BINS AUSENTES
# =============================================================================

print("\nVerificando bins...")

missing = [
    b for b in EXPECTED_BINS
    if b not in groups
]

if missing:
    print("\nWARNING: bins esperados mas não encontrados:")
    for b in missing:
        print(f"  pthat {b[0]}_{b[1]}")


# =============================================================================
# FASTJET
# =============================================================================

jet_def = fj.JetDefinition(
    fj.antikt_algorithm,
    JET_R
)


# =============================================================================
# LOOP NOS BINS
# =============================================================================

results = []

sigma_total = 0.0
variance_total = 0.0


for pthat_bin in EXPECTED_BINS:

    lo, hi = pthat_bin

    if pthat_bin not in groups:
        continue

    filenames = groups[pthat_bin]

    print("\n" + "-" * 80)
    print(f"pTHAT BIN = [{lo}, {hi}] GeV")
    print("-" * 80)

    # -------------------------------------------------------------------------
    # Primeiro coletamos todos os arquivos do mesmo bin
    #
    # Para o mesmo bin:
    #
    #   sigma_bin =
    #       weighted average de sigma_gen
    #
    # ponderado pelo número de eventos gerados.
    # -------------------------------------------------------------------------

    total_generated = 0
    total_fiducial = 0

    weighted_sigma_sum = 0.0

    file_results = []

    for filename in filenames:

        xsec = load_xsec(filename)

        sigma_gen = float(xsec["sigma_gen_mb"])
        n_written = int(xsec["n_written"])

        n_read = 0
        n_fid = 0

        print(
            f"\n{os.path.basename(filename)}"
        )

        print(
            f"  sigma_gen = {sigma_gen:.10g} mb"
        )

        print(
            f"  N generated (sidecar) = {n_written}"
        )

        with pyhepmc.open(filename) as f:

            for event in f:

                n_read += 1

                if passes_selection(event, jet_def):
                    n_fid += 1

        if n_read != n_written:

            print(
                f"  WARNING: N lido = {n_read}, "
                f"sidecar n_written = {n_written}"
            )

        efficiency = (
            n_fid / n_read
            if n_read > 0
            else 0.0
        )

        sigma_fid = sigma_gen * efficiency

        print(
            f"  N fiducial = {n_fid}"
        )

        print(
            f"  efficiency = {efficiency:.8f}"
        )

        print(
            f"  sigma_fid = {sigma_fid:.10g} mb"
        )

        total_generated += n_read
        total_fiducial += n_fid

        weighted_sigma_sum += sigma_gen * n_read

        file_results.append({
            "file": os.path.basename(filename),
            "sigma_gen_mb": sigma_gen,
            "n_generated": n_read,
            "n_fiducial": n_fid,
            "efficiency": efficiency,
            "sigma_fid_mb": sigma_fid,
        })


    # -------------------------------------------------------------------------
    # SEÇÃO DE CHOQUE DO BIN
    # -------------------------------------------------------------------------

    if total_generated <= 0:
        continue

    # média ponderada da seção de choque dos arquivos
    sigma_bin = (
        weighted_sigma_sum / total_generated
    )

    efficiency_bin = (
        total_fiducial / total_generated
    )

    sigma_fid_bin = (
        sigma_bin * efficiency_bin
    )

    # Erro estatístico binomial na eficiência
    #
    # Var(epsilon) = epsilon(1-epsilon)/N
    #
    # sigma_fid = sigma_bin * epsilon
    #

    var_eff = (
        efficiency_bin
        * (1.0 - efficiency_bin)
        / total_generated
    )

    sigma_err_bin = (
        sigma_bin * math.sqrt(max(var_eff, 0.0))
    )

    sigma_total += sigma_fid_bin
    variance_total += sigma_err_bin ** 2

    print("\nBIN RESULTADO:")
    print(
        f"  N generated = {total_generated}"
    )
    print(
        f"  N fiducial  = {total_fiducial}"
    )
    print(
        f"  efficiency  = {efficiency_bin:.8f}"
    )
    print(
        f"  sigma_gen   = {sigma_bin:.10g} mb"
    )
    print(
        f"  sigma_fid   = "
        f"{sigma_fid_bin:.10g} +/- {sigma_err_bin:.3g} mb"
    )

    results.append({
        "pthat_min": lo,
        "pthat_max": hi,
        "n_files": len(filenames),
        "n_generated": total_generated,
        "n_fiducial": total_fiducial,
        "efficiency": efficiency_bin,
        "sigma_gen_mb": sigma_bin,
        "sigma_fid_mb": sigma_fid_bin,
        "stat_unc_mb": sigma_err_bin,
        "files": file_results,
    })


# =============================================================================
# RESULTADO FINAL
# =============================================================================

sigma_total_err = math.sqrt(
    max(variance_total, 0.0)
)

print("\n")
print("=" * 80)
print(" RESULTADO FINAL")
print("=" * 80)

print(
    f"\nSigma segundo scatter = "
    f"{sigma_total:.10g} +/- {sigma_total_err:.4g} mb"
)

print(
    f"\nSigma segundo scatter = "
    f"{sigma_total * 1e3:.6g} +/- "
    f"{sigma_total_err * 1e3:.4g} microbarn"
)

print(
    f"\nSigma segundo scatter = "
    f"{sigma_total * 1e6:.6g} +/- "
    f"{sigma_total_err * 1e6:.4g} nb"
)


# =============================================================================
# SALVA JSON
# =============================================================================

output = {
    "selection": {
        "jet_algorithm": "anti-kt",
        "jet_R": JET_R,
        "jet_pt_min_GeV": JET_PT_MIN,
        "jet_eta_max": JET_ETA_MAX,
        "particle_selection": "charged stable",
        "particle_eta_max": JET_ETA_MAX,
        "min_njets": 2,
    },

    "mpi": args.mpi,
    "jet_multiplicity": "ge2",
    "input_dir": INPUT_DIR,
    "definition": (
        "sigma_second_scatter = sum_b "
        "sigma_gen_b * N_fid_b / N_gen_b"
    ),

    "sigma_second_scatter_mb": sigma_total,
    "stat_unc_mb": sigma_total_err,

    "sigma_second_scatter_microbarn": sigma_total * 1e3,
    "stat_unc_microbarn": sigma_total_err * 1e3,

    "sigma_second_scatter_nb": sigma_total * 1e6,
    "stat_unc_nb": sigma_total_err * 1e6,

    "bins": results,
}


with open(OUTPUT_JSON, "w") as f:
    json.dump(
        output,
        f,
        indent=2
    )


# =============================================================================
# SALVA TXT
# =============================================================================

with open(OUTPUT_TXT, "w") as f:

    f.write(
        "# ================================================================\n"
    )
    f.write(
        "# SECOND SCATTER CROSS SECTION\n"
    )
    f.write(
        "# ================================================================\n"
    )

    f.write(
        f"# MPI = {args.mpi} | Multiplicity = ge2 | Input = {INPUT_DIR}\n"
    )
    f.write(
        "# Selection: anti-kt R=0.5, pT>20 GeV, |eta|<2, Njets>=2\n"
    )
    f.write(
        "# Particles: charged stable, |eta|<2\n"
    )

    f.write("\n")

    f.write(
        "# pthat_min pthat_max "
        "N_generated N_fiducial efficiency "
        "sigma_gen_mb sigma_fid_mb stat_unc_mb\n"
    )

    for r in results:

        f.write(
            f"{r['pthat_min']:8d} "
            f"{r['pthat_max']:8d} "
            f"{r['n_generated']:12d} "
            f"{r['n_fiducial']:12d} "
            f"{r['efficiency']:.10g} "
            f"{r['sigma_gen_mb']:.10g} "
            f"{r['sigma_fid_mb']:.10g} "
            f"{r['stat_unc_mb']:.5g}\n"
        )

    f.write("\n")

    f.write(
        f"sigma_second_scatter_mb = "
        f"{sigma_total:.10g}\n"
    )

    f.write(
        f"stat_unc_mb = "
        f"{sigma_total_err:.10g}\n"
    )

    f.write(
        f"sigma_second_scatter_microbarn = "
        f"{sigma_total * 1e3:.10g}\n"
    )

    f.write(
        f"sigma_second_scatter_nb = "
        f"{sigma_total * 1e6:.10g}\n"
    )


print("\nArquivos salvos:")
print(f"  {OUTPUT_JSON}")
print(f"  {OUTPUT_TXT}")
print("\nConcluido.")
