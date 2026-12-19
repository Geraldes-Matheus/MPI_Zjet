#!/usr/bin/env python3
"""
stats_prd.py - Gera estatísticas detalhadas a partir dos arquivos parciais .npz
Uso: python3 stats_prd.py [diretorio_dos_npz] [--plot]
    diretorio_dos_npz : onde estão os partial_prd_*.npz (padrão: .)
    --plot            : (opcional) gera os mesmos plots do merge com anotações
"""

import sys
import os
import glob
import numpy as np
from collections import defaultdict

# ============================================================================
# CONFIGURAÇÕES (iguais às do worker)
# ============================================================================
OBS_LIST      = ['multiplicity', 'delta_pt_rel', 'delta_s']
SCENARIO_LIST = ['inclusive', 'enhanced']

# Chaves esperadas nos .npz
NPZ_KEYS_SUMW  = [f'{p}_{o}_sumw' for p in ('inc','enh') for o in ('mult','dpt','ds')]
NPZ_KEYS_SUMW2 = [k.replace('sumw','sumw2') for k in NPZ_KEYS_SUMW]
NPZ_KEYS_NORM  = [f'total_w_{p}_{o}' for p in ('inc','enh') for o in ('mult','dpt','ds')]

def collect_files(npz_dir, mpi_label):
    pattern = os.path.join(npz_dir, f"partial_prd_{mpi_label}_*.npz")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"Nenhum arquivo encontrado: {pattern}")
    return files

def merge_npz(file_list):
    """Soma todos os .npz parciais e retorna dicionário com acumuladores."""
    merged = {k: None for k in NPZ_KEYS_SUMW + NPZ_KEYS_SUMW2}
    norms = {k: 0.0 for k in NPZ_KEYS_NORM}
    bins = None

    for fpath in file_list:
        with np.load(fpath) as d:
            if bins is None:
                bins = {
                    'multiplicity': d['bins_multiplicity'],
                    'delta_pt_rel': d['bins_delta_pt_rel'],
                    'delta_s':      d['bins_delta_s'],
                }
            for k in NPZ_KEYS_NORM:
                norms[k] += float(np.asarray(d[k]).ravel()[0])
            for k in NPZ_KEYS_SUMW + NPZ_KEYS_SUMW2:
                if merged[k] is None:
                    merged[k] = d[k].copy()
                else:
                    merged[k] += d[k]
    merged['bins'] = bins
    merged['norms'] = norms
    return merged

def rel_uncertainty(sum_w, sum_w2):
    """Incerteza relativa = sqrt(sum_w2) / sum_w, com proteção para sum_w=0."""
    with np.errstate(divide='ignore', invalid='ignore'):
        unc = np.where(sum_w > 0, np.sqrt(sum_w2) / sum_w, np.inf)
    return unc

# ============================================================================
# ESTATÍSTICAS PRINCIPAIS
# ============================================================================
def write_stats(mpi_on, mpi_off, output_txt):
    """Escreve arquivo de texto com todas as estatísticas."""
    with open(output_txt, 'w') as f:
        for mpi_label, merged in [("MPI ON", mpi_on), ("MPI OFF", mpi_off)]:
            f.write("=" * 60 + "\n")
            f.write(f"{mpi_label}\n")
            f.write("=" * 60 + "\n")

            # Totais e eficiência do corte pT(Z)<10
            inc_total = merged['norms']['total_w_inc_mult']
            enh_total = merged['norms']['total_w_enh_mult']
            eff = (enh_total / inc_total * 100) if inc_total > 0 else 0
            f.write(f"Total events after Z selection (inclusive) : {inc_total:,.0f}\n")
            f.write(f"Total events after Z selection and pT(Z)<10 : {enh_total:,.0f}\n")
            f.write(f"Efficiency of pT(Z)<10 cut                 : {eff:.2f}%\n\n")

            for scenario in SCENARIO_LIST:
                f.write(f"--- {scenario.capitalize()} scenario ---\n")
                prefix = 'inc' if scenario=='inclusive' else 'enh'
                for obs in OBS_LIST:
                    # Mapeamento para as chaves
                    if obs == 'multiplicity':
                        obs_key = 'mult'
                        norm_key = f'total_w_{prefix}_mult'
                        bins = merged['bins']['multiplicity']
                    elif obs == 'delta_pt_rel':
                        obs_key = 'dpt'
                        norm_key = f'total_w_{prefix}_dpt'
                        bins = merged['bins']['delta_pt_rel']
                    else:  # delta_s
                        obs_key = 'ds'
                        norm_key = f'total_w_{prefix}_ds'
                        bins = merged['bins']['delta_s']

                    sum_w  = merged[f'{prefix}_{obs_key}_sumw']
                    sum_w2 = merged[f'{prefix}_{obs_key}_sumw2']
                    norm = merged['norms'][norm_key]

                    f.write(f"\n  {obs.replace('_',' ').capitalize()}:\n")
                    f.write(f"    Normalization denominator = {norm:,.0f}\n")

                    # Para cada bin
                    for i in range(len(sum_w)):
                        low  = bins[i]
                        high = bins[i+1]
                        count = sum_w[i]
                        if count == 0:
                            continue
                        unc_rel = rel_uncertainty(np.array([count]), np.array([sum_w2[i]]))[0]
                        fraction = (count / norm * 100) if norm > 0 else 0
                        f.write(f"    Bin {i:2d} [{low:.2f}, {high:.2f}]: "
                                f"sum_w = {count:>10,.0f}, "
                                f"unc_rel = {unc_rel*100:5.2f}%, "
                                f"fraction = {fraction:6.3f}%\n")
                f.write("\n")

def main():
    npz_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    make_plot = '--plot' in sys.argv

    print(f"Coletando arquivos em: {npz_dir}")
    files_on  = collect_files(npz_dir, "on")
    files_off = collect_files(npz_dir, "off")
    print(f"MPI ON : {len(files_on)} arquivos")
    print(f"MPI OFF: {len(files_off)} arquivos")

    print("Merge MPI ON...")
    m_on = merge_npz(files_on)
    print("Merge MPI OFF...")
    m_off = merge_npz(files_off)

    output_txt = os.path.join(npz_dir, "statistics_summary.txt")
    write_stats(m_on, m_off, output_txt)
    print(f"\nEstatísticas salvas em: {output_txt}")

    if make_plot:
        # Opcional: chame aqui a sua rotina de plotagem (pode ser a mesma do merge)
        # Exemplo: importar a função de plot do merge e chamá-la com m_on, m_off
        print("Geração de plots não implementada neste exemplo. "
              "Use o merge original ou adapte.")

if __name__ == "__main__":
    main()
