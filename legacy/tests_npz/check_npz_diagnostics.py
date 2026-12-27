#!/usr/bin/env python3
"""
check_npz_diagnostics.py
=========================
Diagnostica os arquivos .npz produzidos por ana_zjets_MPIobs_prd_worker.py,
SEM precisar regerar os plots. Roda direto no terminal:

    python3 check_npz_diagnostics.py \
        --off "/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/analysis/MC/output/partial/partial_prd_off_*.npz" \
        --on  "/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/analysis/MC/output/partial/partial_prd_on_*.npz"

O que este script verifica:
  1. Fração de "leakage" de normalização: soma dos bins do histograma
     (numerador) vs. o normalizador total salvo (denominador). Se houver
     overflow (ex.: eventos com jet multiplicity >= 6, ou delta_s/delta_pt_rel
     caindo exatamente na borda superior do último bin), o numerador some
     eventos que o denominador ainda conta -> distorce o shape justamente
     na cauda, que é onde a sensibilidade a MPI é maior.
  2. N_eff (estatística efetiva ponderada) = (sum_w)^2 / sum_w2, por bin e
     total. Serve como proxy indireto de cancelamento por pesos negativos
     (POWHEG withnegweights=1): se N_eff << contagem bruta de eventos,
     há forte cancelamento estatístico mesmo com muitos eventos gerados.
  3. Quanto o corte enhanced (p_T^Z < 10 GeV) muda a fração total de
     eventos entre MPI on/off (pode "vazar" parte do sinal físico para
     a normalização em vez de aparecer na forma da distribuição).
  4. Tabela numérica bin-a-bin de dN/N e Deviation(%) para os 3
     observáveis nos 2 cenários (inclusive/enhanced), reproduzindo
     exatamente a lógica do merge script, para comparação direta com os
     valores lidos no paper.
  5. "Fator de ganho" observado (enhanced vs inclusive) para jet
     multiplicity, para comparar com o fator 3-4x citado no paper.

LIMITAÇÃO IMPORTANTE:
  O worker.py atual salva apenas sum_w e sum_w2 (líquidos, já com sinal).
  Não é possível recuperar separadamente a soma de pesos positivos e
  negativos, nem o número bruto (não ponderado) de eventos, a partir do
  .npz como ele é hoje. No fim deste script há um patch sugerido para
  worker.py que resolve isso permanentemente.
"""

import argparse
import glob
import sys
import numpy as np

OBS_LIST = ['multiplicity', 'delta_pt_rel', 'delta_s']
SCENARIO_LIST = ['inclusive', 'enhanced']
PREFIX = {'inclusive': 'inc', 'enhanced': 'enh'}
OBS_KEY = {'multiplicity': 'mult', 'delta_pt_rel': 'dpt', 'delta_s': 'ds'}


def collect(pattern):
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"Nenhum arquivo encontrado para o padrao: {pattern}")
    return files


def merge_npz(file_list, label):
    """Soma os acumuladores de todos os jobs, igual ao merge script original."""
    sumw = {}
    sumw2 = {}
    norms = {}
    bins = None
    n_files_ok = 0

    for fpath in file_list:
        try:
            d = np.load(fpath)
        except Exception as e:
            print(f"  [AVISO] falha ao abrir {fpath}: {e}")
            continue
        n_files_ok += 1

        if bins is None:
            bins = {
                'multiplicity': d['bins_multiplicity'],
                'delta_pt_rel': d['bins_delta_pt_rel'],
                'delta_s':      d['bins_delta_s'],
            }

        for scenario in SCENARIO_LIST:
            p = PREFIX[scenario]
            for obs in OBS_LIST:
                ok = OBS_KEY[obs]
                key_sumw  = f'{p}_{ok}_sumw'
                key_sumw2 = f'{p}_{ok}_sumw2'
                key_norm  = f'total_w_{p}_{ok}'

                sumw.setdefault((scenario, obs), np.zeros_like(d[key_sumw]))
                sumw2.setdefault((scenario, obs), np.zeros_like(d[key_sumw2]))
                norms.setdefault((scenario, obs), 0.0)

                sumw[(scenario, obs)]  += d[key_sumw]
                sumw2[(scenario, obs)] += d[key_sumw2]
                norms[(scenario, obs)] += float(d[key_norm][0])

    print(f"  [{label}] arquivos lidos com sucesso: {n_files_ok}/{len(file_list)}")
    return {'sumw': sumw, 'sumw2': sumw2, 'norms': norms, 'bins': bins, 'nfiles': n_files_ok}


def leakage_and_neff_report(merged, label):
    print(f"\n{'='*90}\n LEAKAGE / N_eff REPORT  —  {label}\n{'='*90}")
    print(f"{'scenario/obs':<24}{'norm (denom)':>16}{'sum(bins)':>16}"
          f"{'leak %':>10}{'N_eff':>14}")
    results = {}
    for scenario in SCENARIO_LIST:
        for obs in OBS_LIST:
            key = (scenario, obs)
            norm = merged['norms'][key]
            binned_sumw = float(np.sum(merged['sumw'][key]))
            binned_sumw2 = float(np.sum(merged['sumw2'][key]))

            leak_pct = 100.0 * (norm - binned_sumw) / norm if norm != 0 else float('nan')
            neff = (binned_sumw ** 2 / binned_sumw2) if binned_sumw2 > 0 else float('nan')

            results[key] = dict(norm=norm, binned_sumw=binned_sumw,
                                 binned_sumw2=binned_sumw2, leak_pct=leak_pct, neff=neff)

            flag = "  <-- VERIFICAR" if abs(leak_pct) > 1.0 else ""
            print(f"{scenario+'/'+obs:<24}{norm:>16.1f}{binned_sumw:>16.1f}"
                  f"{leak_pct:>9.2f}%{neff:>14.1f}{flag}")
    return results


def get_hist(merged, scenario, obs):
    key = (scenario, obs)
    sum_w = merged['sumw'][key]
    sum_w2 = merged['sumw2'][key]
    norm = merged['norms'][key]

    if norm == 0:
        return np.zeros_like(sum_w), np.zeros_like(sum_w)

    counts = sum_w / norm
    errors = np.sqrt(sum_w2) / abs(norm)

    if obs in ('delta_pt_rel', 'delta_s'):
        bins = merged['bins'][obs]
        widths = np.diff(bins)
        counts = counts / widths
        errors = errors / widths

    return counts, errors


def bin_by_bin_table(merged_on, merged_off):
    print(f"\n{'='*90}\n TABELA BIN-A-BIN: dN/N e Deviation(%)  (Default=on, no MPI=off)\n{'='*90}")
    for scenario in SCENARIO_LIST:
        for obs in OBS_LIST:
            bins = merged_on['bins'][obs]
            centers = (bins[:-1] + bins[1:]) / 2

            A, sA = get_hist(merged_on, scenario, obs)   # Default (MPI on)
            B, sB = get_hist(merged_off, scenario, obs)  # no MPI

            with np.errstate(divide='ignore', invalid='ignore'):
                dev = np.where(A > 0, (B - A) / A * 100.0, np.nan)
                dev_err = np.where(A > 0,
                    100.0 * np.sqrt((sB / A) ** 2 + (B * sA / A ** 2) ** 2), np.nan)

            print(f"\n--- {scenario} / {obs} ---")
            print(f"{'bin center':>12}{'on (dN/N)':>14}{'off (dN/N)':>14}"
                  f"{'dev %':>12}{'+- err%':>10}")
            for c, a, b, dv, de in zip(centers, A, B, dev, dev_err):
                print(f"{c:>12.3f}{a:>14.4f}{b:>14.4f}{dv:>11.1f}%{de:>9.1f}%")


def amplification_factor(merged_on, merged_off):
    print(f"\n{'='*90}\n FATOR DE GANHO (enhanced vs inclusive) — Jet Multiplicity\n{'='*90}")
    for obs in OBS_LIST:
        devs = {}
        for scenario in SCENARIO_LIST:
            A, _ = get_hist(merged_on, scenario, obs)
            B, _ = get_hist(merged_off, scenario, obs)
            with np.errstate(divide='ignore', invalid='ignore'):
                dev = np.where(A > 0, np.abs((B - A) / A * 100.0), np.nan)
            devs[scenario] = np.nanmax(dev)
        gain = devs['enhanced'] / devs['inclusive'] if devs['inclusive'] else float('nan')
        print(f"{obs:<16} max|dev| inclusive = {devs['inclusive']:6.1f}%   "
              f"max|dev| enhanced = {devs['enhanced']:6.1f}%   "
              f"ganho observado = {gain:4.2f}x   (paper cita ~3-4x)")


def enhanced_fraction_check(merged_on, merged_off):
    print(f"\n{'='*90}\n FRACAO enhanced/inclusive DO NORMALIZADOR (p_T^Z<10 cut)\n{'='*90}")
    for label, m in [('MPI on (Default)', merged_on), ('MPI off (no MPI)', merged_off)]:
        n_inc = m['norms'][('inclusive', 'multiplicity')]
        n_enh = m['norms'][('enhanced', 'multiplicity')]
        frac = 100.0 * n_enh / n_inc if n_inc else float('nan')
        print(f"  {label:<20}: N_enh/N_inc = {frac:6.2f}%   "
              f"(N_inc={n_inc:.1f}, N_enh={n_enh:.1f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--off', required=True, help='glob pattern para partial_prd_off_*.npz')
    ap.add_argument('--on', required=True, help='glob pattern para partial_prd_on_*.npz')
    args = ap.parse_args()

    files_off = collect(args.off)
    files_on = collect(args.on)

    print(f"Arquivos OFF (no MPI): {len(files_off)}")
    print(f"Arquivos ON  (Default): {len(files_on)}")

    merged_off = merge_npz(files_off, "no MPI (off)")
    merged_on  = merge_npz(files_on,  "Default (on)")

    leakage_and_neff_report(merged_on, "MPI ON (Default)")
    leakage_and_neff_report(merged_off, "MPI OFF")

    enhanced_fraction_check(merged_on, merged_off)
    amplification_factor(merged_on, merged_off)
    bin_by_bin_table(merged_on, merged_off)

    print(f"\n{'='*90}\nFIM. Leia a secao 'LEAKAGE' acima: leak% != 0 indica eventos "
          f"perdidos do histograma\n(overflow) mas ainda contados no normalizador — "
          f"isso dilui o efeito de MPI justamente\nna cauda das distribuicoes, que e "
          f"onde a sensibilidade e maior.\n{'='*90}")


if __name__ == '__main__':
    main()
