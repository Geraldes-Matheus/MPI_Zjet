"""
ana_zjets_MPIobs_prd_merge_compare.py

Compara POWHEG+Pythia8 (NLO) vs Pythia8 alone (LO), cada um com MPI On/Off.
Pythia8 alone -> linha tracejada + marcadores abertos.
POWHEG+Pythia8 -> linha solida + marcadores cheios.
Cor: preto = MPI On, vermelho = MPI Off.

Usage:
  python3 ana_zjets_MPIobs_prd_merge_compare.py [POWHEG_DIR] [PY8_DIR] [OUT_DIR]
"""

import sys
import os
from pathlib import Path
_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.ticker import LogLocator, NullFormatter, AutoMinorLocator
import config.paths as cfg_paths

# =============================================================================
# ARGUMENTS  (defaults lidos de config/paths.py ou relativos ao repositorio)
# =============================================================================
_OUT_BASE = cfg_paths.get_path("OUTPUT_BASE") or os.path.join(_REPO_ROOT, "output")
NPZ_DIR_POWHEG = sys.argv[1] if len(sys.argv) > 1 else os.path.join(_OUT_BASE, "partial")
NPZ_DIR_PY8    = sys.argv[2] if len(sys.argv) > 2 else os.path.join(_OUT_BASE, "partial_PY8only_prd")
OUT_DIR        = sys.argv[3] if len(sys.argv) > 3 else os.path.join(_REPO_ROOT, "results", "figures", "common")

os.makedirs(OUT_DIR, exist_ok=True)

OBS_LIST      = ['multiplicity', 'delta_pt_rel', 'delta_s']
SCENARIO_LIST = ['inclusive', 'enhanced']

NPZ_KEYS_SUMW  = [f'{p}_{o}_sumw'
                  for p in ('inc', 'enh')
                  for o in ('mult', 'dpt', 'ds')]
NPZ_KEYS_SUMW2 = [k.replace('sumw', 'sumw2') for k in NPZ_KEYS_SUMW]
NPZ_KEYS_NORM  = [f'total_w_{p}_{o}'
                  for p in ('inc', 'enh')
                  for o in ('mult', 'dpt', 'ds')]

# =============================================================================
# COLLECT NPZ FILES  (os.scandir -> robusto p/ 10k+ arquivos)
# =============================================================================
def collect(mpi_label, npz_dir):
    if not os.path.isdir(npz_dir):
        raise NotADirectoryError(f"Nao e um diretorio: {npz_dir}")

    prefix = f"partial_prd_{mpi_label}_"
    files = []
    with os.scandir(npz_dir) as it:
        for entry in it:
            if not entry.is_file():
                continue
            name = entry.name
            if name.startswith(prefix) and name.endswith(".npz"):
                files.append(entry.path)

    files.sort()
    if not files:
        raise FileNotFoundError(
            f"Nenhum arquivo com prefixo '{prefix}*.npz' em {npz_dir}"
        )
    print(f"  [{mpi_label:>3s}] {npz_dir}: {len(files)} arquivo(s)")
    return files


print("Collecting files...")
files_pp_on  = collect("on",  NPZ_DIR_POWHEG)
files_pp_off = collect("off", NPZ_DIR_POWHEG)
files_p8_on  = collect("on",  NPZ_DIR_PY8)
files_p8_off = collect("off", NPZ_DIR_PY8)

total_pp = len(files_pp_on) + len(files_pp_off)
total_p8 = len(files_p8_on) + len(files_p8_off)
print(f"\n  POWHEG+Pythia8: {total_pp} arquivos "
      f"(on={len(files_pp_on)}, off={len(files_pp_off)})")
print(f"  Pythia8 alone : {total_p8} arquivos "
      f"(on={len(files_p8_on)}, off={len(files_p8_off)})")
print(f"  TOTAL         : {total_pp + total_p8} arquivos\n")

# =============================================================================
# MERGE: sum accumulators from all jobs
# =============================================================================
def merge_npz(file_list, label=""):
    merged = {k: None for k in NPZ_KEYS_SUMW + NPZ_KEYS_SUMW2}
    norms  = {k: 0.0  for k in NPZ_KEYS_NORM}
    bins   = None

    for i, fpath in enumerate(file_list):
        d = np.load(fpath)

        if bins is None:
            bins = {
                'multiplicity': d['bins_multiplicity'],
                'delta_pt_rel': d['bins_delta_pt_rel'],
                'delta_s':      d['bins_delta_s'],
            }

        for k in NPZ_KEYS_NORM:
            norms[k] += d[k][0]

        for k in NPZ_KEYS_SUMW + NPZ_KEYS_SUMW2:
            if merged[k] is None:
                merged[k] = d[k].copy()
            else:
                merged[k] += d[k]

        # progresso a cada 1000 arquivos (evita poluir log com 10k linhas)
        if (i + 1) % 1000 == 0:
            print(f"    [{label}] {i+1}/{len(file_list)} arquivos lidos")

    merged['bins']  = bins
    merged['norms'] = norms
    return merged


print("Merging POWHEG+Pythia8 MPI ON:")
m_pp_on  = merge_npz(files_pp_on,  "PP_on")
print("Merging POWHEG+Pythia8 MPI OFF:")
m_pp_off = merge_npz(files_pp_off, "PP_off")
print("Merging Pythia8 MPI ON:")
m_p8_on  = merge_npz(files_p8_on,  "P8_on")
print("Merging Pythia8 MPI OFF:")
m_p8_off = merge_npz(files_p8_off, "P8_off")

# =============================================================================
# GET_HIST — correct normalizer per observable
# =============================================================================
_NORM_KEY = {
    ('inclusive', 'multiplicity'): 'total_w_inc_mult',
    ('inclusive', 'delta_pt_rel'): 'total_w_inc_dpt',
    ('inclusive', 'delta_s'):      'total_w_inc_ds',
    ('enhanced',  'multiplicity'): 'total_w_enh_mult',
    ('enhanced',  'delta_pt_rel'): 'total_w_enh_dpt',
    ('enhanced',  'delta_s'):      'total_w_enh_ds',
}
_OBS_PREFIX = {
    'multiplicity': 'mult',
    'delta_pt_rel': 'dpt',
    'delta_s':      'ds',
}

def get_hist(merged, scenario, obs):
    prefix   = 'inc' if scenario == 'inclusive' else 'enh'
    obs_key  = _OBS_PREFIX[obs]
    sum_w    = merged[f'{prefix}_{obs_key}_sumw']
    sum_w2   = merged[f'{prefix}_{obs_key}_sumw2']
    norm_key = _NORM_KEY[(scenario, obs)]
    norm     = merged['norms'][norm_key]

    if norm == 0:
        return np.zeros_like(sum_w), np.zeros_like(sum_w)

    counts = sum_w  / norm
    errors = np.sqrt(sum_w2) / abs(norm)

    if obs in ['delta_pt_rel', 'delta_s']:
        bins = merged['bins'][obs]
        bin_widths = np.diff(bins)
        counts /= bin_widths
        errors /= bin_widths

    return counts, errors

# =============================================================================
# DATASETS & STYLES (4 curvas, mesmo estilo visual)
#   Preto  = MPI On  |  Vermelho = MPI Off
#   Solido = POWHEG+Pythia8 (marcadores cheios)
#   Tracejado = Pythia8 alone (marcadores abertos)
# =============================================================================
datasets = {
    "POWHEG+Pythia8, MPI On":  m_pp_on,
    "POWHEG+Pythia8, MPI Off": m_pp_off,
    "Pythia8 alone, MPI On":   m_p8_on,
    "Pythia8 alone, MPI Off":  m_p8_off,
}
styles = {
    "POWHEG+Pythia8, MPI On":  ('black', 'o', '-',  'black'),
    "POWHEG+Pythia8, MPI Off": ('#B22222',   '^', '-',  'red'),
    "Pythia8 alone, MPI On":   ('#888888', 'o', '--', 'white'),
    "Pythia8 alone, MPI Off":  ('#FF9999',   '^', '--', 'white'),
}

# =============================================================================
# DEVIATION PANEL CONFIG (mesmos limites/ticks do original)
# =============================================================================
plt.rcParams.update({'font.size': 9, 'font.family': 'serif'})

DEV_AXIS = {
    ('inclusive', 'multiplicity'): {
        'ylim': (-30, 10),
        'yticks': [-30, -20, -10, 0, 10],
    },
    ('enhanced', 'multiplicity'): {
        'ylim': (-100, 150),
        'yticks': [-100, -50, 0, 50, 100, 150],
    },
    ('inclusive', 'delta_pt_rel'): {
        'ylim': (-22, 22),
        'yticks': [-20, -10, 0, 10, 20],
    },
    ('enhanced', 'delta_pt_rel'): {
        'ylim': (-60, 60),
        'yticks': [-60, -40, -20, 0, 20, 40, 60],
    },
    ('inclusive', 'delta_s'): {
        'ylim': (-30, 20),
        'yticks': [-30, -20, -10, 0, 10, 20],
    },
    ('enhanced', 'delta_s'): {
        'ylim': (-40, 40),
        'yticks': [-40, -20, 0, 20, 40],
    },
}

MAIN_AXIS = {
    ('enhanced', 'delta_s'): {
        'ylim': (2e-2, 2),
    },
    ('enhanced', 'delta_pt_rel'): {
        'ylim': (1e-1, 5e0),
    },
    ('inclusive', 'delta_pt_rel'): {
        'ylim': (1e-1, 5e0),
    },
}

# =============================================================================
# FILL AXES
# =============================================================================
def fill_axes(
    ax_main,
    ax_ratio,
    scenario,
    key,
    bins,
    title_fontsize=8.4,
    label_fontsize=13,
    tick_fontsize=10,
    legend_fontsize=11,
    cuts_fontsize=9,
    dev_label_fontsize=9,
):
    h_counts = {}

    for label, merged in datasets.items():
        color, fmt, ls, mfc = styles[label]
        counts, errors = get_hist(merged, scenario, key)

        plot_bins = bins.copy()
        if key == 'multiplicity':
            counts = counts[:6]
            errors = errors[:6]
            plot_bins = plot_bins[:7]

        bin_centers = (plot_bins[:-1] + plot_bins[1:]) / 2

        ax_main.errorbar(bin_centers, counts, yerr=errors,
                         fmt=fmt, color=color,
                         mfc=mfc, mec=color,
                         ls='none',
                         label=label,
                         markersize=4, capsize=2)
        ax_main.step(plot_bins, np.append(counts, counts[-1]),
                     where='post', color=color, ls=ls, lw=2)
        ax_main.set_xlim(plot_bins[0], plot_bins[-1])
        h_counts[label] = {'values': counts, 'errors': errors}

    ax_main.set_yscale('log')
    ax_main.tick_params(axis='both', which='major',
                        labelsize=tick_fontsize, length=5, width=1.2)
    ax_ratio.tick_params(axis='both', which='major',
                         labelsize=tick_fontsize, length=5, width=1.2)

    cfg = MAIN_AXIS.get((scenario, key))
    if cfg is not None:
        ax_main.set_ylim(*cfg['ylim'])

    ax_main.set_ylabel("dN/N", fontsize=label_fontsize)

    ax_main.set_title(
        r" Work in Progress      pp $\rightarrow$ Z + jets      $\sqrt{s} = 13$ TeV",
        fontsize=title_fontsize, loc='left'
    )
    ax_main.legend(frameon=False, fontsize=legend_fontsize)
    ax_main.grid(True, which='both', axis='y', alpha=0.1)

    common_cuts = (
        r"$60 < M_{\mu\mu} < 120$ GeV" + "\n"
        r"$p_T^\mu > 20$ GeV, $|\eta^\mu| < 2.5$" + "\n"
        r"$p_T^{\rm jet} > 20$ GeV, $|\eta^{\rm jet}| < 2.0$"
    )
    text = common_cuts + ("\n" + r"$p_T^Z < 10$ GeV" if scenario == 'enhanced' else "")

    text_positions = {
        'inclusive': {
            'multiplicity': (0.05, 0.05),
            'delta_pt_rel': (0.52, 0.05),
            'delta_s':      (0.52, 0.05),
        },
        'enhanced': {
            'multiplicity': (0.05, 0.05),
            'delta_pt_rel': (0.05, 0.05),
            'delta_s':      (0.52, 0.05),
        },
    }
    x_t, y_t = text_positions[scenario][key]
    ax_main.text(x_t, y_t, text, transform=ax_main.transAxes,
                 fontsize=cuts_fontsize, verticalalignment='bottom')

    # -------------------------------------------------------------------------
    # Deviation panel: (no MPI - Default)/Default  ->  uma curva por gerador
    # -------------------------------------------------------------------------
    dev_pairs = [
        ("POWHEG+Pythia8, MPI On", "POWHEG+Pythia8, MPI Off", '-'),
        ("Pythia8 alone, MPI On",  "Pythia8 alone, MPI Off",  '--'),
    ]
    for on_key, off_key, ls in dev_pairs:
        if on_key not in h_counts or off_key not in h_counts:
            continue
        A, sA = h_counts[on_key]["values"],  h_counts[on_key]["errors"]
        B, sB = h_counts[off_key]["values"], h_counts[off_key]["errors"]

        with np.errstate(divide='ignore', invalid='ignore'):
            dev     = np.where(A > 0, (B - A) / A * 100, 0.0)
            dev_err = np.where(A > 0,
                100.0 * np.sqrt((sB / A)**2 + (B * sA / A**2)**2), 0.0)

        ratio_bins = bins.copy()
        if key == 'multiplicity':
            ratio_bins = bins[:7]
            dev        = dev[:6]
            dev_err    = dev_err[:6]

        ax_ratio.step(ratio_bins, np.append(dev, dev[-1]),
                      where='post', color='red', ls=ls, lw=1.2)
        ax_ratio.fill_between(
            ratio_bins,
            np.append(dev - dev_err, (dev - dev_err)[-1]),
            np.append(dev + dev_err, (dev + dev_err)[-1]),
            step='post', color='red', alpha=0.15
        )
        ax_ratio.set_xlim(ratio_bins[0], ratio_bins[-1])

    ax_ratio.axhline(0, color='black', linestyle='-.', lw=0.8)
    ax_ratio.set_ylabel("Dev. (%)", fontsize=dev_label_fontsize)

    cfg = DEV_AXIS[(scenario, key)]
    ax_ratio.set_ylim(*cfg['ylim'])
    ax_ratio.set_yticks(cfg['yticks'])

    ax_ratio.yaxis.set_minor_locator(AutoMinorLocator(5))
    ax_ratio.tick_params(axis='y', which='minor', length=3, width=0.8)
    ax_ratio.grid(True, alpha=0.3)

    if key == 'delta_pt_rel':
        ticks = np.arange(0, 1.01, 0.1)
        ax_ratio.set_xticks(ticks)
        ax_main.set_xticks(ticks)
        ax_ratio.set_xticklabels([f"{x:g}" for x in ticks])

# =============================================================================
# PLOTTING (PART 1) — Big combined figure (all 6 plots)
# =============================================================================
bins_cfg = [
    m_pp_on['bins']['multiplicity'],
    m_pp_on['bins']['delta_pt_rel'],
    m_pp_on['bins']['delta_s'],
]
obs_keys = ['multiplicity', 'delta_pt_rel', 'delta_s']
labels_x = [
    "Jet Multiplicity",
    r"$\Delta p_T^{\rm rel}(j1, j2)$",
    r"$\Delta S(Z,\,{\rm dijet})$ [rad]",
]

fig = plt.figure(figsize=(18, 15), constrained_layout=False)
gs_master = gridspec.GridSpec(2, 1, figure=fig, hspace=0.25)

for row_idx, scenario in enumerate(['inclusive', 'enhanced']):
    gs_sub = gridspec.GridSpecFromSubplotSpec(
        2, 3,
        subplot_spec=gs_master[row_idx],
        height_ratios=[3, 1],
        hspace=0.03,
        wspace=0.30,
    )

    for col_idx, key in enumerate(obs_keys):
        ax_main  = plt.subplot(gs_sub[0, col_idx])
        ax_ratio = plt.subplot(gs_sub[1, col_idx], sharex=ax_main)

        fill_axes(ax_main, ax_ratio, scenario, key, bins_cfg[col_idx])

        ax_ratio.set_xlabel(labels_x[col_idx], fontsize=11)
        plt.setp(ax_main.get_xticklabels(), visible=False)

OUTPUT = os.path.join(
    OUT_DIR,
    "ZJ_ZToMuMu_M60To120GeV_PowhegPythia8vsPY8_MPIObs_ONxOFF_PRD.png"
)
fig.savefig(OUTPUT, dpi=200, bbox_inches='tight')
plt.close(fig)
print(f"\nCombined plot saved: {OUTPUT}")

# =============================================================================
# PLOTTING (PART 2) — Save each histogram individually
# =============================================================================
IND_TITLE_FONTSIZE     = 15.5
IND_LABEL_FONTSIZE     = 18
IND_TICK_FONTSIZE      = 15
IND_LEGEND_FONTSIZE    = 15
IND_CUTS_FONTSIZE      = 13
IND_DEV_LABEL_FONTSIZE = 18

print("\nSaving individual plots...")
for scenario in SCENARIO_LIST:
    for key in obs_keys:
        fig_ind, (ax_main, ax_ratio) = plt.subplots(
            2, 1, figsize=(8, 8), sharex=True,
            gridspec_kw={'height_ratios': [2, 1]},
            constrained_layout=True
        )

        fill_axes(
            ax_main,
            ax_ratio,
            scenario,
            key,
            m_pp_on['bins'][key],
            title_fontsize=IND_TITLE_FONTSIZE,
            label_fontsize=IND_LABEL_FONTSIZE,
            tick_fontsize=IND_TICK_FONTSIZE,
            legend_fontsize=IND_LEGEND_FONTSIZE,
            cuts_fontsize=IND_CUTS_FONTSIZE,
            dev_label_fontsize=IND_DEV_LABEL_FONTSIZE,
        )

        ax_ratio.set_xlabel(labels_x[obs_keys.index(key)], fontsize=18)

        individual_name = os.path.join(
            OUT_DIR,
            f"ZJ_ZToMuMu_{scenario}_{key}_MPIObs_compare.png"
        )
        fig_ind.savefig(individual_name, dpi=200, bbox_inches='tight')
        plt.close(fig_ind)
        print(f"  Saved: {individual_name}")

# =============================================================================
# REPORT STATISTICS
# =============================================================================
print("\nTotal statistics:")
for label, m in datasets.items():
    print(f"{label}:")
    for k, v in m['norms'].items():
        print(f"  {k} = {v:.0f}")