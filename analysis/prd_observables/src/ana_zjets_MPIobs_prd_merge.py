"""
ana_zjets_MPIobs_prd_merge.py
Collects all partial_prd_mpi{on,off}_*.npz files, sums the accumulators
and produces the final plot Zjets_MPIobs_ONxOFF_PRD.png

Usage:
  python3 ana_zjets_MPIobs_prd_merge.py <folder_with_npz>

  <folder_with_npz> : directory containing the partial_*.npz files
                      (default: current directory)
"""

import sys
import os
import glob
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.ticker import LogLocator, NullFormatter, AutoMinorLocator

# =============================================================================
# ARGUMENTS
# =============================================================================
NPZ_DIR = sys.argv[1] if len(sys.argv) > 1 else "."
OUT_DIR = sys.argv[2] if len(sys.argv) > 2 else "."
os.makedirs(OUT_DIR, exist_ok=True)
 
OBS_LIST      = ['multiplicity', 'delta_pt_rel', 'delta_s']
SCENARIO_LIST = ['inclusive', 'enhanced']
 
# keys that exist in the .npz file
NPZ_KEYS_SUMW  = [f'{p}_{o}_sumw'
                  for p in ('inc', 'enh')
                  for o in ('mult', 'dpt', 'ds')]
NPZ_KEYS_SUMW2 = [k.replace('sumw', 'sumw2') for k in NPZ_KEYS_SUMW]
NPZ_KEYS_NORM  = [f'total_w_{p}_{o}'
                  for p in ('inc', 'enh')
                  for o in ('mult', 'dpt', 'ds')]

# =============================================================================
# COLLECT NPZ FILES
# =============================================================================
def collect(mpi_label, npz_dir):
    pattern = os.path.join(npz_dir, f"partial_prd_{mpi_label}_*.npz")
    files   = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No files: {pattern}")
    print(f"  MPI {mpi_label}: {len(files)} file(s)")
    return files
 
print("Collecting files...")
files_on  = collect("on",  NPZ_DIR)
files_off = collect("off", NPZ_DIR)

# =============================================================================
# MERGE: sum accumulators from all jobs
# =============================================================================
def merge_npz(file_list):
    merged = {k: None for k in NPZ_KEYS_SUMW + NPZ_KEYS_SUMW2}
    norms  = {k: 0.0  for k in NPZ_KEYS_NORM}
    bins   = None
 
    for fpath in file_list:
        d = np.load(fpath)
 
        # bins (check on first iteration)
        if bins is None:
            bins = {
                'multiplicity': d['bins_multiplicity'],
                'delta_pt_rel': d['bins_delta_pt_rel'],
                'delta_s':      d['bins_delta_s'],
            }
 
        # accumulate normalizers
        for k in NPZ_KEYS_NORM:
            norms[k] += d[k][0]
 
        # sum histogram accumulators
        for k in NPZ_KEYS_SUMW + NPZ_KEYS_SUMW2:
            if merged[k] is None:
                merged[k] = d[k].copy()
            else:
                merged[k] += d[k]
 
        print(f"    {os.path.basename(fpath)}: "
              f"inc_mult={d['total_w_inc_mult'].item():.0f}  "
              f"inc_dpt={d['total_w_inc_dpt'].item():.0f}  "
              f"inc_ds={d['total_w_inc_ds'].item():.0f}")
 
    merged['bins']  = bins
    merged['norms'] = norms
    return merged
 
print("\nMerging MPI ON:")
m_on  = merge_npz(files_on)
print("\nMerging MPI OFF:")
m_off = merge_npz(files_off)

# =============================================================================
# GET_HIST — correct normalizer per observable
# =============================================================================
# Mapping: (scenario, obs) -> normalizer key in npz
_NORM_KEY = {
    ('inclusive', 'multiplicity'): 'total_w_inc_mult',
    ('inclusive', 'delta_pt_rel'): 'total_w_inc_dpt',
    ('inclusive', 'delta_s'):      'total_w_inc_ds',
    ('enhanced',  'multiplicity'): 'total_w_enh_mult',
    ('enhanced',  'delta_pt_rel'): 'total_w_enh_dpt',
    ('enhanced',  'delta_s'):      'total_w_enh_ds',
}
# Mapping: obs -> prefix in npz
_OBS_PREFIX = {
    'multiplicity': 'mult',
    'delta_pt_rel': 'dpt',
    'delta_s':      'ds',
}
 
def get_hist(merged, scenario, obs):
    """
    Returns (norm_counts, norm_errors) with the correct normalizer
    for each observable:
      multiplicity : all events with selected Z
      delta_pt_rel : events with >= 2 jets
      delta_s      : events with >= 2 jets AND mag > 1 GeV
    """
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
# HELPER FUNCTION: FILLS ONE SINGLE PLOT (MAIN + RATIO)
# =============================================================================
plt.rcParams.update({'font.size': 9, 'font.family': 'serif'})

datasets = {
    "Default": m_on,
    "no MPI":  m_off,
}
styles = {
    "Default": ('black', 'o'),
    "no MPI":  ('red',   '^'),
}

# Configuração do painel de deviation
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
        'ylim': (2e-1, 5e0),
    },
}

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
        color, fmt = styles[label]
        counts, errors = get_hist(merged, scenario, key)

        plot_bins = bins.copy()
        if key == 'multiplicity':
            counts = counts[:6]
            errors = errors[:6]
            plot_bins = plot_bins[:7]

        bin_centers    = (plot_bins[:-1] + plot_bins[1:]) / 2

        ax_main.errorbar(bin_centers, counts, yerr=errors,
                         fmt=fmt, color=color, label=label,
                         markersize=4, capsize=2)
        ax_main.step(plot_bins, np.append(counts, counts[-1]),
                     where='post', color=color, lw=2)
        ax_main.set_xlim(plot_bins[0], plot_bins[-1])
        h_counts[label] = {'values': counts, 'errors': errors}

    ax_main.set_yscale('log')
    ax_main.tick_params(
        axis='both',
        which='major',
        labelsize=tick_fontsize,
        length=5,
        width=1.2
    )

    ax_ratio.tick_params(
        axis='both',
        which='major',
        labelsize=tick_fontsize,
        length=5,
        width=1.2
    )

    # Configuração específica do eixo y
    cfg = MAIN_AXIS.get((scenario, key))

    if cfg is not None:
        ax_main.set_ylim(*cfg['ylim'])

        # # estilo log tipo ROOT
        # ax_main.yaxis.set_major_locator(
        #     LogLocator(base=10.0)
        # )

        # ax_main.yaxis.set_minor_locator(
        #     LogLocator(base=10.0, subs=[2, 10])
        # )

        # ax_main.yaxis.set_minor_formatter(
        #     NullFormatter()
        # )

    ax_main.set_ylabel("dN/N", fontsize=label_fontsize)

    ax_main.set_title(
        r"POWHEG+Pythia8 (MiNNLO)   pp $\rightarrow$ Z + jets   $\sqrt{s} = 13$ TeV",
        fontsize=title_fontsize, loc='left'
    )
    ax_main.legend(frameon=False, fontsize=legend_fontsize)
    ax_main.grid(True, which='both', axis='y', alpha=0.1)

    common_cuts = (
        "Tune CMS CP5\n"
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
            'multiplicity': (0.52, 0.60),
            'delta_pt_rel': (0.05, 0.05),
            'delta_s':      (0.52, 0.05),
        },
    }
    x_t, y_t = text_positions[scenario][key]
    ax_main.text(x_t, y_t, text, transform=ax_main.transAxes,
                 fontsize=cuts_fontsize, verticalalignment='bottom')

    # Deviation panel
    if "Default" in h_counts and "no MPI" in h_counts:
        A, sA = h_counts["Default"]["values"], h_counts["Default"]["errors"]
        B, sB = h_counts["no MPI"]["values"],  h_counts["no MPI"]["errors"]
        with np.errstate(divide='ignore', invalid='ignore'):
            dev     = np.where(A > 0, (B - A) / A * 100, 0.0)
            dev_err = np.where(A > 0,
                100.0 * np.sqrt((sB/A)**2 + (B*sA/A**2)**2), 0.0)

        ratio_bins = bins.copy()
        if key == 'multiplicity':
            ratio_bins = bins[:7]
            dev = dev[:6]
            dev_err = dev_err[:6]

        ax_ratio.step(ratio_bins, np.append(dev, dev[-1]),
                      where='post', color='red', lw=1.2)
        ax_ratio.set_xlim(ratio_bins[0], ratio_bins[-1])
        ax_ratio.fill_between(
            ratio_bins,
            np.append(dev - dev_err, (dev - dev_err)[-1]),
            np.append(dev + dev_err, (dev + dev_err)[-1]),
            step='post', color='red', alpha=0.15
        )

    ax_ratio.axhline(0, color='black', linestyle='-.', lw=0.8)
    ax_ratio.set_ylabel("Dev. (%)", fontsize=dev_label_fontsize)

    cfg = DEV_AXIS[(scenario, key)]
    ax_ratio.set_ylim(*cfg['ylim'])
    ax_ratio.set_yticks(cfg['yticks'])

    # Subdivisões somente no eixo Y do deviation
    ax_ratio.yaxis.set_minor_locator(AutoMinorLocator(5))
    ax_ratio.tick_params(
        axis='y',
        which='minor',
        length=3,
        width=0.8
    )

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
    m_on['bins']['multiplicity'],
    m_on['bins']['delta_pt_rel'],
    m_on['bins']['delta_s'],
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
        
        # Preenche usando a função auxiliar
        fill_axes(ax_main, ax_ratio, scenario, key, bins_cfg[col_idx])
        
        # Adiciona o label do eixo X apenas no painel de baixo
        ax_ratio.set_xlabel(labels_x[col_idx], fontsize=11)
        plt.setp(ax_main.get_xticklabels(), visible=False)

OUTPUT = os.path.join(OUT_DIR, "ZJ_ZToMuMu_M60To120GeV_PowhegPythia8_MPIObs_ONxOFF_PRD.png")
#fig.tight_layout()
fig.savefig(OUTPUT, dpi=200, bbox_inches='tight')
plt.close(fig)
print(f"\nCombined plot saved: {OUTPUT}")

# =============================================================================
# PLOTTING (PART 2) — Save each histogram individually
# =============================================================================

# -------------------- Font sizes for individual plots --------------------
IND_TITLE_FONTSIZE = 15.5
IND_LABEL_FONTSIZE = 18       # eixo Y e eixo X
IND_TICK_FONTSIZE  = 15       # números dos eixos
IND_LEGEND_FONTSIZE = 15
IND_CUTS_FONTSIZE = 13
IND_DEV_LABEL_FONTSIZE = 18    # "Dev. (%)"

print("\nSaving individual plots...")
for scenario in SCENARIO_LIST:
    for key in obs_keys:
        # Cria uma nova figura individual com um painel principal e um de razão
        fig_ind, (ax_main, ax_ratio) = plt.subplots(
            2, 1, figsize=(8, 8), sharex=True,
            gridspec_kw={'height_ratios': [2, 1]},
            constrained_layout=True
        )
        
        # Preenche com os dados
        fill_axes(
            ax_main,
            ax_ratio,
            scenario,
            key,
            m_on['bins'][key],
            title_fontsize=IND_TITLE_FONTSIZE,
            label_fontsize=IND_LABEL_FONTSIZE,
            tick_fontsize=IND_TICK_FONTSIZE,
            legend_fontsize=IND_LEGEND_FONTSIZE,
            cuts_fontsize=IND_CUTS_FONTSIZE,
            dev_label_fontsize=IND_DEV_LABEL_FONTSIZE,
        )
        
        # Adiciona o label do eixo X
        ax_ratio.set_xlabel(labels_x[obs_keys.index(key)], fontsize=18)
        
        # Salva o arquivo individual
        individual_name = os.path.join(OUT_DIR, f"ZJ_ZToMuMu_{scenario}_{key}_MPIObs.png")
        #fig_ind.tight_layout()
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