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

# =============================================================================
# ARGUMENTS
# =============================================================================
NPZ_DIR = sys.argv[1] if len(sys.argv) > 1 else "."
 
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
            norms[k] += float(d[k])
 
        # sum histogram accumulators
        for k in NPZ_KEYS_SUMW + NPZ_KEYS_SUMW2:
            if merged[k] is None:
                merged[k] = d[k].copy()
            else:
                merged[k] += d[k]
 
        print(f"    {os.path.basename(fpath)}: "
              f"inc_mult={float(d['total_w_inc_mult']):.0f}  "
              f"inc_dpt={float(d['total_w_inc_dpt']):.0f}  "
              f"inc_ds={float(d['total_w_inc_ds']):.0f}")
 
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
 
    if norm <= 0:
        return np.zeros_like(sum_w), np.zeros_like(sum_w)
 
    counts = sum_w  / norm
    errors = np.sqrt(sum_w2) / norm
    return counts, errors
 
# Print statistics
print("\nTotal statistics:")
for label, m in [("MPI ON", m_on), ("MPI OFF", m_off)]:
    print(f"  {label}:")
    for k, v in m['norms'].items():
        print(f"    {k} = {v:.0f}")

# =============================================================================
# PLOTTING — reproduces Figs 1, 2, 3 of PRD 93, 054019
# =============================================================================
plt.rcParams.update({'font.size': 9, 'font.family': 'serif'})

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

common_cuts = (
    r"$60 < M_{\mu\mu} < 120$ GeV" + "\n"
    r"$p_T^\mu > 20$ GeV, $|\eta^\mu| < 2.5$" + "\n"
    r"$p_T^{\rm jet} > 20$ GeV, $|\eta^{\rm jet}| < 2.0$"
)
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

datasets = {
    "Default": m_on,
    "no MPI":  m_off,
}
styles = {
    "Default": ('black', 'o'),
    "no MPI":  ('red',   '^'),
}

fig = plt.figure(figsize=(18, 15))
gs_master = gridspec.GridSpec(2, 1, figure=fig, hspace=0.25)

for row_idx, scenario in enumerate(['inclusive', 'enhanced']):
    gs_sub = gridspec.GridSpecFromSubplotSpec(
        2, 3,
        subplot_spec=gs_master[row_idx],
        height_ratios=[3, 1],
        hspace=0.05,
        wspace=0.30,
    )

    for col_idx, key in enumerate(obs_keys):
        ax_main  = plt.subplot(gs_sub[0, col_idx])
        ax_ratio = plt.subplot(gs_sub[1, col_idx], sharex=ax_main)
        h_counts = {}
        bins     = bins_cfg[col_idx]

        for label, merged in datasets.items():
            color, fmt = styles[label]
            counts, errors = get_hist(merged, scenario, key)
            bin_centers    = (bins[:-1] + bins[1:]) / 2

            ax_main.errorbar(bin_centers, counts, yerr=errors,
                             fmt=fmt, color=color, label=label,
                             markersize=4, capsize=2)
            ax_main.step(bins, np.append(counts, counts[-1]),
                         where='post', color=color, lw=1)
            h_counts[label] = {'values': counts, 'errors': errors}

        ax_main.set_yscale('log')
        ax_main.set_ylabel("dN/N", fontsize=13)
        ax_main.set_title(
            r"PYTHIA8(LO)    pp $\rightarrow$ Z + jets    $\sqrt{s} = 13$ TeV",
            fontsize=9, loc='left'
        )
        ax_main.legend(frameon=False, fontsize=11)
        plt.setp(ax_main.get_xticklabels(), visible=False)
        ax_main.grid(True, which='both', axis='y', alpha=0.1)

        text = common_cuts + ("\n" + r"$p_T^Z < 10$ GeV" if scenario == 'enhanced' else "")
        x_t, y_t = text_positions[scenario][key]
        ax_main.text(x_t, y_t, text, transform=ax_main.transAxes,
                     fontsize=9, verticalalignment='bottom')

        # Deviation panel
        if "Default" in h_counts and "no MPI" in h_counts:
            A, sA = h_counts["Default"]["values"], h_counts["Default"]["errors"]
            B, sB = h_counts["no MPI"]["values"],  h_counts["no MPI"]["errors"]
            with np.errstate(divide='ignore', invalid='ignore'):
                dev     = np.where(A > 0, (B - A) / A * 100, 0.0)
                dev_err = np.where(A > 0,
                    100.0 * np.sqrt((sB/A)**2 + (B*sA/A**2)**2), 0.0)

            ax_ratio.step(bins, np.append(dev, dev[-1]),
                          where='post', color='red', lw=1.2)
            ax_ratio.fill_between(
                bins,
                np.append(dev - dev_err, (dev - dev_err)[-1]),
                np.append(dev + dev_err, (dev + dev_err)[-1]),
                step='post', color='red', alpha=0.15
            )

        ax_ratio.axhline(0, color='black', linestyle='-.', lw=0.8)
        ax_ratio.set_ylabel("Dev. (%)", fontsize=9)
        ax_ratio.set_xlabel(labels_x[col_idx], fontsize=11)
        ax_ratio.set_ylim(-60, 60)
        ax_ratio.grid(True, alpha=0.3)

OUTPUT = "PHxPY8_paralell_Zjets_MPIobs_ONxOFF_PRD.png"
plt.tight_layout()
plt.savefig(OUTPUT, dpi=200, bbox_inches='tight')
print(f"\nPlot saved: {OUTPUT}")

# Report total statistics
for label, m in datasets.items():
    print(f"{label}:")
    for k, v in m['norms'].items():
        print(f"  {k} = {v:.0f}")