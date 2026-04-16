#!/usr/bin/env python3
"""
ctrl_plots_merge.py
Collects all ctrl_<sample>_*.npz files, sums histograms, normalises,
and produces control plots.

Usage:
  python3 ctrl_plots_merge.py <folder_with_npz> [output_prefix]

  folder_with_npz : directory containing the ctrl_*.npz files
  output_prefix   : optional prefix for output PNG (default: "control_plots")
"""

import sys
import os
import glob
import numpy as np
import matplotlib.pyplot as plt

# =============================================================================
# ARGUMENTS
# =============================================================================
NPZ_DIR = sys.argv[1] if len(sys.argv) > 1 else "."
OUT_PREFIX = sys.argv[2] if len(sys.argv) > 2 else "control_plots"

# List of observables (must match worker)
OBS_LIST = [
    'z_mass', 'z_pt', 'z_y',
    'mu_pt', 'mu_eta',
    'jet_pt', 'jet_eta', 'lead_jet_pt', 'subjet_pt', 'n_jets'
]

# Define which observables are continuous (need division by bin width)
# For discrete ones like n_jets, we do NOT divide by bin width.
CONTINUOUS_OBS = [
    'z_mass', 'z_pt', 'z_y',
    'mu_pt', 'mu_eta',
    'jet_pt', 'jet_eta', 'lead_jet_pt', 'subjet_pt'
]

# Plot styling
LABELS = {
    'z_mass'      : r'$M_{\mu\mu}$ [GeV]',
    'z_pt'        : r'$p_T(Z)$ [GeV]',
    'z_y'         : r'$y(Z)$',
    'mu_pt'       : r'$p_T(\mu)$ [GeV]',
    'mu_eta'      : r'$\eta(\mu)$',
    'jet_pt'      : r'$p_T(\text{jet})$ [GeV]',
    'jet_eta'     : r'$\eta(\text{jet})$',
    'lead_jet_pt' : r'$p_T(\text{leading jet})$ [GeV]',
    'subjet_pt'   : r'$p_T(\text{subleading jet})$ [GeV]',
    'n_jets'      : r'Jet multiplicity',
}

TITLES = {
    'z_mass'      : 'Z boson mass',
    'z_pt'        : 'Z boson $p_T$',
    'z_y'         : 'Z boson rapidity',
    'mu_pt'       : 'Muon $p_T$',
    'mu_eta'      : 'Muon $\eta$',
    'jet_pt'      : 'Jet $p_T$ (all jets)',
    'jet_eta'     : 'Jet $\eta$ (all jets)',
    'lead_jet_pt' : 'Leading jet $p_T$',
    'subjet_pt'   : 'Subleading jet $p_T$',
    'n_jets'      : 'Jet multiplicity',
}

# Common cuts used in the analysis (to display on plots)
CUTS_TEXT = ( 
    r"$p_T(\mu) > 20$ GeV, $|\eta(\mu)| < 2.5$" + "\n" 
    r"$60 < M_{\mu\mu} < 120$ GeV" + "\n" 
    r"$p_T(\text{jet}) > 20$ GeV, $|\eta(\text{jet})| < 2.0$" + "\n" 
    r"Anti-$k_T$, $R=0.5$, charged particles only" 
    )

# =============================================================================
# COLLECT NPZ FILES
# =============================================================================
def collect_files(npz_dir, sample):
    pattern = os.path.join(npz_dir, f"ctrl_{sample}_*.npz")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No files found for sample '{sample}': {pattern}")
    print(f"Sample '{sample}': {len(files)} files")
    return files

# We assume there are two samples: mpi_on and mpi_off (or you can modify)
try:
    files_on  = collect_files(NPZ_DIR, "mpi_on")
    files_off = collect_files(NPZ_DIR, "mpi_off")
except FileNotFoundError as e:
    print(e)
    print("Will only process available samples (maybe just one).")
    files_on = files_off = []
    # Try to get any sample
    all_files = glob.glob(os.path.join(NPZ_DIR, "ctrl_*.npz"))
    if all_files:
        # extract unique sample names
        samples = set()
        for f in all_files:
            base = os.path.basename(f)
            parts = base.split('_')
            if len(parts) >= 2:
                samples.add(parts[1])
        for s in samples:
            if "on" in s:
                files_on = collect_files(NPZ_DIR, s)
            elif "off" in s:
                files_off = collect_files(NPZ_DIR, s)

# =============================================================================
# MERGE FUNCTION
# =============================================================================
def merge_control_files(file_list):
    merged = {obs: {'sumw': None, 'sumw2': None, 'bins': None}
              for obs in OBS_LIST}
    total_weight = 0.0

    for fpath in file_list:
        d = np.load(fpath)

        # First file: store bin edges
        for obs in OBS_LIST:
            if merged[obs]['bins'] is None:
                merged[obs]['bins'] = d[f'{obs}_bins']

        # Sum total weight
        total_weight += float(d['total_weight'])

        # Sum histograms
        for obs in OBS_LIST:
            sumw = d[f'{obs}_sumw']
            sumw2 = d[f'{obs}_sumw2']
            if merged[obs]['sumw'] is None:
                merged[obs]['sumw'] = sumw.copy()
                merged[obs]['sumw2'] = sumw2.copy()
            else:
                merged[obs]['sumw'] += sumw
                merged[obs]['sumw2'] += sumw2

        print(f"  {os.path.basename(fpath)}: weight={float(d['total_weight']):.0f}")

    return merged, total_weight

# =============================================================================
# NORMALISE HISTOGRAM
# -----------------------------------------------------------------------------
# For continuous variables: returns (1/N) * dN/dx  (area = 1)
# For discrete variables (n_jets): returns (1/N) * dN  (sum = 1)
# =============================================================================
def normalise_hist(merged, obs, total_weight):
    sumw = merged[obs]['sumw']
    sumw2 = merged[obs]['sumw2']
    bins = merged[obs]['bins']
    
    if total_weight <= 0:
        return sumw, sumw2
    
    if obs in CONTINUOUS_OBS:
        # Bin widths
        bin_widths = np.diff(bins)
        norm = sumw / (total_weight * bin_widths)
        err  = np.sqrt(sumw2) / (total_weight * bin_widths)
    else:
        # Discrete: n_jets (bin width = 1 implicitly, but we don't divide)
        norm = sumw / total_weight
        err  = np.sqrt(sumw2) / total_weight
    
    return norm, err

# =============================================================================
# PLOTTING
# =============================================================================
def make_control_plot(obs, bins, hist_on, hist_off, err_on, err_off,
                      total_weight_on, total_weight_off, out_prefix):
    """Plot a single control observable, optionally comparing two samples."""
    bin_centers = (bins[:-1] + bins[1:]) / 2

    plt.figure(figsize=(6,5))

    # If both samples exist, plot both
    if hist_on is not None and hist_off is not None:
        plt.errorbar(bin_centers, hist_on, yerr=err_on,
                     fmt='o', color='black', label='MPI ON', markersize=3, capsize=2)
        plt.errorbar(bin_centers, hist_off, yerr=err_off,
                     fmt='^', color='red', label='MPI OFF', markersize=3, capsize=2)
        plt.legend()
    elif hist_on is not None:
        plt.errorbar(bin_centers, hist_on, yerr=err_on,
                     fmt='o', color='black', label='MPI ON', markersize=3, capsize=2)
    elif hist_off is not None:
        plt.errorbar(bin_centers, hist_off, yerr=err_off,
                     fmt='^', color='red', label='MPI OFF', markersize=3, capsize=2)

    plt.xlabel(LABELS.get(obs, obs), fontsize=12)
    
    # Y-axis label depends on normalisation
    if obs in CONTINUOUS_OBS:
        plt.ylabel(r'$(1/N) \, dN/dx$', fontsize=12)
    else:
        plt.ylabel(r'$(1/N) \, dN$', fontsize=12)
    
    plt.title(TITLES.get(obs, obs), fontsize=10)
    plt.grid(True, alpha=0.3)

    # Add cuts text box
    props = dict(boxstyle='round', facecolor='white', alpha=0.7)
    plt.text(0.05, 0.95, CUTS_TEXT, transform=plt.gca().transAxes,
             fontsize=8, verticalalignment='top', bbox=props)

    # For multiplicity, use log scale if needed
    if obs == 'n_jets':
        plt.yscale('log')
        # ensure y limits reasonable
        ymin = min([min(h[ h>0 ]) for h in [hist_on, hist_off] if h is not None], default=1e-4)
        plt.ylim(ymin*0.8, 1.0)

    outfile = f"{out_prefix}_{obs}.png"
    plt.savefig(outfile, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  -> Saved {outfile}")

# =============================================================================
# MAIN
# =============================================================================
print("\nMerging MPI ON...")
merged_on, w_on = merge_control_files(files_on) if files_on else (None, 0)
print("\nMerging MPI OFF...")
merged_off, w_off = merge_control_files(files_off) if files_off else (None, 0)

print(f"\nTotal weights: MPI ON = {w_on:.1f}, MPI OFF = {w_off:.1f}")

for obs in OBS_LIST:
    bins = None
    hist_on = err_on = None
    hist_off = err_off = None

    if merged_on is not None and obs in merged_on:
        bins = merged_on[obs]['bins']
        hist_on, err_on = normalise_hist(merged_on, obs, w_on)
    if merged_off is not None and obs in merged_off:
        bins = merged_off[obs]['bins']  # use bins from either (should be identical)
        hist_off, err_off = normalise_hist(merged_off, obs, w_off)

    if bins is None:
        print(f"Warning: no data for {obs}, skipping")
        continue

    make_control_plot(obs, bins, hist_on, hist_off, err_on, err_off,
                      w_on, w_off, OUT_PREFIX)

print("\nAll control plots generated.")