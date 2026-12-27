#!/usr/bin/env python3
"""
ctrl_plots_merge.py

Collects all ctrl_<sample>_*.npz files, sums histograms and
produces control plots.

The plots show:
  - Weighted number of events on the Y axis
  - Logarithmic Y scale
  - MPI ON  : black
  - MPI OFF : red
  - Step-style histograms
  - Statistical uncertainties as transparent bands

Usage:
  python3 ctrl_plots_merge.py <folder_with_npz> [output_prefix]

Example:
  python3 ctrl_plots_merge.py ./npz control_plots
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


# =============================================================================
# OBSERVABLES
# =============================================================================

OBS_LIST = [
    'z_mass',
    'z_pt',
    'z_y',

    'lead_mu_pt',
    'sublead_mu_pt',
    'lead_mu_eta',
    'sublead_mu_eta',

    'jet_pt',
    'jet_eta',
    'lead_jet_pt',
    'subjet_pt',
    'n_jets'
]


# =============================================================================
# PLOT LABELS
# =============================================================================

LABELS = {
    'z_mass'        : r'$M_{\mu\mu}$ [GeV]',
    'z_pt'          : r'$p_T(Z)$ [GeV]',
    'z_y'           : r'$y(Z)$',

    'lead_mu_pt'   : r'$p_T(\mathrm{leading\ }\mu)$ [GeV]',
    'sublead_mu_pt': r'$p_T(\mathrm{subleading\ }\mu)$ [GeV]',
    'lead_mu_eta'  : r'$\eta(\mathrm{leading\ }\mu)$',
    'sublead_mu_eta': r'$\eta(\mathrm{subleading\ }\mu)$',

    'jet_pt'        : r'$p_T(\mathrm{jet})$ [GeV]',
    'jet_eta'       : r'$\eta(\mathrm{jet})$',
    'lead_jet_pt'   : r'$p_T(\mathrm{leading\ jet})$ [GeV]',
    'subjet_pt'     : r'$p_T(\mathrm{subleading\ jet})$ [GeV]',
    'n_jets'        : r'Jet multiplicity',
}


TITLES = {
    'z_mass'        : r'$Z$ boson mass ($\sqrt{s}=13$ TeV)',
    'z_pt'          : r'$Z$ boson $p_T$ ($\sqrt{s}=13$ TeV)',
    'z_y'           : r'$Z$ boson rapidity ($\sqrt{s}=13$ TeV)',

    'lead_mu_pt'    : r'Leading muon $p_T$ ($\sqrt{s}=13$ TeV)',
    'sublead_mu_pt' : r'Subleading muon $p_T$ ($\sqrt{s}=13$ TeV)',
    'lead_mu_eta'   : r'Leading muon $\eta$ ($\sqrt{s}=13$ TeV)',
    'sublead_mu_eta': r'Subleading muon $\eta$ ($\sqrt{s}=13$ TeV)',

    'jet_pt'        : r'Jet $p_T$ (all jets, $\sqrt{s}=13$ TeV)',
    'jet_eta'       : r'Jet $\eta$ (all jets, $\sqrt{s}=13$ TeV)',
    'lead_jet_pt'   : r'Leading jet $p_T$ ($\sqrt{s}=13$ TeV)',
    'subjet_pt'     : r'Subleading jet $p_T$ ($\sqrt{s}=13$ TeV)',
    'n_jets'        : r'Jet multiplicity ($\sqrt{s}=13$ TeV)',
}


# =============================================================================
# ANALYSIS INFORMATION
# =============================================================================

CUTS_TEXT = (
    r"$p_T(\mu) > 20$ GeV, $|\eta(\mu)| < 2.5$" + "\n"
    r"$60 < M_{\mu\mu} < 120$ GeV" + "\n"
    r"$p_T(\mathrm{jet}) > 20$ GeV, $|\eta(\mathrm{jet})| < 2.0$" + "\n"
    r"Anti-$k_T$, $R=0.5$, charged particles only"
)


# =============================================================================
# COLORS
# =============================================================================

# Keep the requested colors:
# MPI ON  = black
# MPI OFF = red

COLOR_ON = 'black'
COLOR_OFF = 'red'


# =============================================================================
# MATPLOTLIB STYLE
# =============================================================================

plt.rcParams.update({
    'font.size': 12,
    'axes.labelsize': 13,
    'axes.titlesize': 13,
    'legend.fontsize': 11,

    'xtick.labelsize': 11,
    'ytick.labelsize': 11,

    'axes.linewidth': 1.2,

    # Ticks inside the plot, common in HEP figures
    'xtick.direction': 'in',
    'ytick.direction': 'in',

    # Ticks also on top/right
    'xtick.top': True,
    'ytick.right': True,

    # White background
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
})


# =============================================================================
# COLLECT NPZ FILES
# =============================================================================

def collect_files(npz_dir, sample):
    """
    Find all ctrl_<sample>_*.npz files.
    """

    pattern = os.path.join(
        npz_dir,
        f"ctrl_{sample}_*.npz"
    )

    files = sorted(glob.glob(pattern))

    if not files:
        raise FileNotFoundError(
            f"No files found for sample '{sample}': {pattern}"
        )

    print(
        f"Sample '{sample}': {len(files)} files"
    )

    return files


# =============================================================================
# MERGE FUNCTION
# =============================================================================

def merge_control_files(file_list):
    """
    Merge all NPZ files belonging to one sample.

    For every histogram:
        sumw  = sum of event weights
        sumw2 = sum of squared event weights

    No normalization is performed here.
    """

    merged = {
        obs: {
            'sumw': None,
            'sumw2': None,
            'bins': None
        }
        for obs in OBS_LIST
    }

    total_weight = 0.0

    for fpath in file_list:

        d = np.load(fpath)

        # -------------------------------------------------------------
        # Store binning
        # -------------------------------------------------------------

        for obs in OBS_LIST:

            if merged[obs]['bins'] is None:
                merged[obs]['bins'] = d[f'{obs}_bins'].copy()

        # -------------------------------------------------------------
        # Total event weight
        # -------------------------------------------------------------

        file_weight = d['total_weight'].item()

        total_weight += file_weight

        # -------------------------------------------------------------
        # Merge histograms
        # -------------------------------------------------------------

        for obs in OBS_LIST:

            sumw = d[f'{obs}_sumw']
            sumw2 = d[f'{obs}_sumw2']

            if merged[obs]['sumw'] is None:

                merged[obs]['sumw'] = sumw.copy()
                merged[obs]['sumw2'] = sumw2.copy()

            else:

                merged[obs]['sumw'] += sumw
                merged[obs]['sumw2'] += sumw2

        print(
            f"  {os.path.basename(fpath)}: "
            f"weight = {file_weight:.0f}"
        )

    return merged, total_weight


# =============================================================================
# GET HISTOGRAM
# =============================================================================

def get_hist(merged, obs):
    """
    Return the weighted number of events and statistical uncertainty.

    No normalization is applied.

    hist = sum of event weights
    err  = sqrt(sum of event weights squared)
    """

    sumw = merged[obs]['sumw']
    sumw2 = merged[obs]['sumw2']

    err = np.sqrt(sumw2)

    return sumw, err


# =============================================================================
# STEP-HISTOGRAM HELPER
# =============================================================================

def make_step_values(hist):
    """
    Convert N-bin histogram values into N+1 values suitable
    for plt.step(..., where='post').

    Example:

        bins = [0, 1, 2]
        hist = [10, 20]

    returns:

        [10, 20, 20]
    """

    return np.r_[hist, hist[-1]]


# =============================================================================
# PLOT FUNCTION
# =============================================================================

def make_control_plot(
    obs,
    bins,
    hist_on,
    hist_off,
    err_on,
    err_off,
    out_prefix
):
    """
    Produce one control plot.

    Y axis:
        Weighted number of events

    Scale:
        Logarithmic

    MPI ON:
        Black

    MPI OFF:
        Red
    """

    fig, ax = plt.subplots(
        figsize=(7, 5)
    )

    # -----------------------------------------------------------------
    # MPI ON
    # -----------------------------------------------------------------

    if hist_on is not None:

        y_on = make_step_values(hist_on)

        # Step line
        ax.step(
            bins,
            y_on,
            where='post',
            color=COLOR_ON,
            linewidth=1.8,
            label='MPI ON',
            zorder=3
        )

        # Very light fill
        ax.fill_between(
            bins,
            y_on,
            step='post',
            color=COLOR_ON,
            alpha=0.08,
            zorder=1
        )

        # Statistical uncertainty band
        if err_on is not None:

            upper_on = make_step_values(
                hist_on + err_on
            )

            lower_on = make_step_values(
                np.maximum(hist_on - err_on, 0)
            )

            ax.fill_between(
                bins,
                lower_on,
                upper_on,
                step='post',
                color=COLOR_ON,
                alpha=0.12,
                linewidth=0
            )


    # -----------------------------------------------------------------
    # MPI OFF
    # -----------------------------------------------------------------

    if hist_off is not None:

        y_off = make_step_values(hist_off)

        # Step line
        ax.step(
            bins,
            y_off,
            where='post',
            color=COLOR_OFF,
            linewidth=1.8,
            label='MPI OFF',
            zorder=4
        )

        # Very light fill
        ax.fill_between(
            bins,
            y_off,
            step='post',
            color=COLOR_OFF,
            alpha=0.08,
            zorder=1
        )

        # Statistical uncertainty band
        if err_off is not None:

            upper_off = make_step_values(
                hist_off + err_off
            )

            lower_off = make_step_values(
                np.maximum(hist_off - err_off, 0)
            )

            ax.fill_between(
                bins,
                lower_off,
                upper_off,
                step='post',
                color=COLOR_OFF,
                alpha=0.12,
                linewidth=0
            )


    # -----------------------------------------------------------------
    # Axis labels
    # -----------------------------------------------------------------

    ax.set_xlabel(
        LABELS.get(obs, obs)
    )

    # The Y axis is now the number of events
    ax.set_ylabel(
        'Number of events'
    )


    # -----------------------------------------------------------------
    # Logarithmic Y axis
    # -----------------------------------------------------------------

    ax.set_yscale('log')


    # -----------------------------------------------------------------
    # Determine sensible Y limits
    # -----------------------------------------------------------------

    positive_values = []

    if hist_on is not None:

        positive_on = hist_on[
            hist_on > 0
        ]

        if len(positive_on) > 0:
            positive_values.extend(
                positive_on
            )


    if hist_off is not None:

        positive_off = hist_off[
            hist_off > 0
        ]

        if len(positive_off) > 0:
            positive_values.extend(
                positive_off
            )


    if positive_values:

        ymin = min(positive_values)
        ymax = max(positive_values)

        # Give some space above and below
        ax.set_ylim(
            ymin * 0.5,
            ymax * 5.0
        )


    # -----------------------------------------------------------------
    # X limits
    # -----------------------------------------------------------------

    ax.set_xlim(
        bins[0],
        bins[-1]
    )


    # -----------------------------------------------------------------
    # Legend
    # -----------------------------------------------------------------

    ax.legend(
        loc='upper left',
        bbox_to_anchor=(0.75, 0.8),
        frameon=False,
        handlelength=2.5
    )


    # -----------------------------------------------------------------
    # Analysis cuts
    # -----------------------------------------------------------------

    ax.text(
        0.97,
        0.97,
        CUTS_TEXT,
        transform=ax.transAxes,
        fontsize=8.5,
        verticalalignment='top',
        horizontalalignment='right'
    )


    # -----------------------------------------------------------------
    # Title
    # -----------------------------------------------------------------

    ax.set_title(
        TITLES.get(obs, obs),
        loc='left',
        fontsize=13
    )


    # -----------------------------------------------------------------
    # Grid
    # -----------------------------------------------------------------

    # Only a subtle horizontal grid.
    # This is cleaner for HEP-style plots than a full grid.

    ax.grid(
        True,
        which='major',
        axis='y',
        linestyle=':',
        linewidth=0.7,
        alpha=0.35
    )


    # -----------------------------------------------------------------
    # Make ticks look more like HEP plots
    # -----------------------------------------------------------------

    ax.tick_params(
        which='both',
        direction='in',
        top=True,
        right=True,
        length=5,
        width=1.0
    )

    ax.tick_params(
        which='minor',
        length=3
    )


    # -----------------------------------------------------------------
    # Save
    # -----------------------------------------------------------------

    outfile = f"{out_prefix}_{obs}.png"

    fig.tight_layout()

    fig.savefig(
        outfile,
        dpi=200,
        bbox_inches='tight'
    )

    plt.close(fig)

    print(
        f"  -> Saved {outfile}"
    )


# =============================================================================
# FIND AVAILABLE SAMPLES
# =============================================================================

try:

    files_on = collect_files(
        NPZ_DIR,
        "mpi_on"
    )

except FileNotFoundError:

    files_on = []


try:

    files_off = collect_files(
        NPZ_DIR,
        "mpi_off"
    )

except FileNotFoundError:

    files_off = []


# =============================================================================
# FALLBACK: FIND OTHER SAMPLE NAMES
# =============================================================================

if not files_on and not files_off:

    print(
        "\nStandard samples mpi_on/mpi_off not found."
    )

    print(
        "Trying to discover samples automatically..."
    )

    all_files = glob.glob(
        os.path.join(
            NPZ_DIR,
            "ctrl_*.npz"
        )
    )

    if all_files:

        samples = set()

        for fpath in all_files:

            base = os.path.basename(
                fpath
            )

            parts = base.split('_')

            if len(parts) >= 2:

                samples.add(
                    parts[1]
                )

        for sample in sorted(samples):

            if 'on' in sample:

                try:
                    files_on = collect_files(
                        NPZ_DIR,
                        sample
                    )
                except FileNotFoundError:
                    pass

            elif 'off' in sample:

                try:
                    files_off = collect_files(
                        NPZ_DIR,
                        sample
                    )
                except FileNotFoundError:
                    pass


# =============================================================================
# CHECK INPUT
# =============================================================================

if not files_on and not files_off:

    print(
        "\nERROR: no NPZ files found."
    )

    sys.exit(1)


# =============================================================================
# MERGE MPI ON
# =============================================================================

print(
    "\n============================================================"
)

print(
    "Merging MPI ON..."
)

print(
    "============================================================"
)

if files_on:

    merged_on, w_on = merge_control_files(
        files_on
    )

else:

    merged_on = None
    w_on = 0.0


# =============================================================================
# MERGE MPI OFF
# =============================================================================

print(
    "\n============================================================"
)

print(
    "Merging MPI OFF..."
)

print(
    "============================================================"
)

if files_off:

    merged_off, w_off = merge_control_files(
        files_off
    )

else:

    merged_off = None
    w_off = 0.0


# =============================================================================
# SUMMARY
# =============================================================================

print(
    "\n============================================================"
)

print(
    f"Total weighted events:"
)

print(
    f"  MPI ON  = {w_on:.1f}"
)

print(
    f"  MPI OFF = {w_off:.1f}"
)

print(
    "============================================================"
)


# =============================================================================
# PRODUCE PLOTS
# =============================================================================

for obs in OBS_LIST:

    bins = None

    hist_on = None
    err_on = None

    hist_off = None
    err_off = None


    # -------------------------------------------------------------
    # MPI ON
    # -------------------------------------------------------------

    if (
        merged_on is not None
        and obs in merged_on
    ):

        bins = merged_on[obs]['bins']

        hist_on, err_on = get_hist(
            merged_on,
            obs
        )


    # -------------------------------------------------------------
    # MPI OFF
    # -------------------------------------------------------------

    if (
        merged_off is not None
        and obs in merged_off
    ):

        # Use MPI OFF bins if MPI ON is unavailable
        if bins is None:
            bins = merged_off[obs]['bins']

        hist_off, err_off = get_hist(
            merged_off,
            obs
        )


    # -------------------------------------------------------------
    # Check
    # -------------------------------------------------------------

    if bins is None:

        print(
            f"Warning: no data for {obs}, skipping"
        )

        continue


    # -------------------------------------------------------------
    # Plot
    # -------------------------------------------------------------

    make_control_plot(
        obs=obs,
        bins=bins,
        hist_on=hist_on,
        hist_off=hist_off,
        err_on=err_on,
        err_off=err_off,
        out_prefix=OUT_PREFIX
    )


# =============================================================================
# DONE
# =============================================================================

print(
    "\n============================================================"
)

print(
    "All control plots generated."
)

print(
    "============================================================"
)