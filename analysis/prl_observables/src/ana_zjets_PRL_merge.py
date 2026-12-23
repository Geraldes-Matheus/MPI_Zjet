"""
ana_zjets_PRL_merge.py
Collects all partial_prl_mpi{on,off}_*.npz files, sums accumulators,
and produces the final PRL plots, saving each one individually.

This version includes the partonic HS classification (1HS, 2HS, 3HS)
and produces the stacked Δφ12 plot from the PRL.
"""

import sys, os, glob
from pathlib import Path
_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import FixedLocator, ScalarFormatter, MultipleLocator
from analysis.prl_observables.src.prl_stats_utils import (
    PT_MIN_ARR,
    compute_cumulative_stats,
    compute_profile_stats,
    compute_r152_with_cov,
)

# =============================================================================
# ARGUMENTS & FILE COLLECTION
# =============================================================================
NPZ_DIR = sys.argv[1] if len(sys.argv) > 1 else "."
OUT_DIR = sys.argv[2] if len(sys.argv) > 2 else "."
os.makedirs(OUT_DIR, exist_ok=True)

def collect(mpi_label, npz_dir):
    pattern = os.path.join(npz_dir, f"partial_prl_{mpi_label}_*.npz")
    files   = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No files: {pattern}")
    print(f"  MPI {mpi_label}: {len(files)} file(s)")
    return files

print("Collecting files...")
files_on  = collect("on",  NPZ_DIR)
files_off = collect("off", NPZ_DIR)

# =============================================================================
# MERGE
# =============================================================================
N_CLS = 5  # 0 unused, 1=1HS, 2=2HS[mesmo], 3=2HS[rest], 4=3HS

def merge_npz(file_list):
    tmp = np.load(file_list[0], allow_pickle=True)
    bins_ptz  = tmp['bins_ptz']
    bins_ptj  = tmp['bins_ptj']
    bins_dphi = tmp.get('bins_dphi', np.linspace(0, np.pi, 21))

    n_ptz, n_ptj, n_dphi = len(bins_ptz)-1, len(bins_ptj)-1, len(bins_dphi)-1

    fig2_sumw, fig2_sumw2, fig2_sumwpT, fig2_sumwpT2 = (
        np.zeros(n_ptz), np.zeros(n_ptz), np.zeros(n_ptz), np.zeros(n_ptz)
    )
    fig3_sumw, fig3_sumw2 = np.zeros(n_ptj), np.zeros(n_ptj)
    fig4_sumw, fig4_sumw2 = np.zeros(n_ptj), np.zeros(n_ptj)
    fig4_ally_sumw, fig4_ally_sumw2 = np.zeros(n_ptj), np.zeros(n_ptj)
    norm_fig3, norm_fig4  = 0.0, 0.0
    fig3_cum_sumw, fig3_cum_sumw2 = np.zeros(len(PT_MIN_ARR)), np.zeros(len(PT_MIN_ARR))
    fig4_cum_sumw, fig4_cum_sumw2 = np.zeros(len(PT_MIN_ARR)), np.zeros(len(PT_MIN_ARR))
    fig4_ally_cum_sumw, fig4_ally_cum_sumw2 = np.zeros(len(PT_MIN_ARR)), np.zeros(len(PT_MIN_ARR))
    jobs_n3, jobs_norm3, jobs_n4, jobs_norm4 = [], [], [], []

    fig5_sumw, fig5_sumw2 = np.zeros(n_dphi), np.zeros(n_dphi)
    fig5_highpt_sumw, fig5_highpt_sumw2 = np.zeros(n_dphi), np.zeros(n_dphi)

    # NEW: HS classification accumulators
    fig5_cls_sumw         = np.zeros((N_CLS, n_dphi))
    fig5_cls_sumw2        = np.zeros((N_CLS, n_dphi))
    fig5_cls_sumw_highpt  = np.zeros((N_CLS, n_dphi))
    fig5_cls_sumw2_highpt = np.zeros((N_CLS, n_dphi))

    debug_total = None
    debug_keys  = None

    for fpath in file_list:
        d = np.load(fpath, allow_pickle=True)
        fig2_sumw    += d['fig2_sumw']
        if 'fig2_sumw2' in d:
            fig2_sumw2 += d['fig2_sumw2']
        fig2_sumwpT  += d['fig2_sumwpT']
        fig2_sumwpT2 += d['fig2_sumwpT2']
        fig3_sumw    += d['fig3_sumw']
        fig3_sumw2   += d['fig3_sumw2']
        norm_fig3    += d['norm_fig3'][0]
        fig4_sumw    += d['fig4_sumw']
        fig4_sumw2   += d['fig4_sumw2']
        norm_fig4    += d['norm_fig4'][0]
        if 'fig4_ally_sumw' in d:
            fig4_ally_sumw  += d['fig4_ally_sumw']
            fig4_ally_sumw2 += d['fig4_ally_sumw2']
        if 'fig3_cum_sumw' in d:
            fig3_cum_sumw  += d['fig3_cum_sumw']
            fig3_cum_sumw2 += d['fig3_cum_sumw2']
            jobs_n3.append(np.asarray(d['fig3_cum_sumw'], float))
            jobs_norm3.append(float(d['norm_fig3'][0]))
        if 'fig4_ally_cum_sumw' in d:
            fig4_ally_cum_sumw  += d['fig4_ally_cum_sumw']
            fig4_ally_cum_sumw2 += d['fig4_ally_cum_sumw2']
        if 'fig4_cum_sumw' in d:
            fig4_cum_sumw  += d['fig4_cum_sumw']
            fig4_cum_sumw2 += d['fig4_cum_sumw2']
            jobs_n4.append(np.asarray(d['fig4_cum_sumw'], float))
            jobs_norm4.append(float(d['norm_fig4'][0]))
        elif 'fig4_ally_cum_sumw' in d:
            jobs_n4.append(np.asarray(d['fig4_ally_cum_sumw'], float))
            jobs_norm4.append(float(d['norm_fig4'][0]))

        if 'fig5_sumw' in d:
            fig5_sumw += d['fig5_sumw']
            fig5_sumw2 += d['fig5_sumw2']
        if 'fig5_highpt_sumw' in d:
            fig5_highpt_sumw += d['fig5_highpt_sumw']
            fig5_highpt_sumw2 += d['fig5_highpt_sumw2']

        # NEW: classification
        if 'fig5_cls_sumw' in d:
            fig5_cls_sumw         += d['fig5_cls_sumw']
            fig5_cls_sumw2        += d['fig5_cls_sumw2']
            fig5_cls_sumw_highpt  += d['fig5_cls_sumw_highpt']
            fig5_cls_sumw2_highpt += d['fig5_cls_sumw2_highpt']

        # NEW: debug counters
        if 'debug_arr' in d and 'debug_keys' in d:
            if debug_total is None:
                debug_total = d['debug_arr'].copy()
                debug_keys  = d['debug_keys']
            else:
                debug_total += d['debug_arr']

    out_m = {
        'bins_ptz': bins_ptz, 'bins_ptj': bins_ptj, 'bins_dphi': bins_dphi,
        'fig2_sumw': fig2_sumw, 'fig2_sumw2': fig2_sumw2,
        'fig2_sumwpT': fig2_sumwpT, 'fig2_sumwpT2': fig2_sumwpT2,
        'fig3_sumw': fig3_sumw, 'fig3_sumw2': fig3_sumw2, 'norm_fig3': norm_fig3,
        'fig4_sumw': fig4_sumw, 'fig4_sumw2': fig4_sumw2, 'norm_fig4': norm_fig4,
        'fig4_ally_sumw': fig4_ally_sumw, 'fig4_ally_sumw2': fig4_ally_sumw2,
        'fig3_cum_sumw': fig3_cum_sumw, 'fig3_cum_sumw2': fig3_cum_sumw2,
        'fig4_cum_sumw': fig4_cum_sumw, 'fig4_cum_sumw2': fig4_cum_sumw2,
        'fig4_ally_cum_sumw': fig4_ally_cum_sumw, 'fig4_ally_cum_sumw2': fig4_ally_cum_sumw2,
        'fig5_sumw': fig5_sumw, 'fig5_sumw2': fig5_sumw2,
        'fig5_highpt_sumw': fig5_highpt_sumw, 'fig5_highpt_sumw2': fig5_highpt_sumw2,
        'fig5_cls_sumw': fig5_cls_sumw, 'fig5_cls_sumw2': fig5_cls_sumw2,
        'fig5_cls_sumw_highpt': fig5_cls_sumw_highpt,
        'fig5_cls_sumw2_highpt': fig5_cls_sumw2_highpt,
        'debug_total': debug_total, 'debug_keys': debug_keys,
    }
    if jobs_n3 and len(jobs_n3) == len(jobs_n4):
        out_m['jobs_n3'] = np.array(jobs_n3)
        out_m['jobs_norm3'] = np.array(jobs_norm3)
        out_m['jobs_n4'] = np.array(jobs_n4)
        out_m['jobs_norm4'] = np.array(jobs_norm4)
    return out_m

print("\nMerging MPI ON:")
m_on  = merge_npz(files_on)
print("\nMerging MPI OFF:")
m_off = merge_npz(files_off)

data_results = {"MPI On": m_on, "MPI Off": m_off}

# =============================================================================
# DEBUG SUMMARY
# =============================================================================
def print_debug_summary(merged, label):
    if merged['debug_total'] is None:
        print(f"\n[{label}] Sem contadores de debug.")
        return
    print(f"\n--- Debug summary [{label}] ---")
    total = 0
    for k, v in zip(merged['debug_keys'], merged['debug_total']):
        print(f"  {k:>25s}: {int(v)}")
    # Calcula frações
    keys = list(merged['debug_keys'])
    total_passed = int(merged['fig5_cls_sumw'][1:].sum())
    total_uncls  = int(merged['fig5_sumw'].sum()) - total_passed
    total_cls    = total_passed + total_uncls
    if total_cls > 0:
        print(f"  {'--- classif summary ---':>25s}")
        print(f"  {'total classif':>25s}: {total_cls}")
        print(f"  {'classified':>25s}: {total_passed} ({100*total_passed/total_cls:.2f}%)")
        print(f"  {'unclassified':>25s}: {total_uncls} ({100*total_uncls/total_cls:.2f}%)")

print_debug_summary(m_on, "MPI On")
print_debug_summary(m_off, "MPI Off")

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================
def compute_profile(merged):
    return compute_profile_stats(merged)


def compute_cumulative(bins_ptj, sumw, sumw2, norm, cum_sumw=None, cum_sumw2=None):
    return compute_cumulative_stats(bins_ptj, sumw, sumw2, norm, cum_sumw=cum_sumw, cum_sumw2=cum_sumw2)


def compute_purity(cum_on, err_on, cum_off, err_off):
    purity = np.full_like(cum_on, np.nan)
    purity_err = np.full_like(cum_on, np.nan)

    mask = cum_on > 0
    purity[mask] = (cum_on[mask] - cum_off[mask]) / cum_on[mask]

    a, b = cum_on[mask], cum_off[mask]
    sa, sb = err_on[mask], err_off[mask]

    purity_err[mask] = np.sqrt(
        (b / a**2)**2 * sa**2 +
        (1.0 / a)**2 * sb**2
    )

    return purity, purity_err


# =============================================================================
# PLOTTING STYLES
# =============================================================================
plt.rcParams.update({
    'font.size': 10,
    'font.family': 'serif'
})

styles = {
    "MPI On": {
        'c': '#c0392b',
        'fmt': 'o'
    },
    "MPI Off": {
        'c': '#2980b9',
        'fmt': '^'
    }
}

common_muon = (
    "POWHEG+Pythia8 (MiNNLO), Tune CMS CP5\n"
    r"$66 < M_{\mu\mu} < 116$ GeV" + "\n" +
    r"$p_T^\mu > 27$ GeV, $|\eta^\mu| < 2.5$"
)

skip = 10


# --------------------------------------------------------------------------
# PLOT 1: Fig 2 — Profile pT vs pT_Z
# --------------------------------------------------------------------------
fig2 = plt.figure(figsize=(7, 6))
ax1 = fig2.add_subplot(111)

for label, merged in data_results.items():
    centers, means, errs = compute_profile(merged)
    valid = ~np.isnan(means)

    ax1.errorbar(
        centers[valid],
        means[valid],
        yerr=errs[valid],
        fmt=styles[label]['fmt'],
        color=styles[label]['c'],
        label=label,
        capsize=3,
        markersize=5
    )

    ax1.plot(
        centers[valid],
        means[valid],
        color=styles[label]['c'],
        lw=1,
        alpha=0.5
    )

ax1.plot([0, 35], [0, 35], 'k--', alpha=0.3)

ax1.set_xlabel(r"$p_T^Z$ [GeV]", fontsize=13)
ax1.set_ylabel(r"$\langle p_{T,j}^{\rm lead}\rangle$ [GeV]", fontsize=13)

ax1.set_xlim(0, 35)
ax1.set_ylim(0, 35)

ax1.grid(True, alpha=0.2)
ax1.legend(frameon=False)

ax1.text(
    0.6,
    0.30,
    common_muon + "\nAnti-$k_t$ R=0.7",
    transform=ax1.transAxes,
    fontsize=11,
    va='top'
)

fig2.tight_layout()
fig2.savefig(os.path.join(OUT_DIR, "PYPH_Zj_Fig2_Profile.png"), dpi=200, bbox_inches='tight')
plt.close(fig2)


# --------------------------------------------------------------------------
# PLOT 2: Fig 3 — Cumulative Spectrum and Purity
# --------------------------------------------------------------------------
fig3 = plt.figure(figsize=(7, 8))
gs3 = gridspec.GridSpec(2, 1, height_ratios=[3, 1], hspace=0.06)

ax2 = fig3.add_subplot(gs3[0])
ax3 = fig3.add_subplot(gs3[1], sharex=ax2)

cumulative_3 = {}

for label, merged in data_results.items():
    _, y_vals, y_errs = compute_cumulative(
        merged['bins_ptj'],
        merged['fig3_sumw'],
        merged['fig3_sumw2'],
        merged['norm_fig3'],
        cum_sumw=merged.get('fig3_cum_sumw'),
        cum_sumw2=merged.get('fig3_cum_sumw2'),
    )

    cumulative_3[label] = (y_vals, y_errs)

    ax2.step(PT_MIN_ARR, y_vals, where='mid',
             color=styles[label]['c'], lw=1.5, label=label)
    ax2.errorbar(PT_MIN_ARR[::skip], y_vals[::skip], yerr=y_errs[::skip],
                 fmt=styles[label]['fmt'], color=styles[label]['c'],
                 capsize=0, markersize=4)

ax2.set_ylabel(r"$\langle n(p_{T,j}^{\rm min})\rangle_{C_Z}$", fontsize=13)
ax2.set_xscale('log')
ax2.set_yscale('log')
ax2.set_xlim(2, 60)
ax2.set_ylim(1e-5, 10)
ax2.grid(True, which='both', alpha=0.2)
ax2.legend(frameon=False)
ax2.tick_params(labelbottom=False)
ax2.text(0.05, 0.30,
         common_muon + "\n" + r"$p_T^Z < 2$ GeV, $|y_j| < 2$" + "\nAnti-$k_t$ R=0.4",
         transform=ax2.transAxes, fontsize=11, va='top')

purity, purity_err = compute_purity(
    cumulative_3["MPI On"][0], cumulative_3["MPI On"][1],
    cumulative_3["MPI Off"][0], cumulative_3["MPI Off"][1]
)

ax3.plot(PT_MIN_ARR, purity, color='#333333', lw=1.5)
ax3.errorbar(PT_MIN_ARR[::skip], purity[::skip], yerr=purity_err[::skip],
             fmt='s', color='#333333', capsize=0, markersize=4)

ax3.set_xlabel(r"$p_{T,j}^{\rm min}$ [GeV]", fontsize=13)
ax3.set_ylabel("MPI fraction", fontsize=10)
ax3.set_ylim(0, 1)
ax3.xaxis.set_major_locator(FixedLocator([2, 3, 5, 10, 20, 30, 40, 50, 60]))
ax3.xaxis.set_major_formatter(ScalarFormatter())
ax3.ticklabel_format(axis='x', style='plain')
ax3.grid(True, which='both', alpha=0.2)

fig3.savefig(os.path.join(OUT_DIR, "PYPH_Zj_Fig3_Cumulative.png"), dpi=200, bbox_inches='tight')
plt.close(fig3)


# --------------------------------------------------------------------------
# PLOT 3: Fig 4 — Perturbative Interconnection (r_15/2)
# --------------------------------------------------------------------------
fig4 = plt.figure(figsize=(7, 6))
ax4 = fig4.add_subplot(111)

_, y4_on, err4_on = compute_cumulative(
    m_on['bins_ptj'], m_on['fig4_sumw'], m_on['fig4_sumw2'], m_on['norm_fig4'],
    cum_sumw=m_on.get('fig4_cum_sumw'), cum_sumw2=m_on.get('fig4_cum_sumw2'),
)
_, y4_off, err4_off = compute_cumulative(
    m_off['bins_ptj'], m_off['fig4_sumw'], m_off['fig4_sumw2'], m_off['norm_fig4'],
    cum_sumw=m_off.get('fig4_cum_sumw'), cum_sumw2=m_off.get('fig4_cum_sumw2'),
)

pure_15 = y4_on - y4_off
err_pure_15 = np.sqrt(err4_on**2 + err4_off**2)

pure_2 = cumulative_3["MPI On"][0] - cumulative_3["MPI Off"][0]
err_pure_2 = np.sqrt(cumulative_3["MPI On"][1]**2 + cumulative_3["MPI Off"][1]**2)

r15_2, err_r15_2 = compute_r152_with_cov(m_on, m_off, pure_2, err_pure_2, pure_15, err_pure_15)

ax4.plot(PT_MIN_ARR, r15_2, color='#8e44ad', lw=2,
         label=r"$r_{15/2}$ (POWHEG+Pythia8 MiNNLO, CP5)")
ax4.errorbar(PT_MIN_ARR[::skip], r15_2[::skip], yerr=err_r15_2[::skip],
             fmt='D', color='#8e44ad')
ax4.axhline(1.0, color='k', linestyle='--', alpha=0.6,
            label="Pocket Formula (Ideal expectation)")

ax4.set_xlabel(r"$p_{T,j}^{\rm min}$ [GeV]", fontsize=13)
ax4.set_ylabel(r"$r_{15/2}$", fontsize=13)
ax4.set_xscale('linear')
ax4.set_xlim(20, 60)
ax4.xaxis.set_major_locator(MultipleLocator(5))
ax4.xaxis.set_minor_locator(MultipleLocator(1))
ax4.set_ylim(0, 2.0)
ax4.yaxis.set_major_locator(MultipleLocator(0.25))
ax4.yaxis.set_minor_locator(MultipleLocator(0.05))
ax4.grid(True, which='both', alpha=0.2)
ax4.legend(frameon=False, loc="upper right")

cuts_text = (
    "POWHEG+Pythia8 (MiNNLO), Tune CMS CP5\n"
    r"$66 < M_{\mu\mu} < 116$ GeV" + "\n"
    r"$p_T^\mu > 27$ GeV, $|\eta^\mu| < 2.5$" + "\n"
    r"Anti-$k_t$ R=0.4, $|y_j| < 2$" + "\n"
    r"$p_T^Z < 15$ GeV (loose), $p_T^Z < 2$ GeV (tight)"
)
ax4.text(0.05, 0.95, cuts_text, transform=ax4.transAxes, fontsize=10,
         verticalalignment='top',
         bbox=dict(boxstyle="round,pad=0.3", edgecolor="gray",
                   facecolor="white", alpha=0.8))

fig4.tight_layout()
fig4.savefig(os.path.join(OUT_DIR, "PYPH_Zj_Fig4_r15_2.png"), dpi=200, bbox_inches='tight')
plt.close(fig4)


# --------------------------------------------------------------------------
# PLOT 4: Fig 5 — Delta Phi (Probability Density)
# --------------------------------------------------------------------------
fig5 = plt.figure(figsize=(7, 6))
ax5 = fig5.add_subplot(111)

bins_dphi = m_on['bins_dphi']
centers_dphi = (bins_dphi[:-1] + bins_dphi[1:]) / 2
widths = np.diff(bins_dphi)

h5_low  = m_on['fig5_sumw']
h5_high = m_on['fig5_highpt_sumw']

norm_low  = np.sum(h5_low * widths) if np.sum(h5_low) > 0 else 1.0
norm_high = np.sum(h5_high * widths) if np.sum(h5_high) > 0 else 1.0

norm_weights_low  = h5_low / norm_low
norm_weights_high = h5_high / norm_high

label_low = (r"Paper selection (2HS + 3HS): "
             r"$\sqrt{p_{T1}p_{T2}} > 5.85$ GeV, $p_{T2} > 0.6 p_{T1}$")
label_high = (r"Validation (high-$p_T$): $p_{T1,2} > 15$ GeV (enhances 2HS peak)")

ax5.hist(centers_dphi, bins=bins_dphi, weights=norm_weights_low,
         histtype='step', color='#27ae60', lw=2.5, label=label_low)
ax5.hist(centers_dphi, bins=bins_dphi, weights=norm_weights_high,
         histtype='step', color='#c0392b', lw=2.5, label=label_high)

ax5.set_xlabel(r"$\Delta\phi_{12}$", fontsize=13)
ax5.set_ylabel("Probability Density", fontsize=13)
ax5.set_xlim(0, np.pi)
ax5.set_ylim(bottom=0)
ax5.set_xticks([0, np.pi/4, np.pi/2, 3*np.pi/4, np.pi])
ax5.set_xticklabels(['0', r'$\pi/4$', r'$\pi/2$', r'$3\pi/4$', r'$\pi$'])
ax5.grid(True, alpha=0.2)
ax5.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.02, 0.75),
           fontsize=10)

cuts_text_fig5 = (
    "POWHEG+Pythia8 (MiNNLO), Tune CMS CP5\n"
    r"$66 < M_{\mu\mu} < 116$ GeV" + "\n"
    r"$p_T^\mu > 27$ GeV, $|\eta^\mu| < 2.5$" + "\n"
    r"$p_T^Z < 2$ GeV" + "\n"
    r"Track-jets (Anti-$k_t$ R=0.4, $|\eta| < 2.4$)" + "\n"
    r"Tracks $p_T > 0.5$ GeV"
)
ax5.text(0.02, 0.96, cuts_text_fig5, transform=ax5.transAxes, fontsize=10,
         verticalalignment='top',
         bbox=dict(boxstyle="round,pad=0.3", edgecolor="gray",
                   facecolor="white", alpha=0.8))

fig5.tight_layout()
fig5.savefig(os.path.join(OUT_DIR, "PYPH_Zj_Fig5_DeltaPhi.png"), dpi=200, bbox_inches='tight')
plt.close(fig5)


# --------------------------------------------------------------------------
# PLOT 5 (NEW): PRL stacked Δφ12 by HS class
# --------------------------------------------------------------------------
fig6 = plt.figure(figsize=(7, 6))
ax6 = fig6.add_subplot(111)

bins_dphi = m_on['bins_dphi']
centers = 0.5 * (bins_dphi[:-1] + bins_dphi[1:])
bin_width = bins_dphi[1] - bins_dphi[0]

norm_fig3 = m_on['norm_fig3']
if norm_fig3 <= 0:
    print("WARNING: norm_fig3 == 0, não posso normalizar Fig6.")
    norm_fig3 = 1.0

# Labels e cores do PRL
labels = ["",
          r"1HS  [$HS_{j_1} = HS_{j_2} = HS_Z$]",
          r"2HS  [$HS_{j_1} = HS_{j_2} \neq HS_Z$]",
          r"2HS  [rest]",
          r"3HS  [$HS_{j_1,j_2,Z}$ all differ]"]
colors = ["none", "black", "#E8794F", "#F5B971", "#6BB5A8"]

bottom = np.zeros(len(centers))
for cls in [1, 2, 3, 4]:
    y = m_on['fig5_cls_sumw'][cls] / (norm_fig3 * bin_width)
    ax6.bar(centers, y, width=bin_width, bottom=bottom,
            color=colors[cls], edgecolor="black", linewidth=0.5,
            label=labels[cls])
    bottom += y

ax6.set_xlabel(r"$\Delta\phi_{12}$", fontsize=15)
ax6.set_ylabel(r"$1/\sigma_{p_T^Z}\ d\sigma/d\Delta\phi_{12}$", fontsize=15)
ax6.set_xlim(0, np.pi)
ax6.set_xticks([0, np.pi/4, np.pi/2, 3*np.pi/4, np.pi])
ax6.set_xticklabels(["0", r"$\pi/4$", r"$\pi/2$", r"$3\pi/4$", r"$\pi$"],
                    fontsize=13)
ax6.legend(fontsize=11, loc="upper left", frameon=True)
ax6.text(0.98, 0.98, "POWHEG+Pythia8 (MiNNLO), CP5", transform=ax6.transAxes,
         ha="right", va="top", fontsize=10, color="gray")
ax6.grid(True, alpha=0.15)
ax6.set_axisbelow(True)

# Texto de cortes
cuts_prl = (
    r"$66 < M_{\mu\mu} < 116$ GeV" + "\n"
    r"$p_T^\mu > 27$ GeV, $|\eta^\mu| < 2.5$" + "\n"
    r"$p_T^Z < 2$ GeV" + "\n"
    r"Track-jets (Anti-$k_t$ R=0.4, $|\eta| < 2.4$)" + "\n"
    r"Tracks $p_T > 0.5$ GeV" + "\n"
    r"$\sqrt{p_{T1}p_{T2}} > 5.85$ GeV, $p_{T2} > 0.6 p_{T1}$"
)
ax6.text(0.4, 0.73, cuts_prl, transform=ax6.transAxes, fontsize=9,
         verticalalignment='top', horizontalalignment='right',
         bbox=dict(boxstyle="round,pad=0.3", edgecolor="gray",
                   facecolor="white", alpha=0.8))

fig6.tight_layout()
fig6.savefig(os.path.join(OUT_DIR, "PYPH_Zj_Fig6_PRL_stacked.png"), dpi=200, bbox_inches='tight')
plt.close(fig6)


# --------------------------------------------------------------------------
# PLOT 6 (NEW, opcional): mesma coisa mas com corte high-pT (>15 GeV)
# --------------------------------------------------------------------------
fig7 = plt.figure(figsize=(7, 6))
ax7 = fig7.add_subplot(111)

# Normalização diferente para o corte high-pt (usar norm_fig3 é ok se ainda
# estamos dividindo por eventos que passaram pT_Z < 2, mas com corte extra).
# Aqui normalizamos pela soma dos pesos no próprio histograma high-pt,
# pois só queremos ver a forma (3HS deve sumir).
h_high_total = m_on['fig5_cls_sumw_highpt'][1:].sum()
norm_high = h_high_total if h_high_total > 0 else 1.0

bottom = np.zeros(len(centers))
for cls in [1, 2, 3, 4]:
    y = m_on['fig5_cls_sumw_highpt'][cls] / (norm_high * bin_width)
    ax7.bar(centers, y, width=bin_width, bottom=bottom,
            color=colors[cls], edgecolor="black", linewidth=0.5,
            label=labels[cls])
    bottom += y

ax7.set_xlabel(r"$\Delta\phi_{12}$", fontsize=15)
ax7.set_ylabel("Normalized (arb. units)", fontsize=15)
ax7.set_xlim(0, np.pi)
ax7.set_xticks([0, np.pi/4, np.pi/2, 3*np.pi/4, np.pi])
ax7.set_xticklabels(["0", r"$\pi/4$", r"$\pi/2$", r"$3\pi/4$", r"$\pi$"],
                    fontsize=13)
ax7.legend(fontsize=11, loc="upper left", frameon=True)
ax7.text(0.98, 0.98, "POWHEG+Pythia8 (MiNNLO), CP5 | high-$p_T$ ($p_{T2}>15$ GeV)",
         transform=ax7.transAxes, ha="right", va="top",
         fontsize=10, color="gray")
ax7.grid(True, alpha=0.15)
ax7.set_axisbelow(True)

fig7.tight_layout()
fig7.savefig(os.path.join(OUT_DIR, "PYPH_Zj_Fig7_PRL_stacked_highpt.png"), dpi=200, bbox_inches='tight')
plt.close(fig7)


print("\nAll plots generated successfully.")
print("Generated files:")
for f in ["PYPH_Zj_Fig2_Profile.png",
          "PYPH_Zj_Fig3_Cumulative.png",
          "PYPH_Zj_Fig4_r15_2.png",
          "PYPH_Zj_Fig5_DeltaPhi.png",
          "PYPH_Zj_Fig6_PRL_stacked.png",
          "PYPH_Zj_Fig7_PRL_stacked_highpt.png"]:
    if os.path.exists(os.path.join(OUT_DIR, f)):
        print(f"  ✓ {os.path.join(OUT_DIR, f)}")