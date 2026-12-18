"""
ana_zjets_PRL_merge_compare.py

Compara POWHEG+Pythia8 (NLO) vs Pythia8 alone (LO), cada um com MPI On e MPI Off.
Pythia8-alone: linha tracejada + marcadores abertos
POWHEG+Pythia8: linha solida + marcadores cheios
Cor: vermelho = MPI On, azul = MPI Off

Uso:
    python3 ana_zjets_PRL_merge_compare.py [POWHEG_DIR] [PY8_DIR] [OUT_DIR]
"""

import sys, os, glob
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import FixedLocator, ScalarFormatter, MultipleLocator

# =============================================================================
# DIRETORIOS
# =============================================================================
NPZ_DIR_POWHEG = sys.argv[1] if len(sys.argv) > 1 else \
    "/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/analysis/MC/output/partial_PRL"
NPZ_DIR_PY8    = sys.argv[2] if len(sys.argv) > 2 else \
    "/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/analysis/MC/output/py8only_prl"
OUT_DIR        = sys.argv[3] if len(sys.argv) > 3 else \
    "/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/results/figures/common"

os.makedirs(OUT_DIR, exist_ok=True)

def collect(mpi_label, npz_dir):
    pattern = os.path.join(npz_dir, f"partial_prl_{mpi_label}_*.npz")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"Nenhum arquivo: {pattern}")
    print(f"  [{mpi_label:>3s}] {npz_dir}: {len(files)} arquivo(s)")
    return files

print("Coletando arquivos...")
files_pp_on  = collect("on",  NPZ_DIR_POWHEG)
files_pp_off = collect("off", NPZ_DIR_POWHEG)
files_p8_on  = collect("on",  NPZ_DIR_PY8)
files_p8_off = collect("off", NPZ_DIR_PY8)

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

    fig2_sumw, fig2_sumwpT, fig2_sumwpT2 = np.zeros(n_ptz), np.zeros(n_ptz), np.zeros(n_ptz)
    fig3_sumw, fig3_sumw2 = np.zeros(n_ptj), np.zeros(n_ptj)
    fig4_sumw, fig4_sumw2 = np.zeros(n_ptj), np.zeros(n_ptj)
    norm_fig3, norm_fig4  = 0.0, 0.0

    fig5_sumw, fig5_sumw2 = np.zeros(n_dphi), np.zeros(n_dphi)
    fig5_highpt_sumw, fig5_highpt_sumw2 = np.zeros(n_dphi), np.zeros(n_dphi)

    fig5_cls_sumw         = np.zeros((N_CLS, n_dphi))
    fig5_cls_sumw2        = np.zeros((N_CLS, n_dphi))
    fig5_cls_sumw_highpt  = np.zeros((N_CLS, n_dphi))
    fig5_cls_sumw2_highpt = np.zeros((N_CLS, n_dphi))

    debug_total = None
    debug_keys  = None

    for fpath in file_list:
        d = np.load(fpath, allow_pickle=True)
        fig2_sumw    += d['fig2_sumw']
        fig2_sumwpT  += d['fig2_sumwpT']
        fig2_sumwpT2 += d['fig2_sumwpT2']
        fig3_sumw    += d['fig3_sumw']
        fig3_sumw2   += d['fig3_sumw2']
        norm_fig3    += d['norm_fig3'][0]
        fig4_sumw    += d['fig4_sumw']
        fig4_sumw2   += d['fig4_sumw2']
        norm_fig4    += d['norm_fig4'][0]

        if 'fig5_sumw' in d:
            fig5_sumw  += d['fig5_sumw']
            fig5_sumw2 += d['fig5_sumw2']
        if 'fig5_highpt_sumw' in d:
            fig5_highpt_sumw  += d['fig5_highpt_sumw']
            fig5_highpt_sumw2 += d['fig5_highpt_sumw2']

        if 'fig5_cls_sumw' in d:
            fig5_cls_sumw         += d['fig5_cls_sumw']
            fig5_cls_sumw2        += d['fig5_cls_sumw2']
            fig5_cls_sumw_highpt  += d['fig5_cls_sumw_highpt']
            fig5_cls_sumw2_highpt += d['fig5_cls_sumw2_highpt']

        if 'debug_arr' in d and 'debug_keys' in d:
            if debug_total is None:
                debug_total = d['debug_arr'].copy()
                debug_keys  = d['debug_keys']
            else:
                debug_total += d['debug_arr']

    return {
        'bins_ptz': bins_ptz, 'bins_ptj': bins_ptj, 'bins_dphi': bins_dphi,
        'fig2_sumw': fig2_sumw, 'fig2_sumwpT': fig2_sumwpT, 'fig2_sumwpT2': fig2_sumwpT2,
        'fig3_sumw': fig3_sumw, 'fig3_sumw2': fig3_sumw2, 'norm_fig3': norm_fig3,
        'fig4_sumw': fig4_sumw, 'fig4_sumw2': fig4_sumw2, 'norm_fig4': norm_fig4,
        'fig5_sumw': fig5_sumw, 'fig5_sumw2': fig5_sumw2,
        'fig5_highpt_sumw': fig5_highpt_sumw, 'fig5_highpt_sumw2': fig5_highpt_sumw2,
        'fig5_cls_sumw': fig5_cls_sumw, 'fig5_cls_sumw2': fig5_cls_sumw2,
        'fig5_cls_sumw_highpt': fig5_cls_sumw_highpt,
        'fig5_cls_sumw2_highpt': fig5_cls_sumw2_highpt,
        'debug_total': debug_total, 'debug_keys': debug_keys,
    }

print("\nMerging POWHEG+Pythia8 MPI ON:")
m_pp_on  = merge_npz(files_pp_on)
print("Merging POWHEG+Pythia8 MPI OFF:")
m_pp_off = merge_npz(files_pp_off)
print("Merging Pythia8 MPI ON:")
m_p8_on  = merge_npz(files_p8_on)
print("Merging Pythia8 MPI OFF:")
m_p8_off = merge_npz(files_p8_off)

data_results = {
    "POWHEG+Pythia8, MPI On":  m_pp_on,
    "POWHEG+Pythia8, MPI Off": m_pp_off,
    "Pythia8, MPI On":         m_p8_on,
    "Pythia8, MPI Off":        m_p8_off,
}

# =============================================================================
# DEBUG SUMMARY
# =============================================================================
def print_debug_summary(merged, label):
    if merged['debug_total'] is None:
        print(f"\n[{label}] Sem contadores de debug.")
        return
    print(f"\n--- Debug summary [{label}] ---")
    for k, v in zip(merged['debug_keys'], merged['debug_total']):
        print(f"  {k:>25s}: {int(v)}")
    total_passed = int(merged['fig5_cls_sumw'][1:].sum())
    total_uncls  = int(merged['fig5_sumw'].sum()) - total_passed
    total_cls    = total_passed + total_uncls
    if total_cls > 0:
        print(f"  {'classified':>25s}: {total_passed} ({100*total_passed/total_cls:.2f}%)")
        print(f"  {'unclassified':>25s}: {total_uncls} ({100*total_uncls/total_cls:.2f}%)")

for lbl, m in data_results.items():
    print_debug_summary(m, lbl)

# =============================================================================
# HELPERS
# =============================================================================
def compute_profile(merged):
    sumw, sumwpT, sumwpT2, bins = (
        merged['fig2_sumw'], merged['fig2_sumwpT'],
        merged['fig2_sumwpT2'], merged['bins_ptz']
    )
    centers = (bins[:-1] + bins[1:]) / 2
    means, errs = np.full_like(centers, np.nan), np.full_like(centers, np.nan)
    mask = sumw > 0
    means[mask] = sumwpT[mask] / sumw[mask]
    var = (sumwpT2[mask] / sumw[mask]) - means[mask]**2
    errs[mask] = np.sqrt(np.maximum(var, 0) / sumw[mask])
    return centers, means, errs

PT_MIN_ARR = np.logspace(np.log10(2), np.log10(60), 100)

def compute_cumulative(bins_ptj, sumw, sumw2, norm):
    y_vals, y_errs = np.zeros_like(PT_MIN_ARR), np.zeros_like(PT_MIN_ARR)
    if norm <= 0:
        return PT_MIN_ARR, y_vals, y_errs
    for i, pt_min in enumerate(PT_MIN_ARR):
        idx = np.searchsorted(bins_ptj, pt_min, side='left')
        if idx < len(sumw):
            cum_sum = np.sum(sumw[idx:])
            cum_err = np.sqrt(np.sum(sumw2[idx:]))
            y_vals[i] = cum_sum / norm
            y_errs[i] = cum_err / norm
    return PT_MIN_ARR, y_vals, y_errs

def compute_purity(cum_on, err_on, cum_off, err_off):
    purity = np.full_like(cum_on, np.nan)
    purity_err = np.full_like(cum_on, np.nan)
    mask = cum_on > 0
    purity[mask] = (cum_on[mask] - cum_off[mask]) / cum_on[mask]
    a, b = cum_on[mask], cum_off[mask]
    sa, sb = err_on[mask], err_off[mask]
    purity_err[mask] = np.sqrt((b / a**2)**2 * sa**2 + (1.0 / a)**2 * sb**2)
    return purity, purity_err

# =============================================================================
# ESTILOS
# =============================================================================
plt.rcParams.update({'font.size': 10, 'font.family': 'serif'})

# Cor: mesma para o mesmo estado de MPI. LineStyle: '-' p/ POWHEG+Pythia8,
# '--' p/ Pythia8 alone. Marcadores cheios vs abertos reforcam visualmente.
styles = {
    "POWHEG+Pythia8, MPI On":  {'c': '#c0392b', 'fmt': 'o', 'ls': '-',
                                'mfc': '#c0392b', 'mec': '#c0392b'},
    "POWHEG+Pythia8, MPI Off": {'c': '#2980b9', 'fmt': '^', 'ls': '-',
                                'mfc': '#2980b9', 'mec': '#2980b9'},
    "Pythia8, MPI On":         {'c': '#c0392b', 'fmt': 's', 'ls': '--',
                                'mfc': 'white',   'mec': '#c0392b'},
    "Pythia8, MPI Off":        {'c': '#2980b9', 'fmt': 'v', 'ls': '--',
                                'mfc': 'white',   'mec': '#2980b9'},
}

plot_order = ["POWHEG+Pythia8, MPI On", "POWHEG+Pythia8, MPI Off",
              "Pythia8, MPI On",         "Pythia8, MPI Off"]

common_muon = (
    r"$66 < M_{\mu\mu} < 116$ GeV" + "\n" +
    r"$p_T^\mu > 27$ GeV, $|\eta^\mu| < 2.5$"
)

skip = 10

def savefig(fig, name):
    out = os.path.join(OUT_DIR, name)
    fig.savefig(out, dpi=200, bbox_inches='tight')
    print(f"  saved: {out}")
    plt.close(fig)

# =============================================================================
# FIG 2 : <pT_lead> vs pT_Z
# =============================================================================
fig2 = plt.figure(figsize=(7.5, 6))
ax1 = fig2.add_subplot(111)

for label in plot_order:
    st = styles[label]
    centers, means, errs = compute_profile(data_results[label])
    valid = ~np.isnan(means)
    ax1.errorbar(
        centers[valid], means[valid], yerr=errs[valid],
        fmt=st['fmt'], color=st['c'], mfc=st['mfc'], mec=st['mec'],
        ls=st['ls'], lw=1.6, capsize=3, markersize=6, label=label
    )

ax1.plot([0, 35], [0, 35], 'k--', alpha=0.3)
ax1.set_xlabel(r"$p_T^Z$ [GeV]", fontsize=13)
ax1.set_ylabel(r"$\langle p_{T,j}^{\rm lead}\rangle$ [GeV]", fontsize=13)
ax1.set_xlim(0, 35)
ax1.set_ylim(0, 35)
ax1.grid(True, alpha=0.2)
ax1.legend(frameon=False, fontsize=9, loc='upper left')
ax1.text(0.55, 0.30, common_muon + "\nAnti-$k_t$ R=0.7",
         transform=ax1.transAxes, fontsize=10, va='top')
fig2.tight_layout()
savefig(fig2, "PYPH_Zj_Fig2_Profile.png")

# =============================================================================
# FIG 3 : Cumulative spectrum + MPI fraction (duas purezas)
# =============================================================================
fig3 = plt.figure(figsize=(7.5, 8))
gs3 = gridspec.GridSpec(2, 1, height_ratios=[3, 1], hspace=0.06)
ax2 = fig3.add_subplot(gs3[0])
ax3 = fig3.add_subplot(gs3[1], sharex=ax2)

cumulative_3 = {}

for label in plot_order:
    st = styles[label]
    merged = data_results[label]
    _, y_vals, y_errs = compute_cumulative(
        merged['bins_ptj'], merged['fig3_sumw'], merged['fig3_sumw2'], merged['norm_fig3']
    )
    cumulative_3[label] = (y_vals, y_errs)
    ax2.step(PT_MIN_ARR, y_vals, where='mid', color=st['c'],
             ls=st['ls'], lw=1.6, label=label)
    ax2.errorbar(PT_MIN_ARR[::skip], y_vals[::skip], yerr=y_errs[::skip],
                 fmt=st['fmt'], color=st['c'], mfc=st['mfc'], mec=st['mec'],
                 ls='none', capsize=0, markersize=4)

ax2.set_ylabel(r"$\langle n(p_{T,j}^{\rm min})\rangle_{C_Z}$", fontsize=13)
ax2.set_xscale('log')
ax2.set_yscale('log')
ax2.set_xlim(2, 60)
ax2.set_ylim(1e-5, 10)
ax2.grid(True, which='both', alpha=0.2)
ax2.legend(frameon=False, fontsize=8, loc='lower left')
ax2.tick_params(labelbottom=False)
ax2.text(0.05, 0.42,
         common_muon + "\n" + r"$p_T^Z < 2$ GeV, $|y_j| < 2$" + "\nAnti-$k_t$ R=0.4",
         transform=ax2.transAxes, fontsize=11, va='top')

# --- MPI fraction para cada gerador ---
for gen_tag, c, ls, mk in [
    ("POWHEG+Pythia8", '#333333', '-',  's'),
    ("Pythia8",         '#8e44ad', '--', 'o'),
]:
    cum_on  = cumulative_3[f"{gen_tag}, MPI On"][0]
    err_on  = cumulative_3[f"{gen_tag}, MPI On"][1]
    cum_off = cumulative_3[f"{gen_tag}, MPI Off"][0]
    err_off = cumulative_3[f"{gen_tag}, MPI Off"][1]
    purity, purity_err = compute_purity(cum_on, err_on, cum_off, err_off)
    ax3.plot(PT_MIN_ARR, purity, color=c, ls=ls, lw=1.6, label=gen_tag)
    ax3.errorbar(PT_MIN_ARR[::skip], purity[::skip], yerr=purity_err[::skip],
                 fmt=mk, color=c, mfc='white' if ls == '--' else c,
                 mec=c, ls='none', capsize=0, markersize=4)

ax3.set_xlabel(r"$p_{T,j}^{\rm min}$ [GeV]", fontsize=13)
ax3.set_ylabel("MPI fraction", fontsize=10)
ax3.set_ylim(0, 1)
ax3.xaxis.set_major_locator(FixedLocator([2, 3, 5, 10, 20, 30, 40, 50, 60]))
ax3.xaxis.set_major_formatter(ScalarFormatter())
ax3.ticklabel_format(axis='x', style='plain')
ax3.grid(True, which='both', alpha=0.2)
ax3.legend(frameon=False, fontsize=9, loc='best')

fig3.tight_layout()
savefig(fig3, "PYPH_Zj_Fig3_Cumulative.png")

# =============================================================================
# FIG 4 : r_15/2 para ambos os geradores
# =============================================================================
fig4 = plt.figure(figsize=(7.5, 6))
ax4 = fig4.add_subplot(111)

for gen_tag, c, ls, mk in [
    ("POWHEG+Pythia8", '#8e44ad', '-',  'D'),
    ("Pythia8",         '#16a085', '--', 'o'),
]:
    m_on  = data_results[f"{gen_tag}, MPI On"]
    m_off = data_results[f"{gen_tag}, MPI Off"]

    _, y4_on,  err4_on  = compute_cumulative(
        m_on['bins_ptj'],  m_on['fig4_sumw'],  m_on['fig4_sumw2'],  m_on['norm_fig4'])
    _, y4_off, err4_off = compute_cumulative(
        m_off['bins_ptj'], m_off['fig4_sumw'], m_off['fig4_sumw2'], m_off['norm_fig4'])

    pure_15    = y4_on - y4_off
    err_pure_15 = np.sqrt(err4_on**2 + err4_off**2)

    cum_on  = cumulative_3[f"{gen_tag}, MPI On"][0]
    err_on  = cumulative_3[f"{gen_tag}, MPI On"][1]
    cum_off = cumulative_3[f"{gen_tag}, MPI Off"][0]
    err_off = cumulative_3[f"{gen_tag}, MPI Off"][1]
    pure_2     = cum_on - cum_off
    err_pure_2 = np.sqrt(err_on**2 + err_off**2)

    r15_2     = np.full_like(pure_2, np.nan)
    err_r15_2 = np.full_like(pure_2, np.nan)
    mask_r    = pure_2 > 0
    r15_2[mask_r] = pure_15[mask_r] / pure_2[mask_r]
    with np.errstate(invalid='ignore', divide='ignore'):
        err_r15_2[mask_r] = np.abs(r15_2[mask_r]) * np.sqrt(
            (err_pure_15[mask_r] / pure_15[mask_r])**2 +
            (err_pure_2[mask_r] / pure_2[mask_r])**2
        )

    lbl = r"$r_{15/2}$ " + gen_tag
    ax4.plot(PT_MIN_ARR, r15_2, color=c, ls=ls, lw=2.0, label=lbl)
    ax4.errorbar(PT_MIN_ARR[::skip], r15_2[::skip], yerr=err_r15_2[::skip],
                 fmt=mk, color=c, mfc='white' if ls == '--' else c,
                 mec=c, ls='none')

ax4.axhline(1.0, color='k', linestyle=':', alpha=0.6,
            label="Pocket Formula")

ax4.set_xlabel(r"$p_{T,j}^{\rm min}$ [GeV]", fontsize=13)
ax4.set_ylabel(r"$r_{15/2}$", fontsize=13)
ax4.set_xlim(20, 60)
ax4.xaxis.set_major_locator(MultipleLocator(5))
ax4.xaxis.set_minor_locator(MultipleLocator(1))
ax4.set_ylim(0, 2.0)
ax4.yaxis.set_major_locator(MultipleLocator(0.25))
ax4.yaxis.set_minor_locator(MultipleLocator(0.05))
ax4.grid(True, which='both', alpha=0.2)
ax4.legend(frameon=False, loc='upper right', fontsize=9)
ax4.text(0.05, 0.95,
         r"$66 < M_{\mu\mu} < 116$ GeV" + "\n"
         r"$p_T^\mu > 27$ GeV, $|\eta^\mu| < 2.5$" + "\n"
         r"Anti-$k_t$ R=0.4, $|y_j| < 2$" + "\n"
         r"$p_T^Z < 15$ GeV (loose), $p_T^Z < 2$ GeV (tight)",
         transform=ax4.transAxes, fontsize=9, va='top',
         bbox=dict(boxstyle="round,pad=0.3", edgecolor="gray",
                   facecolor="white", alpha=0.8))

fig4.tight_layout()
savefig(fig4, "PYPH_Zj_Fig4_r15_2.png")

# =============================================================================
# FIG 5 : DeltaPhi (densidade de probabilidade) - 4 configuracoes
# =============================================================================
fig5 = plt.figure(figsize=(7.5, 6))
ax5 = fig5.add_subplot(111)

bins_dphi    = m_pp_on['bins_dphi']
centers_dphi = (bins_dphi[:-1] + bins_dphi[1:]) / 2
bw_dphi      = np.diff(bins_dphi)

for label in plot_order:
    st = styles[label]
    h  = data_results[label]['fig5_sumw']
    if np.sum(h) <= 0:
        continue
    nrm = np.sum(h * bw_dphi)
    y   = h / nrm
    ax5.step(centers_dphi, y, where='mid', color=st['c'],
             ls=st['ls'], lw=2.0, label=label)

ax5.set_xlabel(r"$\Delta\phi_{12}$", fontsize=13)
ax5.set_ylabel("Probability Density", fontsize=13)
ax5.set_xlim(0, np.pi)
ax5.set_ylim(bottom=0)
ax5.set_xticks([0, np.pi/4, np.pi/2, 3*np.pi/4, np.pi])
ax5.set_xticklabels(['0', r'$\pi/4$', r'$\pi/2$', r'$3\pi/4$', r'$\pi$'])
ax5.grid(True, alpha=0.2)
ax5.legend(frameon=False, loc='upper left', fontsize=9)
ax5.text(0.48, 0.52,
         r"$66 < M_{\mu\mu} < 116$ GeV" + "\n"
         r"$p_T^\mu > 27$ GeV, $|\eta^\mu| < 2.5$" + "\n"
         r"$p_T^Z < 2$ GeV" + "\n"
         r"Track-jets (Anti-$k_t$ R=0.4, $|\eta| < 2.4$)" + "\n"
         r"Tracks $p_T > 0.5$ GeV" + "\n"
         r"$\sqrt{p_{T1}p_{T2}} > 5.85$ GeV, $p_{T2} > 0.6 p_{T1}$",
         transform=ax5.transAxes, fontsize=9, va='bottom', ha='right',
         bbox=dict(boxstyle="round,pad=0.3", edgecolor="gray",
                   facecolor="white", alpha=0.8))
fig5.tight_layout()
savefig(fig5, "PYPH_Zj_Fig5_DeltaPhi.png")

# =============================================================================
# FIG 6 : stacked DeltaPhi por classe HS (grade 2x2)
#   rows   = MPI On (topo) / MPI Off (base)
#   cols   = POWHEG+Pythia8 (esq) / Pythia8 alone (dir)
# =============================================================================
LABELS_HS = ["",
             r"1HS  [$HS_{j_1}\!=\!HS_{j_2}\!=\!HS_Z$]",
             r"2HS  [$HS_{j_1}\!=\!HS_{j_2}\!\neq\!HS_Z$]",
             r"2HS  [rest]",
             r"3HS  [all differ]"]
COLORS_HS = ["none", "black", "#E8794F", "#F5B971", "#6BB5A8"]

def plot_stacked(ax, merged, title, use_highpt=False, norm_by_self=False):
    bins = merged['bins_dphi']
    ctr  = 0.5 * (bins[:-1] + bins[1:])
    bw   = bins[1] - bins[0]

    if use_highpt:
        h = merged['fig5_cls_sumw_highpt']
    else:
        h = merged['fig5_cls_sumw']

    if norm_by_self:
        nrm = h[1:].sum()
    else:
        nrm = merged['norm_fig3']
    if nrm <= 0:
        nrm = 1.0

    bottom = np.zeros(len(ctr))
    for cls in [1, 2, 3, 4]:
        y = h[cls] / (nrm * bw)
        ax.bar(ctr, y, width=bw, bottom=bottom,
               color=COLORS_HS[cls], edgecolor="black", linewidth=0.5,
               label=LABELS_HS[cls])
        bottom += y

    ax.set_xlim(0, np.pi)
    ax.set_xticks([0, np.pi/4, np.pi/2, 3*np.pi/4, np.pi])
    ax.set_xticklabels(["0", r"$\pi/4$", r"$\pi/2$", r"$3\pi/4$", r"$\pi$"])
    ax.set_title(title, fontsize=11)
    ax.grid(True, alpha=0.15)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8, loc='upper left', frameon=True)

fig6, axes6 = plt.subplots(2, 2, figsize=(14, 10),
                           sharex=True, sharey='row')

plot_stacked(axes6[0, 0], m_pp_on,  "POWHEG+Pythia8 - MPI On")
plot_stacked(axes6[0, 1], m_p8_on,  "Pythia8 alone - MPI On")
plot_stacked(axes6[1, 0], m_pp_off, "POWHEG+Pythia8 - MPI Off")
plot_stacked(axes6[1, 1], m_p8_off, "Pythia8 alone - MPI Off")

for ax in axes6[:, 0]:
    ax.set_ylabel(r"$1/\sigma_{p_T^Z}\ d\sigma/d\Delta\phi_{12}$", fontsize=12)
for ax in axes6[1, :]:
    ax.set_xlabel(r"$\Delta\phi_{12}$", fontsize=13)

fig6.suptitle(
    r"$p_T^Z < 2$ GeV - track-jets (Anti-$k_t$ R=0.4), "
    r"$\sqrt{p_{T1}p_{T2}} > 5.85$ GeV, $p_{T2} > 0.6 p_{T1}$",
    fontsize=12
)
fig6.tight_layout(rect=[0, 0, 1, 0.96])
savefig(fig6, "PYPH_Zj_Fig6_PRL_stacked.png")

# =============================================================================
# FIG 7 : mesma coisa mas com corte high-pT (pT2 > 15 GeV)
# =============================================================================
fig7, axes7 = plt.subplots(2, 2, figsize=(14, 10),
                           sharex=True, sharey='row')

plot_stacked(axes7[0, 0], m_pp_on,  "POWHEG+Pythia8 - MPI On (high-$p_T$)",
             use_highpt=True, norm_by_self=True)
plot_stacked(axes7[0, 1], m_p8_on,  "Pythia8 alone - MPI On (high-$p_T$)",
             use_highpt=True, norm_by_self=True)
plot_stacked(axes7[1, 0], m_pp_off, "POWHEG+Pythia8 - MPI Off (high-$p_T$)",
             use_highpt=True, norm_by_self=True)
plot_stacked(axes7[1, 1], m_p8_off, "Pythia8 alone - MPI Off (high-$p_T$)",
             use_highpt=True, norm_by_self=True)

for ax in axes7[:, 0]:
    ax.set_ylabel("Normalized (arb. units)", fontsize=12)
for ax in axes7[1, :]:
    ax.set_xlabel(r"$\Delta\phi_{12}$", fontsize=13)

fig7.suptitle(
    r"$p_T^Z < 2$ GeV, $p_{T2} > 15$ GeV (high-$p_T$ selection)",
    fontsize=12
)
fig7.tight_layout(rect=[0, 0, 1, 0.96])
savefig(fig7, "PYPH_Zj_Fig7_PRL_stacked_highpt.png")

print("\nTodos os plots gerados com sucesso em:")
print(f"  {OUT_DIR}")
