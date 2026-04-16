import pyhepmc
import fastjet as fj
import vector
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.ticker import FixedLocator, ScalarFormatter

vector.register_awkward()

# =============================================================================
# CONFIGURATION — PRL 132, 041901 (2024)
# =============================================================================

# Dedicated PRL folder (generated with prl_mpi.cc, Monash tune)
EOS_BASE  = "/eos/cms/store/group/phys_smp/ec/mgeralde/MPI/Data/MC_MPI/Pythia8/prd"
FILES_ON  = [f"{EOS_BASE}/on/200k_prd_mpi_on_{i}.hepmc"  for i in range(10)]
FILES_OFF = [f"{EOS_BASE}/off/200k_prd_mpi_off_{i}.hepmc" for i in range(10)]


FILES = {"MPI On": FILES_ON, "MPI Off": FILES_OFF}

# Kinematic cuts (PRL)
Z_MASS_WINDOW = (66.0, 116.0)   # GeV
MUON_PT_MIN   = 27.0            # GeV
MUON_ETA_MAX  = 2.5
CZ_CUT        = 2.0             # GeV — tight cut from PRL

# Jet parameters
JET_ETA_MAX   = 2.0             # |y_j| < 2

# Radii
JET_R_FIG2 = 0.7   # Fig 2: all particles
JET_R_FIG3 = 0.4   # Fig 3 and Fig 5: charged-track jets

# Track cuts for charged-track jets (Figs 3 and 5)
TRACK_PT_MIN  = 0.5   # GeV
TRACK_ETA_MAX = 2.4

# Fig 5: product and ratio cuts for dijet selection
# product cut: sqrt(pT1 * pT2) > 9 * f_chg  with f_chg = 0.65
F_CHG          = 0.65
PRODUCT_CUT    = 9.0 * F_CHG   # ~ 5.85 GeV
RATIO_CUT      = 0.6            # pT2 > 0.6 * pT1

# Neutrinos
NEUTRINO_PIDS = {12, -12, 14, -14, 16, -16}

# Charged stable particles (for charged-track jets)
CHARGED_STABLE_PIDS = {
    11, -11, 13, -13,
    211, -211, 321, -321, 2212, -2212,
    3222, -3222, 3112, -3112, 3312, -3312, 3334, -3334,
}

def is_charged_stable(pid):
    return abs(pid) in CHARGED_STABLE_PIDS


# =============================================================================
# JET AND AREA DEFINITIONS
# =============================================================================
area_def    = fj.AreaDefinition(fj.active_area_explicit_ghosts,
                                fj.GhostedAreaSpec(5.0))
jet_def_r07 = fj.JetDefinition(fj.antikt_algorithm, JET_R_FIG2)
jet_def_r04 = fj.JetDefinition(fj.antikt_algorithm, JET_R_FIG3)
jet_def_rho = fj.JetDefinition(fj.kt_algorithm, 0.4)

# rho: rapidity |y| < 4, excluding the 2 hardest jets
# This prevents the signal from contaminating the background estimate
# in events with few hard jets (pT^Z < 2 GeV regime).
selector_rho_base    = fj.SelectorAbsRapMax(4.0)
selector_excl_hard2  = ~fj.SelectorNHardest(2)


def calc_rho(pj_inputs):
    """Estimate rho excluding the 2 hardest jets."""
    if not pj_inputs:
        return 0.0
    cs   = fj.ClusterSequenceArea(pj_inputs, jet_def_rho, area_def)
    jets = (selector_rho_base * selector_excl_hard2)(cs.inclusive_jets())
    if not jets:
        return 0.0
    rhos = [j.pt() / j.area() for j in jets if j.area() > 0]
    return float(np.median(rhos)) if rhos else 0.0


# =============================================================================
# MAIN ANALYSIS
# =============================================================================
def analyze_prl(filenames):
    """
    Returns data for the three PRL figures:

    fig2  — <leading_jet_pT> vs pT_Z   (R=0.7, all particles)
    fig3  — cumulative jet spectrum      (R=0.4, charged-track jets)
    fig5  — |Dphi_12| distribution       (R=0.4, charged-track jets,
                                           product + ratio cuts)
    """
    if isinstance(filenames, str):
        filenames = [filenames]

    data_fig2        = []   # (pT_Z, lead_pt_corr, w)
    data_fig3        = []   # (jet_pt_corr, w)
    data_fig5        = []   # (|Dphi12|, w)
    sum_w_cut        = 0.0  # sum of event weights with pT_Z < CZ

    for filename in filenames:
        print(f"  Reading: {filename}")
        with pyhepmc.open(filename) as f:
            for event in f:
                w = event.weights[0] if event.weights else 1.0

                # --- Muon selection ---
                muons = []
                for p in event.particles:
                    if p.status == 1 and abs(p.pid) == 13:
                        v = vector.obj(px=p.momentum.px, py=p.momentum.py,
                                       pz=p.momentum.pz, E=p.momentum.e)
                        if v.pt > MUON_PT_MIN and abs(v.eta) < MUON_ETA_MAX:
                            muons.append({'vec': v, 'pid': p.pid, 'id': p.id})

                if len(muons) < 2:
                    continue
                muons.sort(key=lambda x: x['vec'].pt, reverse=True)
                m1, m2 = muons[0], muons[1]
                if m1['pid'] + m2['pid'] != 0:
                    continue

                z_vec = m1['vec'] + m2['vec']
                if not (Z_MASS_WINDOW[0] < z_vec.mass < Z_MASS_WINDOW[1]):
                    continue

                z_ids = {m1['id'], m2['id']}

                # ==============================================================
                # FIG 2: R=0.7, ALL stable particles (no track filter)
                # PRL uses all particles to expose MPI dynamics
                # without experimental tracker limitations.
                # ==============================================================
                pj_all = []
                for p in event.particles:
                    if p.status == 1 and p.id not in z_ids:
                        if abs(p.pid) in NEUTRINO_PIDS:
                            continue
                        pj_all.append(fj.PseudoJet(
                            p.momentum.px, p.momentum.py,
                            p.momentum.pz, p.momentum.e))

                rho = calc_rho(pj_all)

                lead_pt_corr = 0.0
                if pj_all:
                    cs_r07 = fj.ClusterSequenceArea(pj_all, jet_def_r07,
                                                    area_def)
                    jets_r07 = sorted(cs_r07.inclusive_jets(),
                                      key=lambda j: j.pt(), reverse=True)
                    if jets_r07:
                        j = jets_r07[0]
                        lead_pt_corr = max(0.0, j.pt() - rho * j.area())

                # All valid events go into fig2
                data_fig2.append((z_vec.pt, lead_pt_corr, w))

                # ==============================================================
                # FIG 3 and FIG 5: pT_Z < CZ_CUT
                # R=0.4, CHARGED-TRACK jets with pT_track > 0.5 GeV, |eta| < 2.4
                # ==============================================================
                if z_vec.pt >= CZ_CUT:
                    continue

                sum_w_cut += w

                # Build track inputs
                pj_tracks = []
                for p in event.particles:
                    if p.status == 1 and p.id not in z_ids:
                        if not is_charged_stable(p.pid):
                            continue
                        v_tr = vector.obj(px=p.momentum.px, py=p.momentum.py,
                                          pz=p.momentum.pz, E=p.momentum.e)
                        if v_tr.pt < TRACK_PT_MIN:
                            continue
                        if abs(v_tr.eta) > TRACK_ETA_MAX:
                            continue
                        pj_tracks.append(fj.PseudoJet(
                            p.momentum.px, p.momentum.py,
                            p.momentum.pz, p.momentum.e))

                if not pj_tracks:
                    continue

                cs_r04  = fj.ClusterSequenceArea(pj_tracks, jet_def_r04,
                                                 area_def)
                # All jets within acceptance (no threshold)
                jets_r04 = sorted(
                    [j for j in cs_r04.inclusive_jets()
                     if abs(j.rap()) < JET_ETA_MAX],
                    key=lambda j: j.pt(), reverse=True)

                # Fig 3: cumulative spectrum — store corrected pT of each jet
                for j in jets_r04:
                    pt_corr = max(0.0, j.pt() - rho * j.area())
                    data_fig3.append((pt_corr, w))

                # Fig 5: |Dphi12| with product cut and ratio cut
                if len(jets_r04) >= 2:
                    j1, j2 = jets_r04[0], jets_r04[1]
                    pt1 = max(0.0, j1.pt() - rho * j1.area())
                    pt2 = max(0.0, j2.pt() - rho * j2.area())

                    # product cut: sqrt(pT1 * pT2) > 9 * f_chg
                    if np.sqrt(pt1 * pt2) < PRODUCT_CUT:
                        continue
                    # ratio cut: pT2 > 0.6 * pT1
                    if pt2 < RATIO_CUT * pt1:
                        continue

                    dphi = abs(j1.phi() - j2.phi())
                    if dphi > np.pi:
                        dphi = 2 * np.pi - dphi
                    data_fig5.append((dphi, w))

    return {
        'fig2':      np.array(data_fig2)  if data_fig2  else np.empty((0, 3)),
        'fig3':      np.array(data_fig3)  if data_fig3  else np.empty((0, 2)),
        'fig5':      np.array(data_fig5)  if data_fig5  else np.empty((0, 2)),
        'norm_fig3': sum_w_cut,
    }


# =============================================================================
# EXECUTION
# =============================================================================
print("========== Processing MPI ON ==========")
res_on  = analyze_prl(FILES_ON)

print("\n========== Processing MPI OFF ==========")
res_off = analyze_prl(FILES_OFF)

for label, res in [("MPI On", res_on), ("MPI Off", res_off)]:
    print(f"{label}: fig2={len(res['fig2'])} events, "
          f"fig3={len(res['fig3'])} jets, "
          f"fig5={len(res['fig5'])} events, "
          f"norm={res['norm_fig3']:.1f}")

data_results = {"MPI On": res_on, "MPI Off": res_off}


# =============================================================================
# PLOTTING — 3 panels: Fig 2, Fig 3, Fig 5
# =============================================================================
plt.rcParams.update({'font.size': 10, 'font.family': 'serif'})

fig = plt.figure(figsize=(20, 6))
gs  = gridspec.GridSpec(1, 3, width_ratios=[1, 1, 1], wspace=0.30)

styles = {
    "MPI On":  {'c': '#c0392b', 'fmt': 'o'},
    "MPI Off": {'c': '#2980b9', 'fmt': '^'},
}

common_muon = (
    r"$66 < M_{\mu\mu} < 116$ GeV" + "\n"
    r"$p_T^\mu > 27$ GeV, $|\eta^\mu| < 2.5$"
)

# --------------------------------------------------------------------------
# Fig 2 — <leading_jet_pT> vs pT_Z profile
# --------------------------------------------------------------------------
ax1 = plt.subplot(gs[0])
bins_ptz = np.linspace(0, 35, 36)   # 1 GeV bins

for label, res in data_results.items():
    d = res['fig2']
    if len(d) == 0:
        continue
    ptz, ptj, w = d[:, 0], d[:, 1], d[:, 2]
    style = styles[label]

    means, errs, centers = [], [], []
    for i in range(len(bins_ptz) - 1):
        mask = (ptz >= bins_ptz[i]) & (ptz < bins_ptz[i + 1])
        if not np.any(mask):
            continue
        wb  = w[mask]
        pjb = ptj[mask]
        sw  = np.sum(wb)
        if sw <= 0:
            continue
        avg  = np.average(pjb, weights=wb)
        var  = np.average((pjb - avg)**2, weights=wb)
        neff = sw**2 / np.sum(wb**2) if np.sum(wb**2) > 0 else 1.0
        sem  = np.sqrt(var / neff) if neff > 0 else 0.0
        means.append(avg)
        errs.append(sem)
        centers.append((bins_ptz[i] + bins_ptz[i + 1]) / 2)

    if not means:
        continue
    ax1.errorbar(centers, means, yerr=errs,
                 fmt=style['fmt'], color=style['c'],
                 label=label, capsize=3, markersize=5)
    ax1.plot(centers, means, color=style['c'], lw=1, alpha=0.5)

ax1.plot([0, 35], [0, 35], 'k--', alpha=0.3,
         label=r"$\langle p_{T,j}\rangle = p_T^Z$")
ax1.set_xlabel(r"$p_T^Z$ [GeV]", fontsize=12)
ax1.set_ylabel(r"$\langle p_{T,j}^{\rm lead}\rangle$ [GeV]", fontsize=12)
ax1.set_title(
    r"PYTHIA8 (Monash)    pp $\rightarrow$ $\mu^+\mu^-$    $\sqrt{s}=13$ TeV",
    fontsize=10, loc='center')
ax1.set_xlim(0, 35)
ax1.set_ylim(0, 35)
ax1.grid(True, alpha=0.2)
ax1.legend(frameon=False, fontsize=10)
ax1.text(0.6, 0.05, common_muon + "\n" + r"Anti-$k_T$ $R=0.7$",
         transform=ax1.transAxes, fontsize=9,
         verticalalignment='top')

# --------------------------------------------------------------------------
# Fig 3 — cumulative jet spectrum: <n(pT^min)> vs pT^min
# Normalization: divide by the NUMBER OF EVENTS with pT_Z < CZ (sum_w_cut)
# The x-axis is a dense array of pT^min values (no binning on x)
# --------------------------------------------------------------------------
ax2 = plt.subplot(gs[1])
pt_min_arr = np.logspace(np.log10(2), np.log10(60), 100)

for label, res in data_results.items():
    d    = res['fig3']
    norm = res['norm_fig3']
    if len(d) == 0 or norm <= 0:
        print(f"  WARNING Fig3: no data for {label}")
        continue
    pt_jets = d[:, 0]
    w_jets  = d[:, 1]
    style   = styles[label]

    y_vals, y_errs = [], []
    for pt_min in pt_min_arr:
        mask = pt_jets > pt_min
        if np.any(mask):
            ws   = w_jets[mask]
            yv   = float(np.sum(ws)) / norm
            ye   = float(np.sqrt(np.sum(ws**2))) / norm
        else:
            yv, ye = 0.0, 0.0
        y_vals.append(yv)
        y_errs.append(ye)

    y_vals = np.array(y_vals)
    y_errs = np.array(y_errs)

    ax2.step(pt_min_arr, y_vals, where='mid',
             color=style['c'], lw=1.5, label=label)
    skip = 10
    ax2.errorbar(pt_min_arr[::skip], y_vals[::skip], yerr=y_errs[::skip],
                 fmt=style['fmt'], color=style['c'],
                 capsize=0, markersize=4)

ax2.set_xlabel(r"$p_{T,j}^{\rm min}$ [GeV]", fontsize=12)
ax2.set_ylabel(r"$\langle n(p_{T,j}^{\rm min})\rangle_{C_Z}$", fontsize=12)
ax2.set_title(
    r"PYTHIA8 (Monash)    pp $\rightarrow$ $\mu^+\mu^-$    $\sqrt{s}=13$ TeV",
    fontsize=10, loc='center')
ax2.set_xscale('log')
ax2.set_yscale('log')
ax2.set_xlim(2, 60)
ax2.set_ylim(1e-4, 10)
xticks = [2, 3, 5, 10, 20, 30, 40, 50, 60]
ax2.xaxis.set_major_locator(FixedLocator(xticks))
ax2.xaxis.set_major_formatter(ScalarFormatter())
ax2.ticklabel_format(axis='x', style='plain')
ax2.grid(True, which='both', alpha=0.2)
ax2.legend(frameon=False, fontsize=10)
ax2.text(0.05, 0.05,
         common_muon + "\n"
         + r"$p_T^Z < 2$ GeV, $|y_j| < 2$" + "\n"
         + r"Anti-$k_T$ $R=0.4$" + "\n"
         + r"$p_T^{\rm track}>0.5$ GeV, $|\eta^{\rm track}|<2.4$" + "\n"
         ,
         transform=ax2.transAxes, fontsize=8,
         verticalalignment='top')

# --------------------------------------------------------------------------
# Fig 5 — |Dphi_12| distribution between the two leading jets
# 2HS signal (peak at pi) and 3HS signal (flat plateau)
# Cuts: product cut sqrt(pT1*pT2) > 9*f_chg and ratio cut pT2 > 0.6*pT1
# --------------------------------------------------------------------------
ax3 = plt.subplot(gs[2])
bins_dphi = np.linspace(0, np.pi, 13)   # 12 bins from 0 to pi

for label, res in data_results.items():
    d    = res['fig5']
    norm = res['norm_fig3']   
    if len(d) == 0 or norm <= 0:
        print(f"  WARNING Fig5: no data for {label}")
        continue
    dphi  = d[:, 0]
    w_ev  = d[:, 1]
    style = styles[label]

    counts,   _  = np.histogram(dphi, bins=bins_dphi, weights=w_ev)
    counts_w2, _ = np.histogram(dphi, bins=bins_dphi, weights=w_ev**2)
    bin_w    = bins_dphi[1] - bins_dphi[0]

    # Normalization: (1/sigma_{CZ}) * d sigma / d(Dphi)
    norm_counts = counts    / norm / bin_w
    norm_errs   = np.sqrt(counts_w2) / norm / bin_w
    centers     = (bins_dphi[:-1] + bins_dphi[1:]) / 2

    ax3.errorbar(centers, norm_counts, yerr=norm_errs,
                 fmt=style['fmt'], color=style['c'],
                 label=label, capsize=3, markersize=5)
    ax3.step(bins_dphi, np.append(norm_counts, norm_counts[-1]),
             where='post', color=style['c'], lw=1.2)

ax3.set_xlabel(r"$|\Delta\phi_{12}|$ [rad]", fontsize=12)
ax3.set_ylabel(r"$\frac{1}{\sigma_{C_Z}}\frac{d\sigma}{d|\Delta\phi_{12}|}$",
               fontsize=12)
ax3.set_title(
    r"PYTHIA8 (Monash)    pp $\rightarrow$ $\mu^+\mu^-$    $\sqrt{s}=13$ TeV",
    fontsize=10, loc='center')
ax3.set_xlim(0, np.pi)
ax3.set_xticks([0, np.pi/4, np.pi/2, 3*np.pi/4, np.pi])
ax3.set_xticklabels([r"$0$", r"$\pi/4$", r"$\pi/2$", r"$3\pi/4$", r"$\pi$"])
ax3.grid(True, alpha=0.2)
ax3.legend(frameon=False, fontsize=10)
ax3.text(0.04, 0.85,
         common_muon + "\n"
         + r"$p_T^Z < 2$ GeV, $|y_j| < 2$" + "\n"
         + r"$\sqrt{p_{T1}p_{T2}} > 9f_{\rm chg}$ GeV" + "\n"
         + r"$p_{T2} > 0.6\,p_{T1}$" + "\n"
         + r"Anti-$k_T$ $R=0.4$",
         transform=ax3.transAxes, fontsize=8,
         verticalalignment='top')

plt.tight_layout()
OUTPUT = "Zjets_lowPtZ2GeV_highPurityMPI_ONxOFF_PRL.png"
plt.savefig(OUTPUT, dpi=200, bbox_inches='tight')
print(f"\nPlot saved: {OUTPUT}")