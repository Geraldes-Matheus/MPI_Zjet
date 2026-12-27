import pyhepmc
import fastjet as fj
import vector
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import gridspec
import os

vector.register_awkward()


def check_files(file_list, label):
    print(f"\nChecking files ({label})...")
    missing = []
    for f in file_list:
        if not os.path.isfile(f):
            print(f"  MISSING: {f}")
            missing.append(f)
        else:
            print(f"  OK: {f}")
    if missing:
        raise FileNotFoundError(f"{len(missing)} files missing in {label}")


# =============================================================================
# PARAMETERS  —  PRD 93, 054019
# =============================================================================
EOS_BASE  = "/eos/cms/store/group/phys_smp/ec/mgeralde/MPI/Data/MC_MPI/Pythia8/prd"
FILES_ON  = [f"{EOS_BASE}/on/zjets_pp13TeV_pythia8_mpiON_lowPtZ10GeV_v1_job{i}.hepmc"  for i in range(100)]
FILES_OFF = [f"{EOS_BASE}/off/zjets_pp13TeV_pythia8_mpiOFF_lowPtZ10GeV_v1_job{i}.hepmc" for i in range(100)]

# Muon and Z mass selection
Z_MASS_WINDOW = (60.0, 120.0)   # GeV/c^2
MUON_PT_MIN   = 20.0            # GeV/c
MUON_ETA_MAX  = 2.5

# Jet selection
JET_PT_MIN  = 20.0              # GeV/c  — final jet cut
JET_ETA_MAX = 2.0               # |eta_jet| < 2.0
JET_R       = 0.5               # anti-kt R=0.5  (PRD Sec. II B)

# MPI-enhanced cut
Z_PT_CUT = 10.0                 # GeV/c

# Inputs for jet clustering: only CHARGED particles with |eta| < 2.
CHARGED_STABLE_PIDS = {
    11, -11,          # e+/e-
    13, -13,          # mu+/mu-  (non-Z)
    211, -211,        # pi+/pi-
    321, -321,        # K+/K-
    2212, -2212,      # p/pbar
    3222, -3222,      # Sigma+/Sigma-
    3112, -3112,      # Sigma-/Sigma+
    3312, -3312,      # Xi-/Xi+
    3334, -3334,      # Omega-/Omega+
}

# Neutrinos: always exclude (invisible)
NEUTRINO_PIDS = {12, -12, 14, -14, 16, -16}

def is_charged_stable(pid):
    return abs(pid) in CHARGED_STABLE_PIDS


# =============================================================================
# EVENT ANALYSIS
# =============================================================================
def analyze_zjets_prd(filename):
    """
    Processes a HepMC file and returns the observables from PRD 93, 054019.

    Inputs for clustering (PRD Sec. II B):
      - Only charged stable particles (CHARGED_STABLE_PIDS)
      - |particle_eta| < 2  (tracker acceptance)
      - No minimum particle pT cut
      - Exclude Z muons and neutrinos

    Jet algorithm: anti-kt R=0.5
    Jet cut: pT^jet > 20 GeV/c, |eta_jet| < 2.0
    """
    print(f"  Reading: {filename}")

    res = {
        'inclusive': {'multiplicity': [], 'delta_pt_rel': [], 'delta_s': []},
        'enhanced':  {'multiplicity': [], 'delta_pt_rel': [], 'delta_s': []}
    }

    jet_def = fj.JetDefinition(fj.antikt_algorithm, JET_R)

    with pyhepmc.open(filename) as f:
        for event in f:
            w = event.weights[0] if event.weights else 1.0

            # ------------------------------------------------------------------
            # 1. Muon selection
            # ------------------------------------------------------------------
            muon_cands = []
            for p in event.particles:
                if p.status == 1 and abs(p.pid) == 13:
                    v = vector.obj(px=p.momentum.px, py=p.momentum.py,
                                   pz=p.momentum.pz, E=p.momentum.e)
                    if v.pt > MUON_PT_MIN and abs(v.eta) < MUON_ETA_MAX:
                        muon_cands.append({'vec': v, 'pid': p.pid, 'id': p.id})

            if len(muon_cands) != 2:
                continue
            if muon_cands[0]['pid'] + muon_cands[1]['pid'] != 0:
                continue

            muon_cands.sort(key=lambda x: x['vec'].pt, reverse=True)
            m1, m2    = muon_cands[0]['vec'], muon_cands[1]['vec']
            z_mu_ids  = {muon_cands[0]['id'], muon_cands[1]['id']}
            z_boson   = m1 + m2

            if not (Z_MASS_WINDOW[0] <= z_boson.mass <= Z_MASS_WINDOW[1]):
                continue

            # ------------------------------------------------------------------
            # 2. Inputs for clustering
            #    PRD: only CHARGED particles with |eta| < 2
            #    (no minimum particle pT cut — only applied to jets)
            # ------------------------------------------------------------------
            pj_parts = []
            for p in event.particles:
                if p.status != 1:
                    continue
                if p.id in z_mu_ids:
                    continue                  # remove Z muons
                if abs(p.pid) in NEUTRINO_PIDS:
                    continue                  # remove neutrinos
                if not is_charged_stable(p.pid):
                    continue                  # keep only charged particles

                v_p = vector.obj(px=p.momentum.px, py=p.momentum.py,
                                 pz=p.momentum.pz, E=p.momentum.e)
                if abs(v_p.eta) >= 2.0:
                    continue                  # tracker acceptance: |eta| < 2

                pj_parts.append(fj.PseudoJet(
                    p.momentum.px, p.momentum.py,
                    p.momentum.pz, p.momentum.e
                ))

            # ------------------------------------------------------------------
            # 3. Clustering and jet selection
            # ------------------------------------------------------------------
            cluster = fj.ClusterSequence(pj_parts, jet_def)
            jets = sorted(
                [j for j in cluster.inclusive_jets(ptmin=JET_PT_MIN)
                 if abs(j.eta()) < JET_ETA_MAX],
                key=lambda x: x.pt(), reverse=True
            )

            # ------------------------------------------------------------------
            # 4. Correlation observables (require >= 2 jets)
            # ------------------------------------------------------------------
            dpt, ds = None, None
            if len(jets) >= 2:
                j1, j2 = jets[0], jets[1]

                # Relative Delta pT
                dpt = (np.sqrt((j1.px() + j2.px())**2 + (j1.py() + j2.py())**2)
                       / (j1.pt() + j2.pt()))

                # Delta S: angle between Z and dijet system in transverse plane
                dijet_px = j1.px() + j2.px()
                dijet_py = j1.py() + j2.py()
                dijet_pt = np.sqrt(dijet_px**2 + dijet_py**2)
                dot      = z_boson.px * dijet_px + z_boson.py * dijet_py
                mag      = z_boson.pt * dijet_pt

                # discard if Z or dijet has very low pT
                # (arccos becomes numerically unstable and returns random values)
                if mag > 1.0:
                    ds = np.arccos(np.clip(dot / mag, -1.0, 1.0))

            # ------------------------------------------------------------------
            # 5. Fill results
            # ------------------------------------------------------------------
            # Inclusive: all events with selected Z
            res['inclusive']['multiplicity'].append((len(jets), w))
            if dpt is not None:
                res['inclusive']['delta_pt_rel'].append((dpt, w))
            if ds is not None:
                res['inclusive']['delta_s'].append((ds, w))

            # Enhanced: with cut pT^Z < 10 GeV (MPI-enriched region)
            if z_boson.pt < Z_PT_CUT:
                res['enhanced']['multiplicity'].append((len(jets), w))
                if dpt is not None:
                    res['enhanced']['delta_pt_rel'].append((dpt, w))
                if ds is not None:
                    res['enhanced']['delta_s'].append((ds, w))

    return res


def merge_results(results_list):
    merged = {
        'inclusive': {'multiplicity': [], 'delta_pt_rel': [], 'delta_s': []},
        'enhanced':  {'multiplicity': [], 'delta_pt_rel': [], 'delta_s': []}
    }
    for res in results_list:
        for scenario in ['inclusive', 'enhanced']:
            for key in ['multiplicity', 'delta_pt_rel', 'delta_s']:
                merged[scenario][key].extend(res[scenario][key])
    return merged


# =============================================================================
# EXECUTION
# =============================================================================
check_files(FILES_ON,  "MPI ON")
check_files(FILES_OFF, "MPI OFF")

print("\n========== Processing MPI ON ==========")
results_on  = merge_results([analyze_zjets_prd(f) for f in FILES_ON])

print("\n========== Processing MPI OFF ==========")
results_off = merge_results([analyze_zjets_prd(f) for f in FILES_OFF])

for label, res in [("MPI ON", results_on), ("MPI OFF", results_off)]:
    n_inc = len(res['inclusive']['multiplicity'])
    n_enh = len(res['enhanced']['multiplicity'])
    n_ds  = len(res['inclusive']['delta_s'])
    print(f"{label}: {n_inc} inclusive events | {n_enh} enhanced "
          f"| {n_ds} with ΔS (pT^Z > 1 GeV and dijet > 1 GeV)")

# Datasets: Default = MPI ON, no MPI = MPI OFF
data_sets = {
    "Default": results_on,
    "no MPI":  results_off,
}


# =============================================================================
# PLOTTING  —  reproduces Figs 1, 2, 3 of PRD 93, 054019
# =============================================================================
plt.rcParams.update({'font.size': 9, 'font.family': 'serif'})

obs_keys = ['multiplicity', 'delta_pt_rel', 'delta_s']

bins_cfg = [
    np.arange(-0.5, 6.5, 1),          # jet multiplicity
    np.linspace(0, 1, 11),             # Delta pT rel
    np.linspace(0, np.pi, 11),         # Delta S
]

labels_x = [
    "Jet Multiplicity",
    r"$\Delta p_T^{\rm rel}(j1, j2)$",
    r"$\Delta S(Z,\,{\rm dijet})$ [rad]",
]

# common cuts (for inner legend)
common_cuts = (
    r"$60 < M_{\mu\mu} < 120$ GeV" + "\n"
    r"$p_T^\mu > 20$ GeV, $|\eta^\mu| < 2.5$" + "\n"
    r"$p_T^{\rm jet} > 20$ GeV, $|\eta^{\rm jet}| < 2.0$"
)

# Text positions in axes (axes fraction)
text_positions = {
    'inclusive': {
        'multiplicity': (0.05, 0.05),
        'delta_pt_rel': (0.52, 0.05),
        'delta_s':      (0.52, 0.05)
    },
    'enhanced': {
        'multiplicity': (0.52, 0.6),
        'delta_pt_rel': (0.05, 0.05),
        'delta_s':      (0.52, 0.05)
    }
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
        styles = [
            ("Default", 'black', 'o'),
            ("no MPI",  'red',   '^'),
        ]

        for label, color, fmt in styles:
            vals    = [d[0] for d in data_sets[label][scenario][key]]
            weights = [d[1] for d in data_sets[label][scenario][key]]

            if len(vals) == 0:
                print(f"  WARNING: no data for {label}/{scenario}/{key}")
                continue

            counts,    bins = np.histogram(vals, bins=bins_cfg[col_idx],
                                           weights=weights)
            counts_w2, _   = np.histogram(vals, bins=bins_cfg[col_idx],
                                           weights=np.square(weights))
            sum_w = np.sum(weights)

            norm_counts = counts    / sum_w if sum_w > 0 else counts
            norm_errors = np.sqrt(counts_w2) / sum_w if sum_w > 0 else np.zeros_like(counts)
            bin_centers = (bins[:-1] + bins[1:]) / 2

            ax_main.errorbar(bin_centers, norm_counts, yerr=norm_errors,
                             fmt=fmt, color=color, label=label,
                             markersize=4, capsize=2)
            ax_main.step(bins, np.append(norm_counts, norm_counts[-1]),
                         where='post', color=color, lw=1)

            h_counts[label] = {'values': norm_counts, 'errors': norm_errors}

        # Log scale and main panel formatting
        ax_main.set_yscale('log')
        ax_main.set_ylabel("dN/N", fontsize=15)
        ax_main.set_title(
            r"PYTHIA8(LO)    pp $\rightarrow$ Z + jets    "
            r"$\sqrt{s} = 13$ TeV",
            fontsize=11, loc='left'
        )
        ax_main.legend(frameon=False, fontsize=12)
        plt.setp(ax_main.get_xticklabels(), visible=False)
        ax_main.grid(True, which='both', axis='y', alpha=0.1)

        # Text with cuts
        text = common_cuts
        if scenario == 'enhanced':
            text += "\n" + r"$p_T^Z < 10$ GeV"
        x_txt, y_txt = text_positions[scenario][key]
        ax_main.text(x_txt, y_txt, text,
                     transform=ax_main.transAxes,
                     fontsize=9, verticalalignment='bottom')

        # Deviation panel: (no MPI - Default) / Default * 100
        if "Default" in h_counts and "no MPI" in h_counts:
            A  = h_counts["Default"]["values"]
            B  = h_counts["no MPI"]["values"]
            sA = h_counts["Default"]["errors"]
            sB = h_counts["no MPI"]["errors"]

            with np.errstate(divide='ignore', invalid='ignore'):
                deviation     = np.where(A > 0, (B - A) / A * 100, 0.0)
                deviation_err = np.where(
                    A > 0,
                    100.0 * np.sqrt((sB / A)**2 + (B * sA / A**2)**2),
                    0.0
                )

            ax_ratio.step(bins, np.append(deviation, deviation[-1]),
                          where='post', color='red', lw=1.2)
            ax_ratio.fill_between(
                bins,
                np.append(deviation - deviation_err,
                          (deviation - deviation_err)[-1]),
                np.append(deviation + deviation_err,
                          (deviation + deviation_err)[-1]),
                step='post', color='red', alpha=0.15
            )

        ax_ratio.axhline(0, color='black', linestyle='-.', lw=0.8)
        ax_ratio.set_ylabel("Dev. (%)", fontsize=9)
        ax_ratio.set_xlabel(labels_x[col_idx], fontsize=11)
        ax_ratio.set_ylim(-60, 60)
        ax_ratio.grid(True, alpha=0.3)

OUTPUT_PLOT = "Zjets_MPIobs_ONxOFF_PRD.png"
plt.tight_layout()
plt.savefig(OUTPUT_PLOT, dpi=200, bbox_inches='tight')
print(f"\nPlot saved: {OUTPUT_PLOT}")