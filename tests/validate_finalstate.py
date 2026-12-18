#!/usr/bin/env python3
"""
validate_finalstate.py
======================
Compares two sets of HepMC files (full vs. only-final) in terms of final-state particles
for Z+jets analysis.

Usage:
    python3 validate_finalstate.py \
        --full   "full/run_*.hepmc"   \
        --final  "final/run_*.hepmc"  \
        --output validation_plots.pdf

Variables checked (final-state particles per event):
  - Total number of final-state particles
  - Reconstructed Z pT (from mu+mu-)
  - Z eta
  - Mu+mu- invariant mass
  - Leading jet pT (anti-kt R=0.5, pT>20 GeV, |eta|<2.0)
  - Jet multiplicity
  - Delta-phi between Z and leading jet
  - pT balance (|pT_Z + pT_j1| / pT_Z) — sensitive to UE/MPI

Requirements:
    pip install numpy matplotlib fastjet scipy tqdm
"""

import glob
import sys
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.backends.backend_pdf import PdfPages
from tqdm import tqdm
import gzip

# ---------------------------------------------------------------------------
# Minimal HepMC2 reader (no external HepMC Python library)
# ---------------------------------------------------------------------------

class HepMC2Particle:
    __slots__ = ("pid", "px", "py", "pz", "e", "status")

def open_maybe_gz(filepath, mode='rt'):
    """Open file, using gzip if extension is .gz, else normal open."""
    if filepath.endswith('.gz'):
        return gzip.open(filepath, mode)
    else:
        return open(filepath, mode)

def read_hepmc2_finalstate(filepath):
    """
    Generator: reads a HepMC2 file (plain or .gz) and yields, for each event,
    a list of HepMC2Particle with status=1 (final-state).
    Works for both full and compressed events.
    """
    particles = []
    in_event  = False
    with open_maybe_gz(filepath, 'rt') as fh:
        for line in fh:
            if line.startswith("E "):
                if in_event and particles:
                    yield particles
                particles = []
                in_event  = True
            elif line.startswith("P "):
                cols = line.split()
                # P barcode pid px py pz e m status ...
                status = int(cols[8])
                if status == 1:
                    p        = HepMC2Particle()
                    p.pid    = int(cols[2])
                    p.px     = float(cols[3])
                    p.py     = float(cols[4])
                    p.pz     = float(cols[5])
                    p.e      = float(cols[6])
                    p.status = status
                    particles.append(p)
    if in_event and particles:
        yield particles


def collect_events(pattern, max_files=None):
    """Aggregate all events from all files matching the glob pattern."""
    files = sorted(glob.glob(pattern))
    if not files:
        print(f"ERROR: no files found for '{pattern}'", file=sys.stderr)
        sys.exit(1)
    if max_files:
        files = files[:max_files]
    print(f"  Found {len(files)} files for '{pattern}'")
    all_events = []
    for f in tqdm(files, desc="  reading", ncols=72):
        for evt in read_hepmc2_finalstate(f):
            all_events.append(evt)
    print(f"  Total events read: {len(all_events)}")
    return all_events


# ---------------------------------------------------------------------------
# Kinematics utilities
# ---------------------------------------------------------------------------

def pt(p):
    return np.sqrt(p.px**2 + p.py**2)

def phi(p):
    return np.arctan2(p.py, p.px)

def eta(p):
    pp = np.sqrt(p.px**2 + p.py**2 + p.pz**2)
    if pp == abs(p.pz):
        return np.sign(p.pz) * 1e10
    return 0.5 * np.log((pp + p.pz) / (pp - p.pz))

def delta_phi(a, b):
    d = abs(a - b)
    if d > np.pi:
        d = 2*np.pi - d
    return d

def reconstruct_Z(particles):
    """Returns (px,py,pz,e) of the mu+mu- system, or None."""
    muon    = None
    antimu  = None
    for p in particles:
        if p.pid ==  13 and muon   is None: muon   = p
        if p.pid == -13 and antimu is None: antimu = p
    if muon is None or antimu is None:
        return None
    return (muon.px + antimu.px,
            muon.py + antimu.py,
            muon.pz + antimu.pz,
            muon.e  + antimu.e)


# ---------------------------------------------------------------------------
# Jet clustering with fastjet (anti-kt R=0.5, only charged stable particles)
# ---------------------------------------------------------------------------

try:
    import fastjet
    HAS_FASTJET = True
    # Using anti-kt algorithm with radius R = 0.5
    _JET_DEF = fastjet.JetDefinition(fastjet.antikt_algorithm, 0.5)
except ImportError:
    HAS_FASTJET = False
    print("WARNING: fastjet not found — jet plots will be omitted.")
    print("         Install with: pip install fastjet")

JET_R    = 0.5
JET_PT   = 20.0   # GeV
JET_ETA  = 2.0    # |eta| < 2.0 as per PRD paper

def cluster_jets(particles):
    """
    Returns list of (pt, eta, phi) of jets clustered with anti-kt R=0.5.
    Only stable charged particles (status == 1) with |η| < 2.0,
    excluding the two Z muons and neutrinos, and selecting jets with pT > 20 GeV and |η| < 2.0.
    """
    if not HAS_FASTJET:
        return []
    # Exclude Z muons from clustering
    pseudojets = []
    for p in particles:
        # Skip muons (they belong to the Z)
        if abs(p.pid) == 13:
            continue
        # Skip neutrinos (invisible)
        if abs(p.pid) in (12,14,16):
            continue
        # Only stable charged particles (status==1 and charged)
        # Actually we keep all stable particles that are charged; fastjet doesn't care about charge,
        # but the paper selects "charged particles". We'll keep only those with non-zero charge.
        # Simple check: if |pid| in list of charged hadrons/leptons (except muons already excluded)
        # For simplicity, we keep all final-state particles except muons and neutrinos,
        # but the paper says "only charged particles". Let's enforce that:
        # Charged hadrons: |pid| in [211,321,2212,3222,3112,3312,3334] and electrons/muons already excluded.
        # We'll keep only particles with PDG codes that correspond to charged stable particles.
        charged_pids = {211, 321, 2212, 3222, 3112, 3312, 3334, 11}  # pions, kaons, protons, sigmas, xis, omegas, electrons
        if abs(p.pid) not in charged_pids:
            continue
        pj = fastjet.PseudoJet(p.px, p.py, p.pz, p.e)
        pseudojets.append(pj)
    if not pseudojets:
        return []
    seq  = fastjet.ClusterSequence(pseudojets, _JET_DEF)
    jets = fastjet.sorted_by_pt(seq.inclusive_jets(ptmin=JET_PT))
    # Apply |eta| < 2.0 cut
    return [(j.pt(), j.eta(), j.phi()) for j in jets if abs(j.eta()) < JET_ETA]


# ---------------------------------------------------------------------------
# Extract observables
# ---------------------------------------------------------------------------

def extract_observables(events, label):
    print(f"\nExtracting observables: {label}")
    obs = {
        "n_final"   : [],   # final-state particle multiplicity
        "Z_pt"      : [],
        "Z_eta"     : [],
        "Z_mass"    : [],
        "n_jets"    : [],
        "jet1_pt"   : [],
        "jet1_eta"  : [],
        "dphi_Zj"   : [],   # Delta-phi(Z, leading jet)
        "pt_balance": [],   # |pT_Z + pT_j1| / pT_Z
    }
    n_no_Z   = 0
    n_no_jet = 0

    for particles in tqdm(events, desc=f"  {label}", ncols=72):
        obs["n_final"].append(len(particles))

        Z = reconstruct_Z(particles)
        if Z is None:
            n_no_Z += 1
            continue

        Zpx, Zpy, Zpz, Ze = Z
        Zpt  = np.sqrt(Zpx**2 + Zpy**2)
        Zmass = np.sqrt(max(0, Ze**2 - Zpx**2 - Zpy**2 - Zpz**2))
        Zpp   = np.sqrt(Zpx**2 + Zpy**2 + Zpz**2)
        Zeta  = 0.5*np.log((Zpp+Zpz)/(Zpp-Zpz)) if Zpp != abs(Zpz) else np.sign(Zpz)*1e10
        Zphi  = np.arctan2(Zpy, Zpx)

        obs["Z_pt"  ].append(Zpt)
        obs["Z_eta" ].append(Zeta)
        obs["Z_mass"].append(Zmass)

        jets = cluster_jets(particles)
        obs["n_jets"].append(len(jets))

        if jets:
            j1pt, j1eta, j1phi = jets[0]
            obs["jet1_pt" ].append(j1pt)
            obs["jet1_eta"].append(j1eta)
            dp = delta_phi(Zphi, j1phi)
            obs["dphi_Zj"].append(dp)
            if Zpt > 0:
                # vector pT balance in transverse plane
                bal_px = Zpx + j1pt * np.cos(j1phi)
                bal_py = Zpy + j1pt * np.sin(j1phi)
                obs["pt_balance"].append(np.sqrt(bal_px**2 + bal_py**2) / Zpt)
        else:
            n_no_jet += 1

    print(f"  Events without reconstructed Z : {n_no_Z}")
    print(f"  Events without jet (pT>{JET_PT} GeV): {n_no_jet}")
    return obs


# ---------------------------------------------------------------------------
# Plot comparison
# ---------------------------------------------------------------------------

PLOT_CONFIGS = [
    # (key, title, xlabel, nbins, range, logy)
    ("n_final",    "Final-state particle multiplicity",
     "N final particles",          80,  (0,   800),  False),
    ("Z_pt",       "Z pT (mu+mu-)",
     "pT(Z) [GeV]",                  60,  (0,   300),  True ),
    ("Z_eta",      "Z pseudo-rapidity",
     "eta(Z)",                        50,  (-5,    5),  False),
    ("Z_mass",     "Mu+mu- invariant mass",
     "M(mu+mu-) [GeV]",               60,  (60,  120),  False),
    ("n_jets",     "Jet multiplicity (anti-kt R=0.5, pT>20 GeV, |eta|<2.0)",
     "N jets",                        8,  (-0.5, 7.5), True ),
    ("jet1_pt",    "Leading jet pT",
     "pT(j1) [GeV]",                  60,  (0,   300),  True ),
    ("jet1_eta",   "Leading jet eta",
     "eta(j1)",                        50,  (-5,    5),  False),
    ("dphi_Zj",    "Delta-phi(Z, j1)",
     "Delta-phi(Z, j1) [rad]",         36,  (0,  np.pi), False),
    ("pt_balance", "pT balance: |pT_Z + pT_j1| / pT_Z",
     "|pT_Z + pT_j1| / pT_Z",          50,  (0,    2),  False),
]

COLOR_FULL  = "#2166AC"
COLOR_FINAL = "#D6604D"

def make_comparison_plots(obs_full, obs_final, output_pdf):
    print(f"\nGenerating plots -> {output_pdf}")
    with PdfPages(output_pdf) as pdf:

        # -------------------------------------------------------------------
        # Cover page
        # -------------------------------------------------------------------
        fig = plt.figure(figsize=(11, 4))
        fig.patch.set_facecolor("#0d1117")
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_facecolor("#0d1117")
        ax.axis("off")
        ax.text(0.5, 0.65,
                "HepMC Validation: Full vs. Only-Final",
                ha="center", va="center", fontsize=20, fontweight="bold",
                color="white", transform=ax.transAxes)
        ax.text(0.5, 0.42,
                "Z + jets  |  POWHEG + Pythia8  |  anti-kt R=0.5  pT > 20 GeV  |η| < 2.0",
                ha="center", va="center", fontsize=13,
                color="#aaaaaa", transform=ax.transAxes)
        n_full  = len(obs_full["n_final"])
        n_final = len(obs_final["n_final"])
        ax.text(0.5, 0.22,
                f"Full HepMC: {n_full:,} events    |    Only-final HepMC: {n_final:,} events",
                ha="center", va="center", fontsize=11,
                color="#888888", transform=ax.transAxes)
        pdf.savefig(fig, facecolor=fig.get_facecolor())
        plt.close(fig)

        # -------------------------------------------------------------------
        # Plots page (3 columns x 3 rows)
        # -------------------------------------------------------------------
        configs = [c for c in PLOT_CONFIGS
                   if obs_full.get(c[0]) and obs_final.get(c[0])]

        ncols = 3
        nrows = int(np.ceil(len(configs) / ncols))
        fig = plt.figure(figsize=(ncols * 5.5, nrows * 4.5))
        fig.patch.set_facecolor("#0d1117")
        gs = gridspec.GridSpec(nrows, ncols, figure=fig,
                               hspace=0.52, wspace=0.38,
                               left=0.06, right=0.97,
                               top=0.95, bottom=0.07)

        for idx, (key, title, xlabel, nbins, rng, logy) in enumerate(configs):
            r = idx // ncols
            c = idx  % ncols
            ax = fig.add_subplot(gs[r, c])
            ax.set_facecolor("#161b22")
            for spine in ax.spines.values():
                spine.set_edgecolor("#30363d")

            d_full  = np.array(obs_full [key], dtype=float)
            d_final = np.array(obs_final[key], dtype=float)

            bins = np.linspace(rng[0], rng[1], nbins + 1)

            h_full,  _ = np.histogram(d_full,  bins=bins)
            h_final, _ = np.histogram(d_final, bins=bins)

            # Normalize by number of events (fraction per bin)
            h_full_n  = h_full  / max(1, len(d_full ))
            h_final_n = h_final / max(1, len(d_final))

            cx = 0.5 * (bins[:-1] + bins[1:])
            w  = bins[1] - bins[0]

            ax.bar(cx, h_full_n,  width=w, color=COLOR_FULL,
                   alpha=0.55, label="Full",      zorder=2)
            ax.step(np.append(bins[:-1], bins[-1]),
                    np.append(h_final_n, h_final_n[-1]),
                    where="post", color=COLOR_FINAL,
                    linewidth=1.8, label="Only final", zorder=3)

            if logy:
                ax.set_yscale("log")
                ax.set_ylim(bottom=1e-6)

            ax.set_xlabel(xlabel, color="#cccccc", fontsize=9)
            ax.set_ylabel("Fraction of events / bin", color="#cccccc", fontsize=8)
            ax.set_title(title, color="white", fontsize=9, pad=6)
            ax.tick_params(colors="#888888", labelsize=8)
            ax.legend(fontsize=8, framealpha=0.3,
                      labelcolor="white",
                      facecolor="#1c2128")

            # Ratio panel
            ax2 = ax.inset_axes([0, -0.32, 1, 0.22])
            ax2.set_facecolor("#0d1117")
            for spine in ax2.spines.values():
                spine.set_edgecolor("#30363d")
            ratio = np.where(h_full_n > 0,
                             h_final_n / h_full_n,
                             np.nan)
            ax2.step(np.append(bins[:-1], bins[-1]),
                     np.append(ratio, ratio[-1]),
                     where="post", color="#F4D03F", linewidth=1.4)
            ax2.axhline(1.0, color="#888888", linewidth=0.8, linestyle="--")
            ax2.axhline(1.01, color="#444444", linewidth=0.5, linestyle=":")
            ax2.axhline(0.99, color="#444444", linewidth=0.5, linestyle=":")
            ax2.set_ylim(0.95, 1.05)
            ax2.set_xlim(bins[0], bins[-1])
            ax2.set_ylabel("Final/Full", color="#888888", fontsize=7)
            ax2.tick_params(colors="#888888", labelsize=7)
            ax2.set_xlabel(xlabel, color="#888888", fontsize=7)

        pdf.savefig(fig, facecolor=fig.get_facecolor())
        plt.close(fig)

        # -------------------------------------------------------------------
        # Numerical summary page (KS test + max deviation)
        # -------------------------------------------------------------------
        from scipy.stats import ks_2samp

        fig, ax = plt.subplots(figsize=(11, 5))  # altura um pouco menor
        fig.patch.set_facecolor("#0d1117")
        ax.set_facecolor("#0d1117")
        ax.axis("off")

        MIN_COUNTS = 50
        rows = [["Observable", "KS stat", "p-value",
                "Max |r-1| (N>=50)", "RMS |r-1| (N>=50)"]]
        colors_rows = [["#1c2128"] * 5]

        for key, title, *_ in PLOT_CONFIGS:
            d_f = obs_full.get(key, [])
            d_c = obs_final.get(key, [])
            if not d_f or not d_c:
                continue
            arr_f = np.array(d_f, dtype=float)
            arr_c = np.array(d_c, dtype=float)
            stat, pval = ks_2samp(arr_f, arr_c)

            bins_tmp = np.linspace(min(arr_f.min(), arr_c.min()),
                                max(arr_f.max(), arr_c.max()), 51)
            hf_raw, _ = np.histogram(arr_f, bins=bins_tmp)
            hc_raw, _ = np.histogram(arr_c, bins=bins_tmp)
            hf_n = hf_raw / max(1, len(arr_f))
            hc_n = hc_raw / max(1, len(arr_c))

            mask = hf_raw >= MIN_COUNTS
            with np.errstate(invalid="ignore", divide="ignore"):
                rat = np.where(mask & (hf_n > 0), hc_n / hf_n, np.nan)

            dev = np.abs(rat - 1.0)
            max_dev = np.nanmax(dev) if np.any(~np.isnan(dev)) else np.nan
            rms_dev = np.sqrt(np.nanmean(dev**2)) if np.any(~np.isnan(dev)) else np.nan

            rows.append([
                title[:40],
                f"{stat:.4f}",
                f"{pval:.2e}",
                f"{max_dev*100:.2f}%" if not np.isnan(max_dev) else "—",
                f"{rms_dev*100:.2f}%" if not np.isnan(rms_dev) else "—"
            ])
            colors_rows.append(["#1c2128"] * 5)

        table = ax.table(cellText=rows[1:], colLabels=rows[0],
                        cellLoc="center", loc="center",
                        cellColours=colors_rows[1:])
        table.auto_set_font_size(False)
        table.set_fontsize(8.5)
        table.scale(1.0, 1.8)
        for (row, col), cell in table.get_celld().items():
            cell.set_edgecolor("#30363d")
            if row == 0:
                cell.set_facecolor("#1c2128")
                cell.set_text_props(color="white", weight="bold")
            else:
                cell.set_text_props(color="white")
        ax.set_title("Statistical summary: Full HepMC vs. Only-final HepMC",
                    color="white", fontsize=13, pad=15)

        pdf.savefig(fig, facecolor=fig.get_facecolor())
        plt.close(fig)

    print(f"\nPDF saved: {output_pdf}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Validate full vs. only-final HepMC for Z+jets"
    )
    parser.add_argument("--full",   required=True,
                        help="glob pattern for full HepMC files, e.g., 'full/*.hepmc'")
    parser.add_argument("--final",  required=True,
                        help="glob pattern for only-final HepMC files, e.g., 'final/*.hepmc'")
    parser.add_argument("--output", default="validation_finalstate.pdf",
                        help="output PDF file name")
    parser.add_argument("--max-files", type=int, default=None,
                        help="limit number of files per set (debug)")
    args = parser.parse_args()

    print("=" * 60)
    print("  HepMC Validation: full vs. only-final")
    print("  Z + jets (mu+mu- + jets)")
    print("=" * 60)

    print("\n[1/4] Reading full HepMC...")
    events_full  = collect_events(args.full,  args.max_files)

    print("\n[2/4] Reading only-final HepMC...")
    events_final = collect_events(args.final, args.max_files)

    print("\n[3/4] Extracting observables...")
    obs_full  = extract_observables(events_full,  "Full")
    obs_final = extract_observables(events_final, "Only-final")

    print("\n[4/4] Generating plots...")
    make_comparison_plots(obs_full, obs_final, args.output)

    print("\nDone.")


if __name__ == "__main__":
    main()