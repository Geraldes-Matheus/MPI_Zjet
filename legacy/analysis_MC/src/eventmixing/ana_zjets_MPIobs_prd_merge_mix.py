"""
ana_zjets_MPIobs_prd_merge_mix.py
Closure test do event mixing (observaveis do PRD).

Le partial_prd_{on,off}_*.npz de <dir_onoff> e partial_prd_mix_*.npz de <dir_mix>,
soma os acumuladores e, para cada (cenario, observavel):
  * sobrepoe MPI on (verdade), MPI off (so SPS) e Mixed (template DPS)
  * painel inferior com tres desvios: (off-on)/on, (mix-on)/on, (mix-off)/off
  * grava os plots

Uso:
  python3 ana_zjets_MPIobs_prd_merge_mix.py <dir_onoff> <dir_mix>
"""

import sys, os, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if len(sys.argv) < 3:
    print("Uso: python3 ana_zjets_MPIobs_prd_merge_mix.py <dir_onoff> <dir_mix>")
    sys.exit(1)
DIR_ONOFF, DIR_MIX = sys.argv[1], sys.argv[2]

OBS_LIST      = ['multiplicity', 'delta_pt_rel', 'delta_s']
SCENARIO_LIST = ['inclusive', 'enhanced']
_OBS_PREFIX   = {'multiplicity': 'mult', 'delta_pt_rel': 'dpt', 'delta_s': 'ds'}
_SC_PREFIX    = {'inclusive': 'inc', 'enhanced': 'enh'}
LABELS_X = {
    'multiplicity': "Jet Multiplicity",
    'delta_pt_rel': r"$\Delta p_T^{\rm rel}(j1, j2)$",
    'delta_s':      r"$\Delta S(Z,\,{\rm dijet})$ [rad]",
}

YLIMS = {
    ('enhanced', 'delta_s'): (2e-2, 2),
}

# Cores dos tres desvios no painel inferior
DEV_STYLES = [
    ("(off $-$ on)/on",   'red',     '#c0392b'),
    ("(mix $-$ on)/on",   '#16a085', '#16a085'),
    ("(mix $-$ off)/off", '#8e44ad', '#8e44ad'),
]

# =============================================================================
# COLLECT + MERGE
# =============================================================================
def collect(label, folder):
    files = sorted(glob.glob(os.path.join(folder, f"partial_prd_{label}_*.npz")))
    if not files:
        raise FileNotFoundError(f"No files: {folder}/partial_prd_{label}_*.npz")
    print(f"  {label}: {len(files)} file(s) in {folder}")
    return files

def merge_npz(files):
    acc, bins = {}, {}
    for fp in files:
        d = np.load(fp)
        for k in d.files:
            if k.startswith('bins_'):
                bins[k[len('bins_'):]] = d[k]
            elif k in acc:
                acc[k] = acc[k] + d[k]
            else:
                acc[k] = d[k].astype(float).copy()
    acc['bins'] = bins
    return acc

print("Collecting files...")
m_on  = merge_npz(collect("on",  DIR_ONOFF))
m_off = merge_npz(collect("off", DIR_ONOFF))
m_mix = merge_npz(collect("mix", DIR_MIX))

# =============================================================================
# HISTOGRAMS
# =============================================================================
def get_hist(m, scenario, obs):
    p, o = _SC_PREFIX[scenario], _OBS_PREFIX[obs]
    sw   = m[f'{p}_{o}_sumw']
    sw2  = m[f'{p}_{o}_sumw2']
    norm = float(m[f'total_w_{p}_{o}'][0])
    if norm == 0:
        return np.zeros_like(sw), np.zeros_like(sw)
    c = sw / norm
    e = np.sqrt(sw2) / abs(norm)
    if obs != 'multiplicity':
        w = np.diff(m['bins'][obs])
        c, e = c / w, e / w
    else:
        c, e = c[:6], e[:6]        # mesma truncagem do plot original (0..5 jatos)
    return c, e

# =============================================================================
# HELPERS DE DESVIO  (num - den)/den * 100  com propagacao de erro
# =============================================================================
def dev_ratio(num, snum, den, sden):
    """
    Retorna ((num - den)/den * 100, erro * 100).
    Propagacao:
        d/dnum = 1/den
        d/dden = -num/den^2
    """
    with np.errstate(divide='ignore', invalid='ignore'):
        d = np.where(den != 0, (num - den) / den, np.nan)
        e = np.where(den != 0,
                     np.sqrt((snum / den)**2 + (num * sden / den**2)**2),
                     np.nan)
    return d * 100.0, e * 100.0

def draw_dev(axr, bins, dev, err, color, label):
    """Desenha um desvio como step + banda de erro."""
    axr.step(bins, np.append(dev, dev[-1]),
             where='post', color=color, lw=1.5, label=label)
    axr.fill_between(
        bins,
        np.append(dev - err, (dev - err)[-1]),
        np.append(dev + err, (dev + err)[-1]),
        step='post', color=color, alpha=0.15
    )

# =============================================================================
# PLOTS
# =============================================================================
plt.rcParams.update({'font.size': 11, 'font.family': 'serif'})

def make_plot(scenario, obs):
    A, sA = get_hist(m_on,  scenario, obs)   # on
    B, sB = get_hist(m_off, scenario, obs)   # off
    C, sC = get_hist(m_mix, scenario, obs)   # mix

    bins = m_on['bins'][obs].copy()
    if obs == 'multiplicity':
        bins = bins[:7]
    centers = 0.5 * (bins[:-1] + bins[1:])

    fig, (ax, axr) = plt.subplots(
        2, 1, figsize=(8, 8.5), sharex=True,
        gridspec_kw={'height_ratios': [3, 1.4]},
        constrained_layout=True
    )

    # ---- Painel superior: as tres distribuicoes ----
    sets = [("MPI on (Default)",     A, sA, 'black',   'o'),
            ("MPI off (SPS only)",   B, sB, 'red',     '^'),
            ("Mixed (DPS template)", C, sC, '#16a085', 's')]
    for lab, c, e, col, fmt in sets:
        ax.errorbar(centers, c, yerr=e, fmt=fmt, color=col, label=lab,
                    ms=4, capsize=2)
        ax.step(bins, np.append(c, c[-1]), where='post', color=col, lw=1.5)

    ax.set_yscale('log')
    if (scenario, obs) in YLIMS:
        ax.set_ylim(*YLIMS[(scenario, obs)])
    ax.set_ylabel("dN/N")
    ax.set_xlim(bins[0], bins[-1])
    ax.legend(frameon=False, fontsize=10)
    ax.set_title(r"PYTHIA8 (LO)      pp $\rightarrow$ Z + jets      $\sqrt{s} = 13$ TeV",
                 loc='left', fontsize=10)
    txt = (r"$60<M_{\mu\mu}<120$ GeV" + "\n"
           + r"$p_T^\mu>20$ GeV, $|\eta^\mu|<2.5$" + "\n"
           + r"$p_T^{\rm jet}>20$ GeV, $|\eta^{\rm jet}|<2.0$"
           + ("\n" + r"$p_T^Z<10$ GeV" if scenario == 'enhanced' else ""))
    ax.text(0.03, 0.03, txt, transform=ax.transAxes, fontsize=9, va='bottom')
    ax.grid(True, which='both', axis='y', alpha=0.15)

    # ---- Painel inferior: tres desvios no mesmo eixo ----
    dev_off_on,  e_off_on  = dev_ratio(B, sB, A, sA)   # (off - on)/on
    dev_mix_on,  e_mix_on  = dev_ratio(C, sC, A, sA)   # (mix - on)/on
    dev_mix_off, e_mix_off = dev_ratio(C, sC, B, sB)   # (mix - off)/off

    for (lab, _lw_color, band_color), d, e in zip(
            DEV_STYLES,
            [dev_off_on, dev_mix_on, dev_mix_off],
            [e_off_on,   e_mix_on,   e_mix_off]):
        draw_dev(axr, bins, d, e, band_color, lab)

    axr.axhline(0, color='black', ls='-.', lw=0.8)
    axr.legend(frameon=False, fontsize=9, loc='best', ncol=1)
    axr.set_ylabel("Deviation [%]")
    axr.set_xlabel(LABELS_X[obs])
    axr.grid(True, alpha=0.3)

    # Limite dinamico considerando os tres desvios
    finite = np.concatenate([
        np.abs(d[np.isfinite(d)])
        for d in (dev_off_on, dev_mix_on, dev_mix_off)
    ])
    lim = min(max(20.0, 1.3 * (finite.max() if finite.size else 20.0)), 200.0)
    axr.set_ylim(-lim, lim)

    name = f"ZJ_ZToMuMu_MIX_{scenario}_{obs}_MPIObs.png"
    fig.savefig(name, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {name}")

for sc in SCENARIO_LIST:
    for ob in OBS_LIST:
        make_plot(sc, ob)

print("\nAll plots generated.")