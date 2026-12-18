"""
ana_zjets_PRL_merge_mix.py
Closure test do event mixing (observaveis do PRL).

Le partial_prl_{on,off}_*.npz de <dir_onoff> e partial_prl_mix_*.npz de <dir_mix>.

Saidas:
  PYPH_Zj_MIX_Fig2_Profile.png            perfil <pT lead> vs pTZ (on, off, mix)
  PYPH_Zj_MIX_Fig3_Cumulative_Closure.png espectro cumulativo + razao (on-off)/mix
  PYPH_Zj_MIX_Fig4_r15_2.png              r15/2 (on/off) e r15/2 do mix (pTmin>=20)
  PYPH_Zj_MIX_Fig6_DeltaPhi_HS.png        Delta phi12 por classe HS (mix) vs on

Uso:
  python3 ana_zjets_PRL_merge_mix.py <dir_onoff> <dir_mix>
"""

import sys, os, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import FixedLocator, ScalarFormatter, MultipleLocator

if len(sys.argv) < 3:
    print("Uso: python3 ana_zjets_PRL_merge_mix.py <dir_onoff> <dir_mix>")
    sys.exit(1)
DIR_ONOFF, DIR_MIX = sys.argv[1], sys.argv[2]

# =============================================================================
# COLLECT + MERGE (generico: soma tudo que nao for bins/debug)
# =============================================================================
def collect(label, folder):
    files = sorted(glob.glob(os.path.join(folder, f"partial_prl_{label}_*.npz")))
    if not files:
        raise FileNotFoundError(f"No files: {folder}/partial_prl_{label}_*.npz")
    print(f"  {label}: {len(files)} file(s) in {folder}")
    return files

def merge_npz(files):
    acc, bins = {}, {}
    for fp in files:
        d = np.load(fp, allow_pickle=True)
        for k in d.files:
            if k.startswith('bins_'):
                bins[k] = d[k]
            elif k in ('debug_arr', 'debug_keys'):
                continue
            elif k in acc:
                acc[k] = acc[k] + d[k]
            else:
                acc[k] = d[k].astype(float).copy()
    acc.update(bins)
    return acc

print("Collecting files...")
m_on  = merge_npz(collect("on",  DIR_ONOFF))
m_off = merge_npz(collect("off", DIR_ONOFF))
m_mix = merge_npz(collect("mix", DIR_MIX))

def nrm(m, key):
    return float(m[key][0])

MIX_LABEL = "Mixed (DPS template)"
samples = {"MPI on": m_on, "MPI off": m_off, MIX_LABEL: m_mix}
styles  = {"MPI on":  ('#c0392b', 'o'),
           "MPI off": ('#2980b9', '^'),
           MIX_LABEL: ('#16a085', 's')}

# =============================================================================
# HELPERS
# =============================================================================
PT_MIN_ARR = np.logspace(np.log10(2), np.log10(60), 100)
skip = 10
PTZ_VALID_MIX = 20.0     # veto de jato pT>20 no lado Z => mix so vale ate ~20 GeV

def compute_profile(m):
    sumw, sumwpT, sumwpT2, bins = (m['fig2_sumw'], m['fig2_sumwpT'],
                                   m['fig2_sumwpT2'], m['bins_ptz'])
    centers = 0.5 * (bins[:-1] + bins[1:])
    means = np.full_like(centers, np.nan)
    errs  = np.full_like(centers, np.nan)
    ok = sumw > 0
    means[ok] = sumwpT[ok] / sumw[ok]
    var = sumwpT2[ok] / sumw[ok] - means[ok]**2
    errs[ok] = np.sqrt(np.maximum(var, 0) / sumw[ok])
    return centers, means, errs

def compute_cumulative(bins_ptj, sumw, sumw2, norm):
    y, e = np.zeros_like(PT_MIN_ARR), np.zeros_like(PT_MIN_ARR)
    if norm <= 0:
        return y, e
    for i, pt_min in enumerate(PT_MIN_ARR):
        idx = np.searchsorted(bins_ptj, pt_min, side='left')
        if idx < len(sumw):
            y[i] = np.sum(sumw[idx:]) / norm
            e[i] = np.sqrt(np.sum(sumw2[idx:])) / norm
    return y, e

plt.rcParams.update({'font.size': 10, 'font.family': 'serif'})
common_muon = (r"$66 < M_{\mu\mu} < 116$ GeV" + "\n" +
               r"$p_T^\mu > 27$ GeV, $|\eta^\mu| < 2.5$")

# =============================================================================
# FIG 2: perfil <pT lead> vs pTZ
# =============================================================================
fig, ax = plt.subplots(figsize=(7, 6))
for label, m in samples.items():
    c, mean, err = compute_profile(m)
    ok = ~np.isnan(mean)
    if label == MIX_LABEL:
        ok &= c < PTZ_VALID_MIX
    col, fmt = styles[label]
    ax.errorbar(c[ok], mean[ok], yerr=err[ok], fmt=fmt, color=col, label=label,
                capsize=3, ms=5)
    ax.plot(c[ok], mean[ok], color=col, lw=1, alpha=0.5)
ax.plot([0, 35], [0, 35], 'k--', alpha=0.3)
ax.axvline(PTZ_VALID_MIX, color='gray', ls=':', lw=1)
ax.text(PTZ_VALID_MIX + 0.5, 1.0, "mix: veto de jato\nno lado Z", fontsize=8, color='gray')
ax.set_xlabel(r"$p_T^Z$ [GeV]", fontsize=13)
ax.set_ylabel(r"$\langle p_{T,j}^{\rm lead}\rangle$ [GeV]", fontsize=13)
ax.set_xlim(0, 35); ax.set_ylim(0, 35)
ax.grid(True, alpha=0.2); ax.legend(frameon=False)
ax.text(0.6, 0.30, common_muon + "\nAnti-$k_t$ R=0.7", transform=ax.transAxes,
        fontsize=11, va='top')
fig.tight_layout()
fig.savefig("PYPH_Zj_MIX_Fig2_Profile.png", dpi=200, bbox_inches='tight')
plt.close(fig)

# =============================================================================
# FIG 3: cumulativo (on, off, mix) + closure (on-off)/mix
# =============================================================================
fig = plt.figure(figsize=(7, 8))
gs = gridspec.GridSpec(2, 1, height_ratios=[3, 1], hspace=0.06)
ax  = fig.add_subplot(gs[0])
axr = fig.add_subplot(gs[1], sharex=ax)

cum3 = {}
for label, m in samples.items():
    y, e = compute_cumulative(m['bins_ptj'], m['fig3_sumw'], m['fig3_sumw2'],
                              nrm(m, 'norm_fig3'))
    cum3[label] = (y, e)
    col, fmt = styles[label]
    ax.step(PT_MIN_ARR, y, where='mid', color=col, lw=1.5, label=label)
    ax.errorbar(PT_MIN_ARR[::skip], y[::skip], yerr=e[::skip], fmt=fmt, color=col,
                capsize=0, ms=4)

ax.set_ylabel(r"$\langle n(p_{T,j}^{\rm min})\rangle_{C_Z}$", fontsize=13)
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlim(2, 60); ax.set_ylim(1e-5, 10)
ax.grid(True, which='both', alpha=0.2)
ax.legend(frameon=False)
ax.tick_params(labelbottom=False)
ax.text(0.05, 0.30, common_muon + "\n" + r"$p_T^Z < 2$ GeV, $|y_j| < 2$" + "\nAnti-$k_t$ R=0.4",
        transform=ax.transAxes, fontsize=11, va='top')

y_on, e_on   = cum3["MPI on"]
y_off, e_off = cum3["MPI off"]
y_mx, e_mx   = cum3[MIX_LABEL]
pure, e_pure = y_on - y_off, np.sqrt(e_on**2 + e_off**2)
mask = (pure > 0) & (y_mx > 0)
s, es = np.full_like(pure, np.nan), np.full_like(pure, np.nan)
s[mask]  = pure[mask] / y_mx[mask]
es[mask] = s[mask] * np.sqrt((e_pure[mask] / pure[mask])**2 + (e_mx[mask] / y_mx[mask])**2)

win = mask & (PT_MIN_ARR >= 8) & (PT_MIN_ARR <= 40)
s_med = float(np.nanmedian(s[win])) if win.any() else np.nan

axr.plot(PT_MIN_ARR, s, color='#333333', lw=1.5)
axr.fill_between(PT_MIN_ARR, s - es, s + es, color='#333333', alpha=0.2)
if np.isfinite(s_med):
    axr.axhline(s_med, color='k', ls='--', lw=1,
                label=f"mediana (8-40 GeV) = {s_med:.3f}")
    axr.set_ylim(0, 2 * s_med)
    axr.legend(frameon=False, fontsize=8, loc='upper right')
axr.set_xlabel(r"$p_{T,j}^{\rm min}$ [GeV]", fontsize=13)
axr.set_ylabel("(on - off) / mix", fontsize=10)
axr.xaxis.set_major_locator(FixedLocator([2, 3, 5, 10, 20, 30, 40, 50, 60]))
axr.xaxis.set_major_formatter(ScalarFormatter())
axr.ticklabel_format(axis='x', style='plain')
axr.grid(True, which='both', alpha=0.2)
fig.savefig("PYPH_Zj_MIX_Fig3_Cumulative_Closure.png", dpi=200, bbox_inches='tight')
plt.close(fig)
print(f"Closure (on-off)/mix, mediana em 8-40 GeV: {s_med:.4f}  "
      "(plano em pTmin => pocket formula; valor ~ sigma_ND/sigma_eff)")

# =============================================================================
# FIG 4: r15/2  (on/off  e  mix)
# =============================================================================
fig, ax = plt.subplots(figsize=(7, 6))

y15_on,  e15_on  = compute_cumulative(m_on['bins_ptj'],  m_on['fig4_sumw'],  m_on['fig4_sumw2'],  nrm(m_on,  'norm_fig4'))
y15_off, e15_off = compute_cumulative(m_off['bins_ptj'], m_off['fig4_sumw'], m_off['fig4_sumw2'], nrm(m_off, 'norm_fig4'))
y15_mx,  e15_mx  = compute_cumulative(m_mix['bins_ptj'], m_mix['fig4_sumw'], m_mix['fig4_sumw2'], nrm(m_mix, 'norm_fig4'))

pure15, e_pure15 = y15_on - y15_off, np.sqrt(e15_on**2 + e15_off**2)
r_oo, e_oo = np.full_like(pure, np.nan), np.full_like(pure, np.nan)
m1 = (pure > 0) & (pure15 > 0)
r_oo[m1]  = pure15[m1] / pure[m1]
e_oo[m1]  = r_oo[m1] * np.sqrt((e_pure15[m1] / pure15[m1])**2 + (e_pure[m1] / pure[m1])**2)

# mix: para pTmin >= 20 o lado Z nao contribui com jatos (veto), entao
# <n>_mix ja e' "pure MPI" e r15/2 = mix15/mix2 (esperado 1 por construcao).
r_mx, e_mx_r = np.full_like(pure, np.nan), np.full_like(pure, np.nan)
m2 = (PT_MIN_ARR >= 20.0) & (y_mx > 0) & (y15_mx > 0)
r_mx[m2]   = y15_mx[m2] / y_mx[m2]
e_mx_r[m2] = r_mx[m2] * np.sqrt((e15_mx[m2] / y15_mx[m2])**2 + (e_mx[m2] / y_mx[m2])**2)

ax.plot(PT_MIN_ARR, r_oo, color='#8e44ad', lw=2, label=r"$r_{15/2}$ (on $-$ off)")
ax.errorbar(PT_MIN_ARR[::skip], r_oo[::skip], yerr=e_oo[::skip], fmt='D', color='#8e44ad')
ax.plot(PT_MIN_ARR, r_mx, color='#16a085', lw=2, label=r"$r_{15/2}$ (mix, pocket formula)")
ax.errorbar(PT_MIN_ARR[::skip], r_mx[::skip], yerr=e_mx_r[::skip], fmt='s', color='#16a085')
ax.axhline(1.0, color='k', ls='--', alpha=0.6, label="Pocket formula")
ax.set_xlabel(r"$p_{T,j}^{\rm min}$ [GeV]", fontsize=13)
ax.set_ylabel(r"$r_{15/2}$", fontsize=13)
ax.set_xlim(20, 60); ax.set_ylim(0, 2.0)
ax.xaxis.set_major_locator(MultipleLocator(5)); ax.xaxis.set_minor_locator(MultipleLocator(1))
ax.yaxis.set_major_locator(MultipleLocator(0.25)); ax.yaxis.set_minor_locator(MultipleLocator(0.05))
ax.grid(True, which='both', alpha=0.2)
ax.legend(frameon=False, loc="upper right", fontsize=9)
ax.text(0.05, 0.95,
        r"$66<M_{\mu\mu}<116$ GeV" + "\n" + r"$p_T^\mu>27$ GeV, $|\eta^\mu|<2.5$" + "\n"
        + r"Anti-$k_t$ R=0.4, $|y_j|<2$" + "\n"
        + r"$p_T^Z<15$ GeV (loose), $p_T^Z<2$ GeV (tight)",
        transform=ax.transAxes, fontsize=10, va='top',
        bbox=dict(boxstyle="round,pad=0.3", edgecolor="gray", facecolor="white", alpha=0.8))
fig.tight_layout()
fig.savefig("PYPH_Zj_MIX_Fig4_r15_2.png", dpi=200, bbox_inches='tight')
plt.close(fig)

# =============================================================================
# FIG 6: Delta phi12 por classe HS (mix) + contorno do on
# =============================================================================
fig, ax = plt.subplots(figsize=(7, 6))
bins_dphi = m_mix['bins_dphi']
centers = 0.5 * (bins_dphi[:-1] + bins_dphi[1:])
bw = bins_dphi[1] - bins_dphi[0]
norm_mix = nrm(m_mix, 'norm_fig3') or 1.0
norm_on  = nrm(m_on,  'norm_fig3') or 1.0

labels = ["", r"1HS  [$HS_{j_1}=HS_{j_2}=HS_Z$]", r"2HS  [$HS_{j_1}=HS_{j_2}\neq HS_Z$]",
          "2HS  [rest]", r"3HS  [$HS_{j_1,j_2,Z}$ all differ]"]
colors = ["none", "black", "#E8794F", "#F5B971", "#6BB5A8"]

bottom = np.zeros(len(centers))
for cls in [1, 2, 3, 4]:
    y = m_mix['fig5_cls_sumw'][cls] / (norm_mix * bw)
    if cls == 4 and y.sum() == 0:
        continue                      # 3HS nao existe no mix (so 2 scatterings)
    ax.bar(centers, y, width=bw, bottom=bottom, color=colors[cls],
           edgecolor="black", linewidth=0.5, label="mix: " + labels[cls])
    bottom += y

y_on_tot = m_on['fig5_cls_sumw'][1:].sum(axis=0) / (norm_on * bw)
ax.stairs(y_on_tot, bins_dphi, color='k', lw=2, label="MPI on (todas as classes)")

ax.set_xlabel(r"$\Delta\phi_{12}$", fontsize=15)
ax.set_ylabel(r"$1/\sigma_{p_T^Z}\ d\sigma/d\Delta\phi_{12}$", fontsize=15)
ax.set_xlim(0, np.pi)
ax.set_xticks([0, np.pi/4, np.pi/2, 3*np.pi/4, np.pi])
ax.set_xticklabels(["0", r"$\pi/4$", r"$\pi/2$", r"$3\pi/4$", r"$\pi$"], fontsize=13)
ax.legend(fontsize=9, loc="upper left", frameon=True)
ax.grid(True, alpha=0.15); ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig("PYPH_Zj_MIX_Fig6_DeltaPhi_HS.png", dpi=200, bbox_inches='tight')
plt.close(fig)

tot = m_mix['fig5_cls_sumw'][1:].sum(axis=1)
if tot.sum() > 0:
    print("Fracao por classe HS no mix (1HS, 2HS-same, 2HS-rest, 3HS): "
          + ", ".join(f"{100*t/tot.sum():.1f}%" for t in tot))

print("\nAll mix plots generated.")
