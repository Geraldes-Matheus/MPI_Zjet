#!/usr/bin/env python3
"""
extract_r152.py -- r_15/2 (Eq. 6 e Fig. 4 do PRL 132, 041901)

    r_15/2(ptj,min) = <n(ptj,min)>^{pure-MPI}_{C_Z=15} / <n(ptj,min)>^{pure-MPI}_{C_Z=2}
    <n>^{pure-MPI}_{C_Z} = <n>_ON - <n>_OFF      (cada <n> normalizado ao numero de Z da janela)

Pocket formula => r_15/2 = 1. Interconexao perturbativa entre o Z e o 2o espalhamento => r_15/2 != 1
(No PRL a curva Pythia8+MiNNLO e' consistente com 1 dentro de flutuacoes estatisticas; o desvio de ~25-30% so aparece
no dShower com interconexao. O PRL nao mostra r_15/2 do Pythia8 puro.)

Nao precisa de sigma_jet. Le os jobs empilhados do npz do merge v2 (ou --zpartials).
Bootstrap por job: os MESMOS jobs sao reamostrados para cz2 e cz15 (a amostra cz2 esta contida na cz15),
ON e OFF independentes. Da' erro e covariancia entre limiares; testa r = 1 com chi2 (covariancia completa)
e faz a media GLS do plateau.

Faz as duas variantes de jato gravadas pelo worker: |y|<ymax e sem corte de rapidez (Fig. 4 do PRL).
Saidas: r152.png (diagnostico, 2 paineis), fig4_paper_style.png (Fig. 4 no estilo do paper), r152_summary.txt.

Para a Fig. 4 com a mesma aparencia do paper (curva fina, 20-60 GeV) rode o worker Z com
    NJ_ABOVE_GRID="$(seq -s ' ' 20 1 60)"      (limiares cumulativos de 1 em 1 GeV)

Uso: python3 extract_r152.py <merged_sigeff.npz> <outdir> [--fit-pt-range 15 50] [--nboot 2000]
         [--sqrts 13.6] [--tag Pythia8.3xx] [--variant ally|y] [--xrange 20 60]
"""
import os, sys, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
import sigma_eff_boot as sb

ap = argparse.ArgumentParser()
ap.add_argument("merged")
ap.add_argument("outdir")
ap.add_argument("--fit-pt-range", type=float, nargs=2, default=[15., 50.],
                help="faixa de ptj,min para media e chi2 de r=1 (PRL: pureza do MPI em cz15 ~25%% em 40 GeV)")
ap.add_argument("--nboot", type=int, default=2000)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--zpartials", default=None, help="opcional: dir com os partials (senao usa os jobs do npz)")
ap.add_argument("--zprefix", default="partial_sigeff_")
ap.add_argument("--xrange", type=float, nargs=2, default=[20., 60.], help="eixo x da figura estilo-paper (PRL: 20-60)")
ap.add_argument("--variant", choices=["ally", "y"], default="ally",
                help="figura estilo-paper: ally = sem corte de rapidez (como a Fig. 4 do PRL); y = com |y|<ymax")
ap.add_argument("--sqrts", default="13", help="so para o texto da figura (TeV): CONFIRA com a energia do seu gerador")
ap.add_argument("--tag", default="Pythia8", help="texto pequeno na margem direita, ex.: Pythia8.312")
args = ap.parse_args()
os.makedirs(args.outdir, exist_ok=True)

data = np.load(args.merged)
grid = np.asarray(data["bins_njets_above"], float)
nthr = len(grid)
lo, hi = args.fit_pt_range
sel = np.where((grid >= lo) & (grid <= hi))[0]
ymax = float(np.asarray(data["meta_jet_y_max"]).ravel()[0]) if "meta_jet_y_max" in data.files else float("nan")
use_rap = bool(np.asarray(data["meta_use_rap"]).ravel()[0]) if "meta_use_rap" in data.files else True
ylab = f"{'|y|' if use_rap else '|eta|'}<{ymax:g}"
VAR = [("", rf"jatos com {ylab}"), ("_ally", "sem corte de rapidez (como a Fig. 4 do PRL)")]


def jobs(label, cz, sfx):
    if args.zpartials:
        return sb.load_z_partials(args.zpartials, label, cz, grid, sfx=sfx, prefix=args.zprefix)
    r = sb.load_z_jobs_npz(data, label, cz, sfx)
    if r is None:
        sys.exit(f"ERRO: o npz nao tem os jobs de {label}/{cz}{sfx}: use o merge v2 ou --zpartials")
    return r


results = {}
for sfx, desc in VAR:
    on = {}; off = {}
    for tag, cz in (("2", "cz2"), ("15", "cz15")):
        on[f"S{tag}"], on[f"N{tag}"] = jobs("on", cz, sfx)
        off[f"S{tag}"], off[f"N{tag}"] = jobs("off", cz, sfx)
    r0, n2, n15, R, A2, A15 = sb.bootstrap_r152(on, off, B=args.nboot, seed=args.seed)
    # checagem contra o merge (somas)
    ck = []
    for cz, n in (("cz2", n2), ("cz15", n15)):
        nm = (np.asarray(data[f"on_njets_above_{cz}{sfx}_sumw"], float) / float(data[f"on_ptz_{cz}_norm"][0])
              - np.asarray(data[f"off_njets_above_{cz}{sfx}_sumw"], float) / float(data[f"off_ptz_{cz}_norm"][0]))
        with np.errstate(divide="ignore", invalid="ignore"):
            ck.append(np.nanmax(np.abs(n / nm - 1)))
    e2, e15 = np.nanstd(A2, axis=0, ddof=1), np.nanstd(A15, axis=0, ddof=1)
    er = np.nanstd(R, axis=0, ddof=1)
    res = dict(r=r0, er=er, n2=n2, e2=e2, n15=n15, e15=e15, R=R, chk=max(ck), desc=desc)
    print(f"\n=== r_15/2 : {desc} ===")
    print(f"  jobs ON={len(on['N2'])} OFF={len(off['N2'])}  B={args.nboot}  | checagem vs merge: max|d|={max(ck):.1e} (deve ser ~0)")
    print(f"  {'ptj,min':>8s} {'<n>_pure(2)':>12s} {'err':>9s} {'<n>_pure(15)':>13s} {'err':>9s} {'r_15/2':>9s} {'err':>8s} {'(r-1)/err':>10s}")
    for i, t in enumerate(grid):
        if np.isfinite(r0[i]) and er[i] > 0:
            print(f"  {t:8.1f} {n2[i]:12.4g} {e2[i]:9.3g} {n15[i]:13.4g} {e15[i]:9.3g} {r0[i]:9.3f} {er[i]:8.3f} {(r0[i]-1)/er[i]:10.2f}")
        else:
            print(f"  {t:8.1f} {n2[i]:12.4g} {e2[i]:9.3g} {n15[i]:13.4g} {e15[i]:9.3g} {'N/A':>9s}")
    # estatistica no plateau
    good = [i for i in sel if np.isfinite(r0[i])]
    if len(good) >= 2:
        Xs = R[:, good]; okb = np.all(np.isfinite(Xs), axis=1)
        if okb.sum() >= 50:
            C = np.cov(Xs[okb].T, ddof=1).reshape(len(good), len(good))
            mean, emean, _, _ = sb.gls_const(r0[good], C)
            c1, nd1 = sb.chi2_vs_value(r0[good], C, 1.0)
            try:
                from scipy.stats import chi2 as _c; pv = f", p = {float(_c.sf(c1, nd1)):.3g}"
            except Exception:
                pv = ""
            res.update(mean=mean, emean=emean, chi2_1=c1, nd1=nd1)
            print(f"\n  Faixa {lo:g}-{hi:g} GeV ({len(good)} limiares, {int(okb.sum())}/{args.nboot} replicas validas):")
            print(f"    media GLS de r_15/2 = {mean:.3f} +/- {emean:.3f}  (erro GLS ~15% baixo no toy: cite x1.2)")
            print(f"    chi2(r = 1) = {c1:.2f} / {nd1} (posto da covariancia){pv}")
            print("    limiares cumulativos sao fortemente correlacionados: o posto efetivo pode ser < n de pontos.")
        else:
            print("  replicas validas insuficientes para covariancia no plateau")
    results[sfx] = res

# ---------------------------------------------------------------- plot
fig, axs = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True, sharey=True)
for ax, (sfx, desc) in zip(axs, VAR):
    r = results[sfx]; ok = np.isfinite(r["r"]) & (r["er"] > 0)
    ax.errorbar(grid[ok], r["r"][ok], yerr=r["er"][ok], fmt="o", ms=5, color="k", capsize=2, label="Pythia8 (ON-OFF)")
    ax.axhline(1.0, color="0.5", ls="--", label="pocket formula (r=1)")
    if "mean" in r:
        ax.axhspan(r["mean"] - r["emean"], r["mean"] + r["emean"], xmin=0, xmax=1, color="C1", alpha=0.2,
                   label=rf"GLS {lo:g}-{hi:g} GeV: {r['mean']:.2f}$\pm${r['emean']:.2f}, $\chi^2$(r=1)={r['chi2_1']:.1f}/{r['nd1']}")
    ax.set_xlabel(r"$p_{tj,\min}$ [GeV]"); ax.set_title(desc, loc="left", fontsize=10)
    ax.grid(alpha=.3); ax.legend(frameon=False, fontsize=8)
axs[0].set_ylabel(r"$r_{15/2}$")
fig.suptitle(r"$r_{15/2}=\langle n\rangle^{\rm pure\text{-}MPI}_{C_Z=15}/\langle n\rangle^{\rm pure\text{-}MPI}_{C_Z=2}$  (Eq. 6, PRL 132, 041901)", fontsize=11)
out = os.path.join(args.outdir, "r152.png"); fig.savefig(out, dpi=170, bbox_inches="tight"); plt.close(fig)
print(f"\nPlot: {out}")

# ---------------------------------------------------------------- figura estilo Fig. 4 do PRL
def meta(k, default):
    return float(np.asarray(data[f"meta_{k}"]).ravel()[0]) if f"meta_{k}" in data.files else default
sfx = "_ally" if args.variant == "ally" else ""
r = results[sfx]; x0, x1 = args.xrange
okp = np.isfinite(r["r"]) & (r["er"] > 0) & (grid >= x0) & (grid <= x1)
PURPLE = "#6a1b7a"
fig, ax = plt.subplots(figsize=(6.8, 5.3))
ax.fill_between(grid[okp], (r["r"] - r["er"])[okp], (r["r"] + r["er"])[okp], color=PURPLE, alpha=0.22, lw=0)
ax.plot(grid[okp], r["r"][okp], "-o", color=PURPLE, lw=2.4, ms=4.5, label=r"Pythia8 (ON$-$OFF), $\pm1\sigma$ bootstrap")
ax.axhline(1.0, color="k", ls="--", lw=2.2)
ax.set_xlim(x0, x1); ax.set_ylim(0.0, 2.0)
ax.minorticks_on()
ax.tick_params(which="both", direction="in", top=True, right=True, labelsize=15)
ax.tick_params(which="major", length=7, width=1.2); ax.tick_params(which="minor", length=3.5)
ax.grid(True, which="major", ls=":", color="0.65", lw=0.9)
ax.set_xlabel(r"$p_{tj,\mathrm{min}}$ [GeV]", fontsize=18); ax.set_ylabel(r"$r_{15/2}$", fontsize=18)
txt = [rf"$pp\to Z/\gamma\to\mu\mu$, $\sqrt{{s}}={args.sqrts}$ TeV",
       rf"anti-$k_t$ R={meta('jet_r', float('nan')):g}, charged-track jets",
       rf"${meta('mz_lo', 66):g}<m_{{\mu\mu}}<{meta('mz_hi', 116):g}$ GeV",
       rf"$p_{{t\mu}}>{meta('muon_pt_min', 27):g}$ GeV, $|\eta_\mu|<{meta('muon_eta_max', 2.5):g}$"]
for k, t in enumerate(txt):
    ax.text(0.04, 0.965 - 0.075 * k, t, transform=ax.transAxes, fontsize=14.5, va="top")
ax.legend(loc="lower left", fontsize=13, frameon=True, framealpha=0.92, edgecolor="0.8")
if args.tag:
    ax.text(1.012, 0.995, args.tag, transform=ax.transAxes, rotation=270, va="top", ha="left", fontsize=11, color="0.55")
out2 = os.path.join(args.outdir, "fig4_paper_style.png")
fig.savefig(out2, dpi=200, bbox_inches="tight"); plt.close(fig)
print(f"Plot estilo paper ({'sem corte de rapidez' if sfx else 'com |y|'}): {out2}")

with open(os.path.join(args.outdir, "r152_summary.txt"), "w") as f:
    for sfx, desc in VAR:
        r = results[sfx]
        f.write(f"# r_15/2  {desc}\n# pt_min n_pure_cz2 err n_pure_cz15 err r err\n")
        for i, t in enumerate(grid):
            f.write(f"{t:.2f} {r['n2'][i]:.6g} {r['e2'][i]:.6g} {r['n15'][i]:.6g} {r['e15'][i]:.6g} {r['r'][i]:.6g} {r['er'][i]:.6g}\n")
        if "mean" in r:
            f.write(f"# GLS_{lo:g}_{hi:g} {r['mean']:.6g} {r['emean']:.6g}  chi2(r=1)={r['chi2_1']:.4g}/{r['nd1']}\n")
        f.write("\n")
print("Concluido.")