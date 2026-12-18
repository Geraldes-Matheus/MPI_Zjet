#!/usr/bin/env python3
"""
merge_and_fit.py   (versao corrigida)

sigma_eff = sigma_jj / ( f * R_2j )

  sigma_jj : sigma_ND * eficiencia(>=2 jatos)  [amostra dijetonly/MinBias]
  R_2j     : N(Z + >=2 jatos)/N(Z) na regiao pT(Z)<10, calculado DENTRO da
             amostra 'on' (a partir dos NPZ do onoffmix). sigma_Z cancela.
  f        : fracao DPS entre os eventos Z+>=2 jatos
               (a) fit de template  on = (1-f) off + f mix  em dptrel_cz10
               (b) contagem         f = 1 - R_off/R_on     (so' no MC)

Erros: f (Delta chi2, com erros de on/off/mix e escala sqrt(chi2/ndof)),
       sigma_jj (estatistica da amostra) e R_2j (Poisson).

Uso: python3 merge_and_fit.py [--xsec-dir DIR] [--npz-dir DIR] [--key dptrel_cz10]
"""
import os, glob, json, argparse
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--xsec-dir",
                default="/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/analysis/mix/output/partial_xsec")
ap.add_argument("--npz-dir",
                default="/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/analysis/mix/output/partial_onoffmix")
ap.add_argument("--key", default="dptrel_cz10", help="observavel para o fit")
ap.add_argument("--zkey", default=None,
                help="populacao de Z (default: derivada do sufixo de --key)")
args = ap.parse_args()
if args.zkey is None:
    args.zkey = ("ptz_cz10" if args.key.endswith("_cz10") else
                 "ptz_cz2" if args.key.endswith("_cz2") else "ptz_incl")
print(f"[info] observavel={args.key}  populacao de Z={args.zkey}")

PB_PER_MB = 1e9


def fiducial_xsec(label):
    """sigma_fid = sigma_gen * sumw_sel/sumw_gen, com erro relativo."""
    files = glob.glob(os.path.join(args.xsec_dir, f"partial_xsec_{label}_*.json"))
    if not files:
        raise FileNotFoundError(f"sem JSON para {label} em {args.xsec_dir}")
    sg = ss = ss2 = 0.0
    sigmas = []
    for fp in files:
        d = json.load(open(fp))
        sg += d["sumw_gen"]; ss += d["sumw_sel"]; ss2 += d["sumw2_sel"]
        if d["sigma_gen_pb"] > 0:
            sigmas.append(d["sigma_gen_pb"])
    sigma_gen = float(np.mean(sigmas))
    eff = ss / sg
    rel = np.sqrt(ss2) / ss if ss > 0 else np.inf
    print(f"  {label:10s}: {len(files)} jobs, sigma_gen={sigma_gen:.4e} pb, "
          f"eff={eff:.3e} (N_sel={ss:.0f}), spread sigma_gen/job="
          f"{np.std(sigmas)/sigma_gen:.1%}")
    return sigma_gen * eff, rel


def merge_npz(label):
    files = glob.glob(os.path.join(args.npz_dir, f"partial_onoffmix_{label}_*.npz"))
    if not files:
        raise FileNotFoundError(f"sem NPZ para {label}")
    acc = {}
    for fp in files:
        d = np.load(fp)
        for k in d.files:
            if k.startswith("bins_"):
                continue
            acc[k] = acc[k] + d[k] if k in acc else d[k].astype(float).copy()
    return acc


def get_bins(label, key):
    files = sorted(glob.glob(os.path.join(args.npz_dir, f"partial_onoffmix_{label}_*.npz")))
    return np.load(files[0])[f"bins_{key.split('_')[0]}"]


def shape(m, key):
    sw, sw2 = m[f"{key}_sumw"], m[f"{key}_sumw2"]
    I = sw.sum()
    return sw / I, np.sqrt(sw2) / I


def fit_f(T_on, e_on, T_off, e_off, T_mix, e_mix, n=2001):
    fs = np.linspace(0, 1, n)
    chi2 = np.empty(n)
    for i, f in enumerate(fs):
        M = (1 - f) * T_off + f * T_mix
        var = e_on**2 + ((1 - f) * e_off)**2 + (f * e_mix)**2
        ok = var > 0
        chi2[i] = np.sum((T_on[ok] - M[ok])**2 / var[ok])
    i0 = int(np.argmin(chi2))
    ok = (e_on**2 + e_off**2 + e_mix**2) > 0
    ndof = max(int(ok.sum()) - 2, 1)   # -1 (f) -1 (area unitaria)
    s2 = max(chi2[i0] / ndof, 1.0)     # escala do erro se chi2/ndof > 1
    within = fs[chi2 <= chi2[i0] + s2]
    return fs[i0], fs[i0] - within.min(), within.max() - fs[i0], chi2[i0] / ndof, fs, chi2


def make_plots(bins, T_on, e_on, T_off, e_off, T_mix, e_mix,
               f_fit, f_cnt, R_on, R_off, fs, chi2s, tag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "font.family": "serif"})

    w = np.diff(bins)
    c = 0.5 * (bins[:-1] + bins[1:])
    d = lambda a: a / w                      # densidade
    M_fit = (1 - f_fit) * T_off + f_fit * T_mix
    M_cnt = (1 - f_cnt) * T_off + f_cnt * T_mix

    # forma do MPI "puro": on = (1-f_c) off + f_c pure   (exato, f_c = 1-Roff/Ron)
    P = R_on * T_on - R_off * T_off
    nP = R_on - R_off
    T_pure = P / nP
    e_pure = np.hypot(R_on * e_on, R_off * e_off) / nP

    # ---------- fig 1: o fit ----------
    fig, (ax, axr) = plt.subplots(2, 1, figsize=(7.5, 8), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1]},
                                  constrained_layout=True)
    for lab, T, e, col, mk in [("MPI on", T_on, e_on, "#c0392b", "o"),
                               ("MPI off", T_off, e_off, "#2980b9", "^"),
                               ("Mix (template DPS)", T_mix, e_mix, "#16a085", "s")]:
        ax.errorbar(c, d(T), yerr=d(e), fmt=mk, color=col, ms=4, capsize=2, label=lab)
        ax.step(bins, np.append(d(T), d(T)[-1]), where="post", color=col, lw=1.3)
    ax.step(bins, np.append(d(M_fit), d(M_fit)[-1]), where="post", color="k", lw=2,
            ls="--", label=f"fit: f={f_fit:.2f}")
    ax.step(bins, np.append(d(M_cnt), d(M_cnt)[-1]), where="post", color="gray", lw=2,
            ls=":", label=f"f da contagem = {f_cnt:.2f}")
    ax.set_yscale("log"); ax.set_ylabel("1/N dN/dX")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title(f"Template fit em {tag}", loc="left", fontsize=10)
    ax.grid(True, which="both", alpha=0.15)
    with np.errstate(divide="ignore", invalid="ignore"):
        for M, col, ls in [(M_fit, "k", "--"), (M_cnt, "gray", ":")]:
            r = np.where(T_on > 0, (M - T_on) / T_on * 100, np.nan)
            axr.step(bins, np.append(r, r[-1]), where="post", color=col, ls=ls, lw=1.8)
        axr.fill_between(c, -100 * e_on / T_on, 100 * e_on / T_on, color="red",
                         alpha=0.15, label="erro estat. de on")
    axr.axhline(0, color="k", lw=0.8)
    axr.set_ylabel("(fit-on)/on [%]"); axr.set_xlabel(r"$\Delta p_T^{\rm rel}(j_1,j_2)$")
    axr.legend(frameon=False, fontsize=8); axr.grid(True, alpha=0.3)
    fig.savefig(f"FIT_{tag}.png", dpi=180, bbox_inches="tight"); plt.close(fig)

    # ---------- fig 2: closure de FORMA: (on-off) vs mix ----------
    fig, (ax, axr) = plt.subplots(2, 1, figsize=(7.5, 8), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1]},
                                  constrained_layout=True)
    ax.errorbar(c, d(T_pure), yerr=d(e_pure), fmt="D", color="#6c3483", ms=4.5,
                capsize=2, label="(on - off), forma, area=1")
    ax.errorbar(c, d(T_mix), yerr=d(e_mix), fmt="s", color="#16a085", ms=4,
                capsize=2, label="mix, area=1")
    ax.errorbar(c, d(T_off), yerr=d(e_off), fmt="^", color="#2980b9", ms=4,
                capsize=2, alpha=0.6, label="off, area=1")
    for T, col in [(T_pure, "#6c3483"), (T_mix, "#16a085")]:
        ax.step(bins, np.append(d(T), d(T)[-1]), where="post", color=col, lw=1.3)
    ax.set_yscale("log"); ax.set_ylabel("1/N dN/dX"); ax.legend(frameon=False, fontsize=9)
    ax.set_title(f"Closure de forma: MPI puro vs mix  ({tag})", loc="left", fontsize=10)
    ax.grid(True, which="both", alpha=0.15)
    with np.errstate(divide="ignore", invalid="ignore"):
        ok = T_pure > 0
        r = np.where(ok, T_mix / T_pure, np.nan)
        er = r * np.hypot(e_mix / T_mix, e_pure / np.where(ok, T_pure, 1))
    axr.errorbar(c, r, yerr=er, fmt="s", color="#16a085", ms=4, capsize=2)
    axr.axhline(1, color="k", ls="--", lw=0.8)
    axr.set_ylim(0, min(3, np.nanmax(r) * 1.3)); axr.set_ylabel("mix / (on-off)")
    axr.set_xlabel(r"$\Delta p_T^{\rm rel}(j_1,j_2)$"); axr.grid(True, alpha=0.3)
    fig.savefig(f"CLOSURE_SHAPE_{tag}.png", dpi=180, bbox_inches="tight"); plt.close(fig)

    # ---------- fig 3: perfil de chi2 ----------
    fig, ax = plt.subplots(figsize=(6, 4.5), constrained_layout=True)
    ax.plot(fs, chi2s, color="k")
    ax.axvline(f_cnt, color="gray", ls=":", label=f"f contagem = {f_cnt:.2f}")
    ax.axvline(f_fit, color="r", ls="--", label=f"f fit = {f_fit:.2f}")
    ax.set_xlabel("f"); ax.set_ylabel(r"$\chi^2$"); ax.legend(frameon=False)
    ax.grid(True, alpha=0.3)
    fig.savefig(f"CHI2SCAN_{tag}.png", dpi=180, bbox_inches="tight"); plt.close(fig)
    print(f"Plots: FIT_{tag}.png  CLOSURE_SHAPE_{tag}.png  CHI2SCAN_{tag}.png")


if __name__ == "__main__":
    print("1. sigma_jj fiducial (MinBias)")
    sigma_jj, rel_jj = fiducial_xsec("dijetonly")

    print("2. NPZ on/off/mix")
    on, off, mix = merge_npz("on"), merge_npz("off"), merge_npz("mix")

    NZ_on, NZ_off = float(on[f"{args.zkey}_norm"][0]), float(off[f"{args.zkey}_norm"][0])
    N2_on, N2_off = float(on[f"{args.key}_norm"][0]), float(off[f"{args.key}_norm"][0])
    R_on, R_off = N2_on / NZ_on, N2_off / NZ_off
    # erro de R_2j: Poisson (pesos unitarios)
    rel_R = 1.0 / np.sqrt(N2_on) if N2_on > 0 else np.inf
    print(f"   R_2j(on)={R_on:.3e}  (N2={N2_on:.0f}, NZ={NZ_on:.0f})   "
          f"R_2j(off)={R_off:.3e}")

    print(f"3. Template fit em {args.key}")
    T_on, e_on = shape(on, args.key)
    T_off, e_off = shape(off, args.key)
    T_mix, e_mix = shape(mix, args.key)
    f, fm, fp, chi, fs_scan, chi2_scan = fit_f(T_on, e_on, T_off, e_off, T_mix, e_mix)
    f_cnt = 1.0 - R_off / R_on

    def sigma_eff(fval, f_lo, f_hi):
        if fval <= 0:
            return np.nan, np.nan
        se = sigma_jj / (fval * R_on)
        rel = np.sqrt(rel_jj**2 + rel_R**2 + (0.5 * (f_lo + f_hi) / fval)**2)
        return se, se * rel

    se_fit, ee_fit = sigma_eff(f, fm, fp)
    d_R = R_on - R_off                       # = sigma_jj/sigma_eff (formula de bolso)
    se_cnt = sigma_jj / d_R
    rel_dR = np.hypot(R_on / np.sqrt(N2_on), R_off / np.sqrt(N2_off)) / d_R
    ee_cnt = se_cnt * np.hypot(rel_jj, rel_dR)

    print("\n" + "=" * 62)
    print(f"sigma_jj fiducial      : {sigma_jj:.4e} pb  (+-{rel_jj:.1%})")
    print(f"R_2j = N(Z+>=2j)/N(Z)  : {R_on:.4e}  (+-{rel_R:.1%})")
    print("-" * 62)
    print(f"f (template fit)       : {f:.3f} (-{fm:.3f}/+{fp:.3f})  chi2/ndof={chi:.2f}")
    print(f"f (contagem 1-Roff/Ron): {f_cnt:.3f}")
    print("-" * 62)
    print(f"sigma_DPS/sigma_Z      : {f*R_on:.3e}  (= sigma_jj/sigma_eff)")
    print(f"sigma_eff (fit)        : {se_fit/PB_PER_MB:.1f} +- {ee_fit/PB_PER_MB:.1f} mb")
    print(f"sigma_eff (contagem)   : {se_cnt/PB_PER_MB:.1f} +- {ee_cnt/PB_PER_MB:.1f} mb")
    print("=" * 62)
    print("Sanidade: sigma_eff esperado ~15-30 mb; compare com sigma_ND/kappa "
          "(kappa de (on-off)/mix).")

    make_plots(get_bins("on", args.key), T_on, e_on, T_off, e_off, T_mix, e_mix,
               f, f_cnt, R_on, R_off, fs_scan, chi2_scan, args.key)