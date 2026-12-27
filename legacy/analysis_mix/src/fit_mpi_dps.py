#!/usr/bin/env python3
"""
fit_mpi_dps.py (v8)

Objetivo: medir a TAXA de DPS que descreve o MPI.

Modelo:
    R_MPI(x) = A_fit * T_DPS(x)

    A_fit = taxa de DPS por Z (adimensional) que melhor descreve o excesso ON-OFF

v8: plots reescritos (dados=pontos, modelo=histograma+banda, razao, pulls);
    VIF opcional na variancia do mix (--vif-z, --vif-p); removido sigma_sel/A (formula errada).

Metricas de forma (identicas ao V4):
    chi2_fit / ndof, fracL1, A_fit/int_RMPI

Covariancias:
    C_MPI    = diag(var_R_MPI)/(w_i w_j)
    C_T_DPS  = J diag(var_mix_raw) J^T       (J = Jacobiano da normalizacao)

Uso:
    python3 fit_mpi_dps.py <merged.npz> <outdir> [--vif-z 3.0 --vif-p 1.24]
"""

import sys, os, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =============================================================================
# ARGS
# =============================================================================
ap = argparse.ArgumentParser()
ap.add_argument("input")
ap.add_argument("outdir")
ap.add_argument("--vif-z", type=float, default=1.0,
                help="VIF (reuso de Z no mixing) para observaveis que dependem do Z (ds*). Ex.: 3.0")
ap.add_argument("--vif-p", type=float, default=1.0,
                help="VIF (reuso de parceiros de dijato) para os demais observaveis. Ex.: 1.24")
args = ap.parse_args()

INPUT, OUTDIR = args.input, args.outdir
os.makedirs(OUTDIR, exist_ok=True)


VIF_Z_OBS = ("ds",)   # observaveis que dependem do Z; edite se dptrel/outros dependem tambem


TITLE = (r"Work in Progress    $pp \rightarrow Z + \mathrm{jets}$    "
         r"$\sqrt{s}=13$ TeV")

BASE_CUTS = (
    r"$60 < m_{\mu\mu} < 120$ GeV" "\n"
    r"$p_T^\mu > 20$ GeV, $|\eta^\mu| < 2.5$" "\n"
    r"Anti-$k_t$, $R=0.5$ (charged), $p_T^{\rm jet}>20$ GeV, $|\eta^{\rm jet}|<2.0$"
)

OBS = {
    "dptrel":     ("bins_dptrel",    r"$\Delta p_T^{\rm rel}(j_1,j_2)$", None),
    "dptrel_cz10":("bins_dptrel",    r"$\Delta p_T^{\rm rel}(j_1,j_2)$", r"$p_T^Z<10$ GeV"),
    "dptrel_cz2": ("bins_dptrel",    r"$\Delta p_T^{\rm rel}(j_1,j_2)$", r"$p_T^Z<2$ GeV"),
    "ds":         ("bins_ds",        r"$\Delta S(Z,\mathrm{dijet})$ [rad]", None),
    "ds_cz10":    ("bins_ds",        r"$\Delta S(Z,\mathrm{dijet})$ [rad]", r"$p_T^Z<10$ GeV"),
    "ds_cz2":     ("bins_ds",        r"$\Delta S(Z,\mathrm{dijet})$ [rad]", r"$p_T^Z<2$ GeV"),
    "ptj1_incl":  ("bins_ptj1",      r"$p_T(j_1)$ [GeV]", None),
    "ptj1_cz10":  ("bins_ptj1",      r"$p_T(j_1)$ [GeV]", r"$p_T^Z<10$ GeV"),
    "ptj1_cz2":   ("bins_ptj1",      r"$p_T(j_1)$ [GeV]", r"$p_T^Z<2$ GeV"),
    "ptj2_incl":  ("bins_ptj2",      r"$p_T(j_2)$ [GeV]", None),
    "ptj2_cz10":  ("bins_ptj2",      r"$p_T(j_2)$ [GeV]", r"$p_T^Z<10$ GeV"),
    "ptj2_cz2":   ("bins_ptj2",      r"$p_T(j_2)$ [GeV]", r"$p_T^Z<2$ GeV"),
    "dphijj":     ("bins_dphijj",    r"$\Delta\phi(j_1,j_2)$ [rad]", None),
    "dphijj_cz10":("bins_dphijj_cz10",r"$\Delta\phi(j_1,j_2)$ [rad]", r"$p_T^Z<10$ GeV"),
    "dphijj_cz2": ("bins_dphijj_cz2",r"$\Delta\phi(j_1,j_2)$ [rad]", r"$p_T^Z<2$ GeV"),
    "ptjj":       ("bins_ptjj",      r"$p_T(JJ)$ [GeV]", None),
}


def z_norm_key(key):
    if key.endswith("_cz10"): return "ptz_cz10"
    if key.endswith("_cz2"):  return "ptz_cz2"
    return "ptz_incl"


def shape_with_cov(raw, var_raw, widths):
    I = float(np.sum(raw))
    if not np.isfinite(I) or I == 0.0:
        raise RuntimeError(f"I invalido: {I}")
    n = len(raw); inv_I = 1.0/I
    J = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            J[i, j] = ((1.0 if i == j else 0.0) * inv_I / widths[i]
                       - raw[i] * inv_I * inv_I / widths[i])
    cov_raw   = np.diag(var_raw)
    cov_shape = J @ cov_raw @ J.T
    cov_shape = 0.5 * (cov_shape + cov_shape.T)
    return raw / (I * widths), cov_shape, I


def fit_A(y, t, cov_y, cov_t, niter=50, tol=1e-12):
    """Fit iterativo. NAO usa sigma_eff."""
    Cinv = np.linalg.pinv(cov_y, rcond=1e-12)
    den = float(t @ Cinv @ t)
    if den <= 0: return np.nan, np.nan, np.nan, 0, None
    A = float(t @ Cinv @ y) / den
    for _ in range(niter):
        C = cov_y + A*A * cov_t
        Cinv = np.linalg.pinv(C, rcond=1e-12)
        den = float(t @ Cinv @ t)
        if den <= 0: return np.nan, np.nan, np.nan, 0, None
        A_new = float(t @ Cinv @ y) / den
        if abs(A_new - A) <= tol * max(abs(A_new), 1e-30):
            A = A_new; break
        A = A_new
    C = cov_y + A*A * cov_t
    Cinv = np.linalg.pinv(C, rcond=1e-12)
    err = 1.0/np.sqrt(float(t @ Cinv @ t))
    r = y - A * t
    return A, err, float(r @ Cinv @ r), len(y)-1, Cinv


# =============================================================================
# PLOT
# =============================================================================
def plot_fit(out, bins, idx, y_f, cov_y_f, t_f, cov_t_f, A, dA, chi2_f, ndof,
             I_phys, xlabel, title="", info_txt="", y_all=None, ey_all=None):
    bins = np.asarray(bins, float)
    ctr = 0.5 * (bins[:-1] + bins[1:])
    xf = ctr[idx]
    lo, hi = bins[:-1][idx], bins[1:][idx]
    ey = np.sqrt(np.clip(np.diag(cov_y_f), 0, None))
    # modelo A*T com erro de T (diagonal) e de A, somados em quadratura
    em = np.sqrt((A * np.sqrt(np.clip(np.diag(cov_t_f), 0, None))) ** 2 + (dA * t_f) ** 2)
    model = A * t_f
    # incerteza total usada no chi2 (sem A-erro): C = Cy + A^2 Ct
    C = cov_y_f + A ** 2 * cov_t_f
    pull = (y_f - model) / np.sqrt(np.clip(np.diag(C), 1e-300, None))

    fig, (ax, axr, axp) = plt.subplots(3, 1, figsize=(7, 8.5), sharex=True, constrained_layout=True,
                                       gridspec_kw={"height_ratios": [3, 1, 1]})
    # --- painel principal: dados = pontos; modelo = histograma + banda ---
    out_mask = np.ones(len(ctr), bool); out_mask[idx] = False
    if y_all is not None and out_mask.any():               # bins fora do fit, em cinza
        ax.errorbar(ctr[out_mask], y_all[out_mask], yerr=ey_all[out_mask] if ey_all is not None else None,
                    fmt="o", ms=3, color="0.65", mfc="none", label="fora do ajuste")
    ax.fill_between(np.append(lo, hi[-1]), np.append(model + em, (model + em)[-1]),
                    np.append(np.maximum(model - em, 1e-300), np.maximum(model - em, 1e-300)[-1]),
                    step="post", color="C1", alpha=0.3, lw=0)
    ax.stairs(model, np.append(lo, hi[-1]), color="C1", lw=1.8, baseline=None,
              label=r"$A\,T_{\rm DPS}$ (event mixing, 2HS indep.)")
    ax.errorbar(xf, y_f, yerr=ey, xerr=(hi - lo) / 2, fmt="o", ms=4, color="k", capsize=0, lw=1,
                label=r"Pythia8: ON $-$ OFF ($R_{\rm MPI}$)")
    pos = y_f[y_f > 0]
    ax.set_yscale("log")
    if pos.size:
        ax.set_ylim(pos.min() / 5, pos.max() * 8)           # pontos <=0 saem do eixo log: avisar
    nneg = int(np.sum(y_f <= 0))
    ax.set_ylabel(r"$\frac{1}{N_Z}\,\frac{dN}{dx}$   [por unidade de $x$]")
    ax.set_title(title, loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    txt = (info_txt + f"\n$A=({A:.3g}\\pm{dA:.2g})$ por $Z$"
           f"\n$A/\\int R_{{\\rm MPI}}={A / I_phys:.3f}$"
           f"\n$\\chi^2/{{\\rm ndf}}={chi2_f:.1f}/{ndof}={chi2_f / max(ndof, 1):.2f}$")
    if nneg:
        txt += f"\n[{nneg} bin(s) com $R\\leq0$ nao aparecem em log]"
    ax.text(0.02, 0.03, txt, transform=ax.transAxes, fontsize=8, va="bottom",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.6", alpha=0.9))
    # --- razao dado/modelo: so erro do dado; banda = incerteza do modelo ---
    r = y_f / model
    axr.axhline(1, color="k", lw=0.8, ls="--")
    up, dn = 1 + em / model, 1 - em / model
    axr.fill_between(np.append(lo, hi[-1]), np.append(up, up[-1]), np.append(dn, dn[-1]),
                     step="post", color="C1", alpha=0.3, lw=0)
    axr.errorbar(xf, r, yerr=ey / model, xerr=(hi - lo) / 2, fmt="o", ms=3.5, color="k", lw=1)
    axr.set_ylabel(r"dado / $(A\,T)$")
    axr.set_ylim(0, 2.5)
    # --- pulls (usa a MESMA covariancia do chi2) ---
    axp.axhline(0, color="k", lw=0.8)
    for yline in (-2, 2):
        axp.axhline(yline, color="0.7", lw=0.6, ls=":")
    axp.bar(xf, pull, width=(hi - lo) * 0.8, color=np.where(np.abs(pull) > 2, "C3", "C0"))
    axp.set_ylabel("pull")
    axp.set_xlabel(xlabel)
    axp.set_ylim(-4, 4)
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)


# =============================================================================

print(f"Lendo: {INPUT}")
data = np.load(INPUT)

summary = []

for key, (bins_key, xlabel, cut_label) in OBS.items():
    print(f"\nProcessando {key}")
    try:
        bins = np.asarray(data[bins_key], dtype=float)
    except KeyError:
        print(f"  [SKIP] {bins_key} ausente"); continue

    widths = np.diff(bins); zk = z_norm_key(key)

    try:
        on_sw   = np.asarray(data[f"on_{key}_sumw"],   dtype=float)
        on_sw2  = np.asarray(data[f"on_{key}_sumw2"],  dtype=float)
        off_sw  = np.asarray(data[f"off_{key}_sumw"],  dtype=float)
        off_sw2 = np.asarray(data[f"off_{key}_sumw2"], dtype=float)
        on_nz   = float(np.asarray(data[f"on_{zk}_norm"],  dtype=float).ravel()[0])
        off_nz  = float(np.asarray(data[f"off_{zk}_norm"], dtype=float).ravel()[0])
        mix_sw  = np.asarray(data[f"mix_{key}_sumw"],  dtype=float)
        mix_sw2 = np.asarray(data[f"mix_{key}_sumw2"], dtype=float)
        mix_nz  = float(np.asarray(data[f"mix_{key}_norm"], dtype=float).ravel()[0])
    except KeyError as exc:
        print(f"  [SKIP] {exc}"); continue

    if on_nz <= 0 or off_nz <= 0 or mix_nz <= 0:
        print(f"  [SKIP] norm invalida"); continue

    # MPI: taxa por Z
    r_mpi     = on_sw/on_nz - off_sw/off_nz
    var_r_mpi = on_sw2/on_nz**2 + off_sw2/off_nz**2
    y         = r_mpi / widths
    cov_y     = np.diag(var_r_mpi) / np.outer(widths, widths)
    I_phys    = float(np.sum(r_mpi))

    # DPS: shape + cov pela normalizacao
    mix_raw     = mix_sw / mix_nz
    vif = args.vif_z if key.split("_")[0] in VIF_Z_OBS else args.vif_p
    var_mix_raw = vif * np.maximum(mix_sw2, 0.0) / mix_nz**2
    print(f"  VIF aplicado no mix = {vif}")
    try:
        t_dps, cov_t_dps, _ = shape_with_cov(mix_raw, var_mix_raw, widths)
    except RuntimeError as exc:
        print(f"  [SKIP] DPS: {exc}"); continue

    # bins validos
    ey = np.sqrt(np.maximum(np.diag(cov_y), 0.0))
    et = np.sqrt(np.maximum(np.diag(cov_t_dps), 0.0))
    ok = (np.isfinite(y) & np.isfinite(t_dps) & (ey > 0) & (et > 0))
    if np.count_nonzero(ok) < 3:
        print(f"  [SKIP] bins insuficientes"); continue

    idx = np.where(ok)[0]
    y_f, t_f = y[idx], t_dps[idx]
    cov_y_f = cov_y[np.ix_(idx, idx)]
    cov_t_f = cov_t_dps[np.ix_(idx, idx)]

    # fit livre (V4)
    A, dA, chi2_f, ndof, _ = fit_A(y_f, t_f, cov_y_f, cov_t_f)
    if not np.isfinite(A):
        print(f"  [SKIP] fit falhou"); continue
    chi2ndf_f = chi2_f / ndof if ndof > 0 else np.nan

    # metricas
    ratio_A_int = A / I_phys if I_phys != 0 else np.nan
    resid  = y_f - A * t_f
    w_f    = widths[idx]
    L1_res = float(np.sum(np.abs(resid) * w_f))
    L1_sig = float(np.sum(np.abs(y_f)  * w_f))
    fracL1 = 1.0 - L1_res / L1_sig if L1_sig > 0 else np.nan

    # log
    print(f"  int(R_MPI)   = {I_phys:.6g}")
    print(f"  A_fit        = {A:.6g} +/- {dA:.3g}    "
          f"<- TAXA de DPS por Z")
    print(f"  A/int_RMPI   = {ratio_A_int:.4f}")
    print(f"  chi2_fit     = {chi2_f:.3f}/{ndof} = {chi2ndf_f:.3f}")
    print(f"  fracL1       = {fracL1:.4f}  ({100*fracL1:.2f}%)")

    summary.append((key, I_phys, A, dA, ratio_A_int, chi2_f, ndof, chi2ndf_f,
                    fracL1))

    # ---------------- PLOT ----------------
    out = os.path.join(OUTDIR, f"fit_MPI_DPS_{key}.png")
    info = BASE_CUTS + (("\n" + cut_label) if cut_label else "")
    plot_fit(out, bins, idx, y_f, cov_y_f, t_f, cov_t_f, A, dA, chi2_f, ndof,
             I_phys, xlabel, TITLE, info, y_all=y, ey_all=ey)
    print(f"  Saved: {out}")


# =============================================================================
# SUMMARY
# =============================================================================
sfile = os.path.join(OUTDIR, "fit_mpi_dps_summary.txt")
with open(sfile, "w") as f:
    f.write("# === FORMA (V4) ===      "
            "                                        "
            "      === TAXA ===\n")
    f.write("# obs  int_RMPI  A_fit  err_A  A_over_int  "
            "chi2_fit  ndof  chi2_fit_ndof  fracL1\n")
    for row in summary:
        (key, I, A, dA, rA, c2f, nd, c2nf, L1) = row
        f.write(f"{key:20s} {I:.8g} {A:.8g} {dA:.8g} {rA:.6g} "
                f"{c2f:.8g} {nd:d} {c2nf:.8g} {L1:.6g}\n")

print(f"\nResumo salvo em:\n  {sfile}")
print("Concluido.")