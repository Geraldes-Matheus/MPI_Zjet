#!/usr/bin/env python3
"""
val_merge.py  (v3)
Junta os partials das validacoes, produz plots e uma tabela PASS/WARN/FAIL.

Uso:
  python3 val_merge.py <dir_zside> <dir_dijet> <dir_combined> [--dir-mixcheck DIR]
                       [--vif-z X --vif-p X] [--outdir DIR]

Mudancas da v3 (em relacao a v2):
  * FUNIL de selecao por amostra (lidos -> Z -> Z+>=2 jatos -> cenarios de pT(Z));
  * testes de independencia do mix em DOIS niveis de clusterizacao:
      - SEPARADA (jatos so dos parceiros, Z so do lado Z): tem que dar
        independencia exata; FAIL aqui = problema na construcao do mix;
      - CONJUNTA (a da analise): se falha mas a separada passa, o desvio e'
        sobreposicao entre o recuo hadronico do lado Z e os jatos do parceiro
        (efeito de topologia). Vira WARN, com a magnitude reportada, em vez de FAIL;
  * a curva 'mix (clust. separada)' aparece no painel dphi(Z,JJ).

Da v2: normaliza pela SOMA DOS PESOS; dijet-only pesa cada arquivo por
sigma_gen/N e divide por F_b; barras do mix inflacionadas por sqrt(VIF);
fechamento de sigma_jet e sigma_sel; rotulos de pi corretos.
"""
import sys, os, glob, math, json, argparse
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("dir_zside")
ap.add_argument("dir_dijet")
ap.add_argument("dir_combined")
ap.add_argument("--dir-mixcheck", default=None)
ap.add_argument("--vif-z", type=float, default=None)
ap.add_argument("--vif-p", type=float, default=None)
ap.add_argument("--outdir", default=".")
ap.add_argument("--chi2-warn", type=float, default=2.0)
ap.add_argument("--chi2-fail", type=float, default=3.0)
ap.add_argument("--z-fail", type=float, default=3.0)
ap.add_argument("--rel-tol", type=float, default=0.003,
                help="tolerancia relativa aceita no fechamento mesmo se |z|>z-fail")
args = ap.parse_args()
os.makedirs(args.outdir, exist_ok=True)
plt.rcParams.update({"font.size": 10, "font.family": "serif"})
PI_T = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi]
PI_L = ["0", r"$\pi/4$", r"$\pi/2$", r"$3\pi/4$", r"$\pi$"]
SOFT_NOTE = " [rebaixado FAIL->WARN: a clusterizacao SEPARADA passa => sobreposicao Z-lado/parceiro]"


# ----------------------------------------------------------------------------
# utilidades
# ----------------------------------------------------------------------------
class Summary:
    def __init__(self):
        self.rows = []

    def add(self, status, name, detail=""):
        self.rows.append((status, name, detail))
        print(f"  [{status:4s}] {name}  {detail}")


S = Summary()


def collect(d, pattern):
    files = sorted(glob.glob(os.path.join(d, pattern)))
    print(f"  {os.path.join(d, pattern)}: {len(files)} arquivo(s)")
    return files


def scale_vec(k, v, f):
    if k.startswith("n__"):
        return v * np.array([1.0, f, f * f])
    if k.startswith("mom__"):
        return v * np.array([f, f * f, f, f, f, f, f])
    if k.endswith("__sumw2"):
        return v * f * f
    if k.startswith(("h__", "h2__", "sj__sumwn", "sel__sumw")):
        return v * f
    return v


def merge_npz(files, scales=None):
    acc = {}
    for i, fp in enumerate(files):
        f = 1.0 if scales is None else scales[i]
        d = np.load(fp)
        for k in d.files:
            if k.startswith(("b__", "meta__", "ck__", "sj__thr")):
                acc.setdefault(k, d[k].astype(float).copy())
                continue
            v = scale_vec(k, d[k].astype(float), f)
            acc[k] = acc[k] + v if k in acc else v.copy()
    return acc


def unit(m, scn, obs):
    sw = m[f"h__{scn}__{obs}__sumw"]
    sw2 = m[f"h__{scn}__{obs}__sumw2"]
    tot = sw.sum()
    if tot <= 0:
        return np.zeros_like(sw), np.zeros_like(sw)
    return sw / tot, np.sqrt(sw2) / tot


def chi2(a, ea, b, eb):
    var = ea ** 2 + eb ** 2
    ok = var > 0
    if ok.sum() < 2:
        return float("nan"), 0
    return float(np.sum((a[ok] - b[ok]) ** 2 / var[ok])), int(ok.sum() - 1)


def grade_chi2(name, c, ndf, extra="", soft=False):
    """soft=True: um FAIL vira WARN (usado quando a clusterizacao separada passa)."""
    if ndf <= 0 or not np.isfinite(c):
        S.add("WARN", name, "sem estatistica suficiente " + extra)
        return "WARN"
    r = c / ndf
    st = "PASS" if r < args.chi2_warn else ("WARN" if r < args.chi2_fail else "FAIL")
    if soft and st == "FAIL":
        st, extra = "WARN", extra + SOFT_NOTE
    S.add(st, name, f"chi2/ndf = {c:.1f}/{ndf} = {r:.2f} {extra}")
    return st


def grade_z(name, z, extra="", soft=False):
    st = "PASS" if abs(z) < args.z_fail else "FAIL"
    if soft and st == "FAIL":
        st, extra = "WARN", extra + SOFT_NOTE
    S.add(st, name, f"z = {z:+.2f} {extra}")
    return st


def moment_stats(m, key, vif=1.0):
    if key not in m:
        return None
    Sw, Sw2, Sx, Sy, Sxx, Syy, Sxy = m[key]
    if Sw <= 0 or Sw2 <= 0:
        return None
    neff = Sw * Sw / Sw2 / vif
    mx, my = Sx / Sw, Sy / Sw
    vx, vy = max(Sxx / Sw - mx * mx, 0.0), max(Syy / Sw - my * my, 0.0)
    cov = Sxy / Sw - mx * my
    ex, ey = math.sqrt(vx / neff), math.sqrt(vy / neff)
    r = cov / math.sqrt(vx * vy) if vx > 0 and vy > 0 else 0.0
    zr = math.atanh(max(min(r, 0.999999), -0.999999)) * math.sqrt(max(neff - 3, 1.0))
    return dict(mx=mx, ex=ex, zx=mx / ex if ex > 0 else 0.0, my=my, ey=ey,
                zy=my / ey if ey > 0 else 0.0, r=r, zr=zr, neff=neff)


def flat_chi2(m, scn, obs, vif=1.0):
    sw = m[f"h__{scn}__{obs}__sumw"]
    sw2 = m[f"h__{scn}__{obs}__sumw2"] * vif
    tot, exp = sw.sum(), sw.sum() / len(sw)
    ok = sw2 > 0
    return float(np.sum((sw[ok] - exp) ** 2 / sw2[ok])), int(ok.sum() - 1)


def ratio_panel(axr, centers, c, e, rc, re, color, fmt="o"):
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(rc > 0, c / rc, np.nan)
        rerr = np.where(
            rc > 0,
            np.sqrt((e / np.where(rc > 0, rc, 1)) ** 2 + (c * re / np.where(rc > 0, rc ** 2, 1)) ** 2),
            np.nan,
        )
    axr.errorbar(centers, r, yerr=rerr, fmt=fmt, color=color, ms=3, capsize=2)


def overlay(fname, title, xlabel, bins, series, ref, rlabel, logy=False, pi_axis=False):
    """series: lista de (label, c, e, cor, fmt); ref: indice da referencia do ratio."""
    centers = 0.5 * (bins[:-1] + bins[1:])
    fig, (ax, axr) = plt.subplots(2, 1, figsize=(7, 7), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1]}, constrained_layout=True)
    for i, (lab, c, e, col, fmt) in enumerate(series):
        if i == ref:   # referencia: banda + degrau, para nao ficar escondida atras dos pontos
            ax.fill_between(bins, np.append(np.maximum(c - e, 0), np.maximum(c[-1] - e[-1], 0)),
                            np.append(c + e, c[-1] + e[-1]), step="post", color=col, alpha=0.25, lw=0)
            ax.step(bins, np.append(c, c[-1]), where="post", color=col, lw=2.2, label=lab, zorder=2)
        else:
            ax.errorbar(centers, c, yerr=e, fmt=fmt, color=col, ms=4, capsize=2, label=lab, zorder=3)
    for i, (lab, c, e, col, fmt) in enumerate(series):
        if i != ref:
            ratio_panel(axr, centers, c, e, series[ref][1], series[ref][2], col, fmt)
    ax.set_ylabel("fracao por bin")
    if logy and any(s[1].max() > 0 for s in series):
        ax.set_yscale("log")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title(title, loc="left", fontsize=9)
    ax.grid(True, alpha=0.15)
    axr.axhline(1, color="k", ls="--", lw=0.8)
    axr.set_ylim(0, 2)
    axr.set_ylabel(rlabel)
    axr.set_xlabel(xlabel)
    axr.grid(True, alpha=0.3)
    if pi_axis:
        axr.set_xticks(PI_T)
        axr.set_xticklabels(PI_L)
    fig.savefig(os.path.join(args.outdir, fname), dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {fname}")


# ----------------------------------------------------------------------------
# PARTE 0: mixcheck (estrutura, pesos, vetos, reuso)  -> tambem fornece os VIF
# ----------------------------------------------------------------------------
VIF_Z, VIF_P = 1.0, 1.0
N_PART = None
m_vtx = {}
print("=== Mixcheck ===")
ck_dir = args.dir_mixcheck
ck_files = collect(ck_dir, "partial_val_mixcheck_mix_*.npz") if ck_dir else []
if ck_files:
    tot = Counter()
    mins, maxs, npart_set = [], [], set()
    for fp in ck_files:
        d = np.load(fp)
        for k in d.files:
            if k.startswith("ck__"):
                if k in ("ck__wmin", "ck__wmax", "ck__z_max", "ck__p_max", "ck__npart", "ck__neff",
                         "ck__zhist", "ck__phist", "ck__n21", "ck__n31"):
                    continue
                tot[k] += float(d[k][0])
        npart_set.add(int(d["ck__npart"][0]))
        mins.append(float(d["ck__wmin"][0])); maxs.append(float(d["ck__wmax"][0]))
        for k in ("ck__zhist", "ck__phist", "ck__n21", "ck__n31"):
            tot[k] = tot[k] + d[k] if k in tot and isinstance(tot[k], np.ndarray) else d[k].copy()
        tot["z_max_all"] = max(tot.get("z_max_all", 0), float(d["ck__z_max"][0]))
        tot["p_max_all"] = max(tot.get("p_max_all", 0), float(d["ck__p_max"][0]))
    m_vtx = merge_npz(ck_files)
    N_PART = npart_set.pop() if len(npart_set) == 1 else None
    if N_PART is None:
        S.add("FAIL", "N de parceiros consistente entre os jobs", f"valores: {sorted(npart_set)}")
        N_PART = 1
    nev = tot["ck__nev"]
    S.add("PASS" if nev == tot["ck__nout_json"] else "FAIL", "n_eventos lidos == n_output_events do mix.json",
          f"{int(nev)} vs {int(tot['ck__nout_json'])}")
    S.add("PASS" if tot["ck__n21"][1] == nev else "FAIL", "cada evento tem exatamente 1 vertice de Z (status 21)",
          f"hist [0,1,2,3,4+] = {tot['ck__n21'].astype(int).tolist()}")
    S.add("PASS" if tot["ck__n31"][N_PART] == nev else "FAIL",
          f"cada evento tem exatamente N={N_PART} vertices de parceiro (status 31)",
          f"hist [0..4,5+] = {tot['ck__n31'].astype(int).tolist()}")
    rel = abs(tot["ck__wsum"] / tot["ck__expw"] - 1.0) if tot["ck__expw"] > 0 else 1.0
    S.add("PASS" if rel < 1e-6 else "FAIL", "soma dos pesos == z_weight_sum * sigma_sel^N / N!",
          f"soma = {tot['ck__wsum']:.6g}, esperado = {tot['ck__expw']:.6g}, desvio rel = {rel:.1e}")
    S.add("PASS" if tot["ck__badw"] == 0 else "FAIL", "pesos finitos", f"{int(tot['ck__badw'])} invalidos")
    if tot.get("ck__negw", 0) > 0:
        neg_n = int(tot["ck__negw"])
        S.add("INFO", "pesos negativos (NLO/MiNNLO)", f"{neg_n}/{int(nev)} ({100.0 * neg_n / max(nev, 1):.2f}%)")
    spread = (max(maxs) - min(mins)) / min(mins) if min(mins) > 0 else float("inf")
    S.add("PASS" if spread < 1e-6 else "INFO", "pesos uniformes",
          f"min = {min(mins):.6g}, max = {max(maxs):.6g} (nao uniformes so e' esperado se o w_Z do Z-only variar)")
    for key_, label in (("ck__ptz_viol", "pT(Z) < corte do mixer (VAL_PTZ_PRE)"),
                        ("ck__zveto_viol", "lado Z sem jato acima do veto"),
                        ("ck__pmu_viol", "parceiros sem muon acima do veto"),
                        ("ck__ppre_viol", "parceiros passam no prefiltro (se ligado)"),
                        ("ck__noz", "Z identificavel em todo evento")):
        S.add("PASS" if tot[key_] == 0 else "FAIL", label, f"{int(tot[key_])} violacoes")
    VIF_Z = tot["ck__z_m2"] / tot["ck__z_m"] if tot["ck__z_m"] > 0 else 1.0
    VIF_P = tot["ck__p_m2"] / tot["ck__p_m"] if tot["ck__p_m"] > 0 else 1.0
    S.add("INFO", "reuso do Z", f"K efetivo = {tot['ck__z_m'] / tot['ck__z_u']:.2f} copias por Z, "
          f"VIF_Z = {VIF_Z:.2f}, maximo = {int(tot['z_max_all'])}")
    S.add("PASS" if VIF_P < 1.5 else "WARN", "reuso dos parceiros",
          f"unicos/sorteios = {tot['ck__p_u'] / tot['ck__p_m']:.3f}, VIF_P = {VIF_P:.2f}, "
          f"maximo = {int(tot['p_max_all'])} (VIF alto = poucos parceiros distintos)")
    # grafico de multiplicidade
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, key_, ttl in ((axs[0], "ck__zhist", "copias de cada Z"),
                          (axs[1], "ck__phist", "usos de cada parceiro")):
        ax.bar(np.arange(21)[1:], tot[key_][1:], color="#16a085")
        ax.set_yscale("log"); ax.set_xlabel("multiplicidade (20 = >=20)"); ax.set_title(ttl, fontsize=10)
    fig.savefig(os.path.join(args.outdir, "VAL_mixcheck_multiplicity.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    # independencia nivel gerador (parceiro lider, sem cortes de analise)
    fl, nd = flat_chi2(m_vtx, "vtx", "dphi_zj", VIF_Z)
    grade_chi2("[gerador] dphi(Z, jato lider do parceiro) plano", fl, nd, f"(VIF_Z={VIF_Z:.1f})")
    ms = moment_stats(m_vtx, "mom__vtx__cos", VIF_Z)
    if ms:
        grade_z("[gerador] <cos dphi(Z,j)> = 0", ms["zx"], f"({ms['mx']:+.4f} +- {ms['ex']:.4f})")
        grade_z("[gerador] <cos 2dphi(Z,j)> = 0", ms["zy"], f"({ms['my']:+.4f} +- {ms['ey']:.4f})")
    for key_, label in (("mom__vtx__ptz_ptj1", "pT(Z) x pT(j1 do parceiro)"),
                        ("mom__vtx__etaz_etaj1", "eta(Z) x eta(j1 do parceiro)")):
        ms = moment_stats(m_vtx, key_, VIF_Z)
        if ms:
            grade_z(f"[gerador] correlacao de Pearson {label} = 0", ms["zr"], f"(r = {ms['r']:+.4f})")
else:
    S.add("WARN", "mixcheck ausente", "sem estrutura/pesos/vetos/reuso; erros do mix subestimados (VIF=1)")
if args.vif_z is not None:
    VIF_Z = args.vif_z
if args.vif_p is not None:
    VIF_P = args.vif_p
print(f"VIF usados: Z = {VIF_Z:.2f}, parceiros = {VIF_P:.2f}")

# ----------------------------------------------------------------------------
# PARTE 1: Z-side
# ----------------------------------------------------------------------------
print("=== Z-side ===")
mz = merge_npz(collect(args.dir_zside, "partial_val_zside_zonly_*.npz"))
mm = merge_npz(collect(args.dir_zside, "partial_val_zside_mix_*.npz"))
Z_OBS = {"ptz": r"$p_T^Z$ [GeV]", "ptzlow": r"$p_T^Z$ [GeV] (0-15)", "etaz": r"$\eta^Z$",
         "phiz": r"$\phi^Z$", "mass": r"$m(\mu\mu)$ [GeV]",
         "mu1pt": r"$p_T(\mu_1)$ [GeV]", "mu2pt": r"$p_T(\mu_2)$ [GeV]"}
if "n__all" in mz and "n__mix" in mm:
    for obs, xl in Z_OBS.items():
        bins = mz[f"b__{obs}"]
        c_all, e_all = unit(mz, "all", obs)
        c_cl, e_cl = unit(mz, "clean", obs)
        c_lp, e_lp = unit(mz, "clean_lowptz", obs)
        c_mx, e_mx = unit(mm, "mix", obs)
        e_mx = e_mx * math.sqrt(VIF_Z)
        overlay(f"VAL_zside_{obs}.png", f"Validacao Z-side: {obs}", xl, bins,
                [("Zonly (sem veto)", c_all, e_all, "gray", ":"),
                 ("Zonly (veto)", c_cl, e_cl, "black", "o"),
                 ("Zonly (veto, pTZ<corte)  <- referencia", c_lp, e_lp, "#2980b9", "^"),
                 (f"Mix (erro x sqrt(VIF_Z={VIF_Z:.1f}))", c_mx, e_mx, "#16a085", "s")],
                ref=2, rlabel="/ Zonly(veto,pTZ<corte)", logy=(obs not in ("phiz", "etaz")))
        c, nd = chi2(c_mx, e_mx, c_lp, e_lp)
        grade_chi2(f"[Z-side] mix vs Zonly(veto, pTZ<corte): {obs}", c, nd)
    nb = float(mm["meta__nbad"][0]) if "meta__nbad" in mm else 0
    S.add("PASS" if nb == 0 else "FAIL", "[Z-side] eventos mix sem vertice de Z unico", f"{int(nb)}")
else:
    S.add("WARN", "[Z-side] sem arquivos zonly e/ou mix", "")

# ----------------------------------------------------------------------------
# PARTE 2: dijet-side + fechamento de normalizacao
# ----------------------------------------------------------------------------
print("=== Dijet-side ===")
dj_files = collect(args.dir_dijet, "partial_val_dijet_dijet_*.npz")
mx_files = collect(args.dir_dijet, "partial_val_dijet_mix_*.npz")
if dj_files and mx_files:
    bins_of = [tuple(np.load(fp)["meta__bin"].tolist()) for fp in dj_files]
    cnt = Counter(bins_of)
    print("  bins de pTHat e arquivos por bin:",
          ", ".join(f"{b[0]:g}-{'inf' if b[1] < 0 else format(b[1], 'g')}: {n}" for b, n in sorted(cnt.items())))
    md = merge_npz(dj_files, scales=[1.0 / cnt[b] for b in bins_of])
    mmix = merge_npz(mx_files)
    D_OBS = {"ptj1": r"$p_T(j_1)$ [GeV]", "ptj2": r"$p_T(j_2)$ [GeV]", "etaj1": r"$\eta(j_1)$",
             "etaj2": r"$\eta(j_2)$", "dphi_jj": r"$\Delta\phi(j_1,j_2)$ [rad]", "mjj": r"$m(j_1,j_2)$ [GeV]"}
    for obs, xl in D_OBS.items():
        bins = md[f"b__{obs}"]
        c_d, e_d = unit(md, "dijet", obs)
        c_m, e_m = unit(mmix, "mix", obs)
        e_m = e_m * math.sqrt(VIF_P)
        overlay(f"VAL_dijet_{obs}.png", f"Validacao dijet-side: {obs}", xl, bins,
                [("DijetOnly (peso sigma/N, media por bin)", c_d, e_d, "#2980b9", "^"),
                 (f"Mix, so parceiros (erro x sqrt(VIF_P={VIF_P:.2f}))", c_m, e_m, "#16a085", "s")],
                ref=0, rlabel="mix / DijetOnly", logy=(obs in ("ptj1", "ptj2", "mjj")),
                pi_axis=(obs == "dphi_jj"))
        c, nd = chi2(c_m, e_m, c_d, e_d)
        grade_chi2(f"[dijet-side] mix vs DijetOnly ponderado: {obs}", c, nd)

    # --- fechamento de normalizacao ---
    per_bin = {}
    thr = np.load(dj_files[0])["sj__thr"]
    for fp, b in zip(dj_files, bins_of):
        d = np.load(fp)
        per_bin.setdefault(b, []).append((d["sj__sumwn"], float(d["sel__sumw"][0])))
    S_dij, V_dij = np.zeros(len(thr)), np.zeros(len(thr))
    sel_dij, sel_var = 0.0, 0.0
    for b, lst in per_bin.items():
        F = len(lst)
        arr = np.array([x[0] for x in lst]); sel = np.array([x[1] for x in lst])
        S_dij += arr.mean(axis=0)
        sel_dij += sel.mean()
        if F > 1:
            V_dij += arr.var(axis=0, ddof=1) / F
            sel_var += sel.var(ddof=1) / F
    jobs, sels = [], []
    NP = N_PART or int(np.load(mx_files[0])["meta__npart"][0])
    sigeff = float(np.load(mx_files[0])["meta__sigeff"][0])
    for fp in mx_files:
        d = np.load(fp)
        jobs.append(d["sj__sumwn"] / float(d["meta__zw"][0]))
        sels.append(float(d["meta__sigsel"][0]))
    jobs = np.array(jobs)
    nj = len(jobs)
    mean_mix = jobs.mean(axis=0)
    err_mix = jobs.std(axis=0, ddof=1) / math.sqrt(nj) if nj > 1 else np.full(len(thr), np.nan)
    fac = sel_dij ** (NP - 1) / math.factorial(NP - 1) / (sigeff ** NP if sigeff > 0 else 1.0)
    expct = S_dij * fac
    # sigma_sel
    sm = np.mean(sels)
    se = np.std(sels, ddof=1) / math.sqrt(len(sels)) if len(sels) > 1 else float("nan")
    err = math.sqrt(se ** 2 + sel_var) if np.isfinite(se) else float("nan")
    z = (sm - sel_dij) / err if err and np.isfinite(err) and err > 0 else 0.0
    rel = sm / sel_dij - 1 if sel_dij > 0 else 1.0
    S.add("PASS" if (abs(z) < args.z_fail or abs(rel) < args.rel_tol) else "FAIL",
          "[normalizacao] sigma_sel do mix == soma dos bins do dijet-only",
          f"mix {sm:.5g} mb, dijet-only {sel_dij:.5g} mb, desvio {rel:+.2%} (z = {z:+.1f})")
    ratios, rerrs = [], []
    for k, t in enumerate(thr):
        r = mean_mix[k] / expct[k] if expct[k] > 0 else np.nan
        e = r * math.sqrt((err_mix[k] / mean_mix[k]) ** 2 + (math.sqrt(V_dij[k]) / S_dij[k]) ** 2) \
            if mean_mix[k] > 0 and S_dij[k] > 0 else np.nan
        ratios.append(r); rerrs.append(e)
        zz = (r - 1) / e if e and np.isfinite(e) and e > 0 else 0.0
        ok = abs(zz) < args.z_fail or abs(r - 1) < args.rel_tol
        S.add("PASS" if ok else "FAIL", f"[normalizacao] sigma_jet(pT>{t:g}, |eta|<2): mix/dijet-only",
              f"razao = {r:.4f} +- {e:.4f} (z = {zz:+.1f}); esperado 1 para N={NP}")
    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    ax.errorbar(thr, ratios, yerr=rerrs, fmt="o", color="#16a085", capsize=3)
    ax.axhline(1, color="k", ls="--"); ax.set_ylim(0.9, 1.1)
    ax.set_xlabel("limiar de jato [GeV]"); ax.set_ylabel("sigma_jet: mix / dijet-only")
    ax.set_title("Fechamento da normalizacao (pesos, sidecars, sorteio)", loc="left", fontsize=9)
    fig.savefig(os.path.join(args.outdir, "VAL_closure_sigmajet.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: VAL_closure_sigmajet.png")
else:
    S.add("WARN", "[dijet-side] sem arquivos dijet e/ou mix", "")

# ----------------------------------------------------------------------------
# PARTE 3: combined (on, off, mix) em varios cenarios de pT(Z)
# ----------------------------------------------------------------------------
print("=== Combined (Z + dijet) ===")
labels = ["on", "off", "mix"]
mc = {lab: merge_npz(collect(args.dir_combined, f"partial_val_combined_{lab}_*.npz")) for lab in labels}
colors = {"on": "#c0392b", "off": "#2980b9", "mix": "#16a085"}
fmts = {"on": "o", "off": "^", "mix": "s"}
avail = [l for l in labels if "n__all" in mc[l]]
if "mix" in avail:
    scns = [k[len("n__"):] for k in mc["mix"] if k.startswith("n__")]

    # ---- funil de selecao ----
    for lab in avail:
        m = mc[lab]
        if "fn__nread" in m:
            nr, nz, n2 = (int(m[k][0]) for k in ("fn__nread", "fn__nz", "fn__n2j"))
            per = ", ".join(f"{s}: {int(m['n__' + s][0])}" for s in scns)
            S.add("INFO", f"[funil] {lab}",
                  f"lidos {nr:,} -> Z {nz:,} ({nz / max(nr, 1):.1%}) -> Z+>=2 jatos {n2:,} "
                  f"({n2 / max(nz, 1):.1%} dos Z, {n2 / max(nr, 1):.2%} dos lidos) | {per}"
                  + (" | no mix, 'lidos' conta as K copias de cada Z" if lab == "mix" else ""))
        else:
            S.add("INFO", f"[funil] {lab}", "sem contadores (npz de versao antiga do worker)")

    C_OBS = {"dphi_zjj": (r"$\Delta\phi(Z,JJ)$", True), "dphi_jj": (r"$\Delta\phi(j_1,j_2)$", True),
             "ptj1": (r"$p_T(j_1)$ [GeV]", False), "ptj2": (r"$p_T(j_2)$ [GeV]", False),
             "ptjj": (r"$p_T(JJ)$ [GeV]", False)}
    VIF_MIX = max(VIF_Z, VIF_P)
    for scn in scns:
        fig, axes = plt.subplots(2, len(C_OBS), figsize=(4 * len(C_OBS), 6), sharex="col",
                                 gridspec_kw={"height_ratios": [3, 1]}, constrained_layout=True)
        for col, (obs, (xl, pi_ax)) in enumerate(C_OBS.items()):
            ax, axr = axes[0, col], axes[1, col]
            bins = mc["mix"][f"b__{obs}"]
            centers = 0.5 * (bins[:-1] + bins[1:])
            cm, em = unit(mc["mix"], scn, obs)
            em = em * math.sqrt(VIF_MIX)
            for lab in avail:
                if f"n__{scn}" not in mc[lab]:
                    continue
                c, e = unit(mc[lab], scn, obs)
                n = int(mc[lab][f"n__{scn}"][0])
                ax.errorbar(centers, c, yerr=(e * math.sqrt(VIF_MIX) if lab == "mix" else e),
                            fmt=fmts[lab], color=colors[lab], ms=3, capsize=2, label=f"{lab} (N={n})")
                if lab != "mix":
                    ratio_panel(axr, centers, c, e, cm, em, colors[lab], fmts[lab])
            if obs == "dphi_zjj":
                key_sep = f"h__{scn}__dphi_zjj_sep__sumw"
                if key_sep in mc["mix"] and mc["mix"][key_sep].sum() > 0:
                    cs_, es_ = unit(mc["mix"], scn, "dphi_zjj_sep")
                    ax.errorbar(centers, cs_, yerr=es_ * math.sqrt(VIF_MIX), fmt="x", color="#8e44ad",
                                ms=5, capsize=2, label="mix (clust. separada)")
            ax.set_title(f"{obs} [{scn}]", fontsize=9, loc="left")
            ax.legend(frameon=False, fontsize=7); ax.grid(True, alpha=0.2)
            axr.axhline(1, color="k", ls="--", lw=0.8); axr.set_ylim(0, 3)
            axr.set_xlabel(xl); axr.set_ylabel("/ mix")
            if pi_ax:
                axr.set_xticks(PI_T); axr.set_xticklabels(PI_L)
        fig.savefig(os.path.join(args.outdir, f"VAL_combined_{scn}.png"), dpi=140, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: VAL_combined_{scn}.png")

        # testes de independencia ao nivel de analise (+ controle de poder em on/off)
        for lab in avail:
            m = mc[lab]
            if f"n__{scn}" not in m:
                continue
            vif = VIF_MIX if lab == "mix" else 1.0
            if float(m[f"n__{scn}"][0]) < 20:
                S.add("WARN", f"[analise {scn}] {lab}: poucos eventos", f"N = {int(m[f'n__{scn}'][0])}")
                continue
            fl, nd = flat_chi2(m, scn, "dphi_zjj", vif)
            ms = moment_stats(m, f"mom__{scn}__cos", vif)
            mp = moment_stats(m, f"mom__{scn}__ptz_ptjj", vif)
            if lab == "mix":
                # --- clusterizacao SEPARADA: independencia exata esperada ---
                st_flat_s = st_c1_s = st_c2_s = st_pe_s = None
                ks = f"h__{scn}__dphi_zjj_sep__sumw"
                if ks in m and m[ks].sum() > 0:
                    fl_s, nd_s = flat_chi2(m, scn, "dphi_zjj_sep", vif)
                    st_flat_s = grade_chi2(f"[analise {scn}] mix (clusterizacao SEPARADA): dphi(Z,JJ) plano",
                                           fl_s, nd_s, f"(VIF={vif:.1f})")
                ms_s = moment_stats(m, f"mom__{scn}__sepcos", vif)
                mp_s = moment_stats(m, f"mom__{scn}__sep_ptz_ptjj", vif)
                if ms_s:
                    st_c1_s = grade_z(f"[analise {scn}] mix (clusterizacao SEPARADA): <cos dphi(Z,JJ)> = 0",
                                      ms_s["zx"], f"({ms_s['mx']:+.4f} +- {ms_s['ex']:.4f})")
                    st_c2_s = grade_z(f"[analise {scn}] mix (clusterizacao SEPARADA): <cos 2dphi(Z,JJ)> = 0",
                                      ms_s["zy"], f"({ms_s['my']:+.4f} +- {ms_s['ey']:.4f})")
                if mp_s:
                    st_pe_s = grade_z(f"[analise {scn}] mix (clusterizacao SEPARADA): Pearson(pTZ, pTJJ) = 0",
                                      mp_s["zr"], f"(r = {mp_s['r']:+.4f})")
                # --- clusterizacao CONJUNTA (a da analise) ---
                # So rebaixa FAIL->WARN se NENHUM teste da clusterizacao separada falhou
                # (se algum falhou, a amostra tem dependencia real e nada e' perdoado).
                sep_any_fail = "FAIL" in (st_flat_s, st_c1_s, st_c2_s, st_pe_s)

                def soft_ok(st_sep):
                    return st_sep == "PASS" and not sep_any_fail

                grade_chi2(f"[analise {scn}] mix: dphi(Z,JJ) plano", fl, nd, f"(VIF={vif:.1f})",
                           soft=soft_ok(st_flat_s))
                if ms:
                    grade_z(f"[analise {scn}] mix: <cos dphi(Z,JJ)> = 0", ms["zx"],
                            f"({ms['mx']:+.4f} +- {ms['ex']:.4f})", soft=soft_ok(st_c1_s))
                    grade_z(f"[analise {scn}] mix: <cos 2dphi(Z,JJ)> = 0", ms["zy"],
                            f"({ms['my']:+.4f} +- {ms['ey']:.4f})", soft=soft_ok(st_c2_s))
                if mp:
                    grade_z(f"[analise {scn}] mix: Pearson(pTZ, pTJJ) = 0", mp["zr"],
                            f"(r = {mp['r']:+.4f})", soft=soft_ok(st_pe_s))
            else:
                zc = abs(ms["zx"]) if ms else 0.0
                S.add("INFO", f"[analise {scn}] controle de poder, {lab}",
                      f"chi2/ndf plano = {fl / max(nd, 1):.1f}, <cos dphi(Z,JJ)> = {ms['mx']:+.3f} (z = {zc:.0f})" if ms else "")
                if scn != "all" and zc < args.z_fail and fl / max(nd, 1) < args.chi2_fail:
                    S.add("WARN", f"[analise {scn}] {lab} tambem parece plano", "o teste de independencia nao tem poder neste cenario")

    # 2D: grade (como a sua), normalizada por soma dos pesos, cenario ptz15 ou o primeiro
    scn2 = "ptz15" if "ptz15" in scns else scns[0]
    pairs_pt = [("ptz_ptj1", r"$p_T(j_1)$ [GeV]"), ("ptz_ptj2", r"$p_T(j_2)$ [GeV]"), ("ptz_ptjj", r"$p_T(JJ)$ [GeV]")]
    fig, axes = plt.subplots(4, len(avail), figsize=(4.3 * len(avail), 16), squeeze=False, constrained_layout=True)
    for col, lab in enumerate(avail):
        m = mc[lab]
        if f"h2__{scn2}__ptz_ptj1__sumw" not in m:
            continue
        bpt, bph = m["b__ptz_ptj1_x"], m["b__phiz_phijj_x"]
        for row, (key, yl) in enumerate(pairs_pt):
            h = m[f"h2__{scn2}__{key}__sumw"]
            h = h / h.sum() if h.sum() > 0 else h
            ax = axes[row, col]
            im = ax.imshow(h.T, origin="lower", aspect="auto", extent=[bpt[0], bpt[-1], bpt[0], bpt[-1]], cmap="viridis")
            if row == 0:
                ax.set_title(f"{lab}  [{scn2}]", fontsize=11)
            if col == 0:
                ax.set_ylabel(yl)
            ax.set_xlabel(r"$p_T^Z$ [GeV]")
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax = axes[3, col]
        h = m[f"h2__{scn2}__phiz_phijj__sumw"]
        h = h / h.sum() if h.sum() > 0 else h
        im = ax.imshow(h.T, origin="lower", aspect="auto", extent=[bph[0], bph[-1], bph[0], bph[-1]], cmap="viridis")
        ax.set_xlabel(r"$\phi_Z$ [rad]"); ax.set_ylabel(r"$\phi_{JJ}$ [rad]")
        t = [-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi]
        l = [r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"]
        ax.set_xticks(t); ax.set_xticklabels(l); ax.set_yticks(t); ax.set_yticklabels(l)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Correlacoes Z-dijato (fracao por celula)", fontsize=12)
    fig.savefig(os.path.join(args.outdir, "VAL_combined_2D_grid.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: VAL_combined_2D_grid.png")

    # H / (marginal x marginal): independencia visivel; teste chi2 2D para o mix
    fig, axes = plt.subplots(1, len(avail), figsize=(4.8 * len(avail), 4.2), squeeze=False, constrained_layout=True)
    for col, lab in enumerate(avail):
        m = mc[lab]
        if f"h2__{scn2}__ptz_ptjj__sumw" not in m:
            continue
        h, h2 = m[f"h2__{scn2}__ptz_ptjj__sumw"], m[f"h2__{scn2}__ptz_ptjj__sumw2"]
        bpt = m["b__ptz_ptjj_x"]
        tot = h.sum()
        ax = axes[0, col]
        if tot > 0:
            expc = np.outer(h.sum(axis=1), h.sum(axis=0)) / tot
            with np.errstate(divide="ignore", invalid="ignore"):
                rel = np.where(h > 0, np.sqrt(h2) / h, np.inf)
                rr = np.where((rel < 0.5) & (expc > 0), h / expc, np.nan)
            im = ax.imshow(rr.T, origin="lower", aspect="auto", vmin=0, vmax=2, cmap="RdBu_r",
                           extent=[bpt[0], bpt[-1], bpt[0], bpt[-1]])
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            if lab == "mix":
                vif = VIF_MIX
                ok = (rel < 0.5) & (expc > 0)
                if ok.sum() > 4:
                    c2 = float(np.sum((h[ok] - expc[ok]) ** 2 / (h2[ok] * vif)))
                    nd = int(ok.sum() - (h.shape[0] + h.shape[1] - 1))
                    nd = max(nd, 1)
                    grade_chi2(f"[analise {scn2}] mix: pTZ x pTJJ fatoriza (H = marg x marg)", c2, nd,
                               "(celulas com erro rel < 50%)")
        ax.set_title(f"{lab}: H / (marg x marg)  [{scn2}]", fontsize=9)
        ax.set_xlabel(r"$p_T^Z$ [GeV]"); ax.set_ylabel(r"$p_T(JJ)$ [GeV]")
    fig.savefig(os.path.join(args.outdir, "VAL_combined_indep_ratio.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: VAL_combined_indep_ratio.png")
else:
    S.add("WARN", "[combined] sem arquivos mix", "")

# ----------------------------------------------------------------------------
# RESUMO
# ----------------------------------------------------------------------------
counts = Counter(r[0] for r in S.rows)
txt = ["RESUMO DA VALIDACAO DO EVENT MIXING", "=" * 78]
for st, name, det in S.rows:
    txt.append(f"[{st:4s}] {name}\n        {det}" if det else f"[{st:4s}] {name}")
txt.append("=" * 78)
txt.append(f"PASS {counts['PASS']} | WARN {counts['WARN']} | FAIL {counts['FAIL']} | INFO {counts['INFO']}")
with open(os.path.join(args.outdir, "VAL_summary.txt"), "w") as fh:
    fh.write("\n".join(txt) + "\n")
with open(os.path.join(args.outdir, "VAL_summary.json"), "w") as fh:
    json.dump([dict(status=s, name=n, detail=d) for s, n, d in S.rows], fh, indent=1)
print("\n" + txt[-1])
print(f"Resumo: {os.path.join(args.outdir, 'VAL_summary.txt')}")
sys.exit(1 if counts["FAIL"] else 0)