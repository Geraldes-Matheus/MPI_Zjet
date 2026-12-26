#!/usr/bin/env python3
"""
fit_fdps_v3.py <merged_v2.npz> [--cut cz10|cz5|cz2|cz20|incl|all] [--sel ge2|eq2]
               [--obs dptrel ds] [--sps off|sps] [--outdir DIR]

Modelo fisico (por Z, regiao de pT(Z)):
    r_on,i = r_sps,i + g * f0 * T_i          g = 1/sigma_eff [1/mb]
    f0   = N(Z com 0 jatos)/N(Z)  medido no ON  (= N_Z0j/N_Z)
    T_i  = sum(S_i)/sum(N_Z0j)  [mb]  vindo do MIX  (N_Z0j = soma w_par / sigma_sel, N=1)
Derivacao: DPS esperado por Z0j = sigma_B_sel/sigma_eff * <X>_parceiro, e T = sigma_sel*<X>.

Tres estimativas (todas com covariancia por JACKKNIFE entre jobs; se jobs < 3*dim cai para
covariancia estatistica e AVISA):
  (1) integral : sigma_eff = f0*T/(r_on - r_sps)                      [so' taxas]
  (2) taxa+forma: ajuste de g em (r_on - r_sps)_i = g*f0*T_i, GLS, 1 observavel (a primeira)
  (3) forma    : p_on = (1-f) p_sps + f p_mix (normalizados), varias observaveis juntas
                 (covariancia cruzada via jackknife);  sigma_eff = f0*T/(f*r_on)
f_DPS e' a fracao de DPS entre os eventos da selecao (ge2/eq2) na regiao.
--sps sps usa o SPS "marcado" (truth_to_npz.py) em vez de off como fundo.
Se existir 'dpstruth' no npz, imprime f_true e o sigma_eff implicito (fechamento do mix).
"""
import os
import sys
from pathlib import Path
_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
import json
import argparse
import numpy as np
from scipy.linalg import block_diag
from scipy.optimize import minimize_scalar, brentq
from scipy.stats import chi2 as chi2dist
from analysis.common.io.onoff_common import EDGES

XL = {"dptrel": r"$\Delta p_T^{\rm rel}$", "ds": r"$\Delta S$ [rad]", "dphijj": r"$\Delta\phi_{jj}$ [rad]"}


class Jobs:
    def __init__(self, d, lab):
        pre = lab + "__"
        self.stk = {
            k[len(pre):]: d[k].astype(float)
            for k in d.files
            if k.startswith(pre) and np.issubdtype(d[k].dtype, np.number)
        }
        if not self.stk:
            raise KeyError(lab)
        self.J = next(iter(self.stk.values())).shape[0]
        self.tot = {k: v.sum(0) for k, v in self.stk.items()}

    def jk(self, fn):
        """(valor, covariancia jackknife delete-1-job) de fn(somas)."""
        full = np.atleast_1d(np.asarray(fn(self.tot), float))
        if self.J < 3:
            return full, None
        vals = np.array([np.atleast_1d(fn({k: self.tot[k] - v[j] for k, v in self.stk.items()}))
                         for j in range(self.J)])
        dev = vals - vals.mean(0)
        return full, (self.J - 1) / self.J * dev.T @ dev


def inner(t, o, sel, c):
    return t[f"h_{o}_{sel}_{c}"][:, 1:-1]


def _nsel_per_job(jobs, c, sel):
    nj = jobs.stk[f"nj_{c}"][:, 0, :]
    return nj[:, 2:].sum(axis=1) if sel == "ge2" else nj[:, 2]


def _truth_jackknife(nd_j, ns_j, ns1_j):
    """Jackknife delete-1-job simultaneo sobre os jobs Truth compartilhados."""
    j_cnt = len(nd_j)
    if j_cnt < 3:
        return {k: float("nan") for k in ("err_cdps", "err_sdps", "err_dps_tot", "err_alpha")}
    tot_d, tot_s, tot_s1 = nd_j.sum(), ns_j.sum(), ns1_j.sum()
    vc, vs1, vt, va = [], [], [], []
    for i in range(j_cnt):
        di = tot_d - nd_j[i]
        si = tot_s - ns_j[i]
        s1i = tot_s1 - ns1_j[i]
        den = di + si + s1i
        d_tot = di + s1i
        vc.append(di / den if den > 0 else np.nan)
        vs1.append(s1i / den if den > 0 else np.nan)
        vt.append(d_tot / den if den > 0 else np.nan)
        va.append(s1i / d_tot if d_tot > 0 else np.nan)

    def _jk_sd(arr):
        a = np.asarray(arr, float)
        if not np.all(np.isfinite(a)):
            return float("nan")
        dev = a - a.mean()
        return float(np.sqrt((j_cnt - 1) / j_cnt * np.sum(dev * dev)))

    return {
        "err_cdps": _jk_sd(vc),
        "err_sdps": _jk_sd(vs1),
        "err_dps_tot": _jk_sd(vt),
        "err_alpha": _jk_sd(va),
    }


def nsel(t, c, sel):
    nj = t[f"nj_{c}"][0]
    return nj[2:].sum() if sel == "ge2" else nj[2]


def pval(c2, nd):
    return float(chi2dist.sf(c2, nd)) if nd > 0 else float("nan")


def get_cov(jobs, fn, fb, tag):
    val, cov = jobs.jk(fn)
    if cov is None or jobs.J < 3 * len(val):
        print(f"  [aviso] {tag}: {jobs.J} jobs < 3*dim({3 * len(val)}) -> covariancia ESTATISTICA "
              f"(ignora reuso de Z / pool de parceiros; erros subestimados)")
        cov = fb(jobs.tot)
    return val, cov


# ---------------- construtores de estimadores (fn: somas->vetor ; fb: somas->cov estatistica) -------------
def mk_shape(obs, sel, c):
    def fn(t):
        out = []
        for o in obs:
            h = inner(t, o, sel, c)[0]
            s = h.sum()
            out.append(h / s if s > 0 else np.zeros_like(h))
        return np.concatenate(out)

    def fb(t):
        bl = []
        for o in obs:
            h = inner(t, o, sel, c)
            s = max(h[0].sum(), 1e-300)
            p = h[0] / s
            neff = max(s * s / max(h[1].sum(), 1e-300), 1.0)
            bl.append((np.diag(p) - np.outer(p, p)) / neff)
        return block_diag(*bl)
    return fn, fb


def mk_rate(obs, sel, c, norm="nz"):
    def fn(t):
        return np.concatenate([inner(t, o, sel, c)[0] for o in obs]) / t[f"{norm}_{c}"][0]

    def fb(t):
        return np.diag(np.concatenate([inner(t, o, sel, c)[1] for o in obs]) / t[f"{norm}_{c}"][0] ** 2)
    return fn, fb


def mk_rate_with_f0(obs, sel, c):
    """Vetor conjunto [r_on_1, ..., r_on_nb, f0] para capturar Var(f0) e Cov(r_on, f0)."""
    def fn(t):
        nz = t[f"nz_{c}"][0]
        r_vec = np.concatenate([inner(t, o, sel, c)[0] for o in obs]) / nz
        f0_val = t[f"nj_{c}"][0][0] / nz
        return np.append(r_vec, f0_val)

    def fb(t):
        nz = t[f"nz_{c}"][0]
        var_r = np.concatenate([inner(t, o, sel, c)[1] for o in obs]) / (nz ** 2)
        var_f0 = t[f"nj_{c}"][1][0] / (nz ** 2)
        return np.diag(np.append(var_r, var_f0))
    return fn, fb


def mk_scalars_on(sel, c):
    return lambda t: np.array([nsel(t, c, sel) / t[f"nz_{c}"][0], t[f"nj_{c}"][0][0] / t[f"nz_{c}"][0]])


# ---------------- ajustes 1D ----------------
def profile(chi2f, lo, hi):
    r = minimize_scalar(chi2f, bounds=(lo, hi), method="bounded", options={"xatol": 1e-10 * (hi - lo)})
    x0, m0 = float(r.x), float(r.fun)
    for xb in (lo, hi):
        if chi2f(xb) < m0:
            x0, m0 = xb, chi2f(xb)
    h = lambda x: chi2f(x) - m0 - 1.0
    el = eh = None
    try:
        if x0 > lo and h(lo) > 0:
            el = x0 - brentq(h, lo, x0)
    except ValueError:
        pass
    try:
        if x0 < hi and h(hi) > 0:
            eh = brentq(h, x0, hi) - x0
    except ValueError:
        pass
    return x0, el, eh, m0


def solve_chi2(r, C):
    try:
        return float(r @ np.linalg.solve(C, r))
    except np.linalg.LinAlgError:
        return 1e30


def shape_fit(pon, Con, ps, Cs, pm, Cm, blocks):
    keep = []
    for a, b in blocks:                      # remove 1 bin por observavel (vinculo soma p = 1)
        ids = [i for i in range(a, b) if pon[i] + ps[i] + pm[i] > 0]
        keep += ids[:-1]
    keep = np.array(keep)

    def chi2f(f):
        r = (pon - (1 - f) * ps - f * pm)[keep]
        C = (Con + (1 - f) ** 2 * Cs + f ** 2 * Cm)[np.ix_(keep, keep)]
        return solve_chi2(r, C)
    x, el, eh, m0 = profile(chi2f, 0.0, 1.0)
    nd = len(keep) - 1
    return {"f": x, "el": el, "eh": eh, "chi2": m0, "ndof": nd, "p": pval(m0, nd)}


def rate_fit(D, CD, U, CU):
    gint = float(D.sum() / U.sum()) if U.sum() > 0 else 0.0
    gmax = max(20 * abs(gint), 1e-3)

    def chi2f(g):
        return solve_chi2(D - g * U, CD + g * g * CU)
    x, el, eh, m0 = profile(chi2f, 0.0, gmax)
    nd = len(D) - 1
    return {"g": x, "el": el, "eh": eh, "chi2": m0, "ndof": nd, "p": pval(m0, nd)}


def rate_fit_joint(ron_v, rsp_v, T_v, f0, Cz_on, CRsp, CT):
    """Ajuste de g em (r_on - r_sps) = g * f0 * T propagando Cov conjunta de [r_on, f0]."""
    D = ron_v - rsp_v
    U = f0 * T_v
    nb = len(ron_v)
    gint = float(D.sum() / U.sum()) if U.sum() > 0 else 0.0
    gmax = max(20 * abs(gint), 1e-3)
    eye_nb = np.eye(nb, dtype=float)

    def chi2f(g):
        J_on = np.hstack([eye_nb, (-g * T_v)[:, None]])
        C_tot = J_on @ Cz_on @ J_on.T + CRsp + ((g * f0) ** 2) * CT
        return solve_chi2(D - g * U, C_tot)

    x, el, eh, m0 = profile(chi2f, 0.0, gmax)
    nd = nb - 1
    return {"g": x, "el": el, "eh": eh, "chi2": m0, "ndof": nd, "p": pval(m0, nd)}


def sig_from_g(g, el, eh):
    if g <= 0:
        return float("inf"), None, None
    s = 1.0 / g
    s_dn = s - 1.0 / (g + eh) if eh is not None else None
    s_up = (1.0 / (g - el) - s) if (el is not None and g - el > 0) else None
    return s, s_dn, s_up


def fmt(x, nd=4):
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.{nd}g}"


# ---------------- principal ----------------
def run_one(d, J, c, sel, obs, sps_lab, outdir, plot=True, use_f0_cov=True):
    on, sp, mx = J["on"], J[sps_lab], J["mix"]
    out = {
        "cut": c,
        "sel": sel,
        "obs": obs,
        "sps": sps_lab,
        "selection_config": {"jet_multiplicity": sel, "cut": c, "obs": obs, "sps": sps_lab},
    }
    print(f"\n######## pT(Z): {c} | selecao: {sel} | SPS = {sps_lab} | jobs on/{sps_lab}/mix = "
          f"{on.J}/{sp.J}/{mx.J}")

    # ---- (1) estimador integral
    von, Con = on.jk(mk_scalars_on(sel, c))
    Con = Con if Con is not None else np.zeros((2, 2))
    vs, Cs_ = sp.jk(lambda t: np.array([nsel(t, c, sel) / t[f"nz_{c}"][0]]))
    vm, Cm_ = mx.jk(lambda t: np.array([nsel(t, c, sel) / t[f"nz0_{c}"][0]]))
    Cs_ = Cs_ if Cs_ is not None else np.zeros((1, 1))
    Cm_ = Cm_ if Cm_ is not None else np.zeros((1, 1))
    r_on, f0 = von
    r_sp, T = vs[0], vm[0]
    Dtot = r_on - r_sp
    print(f"  r_on(>={'2' if sel == 'ge2' else '=2'}j)/Z = {r_on:.5e}   r_{sps_lab}/Z = {r_sp:.5e}   "
          f"f0 = {f0:.4f}   T = {T:.5e} mb")
    if Dtot > 0 and T > 0:
        sig = f0 * T / Dtot
        gon = np.array([-sig / Dtot, T / Dtot])
        var = gon @ Con @ gon + (sig / Dtot) ** 2 * Cs_[0, 0] + (f0 / Dtot) ** 2 * Cm_[0, 0]
        fint = Dtot / r_on
        print(f"  (1) integral : sigma_eff = {sig:.4g} +/- {np.sqrt(var):.2g} mb   f_DPS = {fint:.4f} "
              f"(excesso {Dtot:.3e}/Z = {Dtot / np.sqrt(Con[0, 0] + Cs_[0, 0]):.1f} sigma)")
        out["integral"] = {"sigma_eff": sig, "err": float(np.sqrt(var)), "f_dps": fint}
    else:
        print("  (1) integral : excesso on-sps <= 0 ou T<=0 -> sem sinal")
        sig = None

    # ---- (2) taxa + forma (1 observavel)
    o1 = [obs[0]]
    fr, fbr = mk_rate(o1, sel, c)
    ft, fbt = mk_rate(o1, sel, c, norm="nz0")
    rsp_v, CRsp = get_cov(sp, fr, fbr, f"{sps_lab}(taxa)")
    T_v, CT = get_cov(mx, ft, fbt, "mix(T)")
    if use_f0_cov:
        fr_j, fbr_j = mk_rate_with_f0(o1, sel, c)
        zon_v, Cz_on = get_cov(on, fr_j, fbr_j, "on(taxa+f0)")
        ron_v = zon_v[:-1]
        CRon = Cz_on[:-1, :-1]
        Dv, CD = ron_v - rsp_v, CRon + CRsp
        U = f0 * T_v
        rf = rate_fit_joint(ron_v, rsp_v, T_v, f0, Cz_on, CRsp, CT)
    else:
        ron_v, CRon = get_cov(on, fr, fbr, "on(taxa)")
        Dv, CD = ron_v - rsp_v, CRon + CRsp
        U, CU = f0 * T_v, f0 ** 2 * CT
        rf = rate_fit(Dv, CD, U, CU)
    s, sdn, sup = sig_from_g(rf["g"], rf["el"], rf["eh"])
    fr_ = rf["g"] * U.sum() / ron_v.sum()
    print(f"  (2) taxa+forma[{o1[0]}]: sigma_eff = {fmt(s)} (-{fmt(sdn, 2)}/+{fmt(sup, 2)}) mb   "
          f"f_DPS = {fr_:.4f}   chi2/ndof = {rf['chi2']:.1f}/{rf['ndof']}  p = {rf['p']:.3g}"
          + ("  [f0 cov]" if use_f0_cov else "  [f0 fixo]"))
    out["rate_fit"] = {**rf, "sigma_eff": s, "f_dps": fr_, "f0_cov_propagated": bool(use_f0_cov)}

    # ---- (3) forma (joint)
    fs, fbs = mk_shape(obs, sel, c)
    pon, Cpon = get_cov(on, fs, fbs, "on(forma)")
    ps, Cps = get_cov(sp, fs, fbs, f"{sps_lab}(forma)")
    pm, Cpm = get_cov(mx, fs, fbs, "mix(forma)")
    nb = len(pon) // len(obs)
    blocks = [(k * nb, (k + 1) * nb) for k in range(len(obs))]
    sf = shape_fit(pon, Cpon, ps, Cps, pm, Cpm, blocks)
    ef = np.mean([e for e in (sf["el"], sf["eh"]) if e is not None]) if (sf["el"] or sf["eh"]) else np.nan
    if sf["f"] > 0 and r_on > 0 and T > 0:
        sig_s = f0 * T / (sf["f"] * r_on)
        rel = np.sqrt((ef / sf["f"]) ** 2 + (Cm_[0, 0] ** .5 / T) ** 2 + (Con[0, 0] ** .5 / r_on) ** 2)
    else:
        sig_s, rel = float("nan"), float("nan")
    print(f"  (3) forma[{'+'.join(obs)}]: f_DPS = {sf['f']:.4f} +/- {fmt(ef, 2)}   "
          f"sigma_eff ~ {fmt(sig_s)} +/- {fmt(sig_s * rel, 2)} mb (aprox., sem correlacoes)   "
          f"chi2/ndof = {sf['chi2']:.1f}/{sf['ndof']}  p = {sf['p']:.3g}")
    if sf["ndof"] > 0 and sf["chi2"] / sf["ndof"] > 3:
        print("      >>> chi2/ndof>3: (1-f)*SPS + f*mix NAO descreve o ON; nao cite este f sem sistematica.")
    out["shape_fit"] = {**sf, "sigma_eff_approx": sig_s}

    # ---- fechamento com a verdade
    if "dpstruth" in J and "sps" in J:
        has_sdps = "sdps" in J
        nd = nsel(J["dpstruth"].tot, c, sel)
        ns = nsel(J["sps"].tot, c, sel)
        ns1 = nsel(J["sdps"].tot, c, sel) if has_sdps else 0.0
        denom = nd + ns + ns1
        if denom > 0:
            ft_cdps = nd / denom
            ft_sdps = ns1 / denom
            ft_dps_tot = (nd + ns1) / denom
            alpha_true = ns1 / (nd + ns1) if (nd + ns1) > 0 else 0.0

            nd_j = _nsel_per_job(J["dpstruth"], c, sel)
            ns_j = _nsel_per_job(J["sps"], c, sel)
            if has_sdps:
                ns1_j = _nsel_per_job(J["sdps"], c, sel)
            else:
                ns1_j = np.zeros_like(nd_j)

            if len(nd_j) == len(ns_j) == len(ns1_j) and len(nd_j) >= 3:
                jk_err = _truth_jackknife(nd_j, ns_j, ns1_j)
                n_truth_jobs = int(len(nd_j))
            else:
                jk_err = {k: float("nan") for k in ("err_cdps", "err_sdps", "err_dps_tot", "err_alpha")}
                n_truth_jobs = int(min(len(nd_j), len(ns_j), len(ns1_j)))

            st = f0 * T / (ft_cdps * r_on) if ft_cdps > 0 and r_on > 0 else float("nan")
            print(
                f"  VERDADE (tag MPI, sdps={'sim' if has_sdps else 'NAO'}): "
                f"f_cDPS = {ft_cdps:.4f} +/- {fmt(jk_err['err_cdps'], 3)}   "
                f"f_sDPS = {ft_sdps:.4f}   f_DPS_tot = {ft_dps_tot:.4f}   "
                f"alpha_true = {alpha_true:.4f}   "
                f"sigma_eff^cDPS implicito = {fmt(st)} mb"
            )
            out["truth"] = {
                "f_true": ft_cdps,
                "err": jk_err["err_cdps"],
                "sigma_eff_implied": st,
                "f_cDPS_true": ft_cdps,
                "err_cDPS_jk": jk_err["err_cdps"],
                "sigma_eff_cDPS_implied": st,
                "f_sDPS_true": ft_sdps,
                "err_sDPS_jk": jk_err["err_sdps"],
                "f_DPS_tot_true": ft_dps_tot,
                "err_DPS_tot_jk": jk_err["err_dps_tot"],
                "alpha_true": alpha_true,
                "err_alpha_jk": jk_err["err_alpha"],
                "sdps_included_in_denom": bool(has_sdps),
                "n_truth_jobs": n_truth_jobs,
            }

    if plot:
        try:
            edges_map = {
                o: (np.asarray(d[f"edge_{o}"], float) if f"edge_{o}" in d.files else EDGES[o])
                for o in obs
            }
            plot_all(os.path.join(outdir, f"fit_v3_{c}_{sel}.png"), obs, blocks, pon, Cpon, ps, pm,
                     sf["f"], Dv, CD, U, rf["g"], c, sel, sps_lab, o1[0], edges_map=edges_map)
        except Exception as e:
            print(f"  [aviso] plot falhou: {e}")
    return out


def plot_all(path, obs, blocks, pon, Con, ps, pm, f, D, CD, U, g, c, sel, sps_lab, o1, edges_map=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(obs)
    fig, ax = plt.subplots(3, n, figsize=(5.5 * n, 9), squeeze=False,
                           gridspec_kw={"height_ratios": [3, 1, 1.4]}, constrained_layout=True)
    st = lambda y: np.append(y, y[-1])
    for k, (o, (a, b)) in enumerate(zip(obs, blocks)):
        e = edges_map[o] if edges_map and o in edges_map else EDGES[o]
        ctr = 0.5 * (e[:-1] + e[1:])
        sl = slice(a, b)
        model = (1 - f) * ps[sl] + f * pm[sl]
        err = np.sqrt(np.clip(np.diag(Con)[sl], 0, None))
        A = ax[0, k]
        A.errorbar(ctr, pon[sl], err, fmt="ko", label="on")
        A.step(e, st(ps[sl]), where="post", color="C0", label=f"SPS ({sps_lab})")
        A.step(e, st(pm[sl]), where="post", color="C2", ls="--", label="DPS (mix)")
        A.step(e, st(model), where="post", color="C3", ls=":", label=f"fit f={f:.3f}")
        A.set_yscale("log")
        A.set_title(f"{o}  [{c}, {sel}]", fontsize=10)
        A.legend(frameon=False, fontsize=8)
        with np.errstate(divide="ignore", invalid="ignore"):
            ax[1, k].errorbar(ctr, pon[sl] / model, err / model, fmt="ko")
        ax[1, k].axhline(1, color="k", ls="--", lw=.8)
        ax[1, k].set_ylabel("on / fit")
        ax[2, k].set_xlabel(XL.get(o, o))
        if k == 0:
            ed = np.sqrt(np.clip(np.diag(CD), 0, None))
            ax[2, k].errorbar(ctr, D, ed, fmt="ko", label=f"on-{sps_lab} (por Z)")
            ax[2, k].step(e, st(g * U), where="post", color="C2", label=r"$f_0 T/\sigma_{eff}$ (mix)")
            ax[2, k].legend(frameon=False, fontsize=8)
            ax[2, k].set_ylabel("taxa por Z")
        else:
            ax[2, k].axis("off")
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f"  plot: {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--cut", default="cz10", choices=["incl", "cz20", "cz10", "cz5", "cz2", "all"])
    ap.add_argument("--sel", default="ge2", choices=["ge2", "eq2"])
    ap.add_argument("--obs", nargs="+", default=["dptrel", "ds"], choices=["dptrel", "ds", "dphijj"])
    ap.add_argument("--sps", default="off", choices=["off", "sps", "sps01"])
    ap.add_argument("--outdir", default=".")
    ap.add_argument("--no-f0-cov", action="store_true", help="desativa propagacao conjunta de f0 no rate_fit")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    d = np.load(a.npz)
    labs = {l: Jobs(d, l) for l in ("on", "off", "mix", "sps", "sdps", "sps01", "dpstruth") if any(k.startswith(l + "__") for k in d.files)}
    for need in ("on", a.sps, "mix"):
        if need not in labs:
            sys.exit(f"ERRO: label '{need}' ausente no npz")
    cuts = ["cz20", "cz10", "cz5", "cz2"] if a.cut == "all" else [a.cut]
    allres = [run_one(d, labs, c, a.sel, a.obs, a.sps, a.outdir, use_f0_cov=(not a.no_f0_cov)) for c in cuts]
    p = os.path.join(a.outdir, f"fit_v3_results_{a.cut}_{a.sel}.json")
    json.dump(allres, open(p, "w"), indent=1, default=float)
    print(f"\nResultados: {p}")


if __name__ == "__main__":
    main()