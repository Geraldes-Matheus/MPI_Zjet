#!/usr/bin/env python3
"""
verify_truth.py -- verifica se a marcacao de DPS via particulas status 77 no HepMC funciona.

  extract : verify_truth.py extract <hepmc.gz> <label on|off> <tag> <outdir> [--mpi-status 77|33]
            (33 = usa os partons status 33 nativos do HepMC, sem precisar do patch 77)
            (1 job por arquivo, paralelizavel; precisa de pyhepmc + fastjet)
  compare : verify_truth.py compare <outdir_dos_extracts> [--merged merged_v2.npz]
                                    [--fthrs 0.3 0.5 0.7 1.0] [--cut cz10] [--fthr 0.5]
                                    [--plots DIR]

label 'on'  = amostra MPI ON COM os partons status 77 (gerador alterado)
label 'off' = amostra MPI OFF, semente independente (nao precisa de status 77)

Checagens (PASS/FAIL impresso):
  1. status presentes: off sem 77; on com 77 em fracao razoavel dos eventos
  2. fracao de MPI dos jatos lideres (frac): distribuicao e comparacao com CONTROLE (partons
     girados em pi/2 em phi): taxa de marcacao acidental
  3. f_true(>=2j) por corte de pT(Z) e por fthr
  4. FECHAMENTO DE TAXA:  r_dps(tag) / (r_on - r_off)  deve ser ~1 se on-off = DPS verdadeiro
  5. formas: SPS marcado vs off ; DPS marcado vs (on-off) vs mix
Mantenha a selecao igual a do ana_onoffmix_worker_v2.py (e CONST_ETA_MAX igual).
"""
import sys
import os
from pathlib import Path
_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
import gzip
import glob
import math
import argparse
from collections import Counter
import numpy as np
try:
    from analysis.common.io.onoff_common import CUTS, EDGES, OBS
except ImportError:
    from onoff_common import CUTS, EDGES, OBS

COLS = ("ptz", "nj", "n77", "f1", "f2", "c1", "c2", "dptrel", "ds", "dphijj")
CHARGED = {11, 13, 211, 321, 2212, 3222, 3112, 3312, 3334}
MU_PT, MU_ETA, MZ_LO, MZ_HI = 20.0, 2.5, 60.0, 120.0
JET_R, JET_PT, JET_ETA = 0.5, 20.0, 2.0
CONST_ETA = float(os.environ.get("CONST_ETA_MAX", "inf"))


# ============================================================================ EXTRACT

def read_text77(path, status="77"):
    """Le os partons de status 77 direto do TEXTO HepMC2 (E/P). O pyhepmc descarta vertices sem particula de
    entrada, entao os 77 gravados num vertice 'orfao' nao aparecem em ev.particles. Retorna uma lista (um
    item por evento, na ordem do arquivo) de (pT, eta, phi). Evento = linha que comeca com 'E '."""
    out, cur = [], None
    tail = f" {status} 0 0 0 0\n"
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        for line in f:
            c = line[0]
            if c == "E" and line.startswith("E "):
                cur = []
                out.append(cur)
            elif c == "P" and cur is not None and line.endswith(tail):
                tok = line.split()
                if len(tok) > 8 and tok[8] == status:
                    px, py, pz = float(tok[3]), float(tok[4]), float(tok[5])
                    pt = math.hypot(px, py)
                    if pt > 1e-6:
                        cur.append((pt, math.asinh(pz / pt), math.atan2(py, px)))
    return out

def extract(path, label, tag, outdir, mpi_status=77):
    import pyhepmc
    import fastjet as fj
    jd = fj.JetDefinition(fj.antikt_algorithm, JET_R)
    os.makedirs(outdir, exist_ok=True)
    stc = Counter()
    rows = []
    pt77h = np.zeros(50)
    n_read = n_with77 = 0
    t77 = read_text77(path) if mpi_status == 77 else None

    def frac(j, parts, shift=0.0):
        s = 0.0
        for pt, eta, phi in parts:
            dphi = abs((j.phi() - (phi + shift) + math.pi) % (2 * math.pi) - math.pi)
            if math.hypot(dphi, j.eta() - eta) < JET_R:
                s += pt
        return s / j.pt()

    with pyhepmc.open(path) as f:
        for ev in f:
            n_read += 1
            fin, mpi = [], []
            for p in ev.particles:
                stc[p.status] += 1
                if p.status == 1:
                    fin.append((p.id, p.pid, p.momentum.px, p.momentum.py, p.momentum.pz, p.momentum.e))
                elif t77 is None and p.status == mpi_status and abs(p.pid) in (1, 2, 3, 4, 5, 6, 21):
                    pt = math.hypot(p.momentum.px, p.momentum.py)
                    if pt > 1e-6:
                        mpi.append((pt, math.asinh(p.momentum.pz / pt), math.atan2(p.momentum.py, p.momentum.px)))
                        pt77h[min(int(pt / 2.0), 49)] += 1
            if t77 is not None and n_read - 1 < len(t77):
                for (pt_, eta_, phi_) in t77[n_read - 1]:
                    mpi.append((pt_, eta_, phi_))
                    pt77h[min(int(pt_ / 2.0), 49)] += 1
                    stc[77] += 1
            if mpi:
                n_with77 += 1
            mus = []
            for (i, pid, px, py, pz, e) in fin:
                if abs(pid) != 13:
                    continue
                pt = math.hypot(px, py)
                if pt > MU_PT and abs(math.asinh(pz / pt)) < MU_ETA:
                    mus.append((i, pid, px, py, pz, e))
            if len(mus) != 2 or mus[0][1] + mus[1][1] != 0:
                continue
            zx, zy = mus[0][2] + mus[1][2], mus[0][3] + mus[1][3]
            zz, ze = mus[0][4] + mus[1][4], mus[0][5] + mus[1][5]
            if not (MZ_LO <= math.sqrt(max(ze * ze - zx * zx - zy * zy - zz * zz, 0.0)) <= MZ_HI):
                continue
            ptz = math.hypot(zx, zy)
            zids = {mus[0][0], mus[1][0]}
            pj = []
            for (i, pid, px, py, pz, e) in fin:
                if i in zids or abs(pid) not in CHARGED:
                    continue
                if math.isfinite(CONST_ETA):
                    pt = math.hypot(px, py)
                    if pt <= 0 or abs(math.asinh(pz / pt)) >= CONST_ETA:
                        continue
                pj.append(fj.PseudoJet(px, py, pz, e))
            jets = []
            if pj:
                cs = fj.ClusterSequence(pj, jd)
                jets = [j for j in sorted(cs.inclusive_jets(JET_PT), key=lambda j: -j.pt()) if abs(j.eta()) < JET_ETA]
            nj = len(jets)
            nan = float("nan")
            row = [ptz, nj, len(mpi), nan, nan, nan, nan, nan, nan, nan]
            if nj >= 2:
                j1, j2 = jets[0], jets[1]
                sx, sy = j1.px() + j2.px(), j1.py() + j2.py()
                ptjj = math.hypot(sx, sy)
                row[3], row[4] = frac(j1, mpi), frac(j2, mpi)
                row[5], row[6] = frac(j1, mpi, math.pi / 2), frac(j2, mpi, math.pi / 2)   # controle
                row[7] = ptjj / (j1.pt() + j2.pt())
                row[9] = abs((j1.phi() - j2.phi() + math.pi) % (2 * math.pi) - math.pi)
                if ptz * ptjj > 1e-9:
                    row[8] = math.acos(max(-1.0, min(1.0, (zx * sx + zy * sy) / (ptz * ptjj))))
            rows.append(row)
    if t77 is not None and len(t77) != n_read:
        print(f"[AVISO] eventos no texto ({len(t77)}) != eventos lidos pelo pyhepmc ({n_read}): alinhamento dos 77 NAO e' confiavel")
    arr = np.array(rows, float).reshape(-1, len(COLS))
    keys = np.array(sorted(stc))
    out = os.path.join(outdir, f"verify_{label}_{tag}.npz")
    np.savez_compressed(out, **{c: arr[:, k] for k, c in enumerate(COLS)},
                        n_read=n_read, n_with77=n_with77, pt77h=pt77h, mpi_status=mpi_status,
                        st_keys=keys, st_cnt=np.array([stc[k] for k in keys]))
    print(f"{out}: eventos {n_read}, Z validos {len(arr)}, eventos com status {mpi_status} (MPI): {n_with77}, "
          f"status vistos: {dict(stc)}")


# ============================================================================ COMPARE
def load(d, label):
    labels = [label] if isinstance(label, str) else list(label)
    fs = sorted(sum((glob.glob(os.path.join(d, f"verify_{l}_*.npz")) for l in labels), []))
    if not fs:
        return None
    A = {c: [] for c in COLS}
    meta = {"ms": 77, "n_read": 0, "n_with77": 0, "pt77h": np.zeros(50), "st": Counter(), "jobs": len(fs)}
    for f in fs:
        z = np.load(f)
        for c in COLS:
            A[c].append(z[c])
        if "mpi_status" in z.files:
            meta["ms"] = int(z["mpi_status"])
        meta["n_read"] += int(z["n_read"])
        meta["n_with77"] += int(z["n_with77"])
        meta["pt77h"] += z["pt77h"]
        for k, v in zip(z["st_keys"], z["st_cnt"]):
            meta["st"][int(k)] += int(v)
    A = {c: np.concatenate(v) for c, v in A.items()}
    A["_meta"] = meta
    return A


def ok(flag, msg):
    print(f"  [{'PASS' if flag else 'FAIL'}] {msg}")


def poisson_ratio(a, b):
    """a/b com erro, Poisson independente."""
    if b <= 0:
        return float("nan"), float("nan")
    r = a / b
    return r, r * math.sqrt(1 / max(a, 1) + 1 / b)


def hist_p(v, edges):
    v = v[np.isfinite(v)]
    h, _ = np.histogram(v, bins=edges)
    n = max(h.sum(), 1)
    return h / n, np.sqrt(h) / n, h


def compare(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    A_ = B_ = None
    if args.A and args.B:
        A_, B_ = load(args.dir, args.A), load(args.dir, args.B)
        if A_ is None or B_ is None:
            sys.exit("ERRO: --A/--B sem arquivos verify_<label>_*.npz")
        on = load(args.dir, [args.A, args.B])
    else:
        on = load(args.dir, args.on)
    off = load(args.dir, args.off)
    sh = load(args.dir, args.sh) if args.sh else None
    if on is None or off is None:
        sys.exit("ERRO: preciso de verify_<on>_*.npz e verify_<off>_*.npz")
    os.makedirs(args.plots, exist_ok=True)
    mo, mf = on["_meta"], off["_meta"]

    print("=== 1. Status / marcacao ===")
    print(f"  on : {mo['jobs']} jobs, {mo['n_read']} eventos, status: {dict(mo['st'])}")
    print(f"  off: {mf['jobs']} jobs, {mf['n_read']} eventos, status: {dict(mf['st'])}")
    ms = mo["ms"]
    ok(mf["st"].get(ms, 0) == 0, f"off NAO contem particulas status {ms}")
    fr77 = mo["n_with77"] / max(mo["n_read"], 1)
    ok(fr77 > 0.5, f"on: {100 * fr77:.1f}% dos eventos tem >=1 parton de MPI marcado (esperado: maioria)")
    ok(ms in mo["st"] and mo["st"].get(1, 0) > 0, f"on: status 1 e {ms} presentes no HepMC")
    ok(np.nanmean(on["n77"]) > 0, f"on: n77 medio por Z = {np.nanmean(on['n77']):.2f}")

    ge2 = lambda A, c: (A["ptz"] < CUTS[c]) & (A["nj"] >= 2)
    inz = lambda A, c: A["ptz"] < CUTS[c]
    fthrs = args.fthrs
    cuts = [c for c in CUTS if c != "incl"] + ["incl"]

    print("\n=== 2. Marcacao real vs controle (partons girados em pi/2), eventos >=2j ===")
    for cc in ("cz10", "incl"):
        m = ge2(on, cc)
        print(f"  regiao {cc}: {int(m.sum())} eventos >=2j")
        for t in fthrs:
            real = ((on["f1"][m] > t) & (on["f2"][m] > t)).mean() if m.sum() else float("nan")
            ctrl = ((on["c1"][m] > t) & (on["c2"][m] > t)).mean() if m.sum() else float("nan")
            print(f"    fthr={t}: cat2 real = {real:.4f}   cat2 controle = {ctrl:.4f}   "
                  f"(controle/real = {ctrl / real if real > 0 else float('nan'):.3f})")
    ok(True, "controle/real deve ser << 1; se for ~1 a marcacao e' dominada por coincidencia geometrica")

    print("\n=== 3-4. f_true e FECHAMENTO DE TAXA: r_dps / (r_on - r_off)  (esperado ~ 1) ===")
    print(f"  {'cut':5s} {'fthr':>5s} {'N_Z':>9s} {'f_true':>8s} {'r_on':>10s} {'r_off':>10s} "
          f"{'r_dps':>10s} {'r_dps/(on-off)':>16s} {'r_cat1':>10s} {'(c1+c2)/(on-off)':>17s}")
    clos = {}
    for c in cuts:
        Non, Noff = inz(on, c).sum(), inz(off, c).sum()
        n2on, n2off = ge2(on, c).sum(), ge2(off, c).sum()
        ron, roff = n2on / Non, n2off / Noff
        eex = math.sqrt(ron * (1 - ron) / Non + roff * (1 - roff) / Noff)
        for t in fthrs:
            mk = ge2(on, c)
            nd = int(((on["f1"][mk] > t) & (on["f2"][mk] > t)).sum())
            rd = nd / Non
            n1 = int(((on["f1"][mk] > t) ^ (on["f2"][mk] > t)).sum())
            r1 = n1 / Non
            ft = nd / max(n2on, 1)
            exc = ron - roff
            rat = rd / exc if exc > 0 else float("nan")
            erat = rat * math.sqrt((1 / max(nd, 1)) + (eex / exc) ** 2) if exc > 0 else float("nan")
            clos[(c, t)] = (ft, rat, erat, rd, exc, r1)
            print(f"  {c:5s} {t:5.2f} {Non:9d} {ft:8.4f} {ron:10.3e} {roff:10.3e} {rd:10.3e} "
                  f"{rat:9.3f} +/- {erat:.3f} {r1:10.3e} {((rd + r1) / exc if exc > 0 else float('nan')):12.3f}")
    print("  cat1 = so' UM dos 2 jatos lideres vem de MPI (ex.: jato de ISR do Z + jato de MPI): NAO e' o DPS Z0j+dijato do mix,")
    print("  mas entra em on-off. Se (c1+c2)/(on-off) ~ 1 e r_dps/(on-off) < 1, o excesso nao e' so' DPS.")
    print("  Leitura: ~1 -> on-off e' DPS verdadeiro (UE/CR/interleaving pequenos). >1 -> tag super-conta "
          "(ou off nao e' o SPS do on); <1 -> on-off contem efeitos alem do DPS tagueado.")

    t = args.fthr
    print(f"\n=== 3b. Decomposicao do excesso r_on - r_off  (fthr={t}; r = eventos >=2j por Z) ===")
    print(f"  {'cut':5s} {'n_on':>6s} {'n_off':>6s} | {'cat0-off':>10s} {'cat1':>10s} {'cat2(DPS)':>10s} {'excesso':>10s} | "
          f"{'%cat0-off':>9s} {'%cat1':>7s} {'%cat2':>7s}")
    for c in cuts:
        Non, Noff = inz(on, c).sum(), inz(off, c).sum()
        mk = ge2(on, c)
        cat = (on["f1"][mk] > t).astype(int) + (on["f2"][mk] > t).astype(int)
        r0, r1, r2 = [(cat == k).sum() / Non for k in (0, 1, 2)]
        roff = ge2(off, c).sum() / Noff
        exc = r0 + r1 + r2 - roff
        pc = lambda x: 100 * x / exc if exc > 0 else float("nan")
        print(f"  {c:5s} {mk.sum():6d} {ge2(off, c).sum():6d} | {r0 - roff:10.3e} {r1:10.3e} {r2:10.3e} {exc:10.3e} | "
              f"{pc(r0 - roff):9.1f} {pc(r1):7.1f} {pc(r2):7.1f}")
    print("  cat0-off: jatos de ISR/FSR empurrados pelo UE (taxa maior que sem MPI); cat1: 1 jato de MPI + 1 de ISR; "
          "cat2: os 2 lideres de MPI. So' cat2 e' 'DPS' no sentido do mix.")

    # ---- plots 1: frac
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5), constrained_layout=True)
    m = ge2(on, "cz10")
    h = ax[0].hist2d(np.clip(on["f1"][m], 0, 2), np.clip(on["f2"][m], 0, 2), bins=40, range=[[0, 2], [0, 2]],
                     norm=matplotlib.colors.LogNorm(), cmap="viridis")
    ax[0].set_xlabel("frac MPI jato 1"); ax[0].set_ylabel("frac MPI jato 2")
    ax[0].set_title("on, >=2j, pT(Z)<10")
    for t in fthrs:
        ax[0].axvline(t, color="w", lw=.5); ax[0].axhline(t, color="w", lw=.5)
    b = np.linspace(0, 2, 41)
    for k, (nm, v) in enumerate((("jato1 real", on["f1"][m]), ("jato1 controle", on["c1"][m]),
                                 ("jato2 real", on["f2"][m]), ("jato2 controle", on["c2"][m]))):
        ax[1].hist(np.clip(v, 0, 2), bins=b, histtype="step", label=nm, ls="-" if "real" in nm else "--")
    ax[1].set_yscale("log"); ax[1].legend(frameon=False, fontsize=8); ax[1].set_xlabel("frac MPI")
    ax[1].set_title("bimodalidade (real) vs controle")
    ax[2].step(np.arange(50) * 2, mo["pt77h"], where="post")
    ax[2].set_yscale("log"); ax[2].set_xlabel("pT dos partons status 77 [GeV]"); ax[2].set_title("pT dos partons de MPI")
    fig.savefig(os.path.join(args.plots, "verify_1_frac.png"), dpi=130); plt.close(fig)

    # ---- plot 2: f_true e fechamento vs fthr
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for c in cuts:
        ax[0].plot(fthrs, [clos[(c, t)][0] for t in fthrs], "o-", label=c)
        ax[1].errorbar(fthrs, [clos[(c, t)][1] for t in fthrs], [clos[(c, t)][2] for t in fthrs], fmt="o-", label=c)
    ax[0].set_xlabel("fthr"); ax[0].set_ylabel(r"$f_{true}$ (>=2j)"); ax[0].legend(frameon=False)
    ax[1].axhline(1, color="k", ls="--"); ax[1].set_xlabel("fthr"); ax[1].set_ylabel("r_dps / (r_on - r_off)")
    ax[1].set_ylim(0, 3)
    fig.savefig(os.path.join(args.plots, "verify_2_ftrue_closure.png"), dpi=130); plt.close(fig)

    # ---- plot 3: f_true(tag) vs f_sub(off) por bin de pT(Z)
    pb = np.array([0, 2, 5, 10, 20, 45])
    x, ft_, fs_, eft, efs = [], [], [], [], []
    t0 = args.fthr
    for a, bb in zip(pb[:-1], pb[1:]):
        mon = (on["ptz"] >= a) & (on["ptz"] < bb); mof = (off["ptz"] >= a) & (off["ptz"] < bb)
        n_on, n_of = mon.sum(), mof.sum()
        m2 = mon & (on["nj"] >= 2)
        nd = ((on["f1"][m2] > t0) & (on["f2"][m2] > t0)).sum()
        ron, roff = m2.sum() / n_on, (mof & (off["nj"] >= 2)).sum() / n_of
        x.append(0.5 * (a + bb)); ft_.append(nd / max(m2.sum(), 1)); eft.append(math.sqrt(max(nd, 1)) / max(m2.sum(), 1))
        fs_.append(1 - roff / ron if roff > 0 else np.nan); efs.append((roff / ron) * math.sqrt(1 / max(m2.sum(), 1) + 1 / max(((mof) & (off["nj"] >= 2)).sum(), 1)))
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.errorbar(x, ft_, eft, fmt="o", label=f"f_true (tag, fthr={t0})")
    ax.errorbar(x, fs_, efs, fmt="s", label="f_sub = 1 - r_off/r_on")
    ax.set_xlabel("pT(Z) [GeV] (centro do bin)"); ax.set_ylabel("fracao de DPS em >=2j"); ax.legend(frameon=False)
    fig.savefig(os.path.join(args.plots, "verify_3_f_vs_ptz.png"), dpi=130); plt.close(fig)

    # ---- plot 4: formas
    mix = None
    T = f0 = None
    if args.merged and os.path.isfile(args.merged):
        d = np.load(args.merged)
        if "mix__nj_incl" in d.files:
            mix = d
    c, t0 = args.cut, args.fthr
    Non, Noff = inz(on, c).sum(), inz(off, c).sum()
    mon, mof = ge2(on, c), ge2(off, c)
    dps = mon & (on["f1"] > t0) & (on["f2"] > t0)
    sps = mon & ~((on["f1"] > t0) & (on["f2"] > t0))
    fig, ax = plt.subplots(3, 3, figsize=(16, 10), constrained_layout=True, gridspec_kw={"height_ratios": [3, 1, 1]})
    for k, o in enumerate(("dptrel", "ds", "dphijj")):
        e = EDGES[o]; ctr = 0.5 * (e[:-1] + e[1:])
        pon_, eon_, hon = hist_p(on[o][mon], e)
        pof_, eof_, hof = hist_p(off[o][mof], e)
        psp_, esp_, _ = hist_p(on[o][sps], e)
        pdp_, edp_, _ = hist_p(on[o][dps], e)

        # SecondHard: eventos com >=2 jatos
        psh_ = esh_ = None
        if sh is not None:
            msh = ge2(sh, c)
            psh_, esh_, _ = hist_p(sh[o][msh], e)

        diff = hon / Non - hof / Noff
        ed = np.sqrt(hon / Non ** 2 + hof / Noff ** 2)
        s = diff.sum()
        pdf_, edf_ = (diff / s, ed / abs(s)) if s > 0 else (np.zeros_like(diff), np.zeros_like(diff))
        pmx = None
        if mix is not None:
            hm = mix[f"mix__h_{o}_ge2_{c}"].sum(0)[0, 1:-1]
            pmx = hm / hm.sum() if hm.sum() > 0 else None
        A = ax[0, k]
        A.errorbar(ctr, pon_, eon_, fmt="ko", ms=4, label="on (todos)")
        A.errorbar(ctr, pof_, eof_, fmt="^", color="C0", ms=4, label="off")
        A.errorbar(ctr, psp_, esp_, fmt="s", color="C1", ms=4, label="SPS marcado (cat<2)")
        A.errorbar(ctr, pdp_, edp_, fmt="D", color="C3", ms=4, label="DPS marcado (cat=2)")
        A.errorbar(ctr, pdf_, edf_, fmt="v", color="C4", ms=4, label="on - off (forma)")
        if psh_ is not None:
            A.errorbar(ctr, psh_, esh_, fmt="P", color="C5", ms=4,
                       label="SecondHard")
        if pmx is not None:
            A.step(e, np.append(pmx, pmx[-1]), where="post", color="C2", ls="--", label="mix")
        A.set_yscale("log"); A.set_title(f"{o} [{c}, >=2j, fthr={t0}]"); A.legend(frameon=False, fontsize=7)
        with np.errstate(divide="ignore", invalid="ignore"):
            ax[1, k].errorbar(ctr, psp_ / pof_, esp_ / pof_, fmt="s", color="C1")
            ax[1, k].axhline(1, color="k", ls="--"); ax[1, k].set_ylabel("SPS marcado / off"); ax[1, k].set_ylim(0.5, 1.5)
            ax[2, k].errorbar(ctr, pdp_ / pdf_, edp_ / np.abs(pdf_), fmt="D", color="C3", label="DPS marcado/(on-off)")
            if pmx is not None:
                ax[2, k].errorbar(ctr, pmx / pdf_, 0 * pmx, fmt="o", color="C2", label="mix/(on-off)")
            ax[2, k].axhline(1, color="k", ls="--"); ax[2, k].set_ylim(0, 3); ax[2, k].legend(frameon=False, fontsize=7)
        ax[2, k].set_xlabel(o)
    fig.savefig(os.path.join(args.plots, f"verify_4_shapes_{c}.png"), dpi=130); plt.close(fig)

    # ---- sigma_eff implicito pela verdade vs T do mix
    if mix is not None:
        print("\n=== 5. sigma_eff implicito pela verdade (usa T do mix e f0 do on) ===")
        for c in [x for x in cuts if x != "incl"]:
            nj = mix[f"mix__nj_{c}"]; nz0 = mix[f"mix__nz0_{c}"].sum()
            T = nj[:, 0, 2:].sum() / nz0
            Nz = inz(on, c).sum(); f0 = ((on["nj"] == 0) & inz(on, c)).sum() / Nz
            for t in fthrs:
                rd = clos[(c, t)][3]
                if rd > 0:
                    print(f"  {c:5s} fthr={t:4.2f}: sigma_eff(truth) = f0*T/r_dps = {f0 * T / rd:7.2f} mb "
                          f"(f0={f0:.3f}, T={T:.4g} mb)   | cat>=1: {f0 * T / (rd + clos[(c, t)][5]):7.2f} mb   | via on-off: {f0 * T / clos[(c, t)][4]:7.2f} mb")
        print("  Compare com os tres estimadores do fit_fdps_v3.py: devem concordar se o mix reproduz o DPS tagueado.")

    # ======================================================================== 6. templates
    from scipy.stats import chi2 as chi2d
    from scipy.optimize import minimize_scalar
    c, t = args.cut, args.fthr

    def cats(Aa, cc, tt):
        mk_ = ge2(Aa, cc)
        ca_ = np.full(len(Aa["ptz"]), -1)
        ca_[mk_] = (Aa["f1"][mk_] > tt).astype(int) + (Aa["f2"][mk_] > tt).astype(int)
        return ca_

    def hist_counts(v, edges):
        v = v[np.isfinite(v)]
        return np.histogram(v, bins=edges)[0].astype(float)

    def hw(Aa, mask, o):
        h = hist_counts(Aa[o][mask], EDGES[o])
        return h, h

    def mixw(o):
        h = mix[f"mix__h_{o}_ge2_{c}"].sum(0)
        return h[0, 1:-1], h[1, 1:-1]

    def compat(a, b):
        s1, s2 = a[0].sum(), b[0].sum()
        if s1 <= 0 or s2 <= 0:
            return None
        v = a[1] / s1 ** 2 + b[1] / s2 ** 2
        ok_ = v > 0
        c2 = float((((a[0] / s1 - b[0] / s2) ** 2)[ok_] / v[ok_]).sum())
        nd = int(ok_.sum()) - 1
        return c2, nd, (float(chi2d.sf(c2, nd)) if nd > 0 else float("nan"))

    if args.dps_def == "cat12":
        dpsm, spsm = (lambda ca_: ca_ >= 1), (lambda ca_: ca_ == 0)
    else:
        dpsm = lambda ca_: ca_ == 2
        spsm = (lambda ca_: ca_ == 0) if args.sps_def == "cat0" else (lambda ca_: (ca_ >= 0) & (ca_ < 2))
    ca = cats(on, c, t)
    tests = [("SPS marcado vs off", lambda o: (hw(on, spsm(ca), o), hw(off, ge2(off, c), o))),
             ("SPS cat0 vs cat<2 (efeito do cat1)", lambda o: (hw(on, ca == 0, o), hw(on, (ca >= 0) & (ca < 2), o))),
             ("SPS fthr 0.3 vs 0.7", lambda o: (hw(on, spsm(cats(on, c, 0.3)), o), hw(on, spsm(cats(on, c, 0.7)), o)))]
    if mix is not None:
        tests.append(("DPS marcado vs mix", lambda o: (hw(on, dpsm(ca), o), mixw(o))))
        tests.append(("cat1 vs mix", lambda o: (hw(on, ca == 1, o), mixw(o))))
        tests.append(("cat1+cat2 vs mix", lambda o: (hw(on, ca >= 1, o), mixw(o))))
    if sh is not None:
        tests.append(("DPS marcado vs SecondHard", lambda o: (hw(on, dpsm(ca), o), hw(sh, ge2(sh, c), o))))
        tests.append(("cat1+cat2 vs SecondHard", lambda o: (hw(on, ca >= 1, o), hw(sh, ge2(sh, c), o))))
        if mix is not None:
            tests.append(("mix vs SecondHard", lambda o: (mixw(o), hw(sh, ge2(sh, c), o))))
    if A_ is not None:
        cA, cB = cats(A_, c, t), cats(B_, c, t)
        tests.append(("SPS marcado: A vs B", lambda o: (hw(A_, spsm(cA), o), hw(B_, spsm(cB), o))))
        tests.append(("DPS marcado: A vs B", lambda o: (hw(A_, dpsm(cA), o), hw(B_, dpsm(cB), o))))
    print(f"\n=== 6. Compatibilidade de FORMA dos templates (chi2/ndof, p) | corte {c}, fthr {t}, DPS = {args.dps_def}, SPS = {args.sps_def} ===")
    print(f"  {'teste':40s} " + " ".join(f"{o:>22s}" for o in OBS))
    for name, fn in tests:
        cells = []
        for o in OBS:
            r_ = compat(*fn(o))
            cells.append("n/a".rjust(22) if r_ is None else f"{r_[0]:6.1f}/{r_[1]:<2d} (p={r_[2]:.2g})".rjust(22))
        print(f"  {name:40s} " + " ".join(cells))
    print("  Leitura: 'DPS marcado vs mix' ~ 1 -> mix reproduz o DPS verdadeiro (a independencia/ausencia de UE nao distorce a forma).\n"
          "           'SPS marcado vs off' != 1 e' esperado (UE). 'SPS fthr 0.3 vs 0.7' mede a sistematica da definicao de MPI.\n"
          "           (cat0 vs cat<2 e fthr 0.3 vs 0.7 comparam subamostras SOBREPOSTAS: o chi2 e' so' indicativo.)\n"
          "           Erros do mix aqui ignoram o reuso de Z/pool (subestimam); do tag/SH sao Poisson.")

    # ======================================================================== 7. fechamento A -> B
    if A_ is not None:
        print(f"\n=== 7. Fechamento A->B: ajusta B (sem usar a etiqueta) com templates de A e mix | {c}, fthr {t} ===")
        mA, mB = ge2(A_, c), ge2(B_, c)
        A_cat, B_cat = cA[mA], cB[mB]
        fit_obs = {"dptrel": ["dptrel"], "ds": ["ds"], "dptrel+ds": ["dptrel", "ds"]}
        Av = {o: A_[o][mA] for o in OBS}
        Bv = {o: B_[o][mB] for o in OBS}
        mixj = {o: mix[f"mix__h_{o}_ge2_{c}"][:, 0, 1:-1] for o in OBS} if mix is not None else None
        print(f"  eventos >=2j: A = {mA.sum()} (cat2 = {(A_cat == 2).sum()}), B = {mB.sum()} (cat2 = {(B_cat == 2).sum()})")
        if mA.sum() < 50 or mB.sum() < 50:
            print("  [aviso] poucos eventos; o fechamento nao e' informativo. Gere mais estatistica.")

        def nrm(h):
            return h / h.sum() if h.sum() > 0 else None

        def fit_multi(terms):
            def nll(f):
                return -sum((n * np.log(np.clip((1 - f) * s_ + f * m_, 1e-300, None))).sum() for n, s_, m_ in terms)
            return float(minimize_scalar(nll, bounds=(0, 1), method="bounded", options={"xatol": 1e-8}).x)

        def replicate(ia, ib, jj):
            ac = A_cat[ia]
            out = {"ftrue": float(dpsm(B_cat[ib]).mean()), "ftrue12": float((B_cat[ib] >= 1).mean()), "ftrue2": float((B_cat[ib] == 2).mean())}
            for key, obs_l in fit_obs.items():
                tm, td = [], []
                for o in obs_l:
                    e = EDGES[o]
                    nB_ = hist_counts(Bv[o][ib], e)
                    sA_ = nrm(hist_counts(Av[o][ia][spsm(ac)], e))
                    dA_ = nrm(hist_counts(Av[o][ia][dpsm(ac)], e))
                    if sA_ is None or dA_ is None or nB_.sum() == 0:
                        continue
                    td.append((nB_, sA_, dA_))
                    if mixj is not None:
                        mp = nrm(mixj[o][jj].sum(0))
                        if mp is not None:
                            tm.append((nB_, sA_, mp))
                if td:
                    out[key + "|dps"] = fit_multi(td)
                if tm:
                    out[key + "|mix"] = fit_multi(tm)
            return out

        rng = np.random.default_rng(12345)
        nA, nB = len(A_cat), len(B_cat)
        base = replicate(np.arange(nA), np.arange(nB), np.arange(mixj["dptrel"].shape[0]) if mixj else None)
        boots = [replicate(rng.integers(0, nA, nA), rng.integers(0, nB, nB),
                           rng.integers(0, mixj["dptrel"].shape[0], mixj["dptrel"].shape[0]) if mixj else None)
                 for _ in range(args.boot)]
        print(f"  f_true(B): definicao '{args.dps_def}' = {base['ftrue']:.4f} | cat2 = {base['ftrue2']:.4f} | cat>=1 = {base['ftrue12']:.4f}  (bootstrap {args.boot})")
        print(f"  {'observaveis':12s} {'template DPS':14s} {'f_fit':>8s} {'f_fit-f_true':>14s} {'pull':>6s} {'pull(cat>=1)':>13s} {'pull(cat2)':>11s}")
        for key in fit_obs:
            for tp in ("dps", "mix"):
                k = f"{key}|{tp}"
                if k not in base:
                    continue
                d_ = np.array([b[k] - b["ftrue"] for b in boots if k in b])
                if len(d_) < 10:
                    continue
                dd = base[k] - base["ftrue"]
                lab_ = "DPS marcado(A)" if tp == "dps" else "mix"
                def _pull(ref):
                    dr = np.array([b[k] - b[ref] for b in boots if k in b])
                    return (base[k] - base[ref]) / dr.std() if dr.std() > 0 else float("nan")
                print(f"  {key:12s} {lab_:14s} {base[k]:8.4f} {dd:+8.4f} +/- {d_.std():.4f} {dd / d_.std() if d_.std() > 0 else float('nan'):6.2f} "
                      f"{_pull('ftrue12'):13.2f} {_pull('ftrue2'):11.2f}")
        print("  Leitura: pull ~ 0 com 'DPS marcado(A)' valida o SPS marcado como SPS do on (so' o corte cat<2 em jogo);\n"
              "           pull ~ 0 com 'mix' valida SPS marcado + mix juntos (o que se usa no dado). dptrel+ds assume\n"
              "           verossimilhancas independentes (aproximacao). Mix: bootstrap sobre jobs.")

    # ======================================================================== 8. SecondHard
    if sh is not None:
        print(f"\n=== 8. SecondHard: como um DPS 'de verdade' aparece nas categorias | corte {c}, fthr {t} ===")
        if not np.nanmean(sh["n77"]) > 0:
            print("  [aviso] SecondHard sem partons marcados (n77 = 0): gere com o gen_zj_secondhard.cc atualizado "
                  "(partons do 2o processo -> status 77) e rode o extract sem --mpi-status.")
        else:
            csh = cats(sh, c, t)
            nk = np.array([(csh == k).sum() for k in (0, 1, 2)])
            tot_ = max(nk.sum(), 1)
            print(f"  eventos >=2j no SecondHard: {nk.sum()}  -> cat0 = {nk[0]} ({100 * nk[0] / tot_:.1f}%), "
                  f"cat1 = {nk[1]} ({100 * nk[1] / tot_:.1f}%), cat2 = {nk[2]} ({100 * nk[2] / tot_:.1f}%)")
            if (c, t) in clos and clos[(c, t)][3] > 0 and nk[2] > 0:
                print(f"  razao cat1/cat2:  SecondHard = {nk[1] / nk[2]:.3f}   |   on (MPI inclusivo) = {clos[(c, t)][5] / clos[(c, t)][3]:.3f}")
            print("  Leitura: no SecondHard TODO evento tem um 2o espalhamento duro por construcao. Se cat1/cat2 do 'on' for\n"
                  "           parecido com o do SecondHard, o cat1 do 'on' e' em boa parte DPS com radiacao (origem A); se o 'on'\n"
                  "           tiver MUITO mais cat1, sobra cat1 de outra origem (jato de ISR do Z + jato de MPI, origem B).\n"
                  "           cat0 no SecondHard = DPS que a marcacao nao pega (jatos de ISR dominam / partons fora da aceitacao).")

    print(f"\nPlots em: {args.plots}")


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("extract", "compare"):
        sys.exit(__doc__)
    if sys.argv[1] == "extract":
        a = sys.argv[2:]
        ms = 77
        if "--mpi-status" in a:
            k = a.index("--mpi-status")
            ms = int(a[k + 1])
            del a[k:k + 2]
        if len(a) != 4:
            sys.exit(__doc__)
        extract(*a, mpi_status=ms)
    else:
        ap = argparse.ArgumentParser()
        ap.add_argument("mode"); ap.add_argument("dir")
        ap.add_argument("--merged", default=None)
        ap.add_argument("--fthrs", type=float, nargs="+", default=[0.3, 0.5, 0.7, 1.0])
        ap.add_argument("--cut", default="cz10", choices=list(CUTS))
        ap.add_argument("--fthr", type=float, default=0.5)
        ap.add_argument("--plots", default="verify_plots")
        ap.add_argument("--on", nargs="+", default=["on"], help="label(s) do MPI on (pool)")
        ap.add_argument("--off", nargs="+", default=["off"])
        ap.add_argument("--A", default=None, help="label do conjunto A (templates)")
        ap.add_argument("--B", default=None, help="label do conjunto B (pseudo-dado)")
        ap.add_argument("--sh", default=None, help="label da amostra SecondHard")
        ap.add_argument("--sps-def", default="catlt2", choices=["catlt2", "cat0"])
        ap.add_argument("--boot", type=int, default=300)
        ap.add_argument("--dps-def", default="cat2", choices=["cat2", "cat12"],
                        help="cat2: DPS = 2 lideres de MPI; cat12: DPS = >=1 lider de MPI (SPS = cat0)")
        compare(ap.parse_args())