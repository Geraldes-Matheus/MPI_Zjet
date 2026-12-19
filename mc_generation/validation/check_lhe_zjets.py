#!/usr/bin/env python3
"""
check_lhe_zjets.py
==================
Diagnostico em nivel LHE (ANTES do Pythia) do POWHEG Z+jet.

Pergunta que ele responde:
  O excesso de <pT,lead> (intercepto ~3.7 GeV em pTZ->0 e colando na diagonal
  em pTZ = 30-35 GeV) ja existe no .lhe (=> problema do gerador/gridpack)
  ou so aparece depois do shower (=> problema no PowhegHooks/configuracao)?

Observaveis (mesmos cortes de muon da analise PRL):
  - <pT parton lider> e <pT jato R=0.7 (anti-kt, 2 partons)> vs pTZ
  - fracao de eventos com 1 parton (Born) vs 2 partons (real) vs pTZ
  - distribuicao de r = pT,lead / pTZ em varias faixas de pTZ
  - pT,lead para pTZ < 2 GeV
  - SCALUP (escala inicial que o Pythia recebe) vs pTZ
  - estatistica dos pesos XWGTUP (negativos? constante?)
  - mll e eficiencia dos cortes de muon

Uso (teste, 100 arquivos = ~1M eventos):
  python3 check_lhe_zjets.py --nfiles 100 --workers 8 --out lhe_check

Rodar de novo so a parte de plots (sem re-parsear):
  python3 check_lhe_zjets.py --reload --out lhe_check
"""

import argparse
import glob
import math
import os
from pathlib import Path
import re
import sys
import time
from multiprocessing import Pool

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config.paths as cfg_paths

# =============================================================================
# CONFIG
# =============================================================================
_EOS_BASE = cfg_paths.get_path("EOS_BASE")
LHE_DIR_DEFAULT = (
    os.path.join(_EOS_BASE, "Data", "MC_POWHEG", "Zjets", "prd", "lhe")
    if _EOS_BASE
    else "."
)
PATTERN_DEFAULT = "zj_zmumu_prd_NLO_10000evts_*.lhe"

MUON_PT_MIN = 27.0
MUON_ETA_MAX = 2.5
MLL_WIN = (66.0, 116.0)
R_JET = 0.7

PARTON_IDS = {1, 2, 3, 4, 5, 21}

# colunas guardadas por evento
COLS = ["w", "scale", "ptZ", "mll", "mu_pt_min", "mu_eta_max",
        "npart", "ptlead", "ptsub", "ptj07", "ylead"]
IC = {c: i for i, c in enumerate(COLS)}


# =============================================================================
# PARSER LHE (puro python, so IST==1 e guardado)
# =============================================================================
def iter_lhe(path):
    """Gera ((nup, xwgtup, scalup), [(pid, px, py, pz, E), ...]) so p/ IST==1."""
    inev = False
    header = None
    parts = []
    with open(path, "r") as f:
        for line in f:
            if not inev:
                if line.lstrip().startswith("<event"):
                    inev = True
                    header = None
                    parts = []
                continue
            tok = line.split()
            if not tok:
                continue
            t0 = tok[0]
            if t0.startswith("</event"):
                if header is not None:
                    yield header, parts
                inev = False
                continue
            if t0[0] == "#" or t0[0] == "<":      # comentarios #pwg..., <rwgt>, <wgt ...>
                continue
            if header is None:
                header = (int(tok[0]), float(tok[2]), float(tok[3]))
            else:
                if int(tok[1]) == 1:
                    parts.append((int(tok[0]), float(tok[6]), float(tok[7]),
                                  float(tok[8]), float(tok[9])))


def process_file(path):
    rows = []
    cnt = {"events": 0, "no_leptons": 0, "n_gt2": 0, "no_parton": 0}
    try:
        for (nup, w, scale), parts in iter_lhe(path):
            cnt["events"] += 1
            mum = mup = None
            partons = []
            for pid, px, py, pz, E in parts:
                if pid == 13:
                    mum = (px, py, pz, E)
                elif pid == -13:
                    mup = (px, py, pz, E)
                elif abs(pid) in PARTON_IDS:
                    partons.append((px, py, pz, E))
            if mum is None or mup is None:
                cnt["no_leptons"] += 1
                continue

            # --- Z ---
            zx = mum[0] + mup[0]
            zy = mum[1] + mup[1]
            zz = mum[2] + mup[2]
            ze = mum[3] + mup[3]
            ptZ = math.hypot(zx, zy)
            m2 = ze * ze - zx * zx - zy * zy - zz * zz
            mll = math.sqrt(m2) if m2 > 0 else 0.0

            etas = []
            pts = []
            for (px, py, pz, E) in (mum, mup):
                pt = math.hypot(px, py)
                pts.append(pt)
                etas.append(math.asinh(pz / pt) if pt > 0 else 99.0)
            mu_pt_min = min(pts)
            mu_eta_max = max(abs(etas[0]), abs(etas[1]))

            # --- partons ---
            n = len(partons)
            if n == 0:
                cnt["no_parton"] += 1
                ptlead = ptsub = ptj = ylead = 0.0
            else:
                partons.sort(key=lambda p: -math.hypot(p[0], p[1]))
                p1 = partons[0]
                ptlead = math.hypot(p1[0], p1[1])
                ylead = 0.5 * math.log((p1[3] + p1[2]) / (p1[3] - p1[2])) \
                    if (p1[3] - abs(p1[2])) > 0 else 99.0
                ptsub = math.hypot(partons[1][0], partons[1][1]) if n > 1 else 0.0
                ptj = ptlead
                if n == 2:
                    p2 = partons[1]
                    y2 = 0.5 * math.log((p2[3] + p2[2]) / (p2[3] - p2[2])) \
                        if (p2[3] - abs(p2[2])) > 0 else 99.0
                    dphi = abs(math.atan2(p1[1], p1[0]) - math.atan2(p2[1], p2[0]))
                    if dphi > math.pi:
                        dphi = 2 * math.pi - dphi
                    dR = math.hypot(ylead - y2, dphi)
                    # anti-kt com 2 particulas: funde sse dR < R
                    if dR < R_JET:
                        ptj = math.hypot(p1[0] + p2[0], p1[1] + p2[1])
                elif n > 2:
                    cnt["n_gt2"] += 1   # fallback: parton lider

            rows.append((w, scale, ptZ, mll, mu_pt_min, mu_eta_max,
                         n, ptlead, ptsub, ptj, ylead))
    except Exception as e:  # arquivo truncado / erro de IO
        print(f"  [WARN] {os.path.basename(path)}: {e}", file=sys.stderr)

    arr = np.array(rows, dtype=np.float32).reshape(-1, len(COLS))
    return path, arr, cnt


# =============================================================================
# INFO DO PRIMEIRO ARQUIVO
# =============================================================================
def print_file_info(path):
    print("\n" + "=" * 70)
    print(f"Primeiro arquivo: {path}")
    print("=" * 70)
    in_init = False
    n_init = 0
    in_ev = False
    ev_lines = []
    n_ev_done = 0
    with open(path) as f:
        for line in f:
            s = line.strip()
            if s.startswith("<init>"):
                in_init = True
                print("<init>")
                continue
            if in_init:
                print("  " + s)
                n_init += 1
                if s.startswith("</init>"):
                    in_init = False
                continue
            if s.startswith("<event"):
                in_ev = True
                ev_lines = [s]
                continue
            if in_ev:
                ev_lines.append(s)
                if s.startswith("</event"):
                    n_ev_done += 1
                    if n_ev_done == 1:
                        print("\nPrimeiro evento (cru, colunas: ID IST M1 M2 C1 C2 px py pz E m):")
                        for l in ev_lines[:20]:
                            print("  " + l[:130])
                        break
    print("=" * 70 + "\n")


# =============================================================================
# HELPERS DE ANALISE
# =============================================================================
def profile(x, y, w, bins):
    nb = len(bins) - 1
    idx = np.digitize(x, bins) - 1
    ok = (idx >= 0) & (idx < nb)
    idx, yy, ww = idx[ok], y[ok].astype(np.float64), w[ok].astype(np.float64)
    sw = np.bincount(idx, weights=ww, minlength=nb)
    sw2 = np.bincount(idx, weights=ww * ww, minlength=nb)
    swy = np.bincount(idx, weights=ww * yy, minlength=nb)
    swy2 = np.bincount(idx, weights=ww * yy * yy, minlength=nb)
    n = np.bincount(idx, minlength=nb)
    mean = np.full(nb, np.nan)
    err = np.full(nb, np.nan)
    m = sw != 0
    mean[m] = swy[m] / sw[m]
    var = np.maximum(swy2[m] / sw[m] - mean[m] ** 2, 0)
    neff = sw[m] ** 2 / np.maximum(sw2[m], 1e-300)
    err[m] = np.sqrt(var / np.maximum(neff, 1))
    return mean, err, n


def wfrac(mask_num, mask_den, w):
    den = w[mask_den].sum()
    return w[mask_num & mask_den].sum() / den if den != 0 else np.nan


# =============================================================================
# ANALISE + PLOTS
# =============================================================================
def analyse(D, outdir):
    c = {k: D[:, i] for k, i in IC.items()}
    w = c["w"].astype(np.float64)

    # --------- pesos ---------
    print("\n--- Pesos XWGTUP ---")
    print(f"  N total (apos leptoes OK) : {len(w)}")
    print(f"  min / max                 : {w.min():.6g} / {w.max():.6g}")
    print(f"  fracao negativos          : {(w < 0).mean():.4%}")
    aw = np.abs(w)
    print(f"  |w| min / max / std/mean  : {aw.min():.6g} / {aw.max():.6g} / {aw.std()/aw.mean():.3g}")
    print("  (esperado: |w| ~ constante; se muito variavel, a analise "
          "precisa de pesos e o 'weights[0]' no HepMC tambem)")

    # --------- selecao muon ---------
    sel = ((c["mu_pt_min"] > MUON_PT_MIN) & (c["mu_eta_max"] < MUON_ETA_MAX)
           & (c["mll"] > MLL_WIN[0]) & (c["mll"] < MLL_WIN[1]))
    print(f"\n--- Selecao de muons (pT>{MUON_PT_MIN}, |eta|<{MUON_ETA_MAX}, "
          f"{MLL_WIN[0]}<mll<{MLL_WIN[1]}) ---")
    print(f"  eficiencia (por evento)   : {sel.mean():.3%}")
    print(f"  mll  min/mediana/max      : {c['mll'].min():.1f} / "
          f"{np.median(c['mll']):.1f} / {c['mll'].max():.1f}")

    S = {k: v[sel] for k, v in c.items()}
    ws = S["w"].astype(np.float64)
    ptZ = S["ptZ"]
    n = S["npart"]

    # --------- tabela por faixa de pTZ ---------
    edges = [0, 2, 5, 10, 15, 20, 25, 30, 35]
    print("\n--- Tabela por faixa de pTZ (LHE, apos cortes de muon) ---")
    hdr = (f"{'pTZ [GeV]':>10s} {'N_raw':>9s} {'<pTZ>':>7s} {'<pT,part>':>10s} "
           f"{'<pT,j07>':>9s} {'<pTj>/<pTZ>':>12s} {'f(n=1)':>7s} {'f(n>=2)':>8s} "
           f"{'<SCALUP>':>9s}")
    print(hdr)
    print("-" * len(hdr))
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (ptZ >= lo) & (ptZ < hi)
        if m.sum() == 0:
            continue
        ww = ws[m]
        sw = ww.sum()
        mz = (ww * ptZ[m]).sum() / sw
        ml = (ww * S["ptlead"][m]).sum() / sw
        mj = (ww * S["ptj07"][m]).sum() / sw
        f1 = ww[n[m] == 1].sum() / sw
        f2 = ww[n[m] >= 2].sum() / sw
        sc = (ww * S["scale"][m]).sum() / sw
        print(f"{f'{lo}-{hi}':>10s} {m.sum():9d} {mz:7.2f} {ml:10.2f} {mj:9.2f} "
              f"{mj/mz:12.3f} {f1:7.3f} {f2:8.3f} {sc:9.2f}")

    frac_lt2 = ws[ptZ < 2].sum() / ws.sum()
    print(f"\n  fracao de eventos com pTZ<2 GeV (apos cortes): {frac_lt2:.4%}"
          f"   (artigo: ~4-5% para MiNNLO)")

    # --------- figura ---------
    plt.rcParams.update({"font.size": 10, "font.family": "serif"})
    fig, ax = plt.subplots(2, 3, figsize=(16, 9.5))

    # (0,0) perfil
    bins = np.linspace(0, 35, 36)
    ctr = 0.5 * (bins[1:] + bins[:-1])
    m_l, e_l, _ = profile(ptZ, S["ptlead"], ws, bins)
    m_j, e_j, _ = profile(ptZ, S["ptj07"], ws, bins)
    a = ax[0, 0]
    a.errorbar(ctr, m_l, e_l, fmt="o", color="#c0392b", ms=4, label="parton lider (LHE)")
    a.errorbar(ctr, m_j, e_j, fmt="s", mfc="white", color="#2980b9", ms=4,
               label=f"jato anti-$k_t$ R={R_JET} de partons (LHE)")
    a.plot([0, 35], [0, 35], "k--", alpha=0.3)
    a.set_xlim(0, 35); a.set_ylim(0, 40)
    a.set_xlabel(r"$p_T^Z$ [GeV]"); a.set_ylabel(r"$\langle p_{T}^{\rm lead}\rangle$ [GeV]")
    a.set_title("LHE: perfil do lider vs $p_T^Z$")
    a.grid(alpha=0.2); a.legend(frameon=False, fontsize=8, loc="upper left")

    # (0,1) fracao n=1 / n>=2
    f1 = np.full(len(ctr), np.nan); f2 = np.full(len(ctr), np.nan)
    idx = np.digitize(ptZ, bins) - 1
    for i in range(len(ctr)):
        m = idx == i
        if m.sum() > 0 and ws[m].sum() != 0:
            f1[i] = ws[m & (n == 1)].sum() / ws[m].sum()
            f2[i] = ws[m & (n >= 2)].sum() / ws[m].sum()
    a = ax[0, 1]
    a.plot(ctr, f1, "o-", color="#16a085", label="1 parton (Born)")
    a.plot(ctr, f2, "s-", color="#8e44ad", label=r"$\geq$2 partons (real)")
    a.set_xlim(0, 35); a.set_ylim(0, 1.05)
    a.set_xlabel(r"$p_T^Z$ [GeV]"); a.set_ylabel("fracao de eventos")
    a.set_title("Multiplicidade de partons no LHE")
    a.grid(alpha=0.2); a.legend(frameon=False)

    # (0,2) SCALUP e pT sub vs pTZ
    m_s, e_s, _ = profile(ptZ, S["scale"], ws, bins)
    m_2, e_2, _ = profile(ptZ, S["ptsub"], ws, bins)
    a = ax[0, 2]
    a.errorbar(ctr, m_s, e_s, fmt="o", color="#d35400", ms=4, label=r"$\langle$SCALUP$\rangle$")
    a.errorbar(ctr, m_2, e_2, fmt="^", color="#34495e", ms=4, label=r"$\langle p_T^{\rm sub}\rangle$ (0 se n=1)")
    a.plot([0, 35], [0, 35], "k--", alpha=0.3)
    a.set_xlim(0, 35)
    a.set_xlabel(r"$p_T^Z$ [GeV]"); a.set_ylabel("GeV")
    a.set_title("Escala que o Pythia recebe (SCALUP)")
    a.grid(alpha=0.2); a.legend(frameon=False, fontsize=8)

    # (1,0) r = ptlead / ptZ
    rb = np.linspace(0, 3, 61)
    a = ax[1, 0]
    for (lo, hi), col in [((10, 15), "#2980b9"), ((20, 25), "#16a085"), ((30, 35), "#c0392b")]:
        m = (ptZ >= lo) & (ptZ < hi)
        if m.sum() < 10:
            continue
        r = S["ptlead"][m] / ptZ[m]
        h, _ = np.histogram(r, bins=rb, weights=ws[m])
        h = h / (h.sum() * (rb[1] - rb[0]))
        a.step(0.5 * (rb[1:] + rb[:-1]), h, where="mid", color=col, lw=1.8,
               label=f"{lo}<$p_T^Z$<{hi}")
    a.axvline(1.0, color="k", ls=":", alpha=0.5)
    a.set_xlabel(r"$r=p_T^{\rm lead\,parton}/p_T^Z$"); a.set_ylabel("densidade")
    a.set_yscale("log"); a.set_title(r"LHE: $r=p_T^{\rm lead}/p_T^Z$")
    a.grid(alpha=0.2, which="both"); a.legend(frameon=False, fontsize=8)

    # (1,1) pT lead para pTZ < 2
    a = ax[1, 1]
    m = ptZ < 2
    if m.sum() > 10:
        hb = np.linspace(0, 40, 81)
        h, _ = np.histogram(S["ptlead"][m], bins=hb, weights=ws[m])
        h = h / (h.sum() * (hb[1] - hb[0]))
        a.step(0.5 * (hb[1:] + hb[:-1]), h, where="mid", color="#c0392b", lw=1.8)
        mean = (ws[m] * S["ptlead"][m]).sum() / ws[m].sum()
        a.axvline(mean, color="k", ls="--", alpha=0.6)
        a.text(0.55, 0.85, rf"$\langle p_T^{{\rm lead}}\rangle$ = {mean:.2f} GeV"
               f"\n(N = {m.sum()})", transform=a.transAxes)
    a.set_yscale("log")
    a.set_xlabel(r"$p_T^{\rm lead\,parton}$ [GeV]"); a.set_ylabel("densidade")
    a.set_title(r"LHE: $p_T^{\rm lead}$ para $p_T^Z<2$ GeV")
    a.grid(alpha=0.2, which="both")

    # (1,2) SCALUP em duas faixas
    a = ax[1, 2]
    sb = np.linspace(0, 60, 121)
    for (lo, hi), col in [((0, 2), "#2980b9"), ((30, 35), "#c0392b")]:
        m = (ptZ >= lo) & (ptZ < hi)
        if m.sum() < 10:
            continue
        h, _ = np.histogram(S["scale"][m], bins=sb, weights=ws[m])
        h = h / (h.sum() * (sb[1] - sb[0]))
        a.step(0.5 * (sb[1:] + sb[:-1]), h, where="mid", color=col, lw=1.8,
               label=f"{lo}<$p_T^Z$<{hi}")
    a.set_yscale("log"); a.set_xlabel("SCALUP [GeV]"); a.set_ylabel("densidade")
    a.set_title("Distribuicao de SCALUP")
    a.grid(alpha=0.2, which="both"); a.legend(frameon=False, fontsize=8)

    fig.suptitle("POWHEG Zj - diagnostico em nivel LHE "
                 f"(N={len(ptZ):,} eventos apos cortes de muon)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = os.path.join(outdir, "lhe_diagnostic.png")
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"\nFigura salva em: {out}")

    # --------- guia de interpretacao ---------
    m0 = ptZ < 2
    if m0.sum() > 0:
        i0 = (ws[m0] * S["ptlead"][m0]).sum() / ws[m0].sum()
        j0 = (ws[m0] * S["ptj07"][m0]).sum() / ws[m0].sum()
        print("\n--- Leitura rapida ---")
        print(f"  pTZ<2 : <pT,parton> = {i0:.2f} | <pT,j07> = {j0:.2f} GeV")
        print("    Referencias da sua Fig.2 (nivel shower, MPI Off):"
              "  POWHEG ~3.7 GeV | Pythia8 ~2.4 GeV | artigo ~2.5 GeV")
        print("    -> LHE ja ~3.5-4  => problema no gerador/gridpack (sem MiNLO)")
        print("    -> LHE bem menor  => o shower/hook esta ELEVANDO o valor")
    m1 = (ptZ >= 30) & (ptZ < 35)
    if m1.sum() > 0:
        j1 = (ws[m1] * S["ptj07"][m1]).sum() / ws[m1].sum()
        z1 = (ws[m1] * ptZ[m1]).sum() / ws[m1].sum()
        print(f"  pTZ 30-35 : <pT,j07>/<pTZ> = {j1/z1:.3f} (LHE)")
        print("    Referencia shower MPI Off: POWHEG ~34.3/34.5 = 0.99 ; Pythia8 ~30.1/34.5 = 0.87")
        print("    -> LHE ~1.0-1.1 e shower ~0.99 => shower nao 'perde' pT; excesso vem do ME")
        print("    -> LHE >> shower              => shower reduz normalmente (esperado ~5-10%)")


# =============================================================================
# MAIN
# =============================================================================
def natural_key(p):
    m = re.search(r"_(\d+)\.lhe$", p)
    return int(m.group(1)) if m else -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lhe-dir", default=LHE_DIR_DEFAULT)
    ap.add_argument("--pattern", default=PATTERN_DEFAULT)
    ap.add_argument("--nfiles", type=int, default=100)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--random", action="store_true",
                    help="sorteia os arquivos em vez de pegar os primeiros")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="lhe_check")
    ap.add_argument("--reload", action="store_true",
                    help="reusa <out>/lhe_cols.npz sem re-parsear")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    cache = os.path.join(args.out, "lhe_cols.npz")

    if args.reload and os.path.isfile(cache):
        print(f"Recarregando {cache}")
        D = np.load(cache)["cols"]
    else:
        files = sorted(glob.glob(os.path.join(args.lhe_dir, args.pattern)), key=natural_key)
        if not files:
            sys.exit(f"Nenhum arquivo em {args.lhe_dir}/{args.pattern}")
        print(f"Encontrados {len(files)} arquivos LHE")
        if args.random:
            rng = np.random.default_rng(args.seed)
            files = [files[i] for i in rng.choice(len(files), min(args.nfiles, len(files)),
                                                  replace=False)]
        else:
            files = files[:args.nfiles]
        print(f"Usando {len(files)} arquivos, {args.workers} workers")

        print_file_info(files[0])

        t0 = time.time()
        chunks = []
        tot = {"events": 0, "no_leptons": 0, "n_gt2": 0, "no_parton": 0}
        with Pool(args.workers) as pool:
            for i, (path, arr, cnt) in enumerate(pool.imap_unordered(process_file, files), 1):
                chunks.append(arr)
                for k in tot:
                    tot[k] += cnt[k]
                if i % 10 == 0 or i == len(files):
                    el = time.time() - t0
                    print(f"  [{i:4d}/{len(files)}] {tot['events']:>10,d} eventos | {el:6.0f}s")

        D = np.concatenate(chunks, axis=0)
        print(f"\nEventos lidos: {tot['events']:,} | sem 2 muons: {tot['no_leptons']:,} | "
              f"sem parton: {tot['no_parton']:,} | n_partons>2 (fallback): {tot['n_gt2']:,}")
        np.savez_compressed(cache, cols=D, names=np.array(COLS))
        print(f"Colunas salvas em {cache} ({D.nbytes/1e6:.0f} MB em memoria)")

    analyse(D, args.out)


if __name__ == "__main__":
    main()
