#!/usr/bin/env python3
"""
check_onoff.py -- testes de sanidade da subtracao ON-OFF (so precisa do npz do merge v2).

  A) pureza do MPI: 1 - n_OFF/n_ON por limiar (cz2 e cz15), para comparar com o PRL (Fig. 3: 50-90% em cz2;
     texto: ~25% em ptj,min=40 GeV para cz15 com MiNNLO).
  B) forma de pT_Z, ON vs OFF: a razao deve ser ~1. Se o MPI altera a distribuicao de pT_Z (competicao ISR x MPI na
     evolucao ordenada em pT), a hipotese "ISR igual no ON e no OFF" da subtracao esta violada.
  C) teste nulo por divisao: divide os jobs OFF (e ON) em duas metades aleatorias; a diferenca entre metades por
     limiar deve ter pull ~ N(0,1). Pega amostras nao homogeneas (jobs com config diferente) e erro mal estimado.

Uso: python3 check_onoff.py <merged_sigeff.npz> [--nsplit 300] [--nboot 1000]
"""
import argparse, sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("merged")
ap.add_argument("--nsplit", type=int, default=300)
ap.add_argument("--nboot", type=int, default=1000)
ap.add_argument("--seed", type=int, default=1)
args = ap.parse_args()
d = np.load(args.merged)
grid = np.asarray(d["bins_njets_above"], float)
rng = np.random.default_rng(args.seed)


def jobs(lab, cz):
    return np.asarray(d[f"{lab}_jobs_njets_above_{cz}_sumw"], float), np.asarray(d[f"{lab}_jobs_ptz_{cz}_norm"], float)


# ------------------------------------------------------------------ A) pureza
print("=== A) pureza do MPI = 1 - n_OFF/n_ON  (jatos |y|<ymax) ===")
for cz in ("cz2", "cz15"):
    Son, Non = jobs("on", cz); Soff, Noff = jobs("off", cz)
    n_on, n_off = Son.sum(0) / Non.sum(), Soff.sum(0) / Noff.sum()
    pur = 1 - n_off / n_on
    P = np.empty((args.nboot, len(grid)))
    for b in range(args.nboot):
        i = rng.integers(0, len(Non), len(Non)); j = rng.integers(0, len(Noff), len(Noff))
        P[b] = 1 - (Soff[j].sum(0) / Noff[j].sum()) / (Son[i].sum(0) / Non[i].sum())
    e = np.nanstd(P, axis=0, ddof=1)
    print(f"  {cz}:  ptj,min  <n>_ON  <n>_OFF  pureza")
    for g, a, b_, p, ee in zip(grid, n_on, n_off, pur, e):
        print(f"     {g:6.1f} {a:9.4g} {b_:9.4g}  {p:6.1%} +/- {ee:.1%}")
print("  PRL: cz2 -> 50-90% numa faixa larga de ptj,min (Fig. 3); cz15 -> ~25% em 40 GeV (com MiNNLO).")

# ------------------------------------------------------------------ B) forma de pT_Z
print("\n=== B) forma de pT_Z: ON/OFF (normalizada), 0-30 GeV ===")
bh = np.asarray(d["bins_ptz_hist"], float)
hon, hoff = np.asarray(d["on_ptz_hist_n"], float), np.asarray(d["off_ptz_hist_n"], float)
ron = hon / hon.sum(); roff = hoff / hoff.sum()
with np.errstate(divide="ignore", invalid="ignore"):
    rat = ron / roff; er = rat * np.sqrt(1 / hon + 1 / hoff)
ok = np.isfinite(rat) & (er > 0)
chi2 = float(np.sum(((rat[ok] - 1) / er[ok]) ** 2))
print(f"  chi2(razao=1) = {chi2:.1f} / {ok.sum()} bins   (erros binomiais; bins de 1 GeV)")
for lo, hi in ((0, 2), (2, 5), (5, 10), (10, 15), (15, 30)):
    m = (bh[:-1] >= lo) & (bh[1:] <= hi) & ok
    if m.any():
        a, b_ = hon[m].sum() / hon.sum(), hoff[m].sum() / hoff.sum()
        e_ = a / b_ * np.sqrt(1 / hon[m].sum() + 1 / hoff[m].sum())
        print(f"   pT_Z {lo:2d}-{hi:2d}: fracao ON/OFF = {a / b_:.4f} +/- {e_:.4f}")
print("  Desvio sistematico de 1 => o MPI muda o recuo do Z; ISR do ON != ISR do OFF.")

# ------------------------------------------------------------------ C) teste nulo
print("\n=== C) teste nulo: metade A - metade B do MESMO tipo de amostra (pull por limiar) ===")
MINCNT = 30   # com poucos jatos o pull nao e' gaussiano: limiar ignorado (nan)
for lab in ("off", "on"):
    for cz in ("cz2", "cz15"):
        S, N = jobs(lab, cz)
        Z2 = np.zeros(len(grid)); cnt = np.zeros(len(grid))
        for _ in range(args.nsplit):
            p = rng.permutation(len(N)); A, B = p[:len(N) // 2], p[len(N) // 2:]
            nA, nB = S[A].sum(0) / N[A].sum(), S[B].sum(0) / N[B].sum()
            f = len(A) / (len(A) - 1.0)
            vA = f * ((S[A] - nA * N[A, None]) ** 2).sum(0) / N[A].sum() ** 2
            vB = f * ((S[B] - nB * N[B, None]) ** 2).sum(0) / N[B].sum() ** 2
            good = (vA + vB > 0) & (S[A].sum(0) >= MINCNT) & (S[B].sum(0) >= MINCNT)
            Z2[good] += ((nA - nB) ** 2 / (vA + vB))[good]; cnt[good] += 1
        with np.errstate(invalid="ignore", divide="ignore"):
            z = Z2 / cnt
        print(f"  {lab:3s} {cz:4s}: <pull^2> = " + " ".join("  nan" if not np.isfinite(v) else f"{v:5.2f}" for v in z) + "   (esperado ~1)")
print("  Limiares: " + " ".join(f"{g:g}" for g in grid))
print("  <pull^2> >> 1: jobs nao homogeneos ou erro subestimado; << 1: erro superestimado. nan: poucos jatos (<30 por metade).")
print("  Com poucos jobs (<~50) o estimador de variancia e' ruidoso e <pull^2> sai acima de 1 mesmo em amostra homogenea.")
