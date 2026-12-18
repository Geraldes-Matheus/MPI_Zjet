#!/usr/bin/env python3
"""
sigma_jet_worker.py (v2) -- conta, em UM arquivo HepMC (sem pesos), para cada limiar t da grade:

  S1[t]      = soma sobre eventos de n_above(t)               (numero de JATOS acima de t)
                                                              -> sigma_jet inclusivo (Eq. 5 do PRL)
  S2[t]      = soma de n_above(t)^2                           (para a variancia de S1)
  E2[t]      = numero de EVENTOS com >=2 jatos acima de t      (dijet INCLUSIVO; >=2j)
  E2_excl[t] = numero de EVENTOS com EXATAMENTE 2 jatos acima de t  (dijet EXCLUSIVO)
                                                              -> sigma_B da pocket formula

O peso (sigma do bin de pTHat) e o agrupamento por bin sao aplicados depois
(extract_sigma_eff.py). Para E2/E2_excl (Bernoulli por evento) a variancia e o
proprio valor medio: trate como S1 com S2 = E2.

IMPORTANTE: a pocket formula  sigma_eff = sigma_A * sigma_B / sigma_{A+B}  usa o
dijet EXCLUSIVO (E2_excl). O inclusivo (E2) superconta eventos com 3+ jatos, pois
um evento com N jatos contem C(N,2) pares de dijet.

Uso: python3 sigma_jet_worker.py <arquivo.hepmc.gz> [--pt-min-grid ...] [--jet-r 0.5] [--jet-y-max 2.0] [--jet-eta]
                                  [--track-pt-min 0] [--track-eta-max X] [--outdir .]
  --jet-eta : o corte |.|<jet-y-max usa PSEUDORAPIDEZ (igual ao njets/dptrel/dphijj/ds do ana_onoffmix_worker);
              sem a flag usa rapidez (igual ao njets_above do mesmo worker).  ESCOLHA O MESMO QUE A SELECAO Z+>=2j.
"""
import os, sys, argparse
import numpy as np

DEFAULT_GRID = [5., 8., 10., 12., 15., 18., 20., 25., 30., 40., 50.]
CHARGED = {11, 13, 211, 321, 2212, 3222, 3112, 3312, 3334}


def add_jet_args(ap):
    ap.add_argument("--pt-min-grid", type=float, nargs="+", default=DEFAULT_GRID)
    ap.add_argument("--jet-r", type=float, default=0.5)
    ap.add_argument("--jet-y-max", type=float, default=2.0)
    ap.add_argument("--jet-eta", action="store_true", help="corte em |eta| do jato em vez de |y|")
    ap.add_argument("--track-pt-min", type=float, default=0.0)
    ap.add_argument("--track-eta-max", type=float, default=None)


def count_file(fp, a):
    import pyhepmc, fastjet as fj
    grid = np.array(a.pt_min_grid, float)
    jd = fj.JetDefinition(fj.antikt_algorithm, a.jet_r)
    S1      = np.zeros(len(grid))
    S2      = np.zeros(len(grid))
    E2      = np.zeros(len(grid))   # >=2 jatos  (inclusivo)
    E2_excl = np.zeros(len(grid))   # ==2 jatos  (exclusivo)
    nev = 0
    with pyhepmc.open(fp) as f:
        for ev in f:
            nev += 1
            parts = []
            for p in ev.particles:
                if p.status != 1 or abs(p.pid) not in CHARGED:
                    continue
                px, py = p.momentum.px, p.momentum.py
                pt = np.hypot(px, py)
                if a.track_pt_min > 0 and pt < a.track_pt_min:
                    continue
                if a.track_eta_max is not None and (pt == 0 or abs(np.arcsinh(p.momentum.pz / pt)) >= a.track_eta_max):
                    continue
                parts.append(fj.PseudoJet(px, py, p.momentum.pz, p.momentum.e))
            if not parts:
                continue
            cs = fj.ClusterSequence(parts, jd)
            jets = cs.inclusive_jets(float(grid.min()))
            pts = np.array([j.pt() for j in jets if abs(j.eta() if a.jet_eta else j.rap()) < a.jet_y_max])
            if pts.size == 0:
                continue
            # n[i] = numero de jatos com pT > grid[i]
            n = (pts[None, :] > grid[:, None]).sum(axis=1)
            S1 += n
            S2 += n.astype(float) ** 2
            E2      += (n >= 2)   # evento entra se tiver >=2 jatos acima de t
            E2_excl += (n == 2)   # evento entra se tiver EXATAMENTE 2 jatos acima de t
    return S1, S2, E2, E2_excl, nev


def partial_name(fp):
    b = os.path.basename(fp)
    for suf in (".hepmc.gz", ".hepmc"):
        if b.endswith(suf):
            b = b[:-len(suf)]
    return f"partial_sjet_{b}.npz"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("hepmc")
    ap.add_argument("--outdir", default=".")
    ap.add_argument("--name", default=None,
                    help="nome ORIGINAL do arquivo (se o HepMC foi copiado com outro nome, ex. input.hepmc.gz)")
    add_jet_args(ap)
    a = ap.parse_args()
    if not os.path.isfile(a.hepmc):
        sys.exit(f"ERRO: nao existe {a.hepmc}")
    S1, S2, E2, E2_excl, nev = count_file(a.hepmc, a)
    out = os.path.join(a.outdir, partial_name(a.name or a.hepmc))
    np.savez(out,
             S1=S1, S2=S2, E2=E2, E2_excl=E2_excl,
             n_events=nev,
             grid=np.array(a.pt_min_grid, float),
             jet_r=a.jet_r, jet_y_max=a.jet_y_max,
             use_eta=float(a.jet_eta),
             track_pt_min=a.track_pt_min,
             track_eta_max=(-1.0 if a.track_eta_max is None else a.track_eta_max))
    print(f"{os.path.basename(a.hepmc)}: {nev} eventos -> {out}")
    print(f"  S1      (inclusivo, soma de n_above) = {S1}")
    print(f"  E2      (>=2 jatos, inclusivo)       = {E2}")
    print(f"  E2_excl (==2 jatos, exclusivo)       = {E2_excl}")
    print(f"  Razao E2_excl/E2                     = {np.divide(E2_excl, E2, out=np.zeros_like(E2), where=E2>0)}")
