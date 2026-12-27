#!/usr/bin/env python3
"""
sigma_jet_worker.py -- conta jatos acima de cada limiar em UM arquivo HepMC (sem pesos).
Saida: partial_sjet_<nome_do_arquivo>.npz com S1 = sum n_above, S2 = sum n_above^2, n_events, grid.
O peso (sigma do bin) e o agrupamento por bin de pTHat sao aplicados depois, pelo extract_sigma_eff.py.

Uso: python3 sigma_jet_worker.py <arquivo.hepmc.gz> [--pt-min-grid ...] [--jet-r 0.4] [--jet-y-max 2.0] [--no-jet-rap]
                                  [--track-pt-min 0] [--track-eta-max X] [--outdir .]
"""
import os, sys, argparse
import numpy as np

DEFAULT_GRID = [5., 8., 10., 12., 15., 18., 20., 25., 30., 35., 40., 45., 50., 60., 70., 80.]
CHARGED = {11, 13, 211, 321, 2212, 3222, 3112, 3312, 3334}


def add_jet_args(ap):
    ap.add_argument("--pt-min-grid", type=float, nargs="+", default=DEFAULT_GRID)
    # padroes = os do ana_sigma_eff_worker.py v2 (PRL): R=0.4, |y|<2, tracos pT>0.5 e |eta|<2.4
    ap.add_argument("--jet-r", type=float, default=0.4)
    ap.add_argument("--jet-y-max", type=float, default=2.0,
                    help="corte no jato: |y| (padrao, PRL) ou |eta| com --no-jet-rap")
    ap.add_argument("--jet-rap", action=argparse.BooleanOptionalAction, default=True,
                    help="--jet-rap: corte em rapidez |y| (padrao); --no-jet-rap: pseudorapidez |eta|")
    ap.add_argument("--track-pt-min", type=float, default=0.5)
    ap.add_argument("--track-eta-max", type=float, default=2.4)
    ap.add_argument("--area-sub", action="store_true",
                    help="subtracao de area do pedestal (jets_area.py); usar o MESMO no lado Z")
    ap.add_argument("--raw-margin", type=float, default=5.0,
                    help="com --area-sub, o corte antes de subtrair e' (menor limiar - margem)")


def count_file(fp, a):
    import pyhepmc, fastjet as fj
    grid = np.array(a.pt_min_grid, float)
    jd = fj.JetDefinition(fj.antikt_algorithm, a.jet_r)
    TOOLS = None
    if getattr(a, "area_sub", False):
        from jets_area import make_tools
        TOOLS = make_tools(a.jet_r)
    S1 = np.zeros(len(grid)); S2 = np.zeros(len(grid)); nev = 0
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
            if getattr(a, "area_sub", False):
                from jets_area import jets_subtracted
                sp, se, _ = jets_subtracted(parts, TOOLS, max(float(grid.min()) - a.raw_margin, 0.5), use_rap=a.jet_rap)
                pts = sp[np.abs(se) < a.jet_y_max] if len(sp) else np.array([])
            else:
                cs = fj.ClusterSequence(parts, jd)
                pts = np.array([j.pt() for j in cs.inclusive_jets(float(grid.min()))
                                if abs(j.rap() if a.jet_rap else j.eta()) < a.jet_y_max])
            if pts.size == 0:
                continue
            n = (pts[None, :] > grid[:, None]).sum(axis=1)
            S1 += n; S2 += n.astype(float) ** 2
    return S1, S2, nev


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
    S1, S2, nev = count_file(a.hepmc, a)
    out = os.path.join(a.outdir, partial_name(a.name or a.hepmc))
    np.savez(out, S1=S1, S2=S2, n_events=nev, grid=np.array(a.pt_min_grid, float),
             jet_r=a.jet_r, jet_y_max=a.jet_y_max, use_rap=float(a.jet_rap),
             track_pt_min=a.track_pt_min, area_sub=float(a.area_sub), raw_margin=(a.raw_margin if a.area_sub else 0.0), track_eta_max=(-1.0 if a.track_eta_max is None else a.track_eta_max))
    print(f"{os.path.basename(a.hepmc)}: {nev} eventos -> {out}  S1={S1}")