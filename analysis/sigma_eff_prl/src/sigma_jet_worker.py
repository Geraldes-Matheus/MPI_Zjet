#!/usr/bin/env python3
"""
sigma_jet_worker.py (migrado para analysis/sigma_eff_prl)

Conta jatos acima de cada limiar em UM arquivo HepMC (sem pesos):
  S1      = sum n_above(t)          (inclusivo para Eq. 5 do PRL)
  S2      = sum n_above(t)^2        (variancia de S1)
  E2      = eventos com >=2 jatos   (dijet inclusivo)
  E2_excl = eventos com ==2 jatos   (dijet exclusivo)

Saida: partial_sjet_<nome_do_arquivo>.npz.
"""

import argparse
import os
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np

from analysis.common.io.hepmc import partial_sjet_name as partial_name
from analysis.common.physics.jets import jets_subtracted, make_tools
from analysis.common.physics.selections import CHARGED_STABLE_PIDS

DEFAULT_GRID = [5.0, 8.0, 10.0, 12.0, 15.0, 18.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 60.0, 70.0, 80.0]


def add_jet_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--pt-min-grid", type=float, nargs="+", default=DEFAULT_GRID)
    ap.add_argument("--jet-r", type=float, default=0.4)
    ap.add_argument(
        "--jet-y-max",
        type=float,
        default=2.0,
        help="corte no jato: |y| (padrao, PRL) ou |eta| com --no-jet-rap",
    )
    ap.add_argument(
        "--jet-rap",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="--jet-rap: corte em rapidez |y| (padrao); --no-jet-rap: pseudorapidez |eta|",
    )
    ap.add_argument("--track-pt-min", type=float, default=0.5)
    ap.add_argument("--track-eta-max", type=float, default=2.4)
    ap.add_argument(
        "--area-sub",
        action="store_true",
        help="subtracao de area do pedestal (jets_area); usar o MESMO no lado Z",
    )
    ap.add_argument(
        "--raw-margin",
        type=float,
        default=5.0,
        help="com --area-sub, o corte antes de subtrair e' (menor limiar - margem)",
    )


def count_file(fp, a, return_dijet: bool = False):
    import fastjet as fj
    import pyhepmc

    grid = np.array(a.pt_min_grid, float)
    jd = fj.JetDefinition(fj.antikt_algorithm, a.jet_r)
    tools = make_tools(a.jet_r) if getattr(a, "area_sub", False) else None
    S1 = np.zeros(len(grid))
    S2 = np.zeros(len(grid))
    E2 = np.zeros(len(grid))
    E2_excl = np.zeros(len(grid))
    nev = 0
    with pyhepmc.open(fp) as f:
        for ev in f:
            nev += 1
            parts = []
            for p in ev.particles:
                if p.status != 1 or abs(p.pid) not in CHARGED_STABLE_PIDS:
                    continue
                px, py = p.momentum.px, p.momentum.py
                pt = np.hypot(px, py)
                if a.track_pt_min > 0 and pt < a.track_pt_min:
                    continue
                if a.track_eta_max is not None and (
                    pt == 0 or abs(np.arcsinh(p.momentum.pz / pt)) >= a.track_eta_max
                ):
                    continue
                parts.append(fj.PseudoJet(px, py, p.momentum.pz, p.momentum.e))
            if not parts:
                continue
            if getattr(a, "area_sub", False):
                sp, se, _ = jets_subtracted(
                    parts, tools, max(float(grid.min()) - a.raw_margin, 0.5), use_rap=a.jet_rap
                )
                pts = sp[np.abs(se) < a.jet_y_max] if len(sp) else np.array([])
            else:
                cs = fj.ClusterSequence(parts, jd)
                pts = np.array(
                    [
                        j.pt()
                        for j in cs.inclusive_jets(float(grid.min()))
                        if abs(j.rap() if a.jet_rap else j.eta()) < a.jet_y_max
                    ]
                )
            if pts.size == 0:
                continue
            n = (pts[None, :] > grid[:, None]).sum(axis=1)
            S1 += n
            S2 += n.astype(float) ** 2
            E2 += n >= 2
            E2_excl += n == 2
    if return_dijet:
        return S1, S2, E2, E2_excl, nev
    return S1, S2, nev


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("hepmc")
    ap.add_argument("--outdir", default=".")
    ap.add_argument(
        "--name",
        default=None,
        help="nome ORIGINAL do arquivo (se o HepMC foi copiado com outro nome, ex. input.hepmc.gz)",
    )
    add_jet_args(ap)
    a = ap.parse_args()
    if not os.path.isfile(a.hepmc):
        sys.exit(f"ERRO: nao existe {a.hepmc}")
    os.makedirs(a.outdir, exist_ok=True)
    S1, S2, E2, E2_excl, nev = count_file(a.hepmc, a, return_dijet=True)
    out = os.path.join(a.outdir, partial_name(a.name or a.hepmc))
    np.savez(
        out,
        S1=S1,
        S2=S2,
        E2=E2,
        E2_excl=E2_excl,
        n_events=nev,
        grid=np.array(a.pt_min_grid, float),
        jet_r=a.jet_r,
        jet_y_max=a.jet_y_max,
        use_rap=float(a.jet_rap),
        track_pt_min=a.track_pt_min,
        area_sub=float(a.area_sub),
        raw_margin=(a.raw_margin if a.area_sub else 0.0),
        track_eta_max=(-1.0 if a.track_eta_max is None else a.track_eta_max),
    )
    print(f"{os.path.basename(a.hepmc)}: {nev} eventos -> {out}  S1={S1}")
