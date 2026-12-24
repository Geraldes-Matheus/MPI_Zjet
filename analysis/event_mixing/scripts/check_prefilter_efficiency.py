#!/usr/bin/env python3
"""
check_prefilter_efficiency.py

Mede diretamente nos arquivos HardQCD (com sidecar .xsec.json) a eficiencia
do pre-filtro do Event Mixing (R=0.4 full-particle > pre_pt, >= pre_nj jatos)
sobre eventos que passam na selecao do template fit (R=0.5 charged-only
pT >= 20 GeV, |eta| < 2.0, >= 2 jatos).

Uso:
  python3 analysis/event_mixing/scripts/check_prefilter_efficiency.py \
      --hardqcd-dir "$EOS_BASE/Data/MC_MPI/Pythia8/hardqcd_cp5/mpioff"
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import glob
import json
import math
import os
from pathlib import Path
import sys

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import fastjet as fj
import numpy as np
import pyhepmc

from analysis.common.physics.selections import CHARGED_STABLE_PIDS

NEUTRINO_PIDS = {12, 14, 16}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hardqcd-dir", required=True)
    ap.add_argument("--pre-pt", type=float, default=12.0)
    ap.add_argument("--pre-r", type=float, default=0.4)
    ap.add_argument("--pre-nj", type=int, default=2)
    ap.add_argument("--ana-pt", type=float, default=20.0)
    ap.add_argument("--ana-r", type=float, default=0.5)
    ap.add_argument("--ana-eta", type=float, default=2.0)
    ap.add_argument("--max-per-bin", type=int, default=2)
    ap.add_argument("--max-events", type=int, default=50000)
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.hardqcd_dir, "*.hepmc.gz")))
    if not files:
        sys.exit(f"ERRO: nenhum .hepmc.gz em {args.hardqcd_dir}")

    by_bin = defaultdict(list)
    for fp in files:
        sc = fp + ".xsec.json"
        if not os.path.isfile(sc):
            continue
        with open(sc, encoding="utf-8") as fh:
            xs = json.load(fh)
        by_bin[(xs["pthat_min"], xs["pthat_max"])].append((fp, float(xs["sigma_gen_mb"])))

    jd_pre = fj.JetDefinition(fj.antikt_algorithm, args.pre_r)
    jd_ana = fj.JetDefinition(fj.antikt_algorithm, args.ana_r)

    tot_w_ana = 0.0
    tot_w_both = 0.0

    print(
        f"Pre-filtro: R={args.pre_r} full-particle pT>{args.pre_pt} N>={args.pre_nj} | "
        f"Analise: R={args.ana_r} charged pT>={args.ana_pt} |eta|<{args.ana_eta} N>=2"
    )
    print(f"{'bin_pTHat':>12s} {'n_read':>8s} {'pass_ana':>10s} {'pass_both':>10s} {'eff':>9s} {'vies(1-eff)':>12s}")

    for (lo, hi) in sorted(by_bin):
        chosen = by_bin[(lo, hi)][: args.max_per_bin]
        n_read = n_ana = n_both = 0
        sigma_b = float(np.mean([s for _, s in chosen]))
        for fp, _ in chosen:
            with pyhepmc.open(fp) as f:
                for ev in f:
                    if n_read >= args.max_events * len(chosen):
                        break
                    n_read += 1
                    pj_full = []
                    pj_chg = []
                    for p in ev.particles:
                        if p.status != 1:
                            continue
                        apid = abs(p.pid)
                        if apid in NEUTRINO_PIDS:
                            continue
                        px, py, pz, e = p.momentum.px, p.momentum.py, p.momentum.pz, p.momentum.e
                        pj_full.append(fj.PseudoJet(px, py, pz, e))
                        if apid in CHARGED_STABLE_PIDS:
                            pj_chg.append(fj.PseudoJet(px, py, pz, e))
                    if not pj_chg:
                        continue
                    jets_ana = [
                        j
                        for j in fj.ClusterSequence(pj_chg, jd_ana).inclusive_jets(args.ana_pt)
                        if abs(j.eta()) < args.ana_eta
                    ]
                    if len(jets_ana) < 2:
                        continue
                    n_ana += 1
                    jets_pre = fj.ClusterSequence(pj_full, jd_pre).inclusive_jets(args.pre_pt)
                    if len(jets_pre) >= args.pre_nj:
                        n_both += 1

        eff = (n_both / n_ana) if n_ana > 0 else float("nan")
        hi_s = "inf" if hi < 0 else f"{int(hi)}"
        print(
            f"{f'{int(lo)}-{hi_s}':>12s} {n_read:8d} {n_ana:10d} {n_both:10d} "
            f"{(f'{eff*100:8.3f}%' if math.isfinite(eff) else '      N/A'):>9s} "
            f"{(f'{(1-eff)*100:11.3f}%' if math.isfinite(eff) else '         N/A'):>12s}"
        )
        if n_read > 0:
            w = sigma_b / n_read
            tot_w_ana += w * n_ana
            tot_w_both += w * n_both

    if tot_w_ana > 0:
        eff_tot = tot_w_both / tot_w_ana
        print("-" * 68)
        print(
            f"TOTAL PONDERADO (sigma_b): eff = {eff_tot*100:.4f}% | "
            f"vies (1 - eff) = {(1.0 - eff_tot)*100:.4f}%"
        )


if __name__ == "__main__":
    main()
