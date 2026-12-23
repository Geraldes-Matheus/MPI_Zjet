#!/usr/bin/env python3
"""
ana_onoffmix_worker_v2.py <filepath> <on|off|mix> <job_tag> [outdir]

Seleciona Z->mumu + jatos de particulas carregadas e acumula, por pT(Z), SOMENTE o
necessario para f_DPS e sigma_eff (ver onoff_common.py).  Um arquivo .npz por job:
partial_v2_<label>_<tag>.npz     (cada job e' uma unidade para o jackknife no fit)

Selecao (identica em on/off/mix -- e identica ao gerador de verdade gen_zj_truth.cc):
  Z : exatamente 2 muons finais com pT>20, |eta|<2.5, carga oposta, 60<=m<=120
  jatos: anti-kt R=0.5, so' carregados estaveis (sem os 2 muons do Z), pT>=20, |eta|<2
  selecoes: ge2 (>=2 jatos) e eq2 (==2 jatos); observaveis dos 2 jatos lideres.
Opcional: CONST_ETA_MAX=2.5 (env) restringe os CONSTITUINTES (tracker); default = sem corte.
Para label=mix le <arquivo>.mix.json (sigma_sel, z_weight_sum, K, N).
"""
import sys
import os
from pathlib import Path
_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
import json
import math
import numpy as np
import pyhepmc
import fastjet as fj
from analysis.common.io.hepmc import get_max_abs_weight, read_event_weight
from analysis.common.io.onoff_common import Acc, THR
from analysis.common.physics.observables import delta_phi_abs as dphi_abs
from analysis.common.physics.selections import CHARGED_STABLE_PIDS as CHARGED

if len(sys.argv) < 4:
    sys.exit(__doc__)
FILEPATH, LABEL, TAG = sys.argv[1:4]
OUTDIR = sys.argv[4] if len(sys.argv) > 4 else "."
if not os.path.isfile(FILEPATH):
    sys.exit(f"ERRO: arquivo nao existe: {FILEPATH}")
if LABEL not in ("on", "off", "mix"):
    sys.exit("ERRO: label deve ser on, off ou mix")
os.makedirs(OUTDIR, exist_ok=True)

MU_PT, MU_ETA, MZ_LO, MZ_HI = 20.0, 2.5, 60.0, 120.0
JET_R, JET_PT, JET_ETA = 0.5, 20.0, 2.0
CONST_ETA = float(os.environ.get("CONST_ETA_MAX", "inf"))
jet_def = fj.JetDefinition(fj.antikt_algorithm, JET_R)
PTMIN_CLUSTER = min(JET_PT, float(THR.min()))


acc = Acc()
n_read = 0
MAX_ABS_WEIGHT = get_max_abs_weight()
n_weight_spikes = 0

with pyhepmc.open(FILEPATH) as f:
    for event in f:
        n_read += 1
        w, ok = read_event_weight(event, MAX_ABS_WEIGHT)
        if not ok:
            n_weight_spikes += 1
            continue
        fin = [(p.id, p.pid, p.momentum.px, p.momentum.py, p.momentum.pz, p.momentum.e)
               for p in event.particles if p.status == 1]

        # ---------------- Z ----------------
        mus = []
        for (i, pid, px, py, pz, e) in fin:
            if abs(pid) != 13:
                continue
            pt = math.hypot(px, py)
            if pt <= MU_PT or abs(math.asinh(pz / pt)) >= MU_ETA:
                continue
            mus.append((i, pid, px, py, pz, e))
        if len(mus) != 2 or mus[0][1] + mus[1][1] != 0:
            continue
        zx, zy = mus[0][2] + mus[1][2], mus[0][3] + mus[1][3]
        zz, ze = mus[0][4] + mus[1][4], mus[0][5] + mus[1][5]
        mass = math.sqrt(max(ze * ze - zx * zx - zy * zy - zz * zz, 0.0))
        if not (MZ_LO <= mass <= MZ_HI):
            continue
        ptz = math.hypot(zx, zy)
        zids = {mus[0][0], mus[1][0]}

        # ---------------- jatos ----------------
        pj = []
        for (i, pid, px, py, pz, e) in fin:
            if i in zids or abs(pid) not in CHARGED:
                continue
            if math.isfinite(CONST_ETA):
                pt = math.hypot(px, py)
                if pt <= 0 or abs(math.asinh(pz / pt)) >= CONST_ETA:
                    continue
            pj.append(fj.PseudoJet(px, py, pz, e))
        alljets = []
        if pj:
            cs = fj.ClusterSequence(pj, jet_def)
            alljets = sorted(cs.inclusive_jets(PTMIN_CLUSTER), key=lambda j: -j.pt())
        n_above = np.array([sum(1 for j in alljets if abs(j.rap()) < JET_ETA and j.pt() > t)
                            for t in THR], dtype=float)
        jets = [j for j in alljets if abs(j.eta()) < JET_ETA and j.pt() >= JET_PT]
        nj = len(jets)

        obs = None
        if nj >= 2:
            j1, j2 = jets[0], jets[1]
            sx, sy = j1.px() + j2.px(), j1.py() + j2.py()
            ptjj = math.hypot(sx, sy)
            obs = {"dptrel": ptjj / (j1.pt() + j2.pt()),
                   "dphijj": dphi_abs(j1.phi(), j2.phi()),
                   "ds": None}
            if ptz * ptjj > 1e-9:       # so' evita 0/0; NAO e' corte fisico
                cosd = (zx * sx + zy * sy) / (ptz * ptjj)
                obs["ds"] = math.acos(max(-1.0, min(1.0, cosd)))
        acc.fill(w, ptz, nj, obs, n_above)

extra = {"n_events_read": np.array([n_read])}
if LABEL == "mix":
    sc = FILEPATH + ".mix.json"
    if not os.path.isfile(sc):
        sys.exit(f"ERRO: {sc} ausente (preciso de sigma_sel)")
    m = json.load(open(sc))
    if m.get("n_partners", 1) != 1:
        print("AVISO: n_partners != 1; a normalizacao N_Z0j = S_N/sigma_sel so' vale para N=1")
    extra.update({"mix_sigma_sel_mb": np.array([m["sigma_sel_mb"]]),
                  "mix_z_weight_sum": np.array([m["z_weight_sum"]]),
                  "mix_K": np.array([m["partners_per_z"]]),
                  "mix_N": np.array([m["n_partners"]]),
                  "mix_neff_partners": np.array([m["n_eff_partners"]])})
out = os.path.join(OUTDIR, f"partial_onoffmix_{LABEL}_{TAG}.npz")
acc.save(out, extra)
nz = acc.d["nz_incl"]
print(f"Salvo: {out} | lidos {n_read} | Z validos {int(nz[2])} | soma w = {nz[0]:.6g}")
if n_weight_spikes > 0:
    print(f"[WARN] Ignorados {n_weight_spikes} evento(s) com |w| > {MAX_ABS_WEIGHT:g} (DECISION-007)")
