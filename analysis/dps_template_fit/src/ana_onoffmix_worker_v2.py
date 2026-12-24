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
from analysis.common.physics.jets import make_tools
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

FIDUCIAL_PRESET = os.environ.get("FIDUCIAL_PRESET", "default").strip().lower()
_PRESETS = {
    "default": dict(
        MU_PT=20.0, MU_ETA=2.5, MZ_LO=60.0, MZ_HI=120.0,
        JET_R=0.5, JET_PT=20.0, JET_ETA=2.0, USE_RAP=0,
        CONST_PT_MIN=0.0, CONST_ETA_MAX="inf", AREA_SUB=0, MU_JET_DR=0.0,
        JET_PARTICLES="charged",
    ),
    "common_prl": dict(
        MU_PT=27.0, MU_ETA=2.5, MZ_LO=66.0, MZ_HI=116.0,
        JET_R=0.4, JET_PT=20.0, JET_ETA=2.0, USE_RAP=1,
        CONST_PT_MIN=0.5, CONST_ETA_MAX="2.4", AREA_SUB=1, MU_JET_DR=0.4,
        JET_PARTICLES="charged",
    ),
}
if FIDUCIAL_PRESET not in _PRESETS:
    sys.exit(f"ERRO: FIDUCIAL_PRESET invalido: {FIDUCIAL_PRESET}")
_cfg = _PRESETS[FIDUCIAL_PRESET]

MU_PT = float(os.environ.get("MU_PT_MIN", _cfg["MU_PT"]))
MU_ETA = float(os.environ.get("MU_ETA_MAX", _cfg["MU_ETA"]))
MZ_LO = float(os.environ.get("MZ_LO", _cfg["MZ_LO"]))
MZ_HI = float(os.environ.get("MZ_HI", _cfg["MZ_HI"]))
JET_R = float(os.environ.get("JET_R", _cfg["JET_R"]))
JET_PT = float(os.environ.get("JET_PT_MIN", _cfg["JET_PT"]))
JET_ETA = float(os.environ.get("JET_ETA_MAX", _cfg["JET_ETA"]))
USE_RAP = int(os.environ.get("USE_RAP", _cfg["USE_RAP"]))
CONST_PT_MIN = float(os.environ.get("CONST_PT_MIN", _cfg["CONST_PT_MIN"]))
CONST_ETA = float(os.environ.get("CONST_ETA_MAX", _cfg["CONST_ETA_MAX"]))
AREA_SUB = int(os.environ.get("AREA_SUB", _cfg["AREA_SUB"]))
RAW_MARGIN = float(os.environ.get("RAW_MARGIN", "5.0"))
MU_JET_DR = float(os.environ.get("MU_JET_DR", _cfg["MU_JET_DR"]))
JET_PARTICLES = os.environ.get("JET_PARTICLES", _cfg["JET_PARTICLES"]).strip().lower()
NEUTRINO_PIDS = {12, 14, 16}

jet_def = fj.JetDefinition(fj.antikt_algorithm, JET_R)
TOOLS = make_tools(JET_R) if AREA_SUB else None
PTMIN_CLUSTER = min(JET_PT, float(THR.min()))


acc = Acc()
n_read = 0
n_jets_mu_overlap = 0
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
        mu_kin = []
        for (_, _, px, py, pz, _) in mus:
            mpt = math.hypot(px, py)
            mu_kin.append((math.asinh(pz / mpt), math.atan2(py, px)))

        # ---------------- jatos ----------------
        pj = []
        for (i, pid, px, py, pz, e) in fin:
            if i in zids:
                continue
            if JET_PARTICLES == "charged":
                if abs(pid) not in CHARGED:
                    continue
            elif abs(pid) in NEUTRINO_PIDS:
                continue
            if CONST_PT_MIN > 0.0 or math.isfinite(CONST_ETA):
                pt = math.hypot(px, py)
                if pt <= CONST_PT_MIN:
                    continue
                if math.isfinite(CONST_ETA) and abs(math.asinh(pz / pt)) >= CONST_ETA:
                    continue
            pj.append(fj.PseudoJet(px, py, pz, e))

        def _passes_mu_overlap(jeta, jphi):
            if MU_JET_DR <= 0.0:
                return True
            for meta, mphi in mu_kin:
                if math.hypot(jeta - meta, dphi_abs(jphi, mphi)) < MU_JET_DR:
                    return False
            return True

        n_above = np.zeros(len(THR), dtype=float)
        jets_kin = []
        if pj:
            if AREA_SUB:
                cs_area = fj.ClusterSequenceArea(pj, jet_def, TOOLS["area_def"])
                TOOLS["bge"].set_particles(pj)
                rho_val = TOOLS["bge"].rho()
                for j in sorted(cs_area.inclusive_jets(), key=lambda x: -x.pt()):
                    jpt = max(0.0, j.pt() - rho_val * j.area())
                    jy = j.rap() if USE_RAP else j.eta()
                    if abs(jy) >= JET_ETA:
                        continue
                    if not _passes_mu_overlap(j.eta(), j.phi()):
                        n_jets_mu_overlap += 1
                        continue
                    n_above += (jpt > THR).astype(float)
                    if jpt >= JET_PT:
                        jets_kin.append((jpt, j.px() * (jpt / j.pt()) if j.pt() > 0 else 0.0,
                                         j.py() * (jpt / j.pt()) if j.pt() > 0 else 0.0, j.phi()))
            else:
                cs = fj.ClusterSequence(pj, jet_def)
                alljets = sorted(cs.inclusive_jets(PTMIN_CLUSTER), key=lambda j: -j.pt())
                for j in alljets:
                    jy = j.rap() if USE_RAP else j.eta()
                    if abs(jy) >= JET_ETA:
                        continue
                    if not _passes_mu_overlap(j.eta(), j.phi()):
                        n_jets_mu_overlap += 1
                        continue
                    n_above += (j.pt() > THR).astype(float)
                    if j.pt() >= JET_PT:
                        jets_kin.append((j.pt(), j.px(), j.py(), j.phi()))

        nj = len(jets_kin)
        obs = None
        if nj >= 2:
            j1, j2 = jets_kin[0], jets_kin[1]
            sx, sy = j1[1] + j2[1], j1[2] + j2[2]
            ptjj = math.hypot(sx, sy)
            obs = {"dptrel": ptjj / (j1[0] + j2[0]),
                   "dphijj": dphi_abs(j1[3], j2[3]),
                   "ds": None}
            if ptz * ptjj > 1e-9:       # so' evita 0/0; NAO e' corte fisico
                cosd = (zx * sx + zy * sy) / (ptz * ptjj)
                obs["ds"] = math.acos(max(-1.0, min(1.0, cosd)))
        acc.fill(w, ptz, nj, obs, n_above)

extra = {
    "n_events_read": np.array([n_read]),
    "n_jets_mu_overlap": np.array([n_jets_mu_overlap]),
    "meta_fiducial_preset": np.array([FIDUCIAL_PRESET]),
    "meta_jet_r": np.array([JET_R]),
    "meta_mu_pt": np.array([MU_PT]),
    "meta_area_sub": np.array([float(AREA_SUB)]),
    "meta_mu_jet_dr": np.array([MU_JET_DR]),
}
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
