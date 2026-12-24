#!/usr/bin/env python3
"""
ana_sigma_eff_worker.py (migrado para analysis/sigma_eff_prl)

Processa UM HepMC (Z+jets, MPI on ou off) e acumula o necessario para
  - sigma_eff pela Eq. (5) do PRL 132, 041901
  - r_15/2 (Eq. 6 / Fig. 4 do PRL)

Selecao (PRL):
  Z      : 2 muons de carga oposta, pT>27, |eta|<2.5, 66<M<116 GeV
  Tracos : carregados estaveis (sem os muons do Z), pT>=0.5, |eta|<2.4
  Jatos  : anti-kt R=0.4 sobre os tracos; subtracao de area opcional (AREA_SUB=1)
  Janelas: pT_Z < 2 GeV (cz2)  e  pT_Z < 15 GeV (cz15)

Uso:
  python3 -m analysis.sigma_eff_prl.src.ana_sigma_eff_worker <arquivo.hepmc[.gz]> <on|off> <job_index>
Saida: partial_sigeff_<on|off>_<job_index>.npz
"""

import math
import os
import re
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import fastjet as fj
import numpy as np
import pyhepmc

from analysis.common.io.hepmc import get_max_abs_weight, read_event_weight
from analysis.common.physics.jets import jets_subtracted, make_tools
from analysis.common.physics.selections import CHARGED_STABLE_PIDS

if len(sys.argv) != 4:
    sys.exit("Usage: ana_sigma_eff_worker.py <file> <on|off> <job_index>")
FILEPATH, MPI_LABEL, JOB_TAG = sys.argv[1], sys.argv[2], sys.argv[3]
if MPI_LABEL not in ("on", "off"):
    sys.exit(f"ERROR: label must be 'on' or 'off', got: {MPI_LABEL}")
if not os.path.isfile(FILEPATH):
    sys.exit(f"ERROR: file not found: {FILEPATH}")

# ---------------------------------------------------------------------------
# Cortes
# ---------------------------------------------------------------------------
Z_MASS_WINDOW = (66.0, 116.0)
MUON_PT_MIN, MUON_ETA_MAX = 27.0, 2.5
CZ_BOUNDS = {
    "cz2": (0.0, 2.0),
    "cz2_10": (2.0, 10.0),
    "cz10_15": (10.0, 15.0),
    "cz15": (0.0, 15.0),
}
CZ = tuple(CZ_BOUNDS.keys())
TRACK_PT_MIN, TRACK_ETA_MAX = 0.5, 2.4
JET_R = float(os.environ.get("JET_R", "0.4"))
JET_Y_MAX = float(os.environ.get("JET_Y_MAX", "2.0"))
USE_RAP = int(os.environ.get("USE_RAP", "1"))
AREA_SUB = int(os.environ.get("AREA_SUB", "0"))
RAW_MARGIN = float(os.environ.get("RAW_MARGIN", "5.0"))
GRID = np.array(
    [
        float(x)
        for x in os.environ.get(
            "NJ_ABOVE_GRID", "5 8 10 12 15 18 20 25 30 35 40 45 50 60 70 80"
        ).split()
    ]
)
PTZ_HIST_BINS = np.arange(0.0, 31.0, 1.0)

jet_def = fj.JetDefinition(fj.antikt_algorithm, JET_R)
nthr = len(GRID)
TOOLS = make_tools(JET_R) if AREA_SUB else None

# ---------------------------------------------------------------------------
# Acumuladores
# ---------------------------------------------------------------------------
SFX = ("", "_ally")
NJA = {(cz, s): {"sumw": np.zeros(nthr), "sumw2": np.zeros(nthr)} for cz in CZ for s in SFX}
norm = {cz: 0.0 for cz in CZ}
norm2 = {cz: 0.0 for cz in CZ}
ncnt = {cz: 0 for cz in CZ}
hist_w = np.zeros(len(PTZ_HIST_BINS) - 1)
hist_n = np.zeros(len(PTZ_HIST_BINS) - 1)
n_events_total = 0
MAX_ABS_WEIGHT = get_max_abs_weight()
n_weight_spikes = 0

# ---------------------------------------------------------------------------
# Loop de eventos
# ---------------------------------------------------------------------------
with pyhepmc.open(FILEPATH) as f:
    for event in f:
        w, ok = read_event_weight(event, MAX_ABS_WEIGHT)
        if not ok:
            n_weight_spikes += 1
            continue

        # ---- muons candidatos ----
        mu = []
        for p in event.particles:
            if p.status != 1 or abs(p.pid) != 13:
                continue
            px, py, pz, E = p.momentum.px, p.momentum.py, p.momentum.pz, p.momentum.e
            pt = math.hypot(px, py)
            if pt <= MUON_PT_MIN:
                continue
            if abs(math.asinh(pz / pt)) >= MUON_ETA_MAX:
                continue
            mu.append((pt, p.pid, p.id, px, py, pz, E))
        if len(mu) != 2:
            continue
        mu.sort(key=lambda m: m[0], reverse=True)
        m1, m2 = mu
        if m1[1] + m2[1] != 0:
            continue
        pxz, pyz, pzz, Ez = (
            (m1[3] + m2[3]),
            (m1[4] + m2[4]),
            (m1[5] + m2[5]),
            (m1[6] + m2[6]),
        )
        m2z = Ez * Ez - pxz * pxz - pyz * pyz - pzz * pzz
        mz = math.sqrt(m2z) if m2z > 0 else 0.0
        if not (Z_MASS_WINDOW[0] < mz < Z_MASS_WINDOW[1]):
            continue

        n_events_total += 1
        pt_z = math.hypot(pxz, pyz)
        z_ids = {m1[2], m2[2]}
        inw = {cz: (lo <= pt_z < hi) for cz, (lo, hi) in CZ_BOUNDS.items()}
        ib = np.searchsorted(PTZ_HIST_BINS, pt_z, side="right") - 1
        if 0 <= ib < len(hist_w):
            hist_w[ib] += w
            hist_n[ib] += 1
        if not any(inw.values()):
            continue

        # ---- tracos carregados (sem os muons do Z) ----
        parts = []
        for p in event.particles:
            if p.status != 1 or p.id in z_ids or abs(p.pid) not in CHARGED_STABLE_PIDS:
                continue
            px, py, pz = p.momentum.px, p.momentum.py, p.momentum.pz
            pt = math.hypot(px, py)
            if pt < TRACK_PT_MIN or abs(math.asinh(pz / pt)) >= TRACK_ETA_MAX:
                continue
            parts.append(fj.PseudoJet(px, py, pz, p.momentum.e))

        # ---- jatos e contagens cumulativas ----
        n_y = np.zeros(nthr)
        n_all = np.zeros(nthr)
        if parts:
            if AREA_SUB:
                pts, yy, _rho = jets_subtracted(
                    parts, TOOLS, max(float(GRID.min()) - RAW_MARGIN, 0.5), use_rap=bool(USE_RAP)
                )
            else:
                jets = fj.ClusterSequence(parts, jet_def).inclusive_jets(float(GRID.min()))
                pts = np.array([j.pt() for j in jets])
                yy = np.array([j.rap() if USE_RAP else j.eta() for j in jets])
            if len(pts):
                n_all = (pts[None, :] > GRID[:, None]).sum(axis=1).astype(float)
                sel = np.abs(yy) < JET_Y_MAX
                n_y = (pts[sel][None, :] > GRID[:, None]).sum(axis=1).astype(float)

        for cz in CZ:
            if not inw[cz]:
                continue
            for s, n in (("", n_y), ("_ally", n_all)):
                NJA[(cz, s)]["sumw"] += w * n
                NJA[(cz, s)]["sumw2"] += (w * n) ** 2
            norm[cz] += w
            norm2[cz] += w * w
            ncnt[cz] += 1

# ---------------------------------------------------------------------------
# Saida
# ---------------------------------------------------------------------------
out = f"partial_sigeff_{MPI_LABEL}_{JOB_TAG}.npz"
save = {
    "bins_njets_above": GRID,
    "n_events_total": np.array([n_events_total]),
    "bins_ptz_hist": PTZ_HIST_BINS,
    "ptz_hist_sumw": hist_w,
    "ptz_hist_n": hist_n,
}
for cz in CZ:
    for s in SFX:
        save[f"njets_above_{cz}{s}_sumw"] = NJA[(cz, s)]["sumw"]
        save[f"njets_above_{cz}{s}_sumw2"] = NJA[(cz, s)]["sumw2"]
    save[f"ptz_{cz}_norm"] = np.array([norm[cz]])
    save[f"ptz_{cz}_norm2"] = np.array([norm2[cz]])
    save[f"n_{cz}"] = np.array([ncnt[cz]])

meta = dict(
    jet_r=JET_R,
    jet_y_max=JET_Y_MAX,
    use_rap=float(USE_RAP),
    track_pt_min=TRACK_PT_MIN,
    track_eta_max=TRACK_ETA_MAX,
    area_sub=float(AREA_SUB),
    raw_margin=(RAW_MARGIN if AREA_SUB else 0.0),
    muon_pt_min=MUON_PT_MIN,
    muon_eta_max=MUON_ETA_MAX,
    mz_lo=Z_MASS_WINDOW[0],
    mz_hi=Z_MASS_WINDOW[1],
    cz_tight=CZ_BOUNDS["cz2"][1],
    cz_loose=CZ_BOUNDS["cz15"][1],
)
for k, v in meta.items():
    save[f"meta_{k}"] = np.array([float(v)])

src_path = os.environ.get("SOURCE_HEPMC_PATH", FILEPATH)
m_gid = re.search(r"_p(\d+)(?:\.hepmc|\.npz|$)", os.path.basename(src_path))
global_id = int(m_gid.group(1)) if m_gid else -1
save["meta_global_id"] = np.array([global_id], dtype=np.int64)
save["meta_source_file"] = np.array([os.path.basename(src_path)])
np.savez(out, **save)

print(f"Saved: {out}")
print(f"  Z (todo pT_Z): {n_events_total}   cz2: {ncnt['cz2']}   cz15: {ncnt['cz15']}")
print(
    f"  R={JET_R}  {'|y|' if USE_RAP else '|eta|'}<{JET_Y_MAX}  "
    f"area_sub={bool(AREA_SUB)}  grid={GRID.tolist()}"
)
if n_weight_spikes > 0:
    print(f"[WARN] Ignorados {n_weight_spikes} evento(s) com |w| > {MAX_ABS_WEIGHT:g} (DECISION-007)")
