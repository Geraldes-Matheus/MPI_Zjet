#!/usr/bin/env python3
"""
val_zside_worker.py
Validacao do lado Z do event mixing.

Uso:
  python3 val_zside_worker.py <filepath> <zonly|mix> <job_tag>

kind=zonly: preenche tres cenarios
  all          : todo evento com Z valido (sem veto)
  clean        : passa no veto de jato usado pelo mixer
  clean_lowptz : clean E pT(Z) < VAL_PTZ_PRE  <-- comparacao justa com o mix,
                 porque o mixer corta pT(Z) na leitura (--z-ptz-max)
kind=mix  : cenario 'mix'; o lado Z e' extraido do vertice falso status 21
            (nao mistura particulas do parceiro).

Observaveis: pT_Z, pT_Z (0-15 fino), eta_Z, phi_Z, m(mumu), pT(mu1), pT(mu2)
Ambiente: VAL_PTZ_PRE (default 15), VAL_ZJET_VETO_PT (20)
"""
import sys, os
from pathlib import Path
_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
import numpy as np
import pyhepmc
from analysis.common.io.hepmc import get_max_abs_weight, read_event_weight
try:
    from analysis.event_mixing.src.val_common import (Acc, to_array, split_mix_event, find_z_loose, cluster,
                            event_weight, z_kin, env_float)
except ImportError:
    from val_common import (Acc, to_array, split_mix_event, find_z_loose, cluster,
                            event_weight, z_kin, env_float)

if len(sys.argv) != 4:
    print("Uso: python3 val_zside_worker.py <filepath> <zonly|mix> <job_tag>")
    sys.exit(1)
FILEPATH, KIND, JOB_TAG = sys.argv[1:4]
if not os.path.isfile(FILEPATH):
    print(f"ERROR: file not found: {FILEPATH}"); sys.exit(1)
if KIND not in ("zonly", "mix"):
    print(f"ERROR: kind must be 'zonly' or 'mix', got {KIND}"); sys.exit(1)
print(f"Worker started | file: {FILEPATH} | kind: {KIND} | job: {JOB_TAG}")

PTZ_PRE = env_float("VAL_PTZ_PRE", 15.0)
JET_VETO_MODE = os.environ.get("VAL_ZJET_VETO_MODE", "charged").strip().lower()
JET_VETO_PT = env_float("VAL_ZJET_VETO_PT", 20.0)
JET_VETO_R = env_float("VAL_ZJET_VETO_R", 0.5)
JET_VETO_ETA = env_float("VAL_ZJET_VETO_ETA", 2.0)

BINS = {
    "ptz": np.linspace(0, 150, 51), "ptzlow": np.linspace(0, 15, 31),
    "etaz": np.linspace(-5, 5, 51), "phiz": np.linspace(-np.pi, np.pi, 25),
    "mass": np.linspace(50, 140, 46),
    "mu1pt": np.linspace(0, 150, 51), "mu2pt": np.linspace(0, 150, 51),
}
SCN = ["all", "clean", "clean_lowptz"] if KIND == "zonly" else ["mix"]
acc = Acc()
for s in SCN:
    acc.book_n(s)
    for o, b in BINS.items():
        acc.book1(s, o, b)
n_bad = 0
MAX_ABS_WEIGHT = get_max_abs_weight()
n_weight_spikes = 0


def fill(scn, w, ptz, etaz, phiz, mass, pt1, pt2):
    acc.count(scn, w)
    for o, v in (("ptz", ptz), ("ptzlow", ptz), ("etaz", etaz), ("phiz", phiz),
                 ("mass", mass), ("mu1pt", pt1), ("mu2pt", pt2)):
        acc.fill1(scn, o, v, w)


with pyhepmc.open(FILEPATH) as f:
    for event in f:
        w, ok = read_event_weight(event, MAX_ABS_WEIGHT)
        if not ok:
            n_weight_spikes += 1
            continue
        if KIND == "mix":
            zs, _ = split_mix_event(event)
            if len(zs) != 1:
                n_bad += 1
                continue
            arr = zs[0]
        else:
            arr = to_array(event.particles)
        found = find_z_loose(arr)
        if found is None:
            continue
        ia, ib, zv, mass, pt1, pt2 = found
        ptz, etaz, phiz = z_kin(zv)
        if KIND == "mix":
            fill("mix", w, ptz, etaz, phiz, mass, pt1, pt2)
        else:
            fill("all", w, ptz, etaz, phiz, mass, pt1, pt2)
            veto = len(cluster(arr, JET_VETO_PT, JET_VETO_R, JET_VETO_ETA, drop=(ia, ib),
                               charged_only=(JET_VETO_MODE == "charged"))) > 0
            if not veto:
                fill("clean", w, ptz, etaz, phiz, mass, pt1, pt2)
                if ptz < PTZ_PRE:
                    fill("clean_lowptz", w, ptz, etaz, phiz, mass, pt1, pt2)

out = f"partial_val_zside_{KIND}_{JOB_TAG}.npz"
acc.save(out, meta__nbad=n_bad)
print(f"Saved: {out}")
for s in SCN:
    print(f"  {s}: {int(acc.d['n__' + s][0])} eventos")
if n_bad:
    print(f"  AVISO: {n_bad} eventos sem exatamente 1 vertice de Z (status 21)")
if n_weight_spikes > 0:
    print(f"[WARN] Ignorados {n_weight_spikes} evento(s) com |w| > {MAX_ABS_WEIGHT:g} (DECISION-007)")