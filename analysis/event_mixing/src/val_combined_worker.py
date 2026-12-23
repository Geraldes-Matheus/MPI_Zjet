#!/usr/bin/env python3
"""
val_combined_worker.py   (v3)
Correlacao Z-dijato ao nivel de analise, para mpi_on, mpi_off e mix.

Uso:
  python3 val_combined_worker.py <filepath> <on|off|mix> <job_tag>

Selecao: Z (60<m<120, pT_mu>20, |eta_mu|<2.5) + >=2 jatos
(anti-kt R=0.4, pT>20, |eta|<2.0), excluindo os muons do Z.

Cenarios de pT(Z): all | ptz<corte para cada corte de VAL_PTZ_CUTS (default
"45,15,2"; o mix so tem pT(Z) < corte do mixer).

NOVO na v3
----------
1) Funil de selecao (fn__nread, fn__nz, fn__n2j): quantos eventos foram lidos,
   quantos tem Z, quantos tem Z + >=2 jatos. Impresso no log e somado no merge.
2) Para label=mix: clusterizacao SEPARADA. Os jatos sao feitos so com as
   particulas dos parceiros (vertices 31) e o Z vem so do lado Z (vertice 21).
   Como Z e parceiro sao sorteados independentemente, essa versao tem que dar
   independencia EXATA. A diferenca em relacao a clusterizacao CONJUNTA (a
   usada na analise) mede a sobreposicao entre as particulas do lado Z (recuo
   hadronico do Z) e os jatos do parceiro, que e' um efeito de topologia do
   evento, nao de dependencia no sorteio.
   Chaves novas por cenario: h__<scn>__dphi_zjj_sep, mom__<scn>__sepcos,
   mom__<scn>__sep_ptz_ptjj.

Momentos para testes de independencia: <cos dphi(Z,JJ)>, <cos 2dphi(Z,JJ)>,
Pearson(pTZ,pTJJ), Pearson(pTZ,pTj1).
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
    from analysis.event_mixing.src.val_common import (Acc, to_array, split_mix_event, select_z_analysis, z_kin,
                            cluster, event_weight, dphi_abs, wrap_pi)
except ImportError:
    from val_common import (Acc, to_array, split_mix_event, select_z_analysis, z_kin,
                            cluster, event_weight, dphi_abs, wrap_pi)

if len(sys.argv) != 4:
    print("Uso: python3 val_combined_worker.py <filepath> <on|off|mix> <job_tag>")
    sys.exit(1)
FILEPATH, LABEL, JOB_TAG = sys.argv[1:4]
if not os.path.isfile(FILEPATH):
    print(f"ERROR: file not found: {FILEPATH}"); sys.exit(1)
if LABEL not in ("on", "off", "mix"):
    print(f"ERROR: label must be 'on', 'off' or 'mix', got {LABEL}"); sys.exit(1)
print(f"Worker started | file: {FILEPATH} | label: {LABEL} | job: {JOB_TAG}")

JET_R, JET_PT_MIN, JET_ETA_MAX = 0.4, 20.0, 2.0
CUTS = [float(x) for x in os.environ.get("VAL_PTZ_CUTS", "45,15,2").split(",") if x.strip()]
SCN = ["all"] + [f"ptz{c:g}" for c in CUTS]

B_DPHI = np.linspace(0, np.pi, 21)
B_PT = np.linspace(0, 150, 31)
B_PHI = np.linspace(-np.pi, np.pi, 25)
acc = Acc()
for s in SCN:
    acc.book_n(s)
    acc.book1(s, "dphi_zjj", B_DPHI)
    acc.book1(s, "dphi_zjj_sep", B_DPHI)
    acc.book1(s, "dphi_jj", B_DPHI)
    for o in ("ptj1", "ptj2", "ptjj"):
        acc.book1(s, o, B_PT)
    for o in ("ptz_ptj1", "ptz_ptj2", "ptz_ptjj"):
        acc.book2(s, o, B_PT, B_PT)
    acc.book2(s, "phiz_phijj", B_PHI, B_PHI)
    for m in ("cos", "ptz_ptjj", "ptz_ptj1", "sepcos", "sep_ptz_ptjj"):
        acc.book_mom(s, m)

n_read = n_z = n_2j = n_sep = 0
MAX_ABS_WEIGHT = get_max_abs_weight()
n_weight_spikes = 0


def in_scenario(s, ptz):
    return s == "all" or ptz < float(s[3:])


with pyhepmc.open(FILEPATH) as f:
    for event in f:
        n_read += 1
        w, ok = read_event_weight(event, MAX_ABS_WEIGHT)
        if not ok:
            n_weight_spikes += 1
            continue
        arr = to_array(event.particles)

        # ---- clusterizacao SEPARADA (so para o mix) ----
        if LABEL == "mix":
            zs, ps = split_mix_event(event)
            if len(zs) == 1 and ps:
                zsel_s = select_z_analysis(zs[0])
                if zsel_s is not None:
                    jets_s = cluster(np.vstack(ps), JET_PT_MIN, JET_R, JET_ETA_MAX)
                    if len(jets_s) >= 2:
                        n_sep += 1
                        a, b = jets_s[0], jets_s[1]
                        pxs, pys = a[3] + b[3], a[4] + b[4]
                        ptjj_s, phijj_s = float(np.hypot(pxs, pys)), float(np.arctan2(pys, pxs))
                        ptz_s, _, phiz_s = z_kin(zsel_s[2])
                        d_s = dphi_abs(phiz_s, phijj_s)
                        for s in SCN:
                            if not in_scenario(s, ptz_s):
                                continue
                            acc.fill1(s, "dphi_zjj_sep", d_s, w)
                            acc.mom(s, "sepcos", np.cos(d_s), np.cos(2 * d_s), w)
                            acc.mom(s, "sep_ptz_ptjj", ptz_s, ptjj_s, w)

        # ---- clusterizacao CONJUNTA (a da analise) ----
        z = select_z_analysis(arr)
        if z is None:
            continue
        n_z += 1
        ia, ib, zv, _ = z
        jets = cluster(arr, JET_PT_MIN, JET_R, JET_ETA_MAX, drop=(ia, ib))
        if len(jets) < 2:
            continue
        n_2j += 1
        j1, j2 = jets[0], jets[1]
        pxjj, pyjj = j1[3] + j2[3], j1[4] + j2[4]
        ptjj, phijj = float(np.hypot(pxjj, pyjj)), float(np.arctan2(pyjj, pxjj))
        ptz, _, phiz = z_kin(zv)
        d_zjj = dphi_abs(phiz, phijj)
        d_jj = dphi_abs(j1[2], j2[2])
        for s in SCN:
            if not in_scenario(s, ptz):
                continue
            acc.count(s, w)
            acc.fill1(s, "dphi_zjj", d_zjj, w)
            acc.fill1(s, "dphi_jj", d_jj, w)
            acc.fill1(s, "ptj1", j1[0], w); acc.fill1(s, "ptj2", j2[0], w)
            acc.fill1(s, "ptjj", ptjj, w)
            acc.fill2(s, "ptz_ptj1", ptz, j1[0], w)
            acc.fill2(s, "ptz_ptj2", ptz, j2[0], w)
            acc.fill2(s, "ptz_ptjj", ptz, ptjj, w)
            acc.fill2(s, "phiz_phijj", wrap_pi(phiz), wrap_pi(phijj), w)
            acc.mom(s, "cos", np.cos(d_zjj), np.cos(2 * d_zjj), w)
            acc.mom(s, "ptz_ptjj", ptz, ptjj, w)
            acc.mom(s, "ptz_ptj1", ptz, j1[0], w)

out = f"partial_val_combined_{LABEL}_{JOB_TAG}.npz"
acc.save(out, fn__nread=n_read, fn__nz=n_z, fn__n2j=n_2j, fn__nsep=n_sep)
print(f"Saved: {out}  " + ", ".join(f"{s}: {int(acc.d['n__' + s][0])}" for s in SCN))
print(f"Funil: lidos {n_read} -> Z {n_z} ({n_z / max(n_read, 1):.1%}) -> Z+>=2 jatos {n_2j} "
      f"({n_2j / max(n_z, 1):.1%} dos Z)" + (f" | separado: {n_sep}" if LABEL == "mix" else ""))
if n_weight_spikes > 0:
    print(f"[WARN] Ignorados {n_weight_spikes} evento(s) com |w| > {MAX_ABS_WEIGHT:g} (DECISION-007)")