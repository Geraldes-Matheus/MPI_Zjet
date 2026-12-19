#!/usr/bin/env python3
"""
val_dijet_worker.py
Validacao do lado jato (parceiro) do event mixing.

Uso:
  python3 val_dijet_worker.py <filepath> <dijet|mix> <job_tag>

kind=dijet: arquivo do gen_j_hardqcd (um bin de pTHat). Cada evento pesa
            sigma_gen/N (le <arquivo>.xsec.json, que o run_validation copia).
kind=mix  : cada PARCEIRO e' extraido do seu vertice falso (status 31) e
            tratado como um evento de jato, com o peso do evento misto. O lado Z
            NAO entra na clusterizacao (o codigo antigo clusterizava tudo).

Os mesmos vetos do mixer sao aplicados aos dois lados (muon e prefiltro).

Observaveis (jatos pT>5, |eta|<4.5, >=2 jatos): pT(j1), pT(j2), eta(j1),
eta(j2), dphi(j1,j2), m(j1,j2).
Fechamento de normalizacao: sj__sumwn = soma_w de n_jatos(pT>thr, |eta|<2) e
sel__sumw = soma_w dos sobreviventes (-> sigma_jet e sigma_sel).

Ambiente (espelhar as opcoes usadas no mixer): VAL_MUVETO (20),
VAL_PRE_PT (0), VAL_PRE_NJ (0).
"""
import sys, os
from pathlib import Path
_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
import numpy as np
import pyhepmc
try:
    from analysis.event_mixing.src.val_common import (Acc, to_array, split_mix_event, cluster, event_weight,
                            read_json, dphi_abs, env_float)
except ImportError:
    from val_common import (Acc, to_array, split_mix_event, cluster, event_weight,
                            read_json, dphi_abs, env_float)

if len(sys.argv) != 4:
    print("Uso: python3 val_dijet_worker.py <filepath> <dijet|mix> <job_tag>")
    sys.exit(1)
FILEPATH, KIND, JOB_TAG = sys.argv[1:4]
if not os.path.isfile(FILEPATH):
    print(f"ERROR: file not found: {FILEPATH}"); sys.exit(1)
if KIND not in ("dijet", "mix"):
    print(f"ERROR: kind must be 'dijet' or 'mix', got {KIND}"); sys.exit(1)
print(f"Worker started | file: {FILEPATH} | kind: {KIND} | job: {JOB_TAG}")

MUVETO = env_float("VAL_MUVETO", 20.0)
PRE_PT = env_float("VAL_PRE_PT", 0.0)
PRE_NJ = int(env_float("VAL_PRE_NJ", 0))
JET_R, JET_PT_MIN, JET_ETA_MAX = 0.4, 5.0, 4.5
THR = np.array([10.0, 15.0, 20.0, 30.0, 50.0])
SJ_ETA = 2.0

meta = {}
file_w = 1.0
if KIND == "dijet":
    xs = read_json(FILEPATH + ".xsec.json", ("sigma_gen_mb", "n_written", "pthat_min", "pthat_max"))
    file_w = xs["sigma_gen_mb"] / xs["n_written"]
    lo, hi = float(xs["pthat_min"]), float(xs["pthat_max"])
    meta = {"meta__bin": [lo, -1.0 if hi <= lo else hi], "meta__sigma": xs["sigma_gen_mb"],
            "meta__nwritten": xs["n_written"]}
    print(f"sigma_gen = {xs['sigma_gen_mb']:.6g} mb, N = {xs['n_written']}, w_evt = {file_w:.4g} mb")
else:
    mj = FILEPATH + ".mix.json"
    if not os.path.isfile(mj):
        print(f"ERROR: {mj} ausente (run_validation.sh deveria te-lo copiado)"); sys.exit(1)
    mx = read_json(mj, ("z_weight_sum", "n_partners", "sigma_sel_mb"))
    meta = {"meta__zw": mx["z_weight_sum"], "meta__npart": mx["n_partners"],
            "meta__sigsel": mx["sigma_sel_mb"],
            "meta__sigeff": mx["sigma_eff_mb"] if mx.get("sigma_eff_mb") else 0.0}

BINS = {"ptj1": np.linspace(0, 150, 51), "ptj2": np.linspace(0, 150, 51),
        "etaj1": np.linspace(-5, 5, 51), "etaj2": np.linspace(-5, 5, 51),
        "dphi_jj": np.linspace(0, np.pi, 21), "mjj": np.linspace(0, 200, 51)}
SCN = KIND
acc = Acc()
acc.book_n(SCN)
for o, b in BINS.items():
    acc.book1(SCN, o, b)
sj = np.zeros(len(THR))
sel_w, sel_n, n_read, n_vetoed, n_pre = 0.0, 0, 0, 0, 0


def process(arr, w):
    """um 'evento de jato' (dijet-only ou um parceiro do mix)."""
    global sel_w, sel_n, n_vetoed, n_pre
    pid = np.abs(arr[:, 4]).astype(int)
    pt = np.hypot(arr[:, 0], arr[:, 1])
    if np.any((pid == 13) & (pt > MUVETO)):
        n_vetoed += 1
        return
    if PRE_NJ > 0 and len(cluster(arr, PRE_PT, JET_R)) < PRE_NJ:
        n_pre += 1
        return
    sel_w += w
    sel_n += 1
    jets = cluster(arr, JET_PT_MIN, JET_R)
    if len(jets):
        ctr = jets[np.abs(jets[:, 1]) < SJ_ETA]
        for k, t in enumerate(THR):
            sj[k] += w * np.count_nonzero(ctr[:, 0] > t)
    jets = jets[np.abs(jets[:, 1]) < JET_ETA_MAX] if len(jets) else jets
    if len(jets) < 2:
        return
    j1, j2 = jets[0], jets[1]
    px, py, pz, E = j1[3] + j2[3], j1[4] + j2[4], j1[5] + j2[5], j1[6] + j2[6]
    mjj = float(np.sqrt(max(E * E - px * px - py * py - pz * pz, 0.0)))
    acc.count(SCN, w)
    acc.fill1(SCN, "ptj1", j1[0], w); acc.fill1(SCN, "ptj2", j2[0], w)
    acc.fill1(SCN, "etaj1", j1[1], w); acc.fill1(SCN, "etaj2", j2[1], w)
    acc.fill1(SCN, "dphi_jj", dphi_abs(j1[2], j2[2]), w)
    acc.fill1(SCN, "mjj", mjj, w)


with pyhepmc.open(FILEPATH) as f:
    for event in f:
        n_read += 1
        w = file_w if KIND == "dijet" else event_weight(event)
        if KIND == "dijet":
            process(to_array(event.particles), w)
        else:
            _, ps = split_mix_event(event)
            for p in ps:
                process(p, w)

if KIND == "dijet" and n_read != meta["meta__nwritten"]:
    print(f"AVISO: eventos lidos {n_read} != n_written {meta['meta__nwritten']} (arquivo truncado?)")
meta["meta__nread"] = n_read
out = f"partial_val_dijet_{KIND}_{JOB_TAG}.npz"
acc.save(out, sj__thr=THR, sj__sumwn=sj, sel__sumw=sel_w, sel__n=sel_n,
         meta__nvetoed=n_vetoed, meta__npre=n_pre, **meta)
print(f"Saved: {out}  (lidos {n_read}, sobreviventes {sel_n}, vetados mu {n_vetoed}, "
      f"prefiltro {n_pre}, com >=2 jatos {int(acc.d['n__' + SCN][0])})")