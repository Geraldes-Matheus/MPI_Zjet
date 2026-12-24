#!/usr/bin/env python3
"""
val_mixcheck_worker.py
Checagens ESTRUTURAIS, de PESO, de VETO, de REUSO e de INDEPENDENCIA de um
arquivo misto. Usa os vertices falsos do mixer (status 21 = Z, 31 = parceiro).

Uso:
  python3 val_mixcheck_worker.py <filepath> <mix> <job_tag>
  (le <filepath>.mix.json; run_validation.sh o copia para o lado do input)

Checagens:
  estrutura   : cada evento tem exatamente 1 vertice 21 e N vertices 31 (N de mix.json)
  pesos       : soma dos pesos == z_weight_sum*sigma_sel^N/N! [/sigma_eff^N]
  vetos       : sem muon de pT>VAL_MUVETO nos parceiros; sem jato de pT>VAL_ZJET_VETO_PT
                no lado Z; pT(Z) < VAL_PTZ_PRE
  reuso       : quantas vezes cada Z e cada parceiro aparece (-> fator de variancia VIF)
  independen. : dphi(Z, jato lider do parceiro), pTZ x pTj1, etaZ x etaj1 nivel
                gerador, sem corte de analise (alta estatistica)
"""
import sys, os
from pathlib import Path
_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from collections import Counter
import numpy as np
import pyhepmc
try:
    from analysis.event_mixing.src.val_common import (Acc, split_mix_event, find_z_loose, cluster, event_weight,
                            read_json, z_kin, dphi_abs, env_float, event_key)
except ImportError:
    from val_common import (Acc, split_mix_event, find_z_loose, cluster, event_weight,
                            read_json, z_kin, dphi_abs, env_float, event_key)

if len(sys.argv) != 4:
    print("Uso: python3 val_mixcheck_worker.py <filepath> <mix> <job_tag>")
    sys.exit(1)
FILEPATH, LABEL, JOB_TAG = sys.argv[1:4]
if not os.path.isfile(FILEPATH):
    print(f"ERROR: file not found: {FILEPATH}"); sys.exit(1)
if LABEL != "mix":
    print("ERROR: label deve ser 'mix'"); sys.exit(1)
mj = FILEPATH + ".mix.json"
if not os.path.isfile(mj):
    print(f"ERROR: {mj} ausente"); sys.exit(1)
print(f"Worker started | file: {FILEPATH} | job: {JOB_TAG}")

mx = read_json(mj, ("z_weight_sum", "n_partners", "sigma_sel_mb", "n_output_events",
                    "partners_per_z"))
NP = int(mx["n_partners"])
sig_eff = mx.get("sigma_eff_mb") or None
import math
exp_sumw = mx["z_weight_sum"] * mx["sigma_sel_mb"] ** NP / math.factorial(NP)
if sig_eff:
    exp_sumw /= sig_eff ** NP

MUVETO = env_float("VAL_MUVETO", 20.0)
ZVETO = mx.get("z_jet_veto") or {}
ZJET_VETO = float(ZVETO.get("pt", env_float("VAL_ZJET_VETO_PT", 20.0)))
ZJET_R = float(ZVETO.get("r", env_float("VAL_ZJET_VETO_R", 0.4)))
ZJET_ETA = float(ZVETO.get("eta", env_float("VAL_ZJET_VETO_ETA", 4.5)))
ZJET_CHARGED = (ZVETO.get("mode", "all") == "charged")
ZJET_CONST_ETA = ZVETO.get("const_eta", None)
PTZ_PRE = env_float("VAL_PTZ_PRE", 15.0)
PRE_PT = env_float("VAL_PRE_PT", 0.0)
PRE_NJ = int(env_float("VAL_PRE_NJ", 0))

acc = Acc()
SC = "vtx"
acc.book1(SC, "dphi_zj", np.linspace(0, np.pi, 21))
acc.book_mom(SC, "cos")
acc.book_mom(SC, "ptz_ptj1")
acc.book_mom(SC, "etaz_etaj1")
acc.book_n(SC)

n_ev = 0
n21_hist = np.zeros(5)   # 0,1,2,3,4+
n31_hist = np.zeros(6)   # 0..4,5+
n_noz = n_ptz_viol = n_zveto_viol = n_pmu_viol = n_ppre_viol = 0
w_sum = 0.0
w_min, w_max = np.inf, -np.inf
bad_w = 0
neg_w = 0
zkeys, pkeys = Counter(), Counter()


with pyhepmc.open(FILEPATH) as f:
    for event in f:
        n_ev += 1
        w = event_weight(event)
        if not np.isfinite(w):
            bad_w += 1
            continue
        if w < 0:
            neg_w += 1
        w_sum += w
        w_min, w_max = min(w_min, w), max(w_max, w)

        zs, ps = split_mix_event(event)
        n21_hist[min(len(zs), 4)] += 1
        n31_hist[min(len(ps), 5)] += 1
        if len(zs) != 1 or len(ps) == 0:
            continue
        zarr = zs[0]
        zkeys[event_key(zarr)] += 1
        for p in ps:
            pkeys[event_key(p)] += 1

        found = find_z_loose(zarr)
        if found is None:
            n_noz += 1
            continue
        ia, ib, zv, mass, _, _ = found
        ptz, etaz, phiz = z_kin(zv)
        if ptz >= PTZ_PRE:
            n_ptz_viol += 1
        if len(cluster(zarr, ZJET_VETO, ZJET_R, ZJET_ETA, drop=(ia, ib),
                       charged_only=ZJET_CHARGED, const_eta_max=ZJET_CONST_ETA)) > 0:
            n_zveto_viol += 1
        for p in ps:
            pid = np.abs(p[:, 4]).astype(int)
            pt = np.hypot(p[:, 0], p[:, 1])
            if np.any((pid == 13) & (pt > MUVETO)):
                n_pmu_viol += 1
            if PRE_NJ > 0 and len(cluster(p, PRE_PT, 0.4)) < PRE_NJ:
                n_ppre_viol += 1

        # independencia: primeiro parceiro, jato lider (pT>5, |eta|<4.5)
        jets = cluster(ps[0], 5.0, 0.4, 4.5)
        if len(jets):
            j1 = jets[0]
            d = dphi_abs(phiz, j1[2])
            acc.count(SC, w)
            acc.fill1(SC, "dphi_zj", d, w)
            acc.mom(SC, "cos", np.cos(d), np.cos(2 * d), w)
            acc.mom(SC, "ptz_ptj1", ptz, j1[0], w)
            acc.mom(SC, "etaz_etaj1", etaz, j1[1], w)


def dup_stats(c):
    m = np.array(list(c.values()), float)
    return float(m.sum()), float((m * m).sum()), float(len(m)), float(m.max()) if len(m) else 0.0


zs_m, zs_m2, zs_u, zs_max = dup_stats(zkeys)
ps_m, ps_m2, ps_u, ps_max = dup_stats(pkeys)
zhist = np.bincount(np.minimum(list(zkeys.values()), 20), minlength=21)[:21].astype(float)
phist = np.bincount(np.minimum(list(pkeys.values()), 20), minlength=21)[:21].astype(float)

out = f"partial_val_mixcheck_{LABEL}_{JOB_TAG}.npz"
acc.save(out,
         ck__nev=n_ev, ck__n21=n21_hist, ck__n31=n31_hist, ck__noz=n_noz,
         ck__ptz_viol=n_ptz_viol, ck__zveto_viol=n_zveto_viol, ck__pmu_viol=n_pmu_viol,
         ck__ppre_viol=n_ppre_viol, ck__badw=bad_w, ck__negw=neg_w,
         ck__wsum=w_sum, ck__wmin=w_min, ck__wmax=w_max, ck__expw=exp_sumw,
         ck__nout_json=mx["n_output_events"], ck__npart=NP,
         ck__sigsel=mx["sigma_sel_mb"], ck__zw=mx["z_weight_sum"],
         ck__z_m=zs_m, ck__z_m2=zs_m2, ck__z_u=zs_u, ck__z_max=zs_max,
         ck__p_m=ps_m, ck__p_m2=ps_m2, ck__p_u=ps_u, ck__p_max=ps_max,
         ck__zhist=zhist, ck__phist=phist, ck__neff=mx.get("n_eff_partners", 0.0))
print(f"Saved: {out}  ({n_ev} eventos; Z unicos {int(zs_u)}, parceiros unicos {int(ps_u)}; "
      f"violacoes: ptZ {n_ptz_viol}, veto-Z {n_zveto_viol}, mu-parceiro {n_pmu_viol})")