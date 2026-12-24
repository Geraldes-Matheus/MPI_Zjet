#!/usr/bin/env python3
"""
ana_onoffmix_merge_v2.py <dir_com_partial_v2> [saida.npz]

NAO soma os jobs: EMPILHA (um indice por job) para que o fit calcule a covariancia por
jackknife entre jobs (captura reuso de Z no mixer, K>1, e flutuacao job a job).
Chaves de saida:  <label>__<chave>  com shape (J, ...), label em on, off, mix, sps, dpstruth.
Para mix adiciona  nz0_<cut> = nz_<cut>[soma w] / sigma_sel_job  = numero de Z0j (por job),
pois com N=1:  soma(w_par) = sigma_sel * N_Z0j.   (T = soma(S_X)/soma(nz0) em mb)
"""
import sys
import glob
import os
from pathlib import Path
_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
import numpy as np
from analysis.common.io.onoff_common import CUTS

LABELS = ("on", "off", "mix", "sps", "sdps", "sps01", "dpstruth")
if len(sys.argv) < 2:
    sys.exit(__doc__)
D = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(D, "merged_v2.npz")

cfg = None
res = {}
print(f"{'label':10s} {'jobs':>5s} {'N_Z(incl)':>12s} {'N_Z0j/N_Z':>10s} {'r(>=2j)/Z':>11s}")
for lab in LABELS:
    files = sorted(glob.glob(os.path.join(D, f"partial_onoffmix_{lab}_*.npz")))
    if not files:
        continue
    jobs = []
    for fp in files:
        with np.load(fp) as z:
            c = {k: z[k] for k in z.files if k.startswith(("edge_", "thr_grid", "cuts_names"))}
            if cfg is None:
                cfg = c
            else:
                for k in cfg:
                    if not np.array_equal(cfg[k], c[k]):
                        sys.exit(f"ERRO: configuracao '{k}' difere em {fp}")
            if z["nz_incl"][2] == 0:
                print(f"  [aviso] {fp}: nenhum Z valido; ignorado")
                continue
            j = {k: z[k] for k in z.files if k not in cfg}
        if lab == "mix":
            if j["mix_N"][0] != 1:
                sys.exit(f"ERRO: {fp} tem N={j['mix_N'][0]} != 1 (use so' N=1 para sigma_eff)")
            for cut in CUTS:
                j[f"nz0_{cut}"] = np.array([j[f"nz_{cut}"][0] / j["mix_sigma_sel_mb"][0]])
        jobs.append(j)
    if not jobs:
        continue
    keys = set(jobs[0])
    for j in jobs:
        keys &= set(j)
    for k in sorted(keys):
        res[f"{lab}__{k}"] = np.stack([j[k] for j in jobs])
    nz = sum(j["nz_incl"][0] for j in jobs)
    n0 = sum(j["nj_incl"][0][0] for j in jobs)
    n2 = sum(j["nj_incl"][0][2:].sum() for j in jobs)
    print(f"{lab:10s} {len(jobs):5d} {nz:12.6g} {n0 / nz:10.4f} {n2 / nz:11.3e}")
    if lab == "mix":
        ne = [j["mix_neff_partners"][0] for j in jobs]
        print(f"   mix: sigma_sel medio = {np.mean([j['mix_sigma_sel_mb'][0] for j in jobs]):.5g} mb ; "
              f"N_eff parceiros min/max = {min(ne):.0f}/{max(ne):.0f}")
res.update(cfg)
np.savez_compressed(OUT, **res)
print(f"Salvo: {OUT}")
