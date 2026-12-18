#!/usr/bin/env python3
"""
truth_to_npz.py <out_prefix_do_gerador> <outdir> <tag> [--fthr 0.5]

Le <prefix>.cat.txt e <prefix>.truth.json (gen_zj_truth.cc) e escreve, no MESMO formato do worker:
  partial_v2_sps_<tag>.npz       eventos >=2j com categoria < 2  (SPS marcado, MPI ON)  <- template SPS "CMS"
  partial_v2_dpstruth_<tag>.npz  eventos >=2j com 2 jatos lideres de MPI (DPS verdadeiro)
Os dois compartilham o mesmo N_Z (todos os Z da regiao), entao taxas por Z somam: on = sps + dpstruth.
Categoria: n_jatos_MPI = (frac1>fthr)+(frac2>fthr), so' lideres. Varie --fthr (0.3, 0.5, 0.7, 1.0)
como sistematica: o denominador e' pT de jato CARREGADO (~60% do pT total), entao frac e' enviesada para cima.
"""
import sys
import json
import os
import numpy as np
from onoff_common import Acc, CUTS

if len(sys.argv) < 4:
    sys.exit(__doc__)
prefix, outdir, tag = sys.argv[1:4]
fthr = float(sys.argv[sys.argv.index("--fthr") + 1]) if "--fthr" in sys.argv else 0.5
os.makedirs(outdir, exist_ok=True)

tj = json.load(open(prefix + ".truth.json"))
names = tj["cuts"]
assert names == list(CUTS), f"cortes do gerador {names} != onoff_common {list(CUTS)}"
data = np.loadtxt(prefix + ".cat.txt", ndmin=2) if os.path.getsize(prefix + ".cat.txt") > 40 else np.zeros((0, 7))
if data.size == 0:
    data = np.zeros((0, 7))

acc = {"sps": Acc(), "dpstruth": Acc()}
for k, c in enumerate(names):
    N, N0, N1 = tj["nz"][k], tj["n0"][k], tj["n1"][k]
    for lab in acc:
        acc[lab].d[f"nz_{c}"][:] = (N, N, N)
    acc["sps"].d[f"nj_{c}"][:, 0] = (N0, N0)
    acc["sps"].d[f"nj_{c}"][:, 1] = (N1, N1)

ncat = np.zeros(3, int)
for ptz, nj, f1, f2, dpt, ds, dphi in data:
    cat = int(f1 > fthr) + int(f2 > fthr)
    ncat[cat] += 1
    lab = "dpstruth" if cat == 2 else "sps"
    acc[lab].fill(1.0, ptz, int(nj), {"dptrel": dpt, "ds": (ds if ds >= 0 else None), "dphijj": dphi},
                  None, count_z=False)
for lab, a in acc.items():
    a.save(os.path.join(outdir, f"partial_v2_{lab}_{tag}.npz"), {"fthr": np.array([fthr])})
print(f"{prefix}: eventos >=2j = {len(data)} | cat0/1/2 = {ncat.tolist()} | fthr = {fthr}")
if len(data):
    print(f"  f_true(>=2j, incl) = {ncat[2] / len(data):.4f}")
