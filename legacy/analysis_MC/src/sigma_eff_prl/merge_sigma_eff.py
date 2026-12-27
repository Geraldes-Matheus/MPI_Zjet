#!/usr/bin/env python3
"""
merge_sigma_eff.py  (v2)

Junta partial_sigeff_{on,off}_*.npz (ana_sigma_eff_worker.py v2) em UM npz.
Nao faz plots nem calcula erros: so soma, valida e guarda. Os erros reais (bootstrap)
e os plots ficam em extract_sigma_eff.py / extract_r152.py.

Uso: python3 merge_sigma_eff.py <partials_dir> <outfile.npz>

Chaves de saida (<lab> = on|off, <cz> = cz2|cz15, <sfx> = ""|"_ally"):
  bins_njets_above
  <lab>_njets_above_<cz><sfx>_sumw / _sumw2     somas sobre todos os jobs
  <lab>_ptz_<cz>_norm / _norm2                  sum w e sum w^2 (N_Z da janela)
  <lab>_n_<cz>, <lab>_n_events_total            contagens brutas de eventos
  <lab>_ptz_hist_sumw / _n, bins_ptz_hist       distribuicao de pT_Z (validacao do corte)
  <lab>_jobs_njets_above_<cz><sfx>_sumw         (n_jobs, n_limiares): por job, para o bootstrap
  <lab>_jobs_ptz_<cz>_norm                      (n_jobs,)
  meta_<nome>                                   cortes usados (identicos em todos os jobs)
"""
import sys, os, glob
import numpy as np

PART_DIR = sys.argv[1] if len(sys.argv) > 1 else "."
OUT = sys.argv[2] if len(sys.argv) > 2 else "merged_sigeff.npz"
PREFIX = "partial_sigeff_"
CZS = ("cz2", "cz15")
SFX = ("", "_ally")
META = ("jet_r", "jet_y_max", "use_rap", "track_pt_min", "track_eta_max", "area_sub", "raw_margin",
        "muon_pt_min", "muon_eta_max", "mz_lo", "mz_hi", "cz_tight", "cz_loose")
META_OPT = {"raw_margin": 0.0}      # ausente em partials sem area_sub (versoes anteriores): vale 0


def gm(d, m):
    k = f"meta_{m}"
    return float(d[k][0]) if k in d.files else META_OPT[m]



def collect(label):
    files = sorted(glob.glob(os.path.join(PART_DIR, f"{PREFIX}{label}_*.npz")))
    if not files:
        sys.exit(f"ERRO: nenhum {PREFIX}{label}_*.npz em {PART_DIR}")
    return files


def merge_label(label, files, ref_meta, ref_grid):
    first = np.load(files[0])
    need = [f"njets_above_{cz}{s}_sumw" for cz in CZS for s in SFX] + [f"ptz_{cz}_norm" for cz in CZS] + \
           [f"meta_{m}" for m in META if m not in META_OPT]
    miss = [k for k in need if k not in first.files]
    if miss:
        sys.exit(f"ERRO: {os.path.basename(files[0])} nao tem {miss[:3]}...: partial gerado por worker antigo? "
                 f"Rode o ana_sigma_eff_worker.py v2.")
    grid = np.asarray(first["bins_njets_above"], float)
    if ref_grid is not None and not (len(grid) == len(ref_grid) and np.allclose(grid, ref_grid)):
        sys.exit(f"ERRO: grade de {label} difere da grade do outro label")
    meta = {m: gm(first, m) for m in META}
    if ref_meta is not None and any(not np.isclose(meta[m], ref_meta[m]) for m in META):
        diff = {m: (meta[m], ref_meta[m]) for m in META if not np.isclose(meta[m], ref_meta[m])}
        sys.exit(f"ERRO: ON e OFF com cortes diferentes: {diff}")

    n = len(grid)
    acc = {f"njets_above_{cz}{s}_{t}": np.zeros(n) for cz in CZS for s in SFX for t in ("sumw", "sumw2")}
    scal = {k: 0.0 for k in [f"ptz_{cz}_{t}" for cz in CZS for t in ("norm", "norm2")] +
            [f"n_{cz}" for cz in CZS] + ["n_events_total"]}
    hist_w = hist_n = None
    jobs_S = {f"{cz}{s}": [] for cz in CZS for s in SFX}
    jobs_N = {cz: [] for cz in CZS}
    for fp in files:
        d = np.load(fp)
        g = np.asarray(d["bins_njets_above"], float)
        if len(g) != n or not np.allclose(g, grid):
            sys.exit(f"ERRO: grade de {os.path.basename(fp)} difere da do primeiro arquivo")
        for m in META:
            if not np.isclose(gm(d, m), meta[m]):
                sys.exit(f"ERRO: {os.path.basename(fp)}: meta_{m}={gm(d, m)} != {meta[m]}")
        for k in acc:
            acc[k] += d[k]
        for k in scal:
            scal[k] += float(np.asarray(d[k]).ravel()[0])
        hw, hn = np.asarray(d["ptz_hist_sumw"], float), np.asarray(d["ptz_hist_n"], float)
        hist_w = hw if hist_w is None else hist_w + hw
        hist_n = hn if hist_n is None else hist_n + hn
        for cz in CZS:
            for s in SFX:
                jobs_S[f"{cz}{s}"].append(np.asarray(d[f"njets_above_{cz}{s}_sumw"], float))
            jobs_N[cz].append(float(np.asarray(d[f"ptz_{cz}_norm"]).ravel()[0]))
    bins_hist = np.asarray(first["bins_ptz_hist"], float)
    return grid, meta, acc, scal, hist_w, hist_n, bins_hist, jobs_S, jobs_N


print(f"Lendo de {PART_DIR}")
f_on, f_off = collect("on"), collect("off")
print(f"  on : {len(f_on)} jobs\n  off: {len(f_off)} jobs")

grid, meta, acc_on, sc_on, hw_on, hn_on, bh, jS_on, jN_on = merge_label("on", f_on, None, None)
_, _, acc_off, sc_off, hw_off, hn_off, _, jS_off, jN_off = merge_label("off", f_off, meta, grid)

save = {"bins_njets_above": grid, "bins_ptz_hist": bh}
for lab, acc, sc, hw, hn, jS, jN in (("on", acc_on, sc_on, hw_on, hn_on, jS_on, jN_on),
                                      ("off", acc_off, sc_off, hw_off, hn_off, jS_off, jN_off)):
    for k, v in acc.items():
        save[f"{lab}_{k}"] = v
    for k, v in sc.items():
        save[f"{lab}_{k}"] = np.array([v])
    save[f"{lab}_ptz_hist_sumw"], save[f"{lab}_ptz_hist_n"] = hw, hn
    for k, v in jS.items():
        save[f"{lab}_jobs_njets_above_{k}_sumw"] = np.array(v)
    for cz, v in jN.items():
        save[f"{lab}_jobs_ptz_{cz}_norm"] = np.array(v)
for m, v in meta.items():
    save[f"meta_{m}"] = np.array([v])
np.savez(OUT, **save)

print(f"\nSalvo: {OUT}")
print(f"  grade = {grid.tolist()}")
print(f"  cortes: R={meta['jet_r']}  {'|y|' if meta['use_rap'] else '|eta|'}<{meta['jet_y_max']}  "
      f"tracos pT>{meta['track_pt_min']} |eta|<{meta['track_eta_max']}  area_sub={bool(meta['area_sub'])}" + (f" (raw_margin={meta['raw_margin']:g})" if meta['area_sub'] else ""))
print(f"  {'':5s} {'Z(todo pTZ)':>12s} {'N cz2':>10s} {'N cz15':>10s} {'frac cz2':>9s} {'frac cz15':>10s} "
      f"{'Neff cz2':>10s}")
for lab, sc in (("on", sc_on), ("off", sc_off)):
    nt = sc["n_events_total"]
    neff = sc["ptz_cz2_norm"] ** 2 / sc["ptz_cz2_norm2"] if sc["ptz_cz2_norm2"] > 0 else 0
    print(f"  {lab:5s} {nt:12.0f} {sc['n_cz2']:10.0f} {sc['n_cz15']:10.0f} "
          f"{sc['n_cz2'] / nt:9.2%} {sc['n_cz15'] / nt:10.2%} {neff:10.4g}")
print("  (PRL: C_Z = 2 GeV seleciona ~4-5% dos Z que passam os cortes dos muons)")