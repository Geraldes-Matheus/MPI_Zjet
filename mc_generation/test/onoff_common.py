"""
onoff_common.py -- configuracao e acumulador compartilhados por
ana_onoffmix_worker_v2.py, truth_to_npz.py, ana_onoffmix_merge_v2.py e fit_fdps_v3.py.

Tudo que e' salvo por job (um arquivo .npz por job):

  nz_<cut>          (3,)         [soma w, soma w^2, n bruto] dos Z validos com pT(Z) < cut
  nj_<cut>          (2, NJMAX+1) [w, w^2] por multiplicidade de jatos n=0..NJMAX (ultimo = n>=NJMAX)
  h_<obs>_<sel>_<cut> (2, NB+2)  [w, w^2] por bin; indice 0 = underflow, NB+1 = overflow
  nja_<cut>         (2, nthr)    sum(w*n_acima_limiar), sum(w^2 n^2)  (Eq. 5 do PRL)
  edge_<obs>, thr_grid, cuts_names : configuracao (conferida no merge)

  cut in {incl, cz20, cz10, cz5, cz2}   sel in {ge2, eq2}   obs in {dptrel, ds, dphijj}
"""
import os
import numpy as np

CUTS = {"incl": np.inf, "cz20": 20.0, "cz10": 10.0, "cz5": 5.0, "cz2": 2.0}
OBS = ("dptrel", "ds", "dphijj")
SELS = ("ge2", "eq2")
NB = int(os.environ.get("ONOFF_NBINS", "10"))
EDGES = {"dptrel": np.linspace(0.0, 1.0, NB + 1),
         "ds": np.linspace(0.0, np.pi, NB + 1),
         "dphijj": np.linspace(0.0, np.pi, NB + 1)}
NJMAX = 9
THR = np.array([float(x) for x in os.environ.get(
    "NJ_ABOVE_GRID", "15 18 20 25 30 35 40 45 50 60 70 80").split()])


def hist_index(edges, v):
    """0 = underflow, 1..nb = bins, nb+1 = overflow. O ultimo edge pertence ao ultimo bin
    (ds = pi exato nao cai em overflow)."""
    nb = len(edges) - 1
    if v < edges[0]:
        return 0
    if v > edges[-1]:
        return nb + 1
    return min(int(np.searchsorted(edges, v, side="right")), nb)


def config_arrays():
    d = {f"edge_{o}": EDGES[o] for o in OBS}
    d["thr_grid"] = THR
    d["cuts_names"] = np.array(list(CUTS))
    return d


class Acc:
    def __init__(self):
        self.d = {}
        for c in CUTS:
            self.d[f"nz_{c}"] = np.zeros(3)
            self.d[f"nj_{c}"] = np.zeros((2, NJMAX + 1))
            self.d[f"nja_{c}"] = np.zeros((2, len(THR)))
            for s in SELS:
                for o in OBS:
                    self.d[f"h_{o}_{s}_{c}"] = np.zeros((2, NB + 2))

    def fill(self, w, ptz, nj, obs=None, n_above=None, count_z=True):
        """w: peso; ptz: pT(Z); nj: numero de jatos (pT>=20, |eta|<2);
        obs: dict {dptrel, ds, dphijj} (valor ou None) para nj>=2."""
        w2 = w * w
        nb_ = min(int(nj), NJMAX)
        for c, cut in CUTS.items():
            if not ptz < cut:
                continue
            if count_z:
                self.d[f"nz_{c}"] += (w, w2, 1.0)
            self.d[f"nj_{c}"][:, nb_] += (w, w2)
            if n_above is not None:
                self.d[f"nja_{c}"] += np.vstack((w * n_above, w2 * n_above ** 2))
            if obs is None:
                continue
            for s in SELS:
                if (s == "ge2" and nj >= 2) or (s == "eq2" and nj == 2):
                    for o in OBS:
                        v = obs.get(o)
                        if v is None:
                            continue
                        self.d[f"h_{o}_{s}_{c}"][:, hist_index(EDGES[o], v)] += (w, w2)

    def save(self, path, extra=None):
        np.savez_compressed(path, **self.d, **config_arrays(), **(extra or {}))
