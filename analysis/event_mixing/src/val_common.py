#!/usr/bin/env python3
"""
val_common.py — funcoes e acumuladores comuns aos workers de validacao do
event mixing (zside, dijet, combined, mixcheck).  So usa numpy, pyhepmc, fastjet.

Convencao dos npz de saida (somados pelo val_merge.py):
  b__<nome>                      bins (nao somados)
  h__<scn>__<obs>__sumw/sumw2    histograma 1D
  h2__<scn>__<obs>__sumw/sumw2   histograma 2D
  n__<scn>                       [contagem, soma w, soma w^2]
  mom__<scn>__<nome>             [Sw, Sw2, Swx, Swy, Swxx, Swyy, Swxy]
  sj__*, sel__*                  somas ponderadas do fechamento de sigma_jet
  meta__*                        metadados por arquivo (nao somados)
"""
import os
import json
import numpy as np
import pyhepmc
import fastjet as fj
from analysis.common.physics.selections import CHARGED_STABLE_PIDS

MZ = 91.1876
NEUTRINO = (12, 14, 16)
_JD = {}


def jet_def(R):
    if R not in _JD:
        _JD[R] = fj.JetDefinition(fj.antikt_algorithm, R)
    return _JD[R]


def env_float(name, default):
    v = os.environ.get(name)
    if v is None or v == "":
        return default
    return float(v)


def wrap_pi(phi):
    return (phi + np.pi) % (2 * np.pi) - np.pi


def dphi_abs(a, b):
    return abs(wrap_pi(a - b))


def event_weight(event):
    try:
        return float(event.weights[0]) if len(event.weights) else 1.0
    except Exception:
        return 1.0


def to_array(particles, final_only=True):
    rows = [(p.momentum.px, p.momentum.py, p.momentum.pz, p.momentum.e, p.pid)
            for p in particles if (not final_only) or p.status == 1]
    return np.array(rows, dtype=np.float64).reshape(-1, 5)


def split_mix_event(event):
    """Separa um evento misto pelos vertices falsos do mixer:
    incoming status 21 = lado Z, status 31 = um parceiro de jato.
    Retorna (lista de arrays do lado Z, lista de arrays dos parceiros)."""
    zs, ps = [], []
    for v in event.vertices:
        pin = v.particles_in
        if len(pin) != 1:
            continue
        st = pin[0].status
        if st == 21:
            zs.append(to_array(v.particles_out))
        elif st == 31:
            ps.append(to_array(v.particles_out))
    return zs, ps


def event_key(arr):
    """Identidade exata de um sub-evento: copias do mesmo evento tem os mesmos
    bytes. NAO usar somas de momento (valem ~0 em todo evento completo)."""
    return hash((arr.shape[0], arr.tobytes()))


def pt_eta_phi(arr):
    pt = np.hypot(arr[:, 0], arr[:, 1])
    eta = np.arcsinh(np.divide(arr[:, 2], pt, out=np.zeros_like(pt), where=pt > 0))
    phi = np.arctan2(arr[:, 1], arr[:, 0])
    return pt, eta, phi


def not_nu(arr):
    return ~np.isin(np.abs(arr[:, 4]).astype(int), NEUTRINO)


def cluster(arr, ptmin, R=0.4, eta_max=None, drop=(), charged_only=False, const_eta_max=None):
    """anti-kt sobre as particulas finais (sem neutrinos, ou apenas carregadas quando charged_only=True).
    Retorna array (n,7): pt, eta, phi, px, py, pz, E, ordenado por pt."""
    if charged_only:
        keep = np.isin(np.abs(arr[:, 4]).astype(int), list(CHARGED_STABLE_PIDS))
        if const_eta_max is not None and np.isfinite(const_eta_max):
            _, eta_p, _ = pt_eta_phi(arr)
            keep &= np.abs(eta_p) < const_eta_max
    else:
        keep = not_nu(arr)
    for i in drop:
        keep[i] = False
    sub = arr[keep]
    if len(sub) == 0:
        return np.zeros((0, 7))
    pj = [fj.PseudoJet(float(r[0]), float(r[1]), float(r[2]), float(r[3])) for r in sub]
    cs = fj.ClusterSequence(pj, jet_def(R))
    out = []
    for j in cs.inclusive_jets(ptmin):
        if eta_max is not None and abs(j.eta()) >= eta_max:
            continue
        out.append((j.pt(), j.eta(), np.arctan2(j.py(), j.px()),
                    j.px(), j.py(), j.pz(), j.e()))
    out.sort(key=lambda r: -r[0])
    return np.array(out).reshape(-1, 7)


def _inv_mass(v):
    return float(np.sqrt(max(v[3] ** 2 - v[0] ** 2 - v[1] ** 2 - v[2] ** 2, 0.0)))


def find_z_loose(arr, mlo=50.0, mhi=140.0, mu_pt_min=15.0, eta_max=2.5):
    """Mesma selecao 'frouxa' do mixer: par mu-/mu+ mais proximo de mZ.
    Retorna (ia, ib, zvec4, mass, pt1, pt2) ou None."""
    pid = arr[:, 4].astype(int)
    pt, eta, _ = pt_eta_phi(arr)
    ok = (np.abs(pid) == 13) & (pt > mu_pt_min)
    if eta_max is not None:
        ok &= np.abs(eta) < eta_max
    best, bd = None, 1e18
    for a in np.where(ok & (pid == 13))[0]:
        for b in np.where(ok & (pid == -13))[0]:
            s = arr[a, :4] + arr[b, :4]
            m = _inv_mass(s)
            if not (mlo <= m <= mhi):
                continue
            d = abs(m - MZ)
            if d < bd:
                bd = d
                best = (int(a), int(b), s, m,
                        float(max(pt[a], pt[b])), float(min(pt[a], pt[b])))
    return best


def select_z_analysis(arr, mlo=60.0, mhi=120.0, mu_pt_min=20.0, eta_max=2.5):
    """Selecao do Z como nas analises (dois muons de maior pT, carga oposta)."""
    pid = arr[:, 4].astype(int)
    pt, eta, _ = pt_eta_phi(arr)
    idx = np.where((np.abs(pid) == 13) & (pt > mu_pt_min) & (np.abs(eta) < eta_max))[0]
    if len(idx) < 2:
        return None
    idx = idx[np.argsort(-pt[idx])]
    a, b = int(idx[0]), int(idx[1])
    if pid[a] + pid[b] != 0:
        return None
    s = arr[a, :4] + arr[b, :4]
    m = _inv_mass(s)
    if not (mlo < m < mhi):
        return None
    return a, b, s, m


def z_kin(s):
    pt = float(np.hypot(s[0], s[1]))
    eta = float(np.arcsinh(s[2] / pt)) if pt > 0 else 0.0
    return pt, eta, float(np.arctan2(s[1], s[0]))


def read_json(path, required=()):
    with open(path) as fh:
        d = json.load(fh)
    for k in required:
        if k not in d:
            raise KeyError(f"chave '{k}' ausente em {path}")
    return d


class Acc:
    """Acumulador de histogramas ponderados, contadores e momentos."""

    def __init__(self):
        self.d = {}

    def book1(self, scn, name, bins):
        bins = np.asarray(bins, float)
        self.d[f"b__{name}"] = bins
        self.d[f"h__{scn}__{name}__sumw"] = np.zeros(len(bins) - 1)
        self.d[f"h__{scn}__{name}__sumw2"] = np.zeros(len(bins) - 1)

    def book2(self, scn, name, bx, by):
        bx, by = np.asarray(bx, float), np.asarray(by, float)
        self.d[f"b__{name}_x"] = bx
        self.d[f"b__{name}_y"] = by
        self.d[f"h2__{scn}__{name}__sumw"] = np.zeros((len(bx) - 1, len(by) - 1))
        self.d[f"h2__{scn}__{name}__sumw2"] = np.zeros((len(bx) - 1, len(by) - 1))

    def book_n(self, scn):
        self.d[f"n__{scn}"] = np.zeros(3)

    def book_mom(self, scn, name):
        self.d[f"mom__{scn}__{name}"] = np.zeros(7)

    def fill1(self, scn, name, v, w):
        bins = self.d[f"b__{name}"]
        i = int(np.searchsorted(bins, v, side="right")) - 1
        if 0 <= i < len(bins) - 1:
            self.d[f"h__{scn}__{name}__sumw"][i] += w
            self.d[f"h__{scn}__{name}__sumw2"][i] += w * w

    def fill2(self, scn, name, vx, vy, w):
        bx, by = self.d[f"b__{name}_x"], self.d[f"b__{name}_y"]
        i = int(np.searchsorted(bx, vx, side="right")) - 1
        j = int(np.searchsorted(by, vy, side="right")) - 1
        if 0 <= i < len(bx) - 1 and 0 <= j < len(by) - 1:
            self.d[f"h2__{scn}__{name}__sumw"][i, j] += w
            self.d[f"h2__{scn}__{name}__sumw2"][i, j] += w * w

    def count(self, scn, w):
        self.d[f"n__{scn}"] += np.array([1.0, w, w * w])

    def mom(self, scn, name, x, y, w):
        self.d[f"mom__{scn}__{name}"] += np.array(
            [w, w * w, w * x, w * y, w * x * x, w * y * y, w * x * y])

    def save(self, path, **extra):
        out = dict(self.d)
        for k, v in extra.items():
            out[k] = np.atleast_1d(np.asarray(v, float))
        np.savez(path, **out)