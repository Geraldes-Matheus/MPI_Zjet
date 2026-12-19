#!/usr/bin/env python3
"""
Teste da clusterizacao separada: ela tem que distinguir
  (A) sobreposicao Z-lado/parceiro (efeito de topologia, esperado fisicamente) de
  (C) dependencia real no sorteio (bug), e nao acusar nada quando nao ha recuo (B).

  A_recoil   : Z com nuvem de recuo hadronico oposta em phi + parceiro independente
  B_norecoil : Z sem recuo + parceiro independente
  C_corr     : Z com recuo + parceiro com phi correlacionado ao do Z (bug de verdade)

Os eventos mistos sao escritos direto, com os mesmos vertices falsos do mixer
(status 21 = Z, 31 = parceiro). Este teste cobre o worker 'combined' e o merge;
o mixer em si e' testado a parte (test_mix.py).
"""
import atexit, json, math, os, shutil, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
import pyhepmc

REPO_ROOT = str(Path(__file__).resolve().parents[2])
EVENT_MIXING_SRC = os.path.join(REPO_ROOT, "analysis", "event_mixing", "src")
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, EVENT_MIXING_SRC)
from val_common import cluster, find_z_loose

NZ = int(os.environ.get("NZ", 12000))
W = os.environ.get("TEST_WORKDIR") or tempfile.mkdtemp(prefix="mpi_zjet_tc_")
os.makedirs(W, exist_ok=True)
if not os.environ.get("TEST_WORKDIR"):
    atexit.register(lambda: shutil.rmtree(W, ignore_errors=True))
os.chdir(W)
rng = np.random.default_rng(11)
MZ = 91.1876


def boost(p, P):
    px, py, pz, E = p
    M = math.sqrt(max(P[3] ** 2 - P[0] ** 2 - P[1] ** 2 - P[2] ** 2, 1e-9))
    b = np.array(P[:3]) / P[3]
    b2 = b @ b
    g = P[3] / M
    bp = b @ np.array([px, py, pz])
    g2 = (g - 1) / b2 if b2 > 0 else 0.0
    q = np.array([px, py, pz]) + (g2 * bp + g * E) * b
    return (q[0], q[1], q[2], g * (E + bp))


def z_muons(ptz, phi, y):
    mT = math.sqrt(MZ ** 2 + ptz ** 2)
    P = (ptz * math.cos(phi), ptz * math.sin(phi), mT * math.sinh(y), mT * math.cosh(y))
    ct, ph = rng.uniform(-1, 1), rng.uniform(0, 2 * math.pi)
    st, k = math.sqrt(1 - ct * ct), MZ / 2
    a = (k * st * math.cos(ph), k * st * math.sin(ph), k * ct, k)
    b = (-a[0], -a[1], -a[2], k)
    A, B = boost(a, P), boost(b, P)
    return [(A[0], A[1], A[2], A[3], 13), (B[0], B[1], B[2], B[3], -13)]


def soft(n):
    out = []
    for _ in range(n):
        phi, eta = rng.uniform(0, 2 * math.pi), rng.uniform(-2.5, 2.5)
        out.append((0.5 * math.cos(phi), 0.5 * math.sin(phi), 0.5 * math.sinh(eta), 0.5 * math.cosh(eta), 211))
    return out


def parton(pt, phi, eta):
    return (pt * math.cos(phi), pt * math.sin(phi), pt * math.sinh(eta), pt * math.cosh(eta), 21)


def cloud(ptz, phiz):
    """recuo hadronico difuso: partículas de ~pTZ/n, oposto ao Z, largura 0.4 em phi e 0.8 em eta"""
    n = max(4, int(ptz / 1.5))
    eta0 = rng.uniform(-2.0, 2.0)
    out = []
    for _ in range(n):
        ph = phiz + math.pi + 0.4 * rng.normal()
        et = eta0 + 0.8 * rng.normal()
        pt = ptz / n
        out.append((pt * math.cos(ph), pt * math.sin(ph), pt * math.sinh(et), pt * math.cosh(et), 211))
    return out


def z_side(recoil):
    """Z-side no estilo do mixer: pTZ<45, Z identificavel, sem jato > 20 GeV."""
    while True:
        ptz = rng.exponential(7.0)
        if ptz >= 45:
            continue
        phiz = rng.uniform(0, 2 * math.pi)
        parts = z_muons(ptz, phiz, rng.uniform(-1.5, 1.5)) + soft(10)
        if recoil:
            parts += cloud(ptz, phiz)
        arr = np.array(parts, float)
        f = find_z_loose(arr)
        if f is None:
            continue
        if len(cluster(arr, 20.0, 0.4, 4.5, drop=(f[0], f[1]))) > 0:
            continue
        return arr, phiz


def partner(phi1=None):
    t = 18.0 if rng.random() < 0.5 else 24.0     # metade perto do limiar de 20 GeV
    phi1 = rng.uniform(0, 2 * math.pi) if phi1 is None else phi1
    pt1 = abs(t * (1 + 0.10 * rng.normal()))
    pt2 = abs(pt1 * (1 + 0.15 * rng.normal()))
    return np.array([parton(pt1, phi1, rng.uniform(-1.5, 1.5)),
                     parton(pt2, phi1 + math.pi + 0.2 * rng.normal(), rng.uniform(-1.5, 1.5))] + soft(20), float)


def mixed_event(zarr, parr, num):
    ev = pyhepmc.GenEvent(pyhepmc.Units.GEV, pyhepmc.Units.MM)
    ev.event_number, ev.weights = num, [1.0]
    for arr, st, pid in ((zarr, 21, 23), (parr, 31, 21)):
        tot = arr[:, :4].sum(axis=0)
        v = pyhepmc.GenVertex()
        v.add_particle_in(pyhepmc.GenParticle(
            pyhepmc.FourVector(float(tot[0]), float(tot[1]), float(tot[2]), float(tot[3])), pid, st))
        for r in arr:
            v.add_particle_out(pyhepmc.GenParticle(
                pyhepmc.FourVector(float(r[0]), float(r[1]), float(r[2]), float(r[3])), int(r[4]), 1))
        ev.add_vertex(v)
    return ev


def plain_event(arr, num):
    ev = pyhepmc.GenEvent(pyhepmc.Units.GEV, pyhepmc.Units.MM)
    ev.event_number, ev.weights = num, [1.0]
    tot = arr[:, :4].sum(axis=0)
    v = pyhepmc.GenVertex()
    v.add_particle_in(pyhepmc.GenParticle(
        pyhepmc.FourVector(float(tot[0]), float(tot[1]), float(tot[2]), float(tot[3])), 2212, 4))
    for r in arr:
        v.add_particle_out(pyhepmc.GenParticle(
            pyhepmc.FourVector(float(r[0]), float(r[1]), float(r[2]), float(r[3])), int(r[4]), 1))
    ev.add_vertex(v)
    return ev


def sps_event(smear):
    phi1 = rng.uniform(0, 2 * math.pi)
    j1 = parton(abs(rng.normal(26, 4)), phi1, rng.uniform(-1.5, 1.5))
    j2 = parton(abs(rng.normal(26, 4)), phi1 + math.pi + smear * rng.normal(), rng.uniform(-1.5, 1.5))
    px, py = j1[0] + j2[0], j1[1] + j2[1]
    return np.array(z_muons(math.hypot(px, py), math.atan2(-py, -px), rng.uniform(-1, 1)) + [j1, j2] + soft(10), float)


_OLD_PP = os.environ.get("PYTHONPATH", "")
ENV = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in (REPO_ROOT, EVENT_MIXING_SRC, _OLD_PP) if p), VAL_PTZ_CUTS="45,15,2")
for d in ("onoff", "emptyZ", "emptyD"):
    os.makedirs(d)


def run_worker(path, label, tag, outdir):
    os.makedirs(outdir, exist_ok=True)
    r = subprocess.run([sys.executable, os.path.join(EVENT_MIXING_SRC, "val_combined_worker.py"), os.path.abspath(path), label, tag],
                       cwd=outdir, env=ENV, capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-1500:], r.stderr[-1500:]); sys.exit("worker falhou")
    return r.stdout.strip().splitlines()[-1]


t0 = time.time()
for lab, sm in (("on", 0.5), ("off", 0.3)):
    with pyhepmc.open(f"onoff/{lab}.hepmc.gz", "w") as f:
        for i in range(3000):
            f.write(plain_event(sps_event(sm), i))
    run_worker(f"onoff/{lab}.hepmc.gz", lab, f"{lab}0", "onoff")
print(f"on/off prontos ({time.time() - t0:.0f}s)")

SCEN = {"A_recoil": dict(recoil=True, corr=False),
        "B_norecoil": dict(recoil=False, corr=False),
        "C_corr": dict(recoil=True, corr=True)}
funnel = {}
for name, cfg in SCEN.items():
    t0 = time.time()
    path = f"{name}.hepmc.gz"
    with pyhepmc.open(path, "w") as f:
        for i in range(NZ):
            zarr, phiz = z_side(cfg["recoil"])
            p = partner(phi1=(phiz + math.pi + 0.5 * rng.normal()) if cfg["corr"] else None)
            f.write(mixed_event(zarr, p, i))
    last = run_worker(path, "mix", "m0", f"out_{name}/combined")
    for lab in ("on", "off"):
        shutil.copy(f"onoff/partial_val_combined_{lab}_{lab}0.npz", f"out_{name}/combined/")
    funnel[name] = last
    print(f"{name}: {last}  ({time.time() - t0:.0f}s)")

results = {}
for name in SCEN:
    b = f"out_{name}"
    r = subprocess.run([sys.executable, os.path.join(EVENT_MIXING_SRC, "val_merge.py"), "emptyZ", "emptyD",
                        f"{b}/combined", "--outdir", f"{b}/plots"], capture_output=True, text=True)
    if "Traceback" in r.stderr:
        print(r.stdout[-2500:], r.stderr[-2500:]); sys.exit("merge quebrou")
    results[name] = (r.returncode, json.load(open(f"{b}/plots/VAL_summary.json")))

ok = True
def check(name, cond, info=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, info)
    ok &= bool(cond)

def rows(name, status=None, sub=None, scn="ptz45"):
    return [r for r in results[name][1]
            if (status is None or r["status"] == status)
            and (sub is None or sub in r["name"]) and f"[analise {scn}]" in r["name"]]

print()
for name in SCEN:
    print(f"--- {name} ---")
    for r in rows(name, None, "mix", "ptz45"):
        print(f"   [{r['status']}] {r['name'].replace('[analise ptz45] ', '')}  {r['detail'][:75]}")
print()
print("--- A_recoil: o desvio da clusterizacao CONJUNTA cresce com pT(Z)? ---")
for sc in ("ptz2", "ptz15", "ptz45"):
    for r in rows("A_recoil", None, "<cos dphi(Z,JJ)> = 0", sc):
        tag = "separada" if "SEPARADA" in r["name"] else "conjunta "
        print(f"   {sc:6s} {tag}  {r['detail'][:42]}")
print()

# funil: contagens coerentes
for name in SCEN:
    f_rows = [r for r in results[name][1] if r["name"] == "[funil] mix"]
    check(f"[{name}] funil do mix aparece e lista {NZ:,} lidos", bool(f_rows) and f"lidos {NZ:,}" in f_rows[0]["detail"],
          f_rows[0]["detail"][:70] if f_rows else "")

sepA = rows("A_recoil", None, "SEPARADA")
check("A (recuo, independente): clusterizacao SEPARADA passa em tudo",
      len(sepA) >= 4 and all(r["status"] == "PASS" for r in sepA), f"({len(sepA)} testes)")
soft_rows = [r for r in rows("A_recoil", "WARN") if "rebaixado" in r["detail"]]
check("A: a clusterizacao CONJUNTA apresenta desvio e ele e' rebaixado a WARN (nao FAIL)",
      len(soft_rows) >= 1 and not rows("A_recoil", "FAIL"), f"({len(soft_rows)} rebaixados)")

check("B (sem recuo): nenhum FAIL e nada rebaixado",
      not rows("B_norecoil", "FAIL") and not [r for r in rows("B_norecoil", "WARN") if "rebaixado" in r["detail"]])
check("B: SEPARADA e CONJUNTA passam",
      all(r["status"] == "PASS" for r in rows("B_norecoil", None, "<cos dphi(Z,JJ)>")))

sepC = [r for r in rows("C_corr", "FAIL", "SEPARADA")]
check("C (dependencia real): a clusterizacao SEPARADA falha", len(sepC) >= 1, f"({len(sepC)} FAIL)")
check("C: nenhum teste conjunto e' rebaixado (dependencia real nao e' perdoada)",
      not [r for r in rows("C_corr", "WARN") if "rebaixado" in r["detail"]])
check("C: merge sai com codigo != 0", results["C_corr"][0] != 0)
print("\nTUDO OK" if ok else "\nHA FALHAS")
sys.exit(0 if ok else 1)
