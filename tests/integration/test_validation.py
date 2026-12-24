#!/usr/bin/env python3
"""Teste ponta a ponta: mixer real + workers + merge, com dados sinteticos."""
import atexit, json, math, os, shutil, subprocess, sys, glob, tempfile
from pathlib import Path
import numpy as np
import pyhepmc

REPO_ROOT = str(Path(__file__).resolve().parents[2])
EVENT_MIXING_SRC = os.path.join(REPO_ROOT, "analysis", "event_mixing", "src")
MIXER = os.path.join(EVENT_MIXING_SRC, "mix_events_worker.py")
W = os.environ.get("TEST_WORKDIR") or tempfile.mkdtemp(prefix="mpi_zjet_tv_")
os.makedirs(W, exist_ok=True)
if not os.environ.get("TEST_WORKDIR"):
    atexit.register(lambda: shutil.rmtree(W, ignore_errors=True))
rng = np.random.default_rng(7)
MZ = 91.1876


# ---------------------------------------------------------------- geracao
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


def mk_event(parts, num, w=1.0):
    ev = pyhepmc.GenEvent(pyhepmc.Units.GEV, pyhepmc.Units.MM)
    ev.event_number, ev.weights = num, [w]
    v = pyhepmc.GenVertex()
    tot = [sum(p[i] for p in parts) for i in range(4)]
    v.add_particle_in(pyhepmc.GenParticle(pyhepmc.FourVector(*tot), 2212, 4))
    for (px, py, pz, e, pid) in parts:
        v.add_particle_out(pyhepmc.GenParticle(pyhepmc.FourVector(px, py, pz, e), pid, 1))
    ev.add_vertex(v)
    return ev


def z_event_parts():
    ptz = rng.exponential(7.0)
    parts = z_muons(ptz, rng.uniform(0, 2 * math.pi), rng.uniform(-1.5, 1.5)) + soft(10)
    if rng.random() < 0.12:                                   # ISR duro carregado -> vetado pelo mixer
        pt_isr = rng.uniform(25, 40)
        phi_isr = rng.uniform(0, 2 * math.pi)
        eta_isr = rng.uniform(-1.8, 1.8)
        parts.append((pt_isr * math.cos(phi_isr), pt_isr * math.sin(phi_isr),
                      pt_isr * math.sinh(eta_isr), pt_isr * math.cosh(eta_isr), 211))
    return parts


def dijet_parts(t, phi1=None, muon=False):
    phi1 = rng.uniform(0, 2 * math.pi) if phi1 is None else phi1
    pt1 = t * (1 + 0.10 * rng.normal())
    pt2 = pt1 * (1 + 0.15 * rng.normal())
    parts = [parton(abs(pt1), phi1, rng.uniform(-2.5, 2.5)),
             parton(abs(pt2), phi1 + math.pi + 0.2 * rng.normal(), rng.uniform(-2.5, 2.5))] + soft(20)
    if muon:
        parts.append((30.0, 0.0, 0.0, 30.0, 13))
    return parts


def sps_parts(smear):
    """Z recua contra o par de jatos -> dphi(Z,JJ) = pi."""
    phi1 = rng.uniform(0, 2 * math.pi)
    p1 = rng.normal(26, 4); p2 = rng.normal(26, 4)
    j1 = parton(abs(p1), phi1, rng.uniform(-1.5, 1.5))
    j2 = parton(abs(p2), phi1 + math.pi + smear * rng.normal(), rng.uniform(-1.5, 1.5))
    px, py = j1[0] + j2[0], j1[1] + j2[1]
    ptz = math.hypot(px, py)
    phiz = math.atan2(-py, -px)
    return z_muons(ptz, phiz, rng.uniform(-1, 1)) + [j1, j2] + soft(10)


def write(name, gen, n):
    with pyhepmc.open(name, "w") as f:
        for i in range(n):
            f.write(mk_event(gen(), i))


os.chdir(W)

# regressao: evento completo conserva momento -> somas de momento nao identificam o evento
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, EVENT_MIXING_SRC)
from val_common import event_key
_a = rng.normal(size=(60, 5)); _a[:, :3] -= _a[:, :3].mean(axis=0)
_c = _a.copy(); _c[0, 0] += 1e-3; _c[1, 0] -= 1e-3          # mesma multiplicidade e mesmo momento total
assert event_key(_a) == event_key(_a.copy()), "copia exata deve ter a mesma chave"
assert event_key(_a) != event_key(_c), "eventos diferentes (mesmo n, mesmo momento total) colidiram"
print("regressao event_key: OK")
for d in ("data", "good", "bad_corr", "bad_w"):
    os.makedirs(d)
NZF, F, NPER = 3, 3, 1500
for i in range(NZF):
    write(f"data/z{i}.hepmc.gz", z_event_parts, 2500)
BINS = [((15, 20), 17.0, 100.0), ((20, 30), 25.0, 20.0), ((30, 50), 40.0, 2.0)]
for (lo, hi), t, sig in BINS:
    for i in range(F):
        name = f"data/j_{lo}_{hi}_{i}.hepmc.gz"
        with pyhepmc.open(name, "w") as f:
            for k in range(NPER):
                f.write(mk_event(dijet_parts(t, muon=(k % 20 == 0)), k))
        json.dump({"sigma_gen_mb": sig * (1 + 0.004 * (i - 1)), "n_written": NPER, "n_failed": 0,
                   "n_accepted": NPER, "pthat_min": lo, "pthat_max": hi, "mpi": "off"},
                  open(name + ".xsec.json", "w"))
for lab, sm in (("on", 0.5), ("off", 0.3)):
    for i in range(2):
        write(f"data/{lab}{i}.hepmc.gz", lambda sm=sm: sps_parts(sm), 3000)

# ---------------------------------------------------------------- mixer real
for i in range(NZF):
    cmd = [sys.executable, MIXER, "--z-file", f"data/z{i}.hepmc.gz", "--dijet-files"] + \
          [f"data/j_{lo}_{hi}_{i}.hepmc.gz" for (lo, hi), _, _ in BINS] + \
          ["--output", f"good/mixed_{i}.hepmc.gz", "--seed", str(11 + i), "--partners-per-z", "3",
           "--n-partners", "1", "--z-ptz-max", "15"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-800:], r.stderr[-800:]); sys.exit("mixer falhou")
print("mixer: 3 arquivos bons gerados")

# mix ruim 1: parceiro correlacionado com o Z (phi do dijato = phi_Z + pi)
def bad_corr_file(i):
    src = f"good/mixed_{i}.hepmc.gz"
    meta = json.load(open(src + ".mix.json"))
    sigs = np.array([s for _, _, s in BINS]); p = sigs / sigs.sum()
    out = f"bad_corr/mixed_{i}.hepmc.gz"
    with pyhepmc.open(src) as fin, pyhepmc.open(out, "w") as fout:
        for k, ev in enumerate(fin):
            zs = []
            for v in ev.vertices:
                if v.particles_in[0].status == 21:
                    zs = [(q.momentum.px, q.momentum.py, q.momentum.pz, q.momentum.e, q.pid) for q in v.particles_out]
            mu = [q for q in zs if abs(q[4]) == 13]
            s = (mu[0][0] + mu[1][0], mu[0][1] + mu[1][1])
            phiz = math.atan2(s[1], s[0])
            t = BINS[rng.choice(3, p=p)][1]
            ne = pyhepmc.GenEvent(pyhepmc.Units.GEV, pyhepmc.Units.MM)
            ne.event_number, ne.weights = k, [ev.weights[0]]
            for parts, st, pid in ((zs, 21, 23), (dijet_parts(t, phi1=phiz + math.pi + 0.5 * rng.normal()), 31, 21)):
                tot = [sum(q[j] for q in parts) for j in range(4)]
                vv = pyhepmc.GenVertex()
                vv.add_particle_in(pyhepmc.GenParticle(pyhepmc.FourVector(*tot), pid, st))
                for q in parts:
                    vv.add_particle_out(pyhepmc.GenParticle(pyhepmc.FourVector(*q[:4]), int(q[4]), 1))
                ne.add_vertex(vv)
            fout.write(ne)
    sel = sigs.sum() * (1 + 0.0)
    meta["sigma_sel_mb"] = float(np.mean([s for _, _, s in BINS]) * 0 + sel)
    json.dump(meta, open(out + ".mix.json", "w"))

for i in range(NZF):
    bad_corr_file(i)

# mix ruim 2: pesos x2
for i in range(NZF):
    src, out = f"good/mixed_{i}.hepmc.gz", f"bad_w/mixed_{i}.hepmc.gz"
    with pyhepmc.open(src) as fin, pyhepmc.open(out, "w") as fout:
        for ev in fin:
            ev.weights = [2 * ev.weights[0]]
            fout.write(ev)
    shutil.copy(src + ".mix.json", out + ".mix.json")
print("mix ruins gerados")


# ---------------------------------------------------------------- workers
_OLD_PP = os.environ.get("PYTHONPATH", "")
ENV = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in (REPO_ROOT, EVENT_MIXING_SRC, _OLD_PP) if p))
def run(worker, path, label, tag, outdir):
    os.makedirs(outdir, exist_ok=True)
    for ext in (".xsec.json", ".mix.json"):
        if os.path.exists(path + ext):
            shutil.copy(path + ext, os.path.join(outdir, "input.hepmc.gz" + ext))
    shutil.copy(path, os.path.join(outdir, "input.hepmc.gz"))
    r = subprocess.run([sys.executable, os.path.join(EVENT_MIXING_SRC, f"val_{worker}_worker.py"), "input.hepmc.gz", label, tag],
                       cwd=outdir, env=ENV, capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-1500:], r.stderr[-1500:]); sys.exit(f"worker {worker} falhou")
    for ext in (".xsec.json", ".mix.json"):
        p = os.path.join(outdir, "input.hepmc.gz" + ext)
        if os.path.exists(p):
            os.remove(p)
    os.remove(os.path.join(outdir, "input.hepmc.gz"))


for scen in ("good", "bad_corr", "bad_w"):
    base = f"out_{scen}"
    for i in range(NZF):
        for wk, lab in (("zside", "mix"), ("dijet", "mix"), ("combined", "mix"), ("mixcheck", "mix")):
            run(wk, f"{scen}/mixed_{i}.hepmc.gz", lab, f"m{i}", f"{base}/{wk}")
    for i in range(NZF):
        run("zside", f"data/z{i}.hepmc.gz", "zonly", f"z{i}", f"{base}/zside")
        for (lo, hi), _, _ in BINS:
            for k in range(F):
                pass
    for (lo, hi), _, _ in BINS:
        for k in range(F):
            run("dijet", f"data/j_{lo}_{hi}_{k}.hepmc.gz", "dijet", f"j{lo}_{k}", f"{base}/dijet")
    for lab in ("on", "off"):
        for i in range(2):
            run("combined", f"data/{lab}{i}.hepmc.gz", lab, f"{lab}{i}", f"{base}/combined")
    print("workers:", scen)

# ---------------------------------------------------------------- merge
results = {}
for scen in ("good", "bad_corr", "bad_w"):
    b = f"out_{scen}"
    r = subprocess.run([sys.executable, os.path.join(EVENT_MIXING_SRC, "val_merge.py"), f"{b}/zside", f"{b}/dijet",
                        f"{b}/combined", "--dir-mixcheck", f"{b}/mixcheck", "--outdir", f"{b}/plots"],
                       capture_output=True, text=True)
    if "Traceback" in r.stderr:
        print(r.stdout[-2500:], r.stderr[-2500:]); sys.exit("merge quebrou")
    results[scen] = (r.returncode, json.load(open(f"{b}/plots/VAL_summary.json")))

ok = True
def check(name, cond, info=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, info)
    ok &= bool(cond)

def rows(scen, status=None, sub=None):
    return [r for r in results[scen][1] if (status is None or r["status"] == status)
            and (sub is None or sub in r["name"])]

print()
g = results["good"][1]
for r in g:
    if r["status"] in ("FAIL", "WARN"):
        print("   good ->", r["status"], r["name"], "|", r["detail"])
check("mix BOM: nenhum FAIL", not rows("good", "FAIL"), f"({len(rows('good', 'FAIL'))} FAIL, {len(rows('good', 'WARN'))} WARN, {len(rows('good', 'PASS'))} PASS)")
check("mix BOM: fechamento de sigma_jet passa", len(rows("good", "PASS", "sigma_jet")) == 5)
check("mix BOM: independencia (gerador) passa", len(rows("good", "PASS", "[gerador]")) >= 4)
check("mix BOM: controle de poder on/off aparece", len(rows("good", "INFO", "controle de poder")) >= 2)
print()
for r in results["bad_corr"][1]:
    if r["status"] == "FAIL":
        print("   bad_corr ->", r["name"], "|", r["detail"][:90])
check("mix CORRELACIONADO: pega no nivel gerador", any(r["status"] == "FAIL" for r in rows("bad_corr", None, "[gerador]")))
check("mix CORRELACIONADO: pega no nivel analise", any(r["status"] == "FAIL" for r in rows("bad_corr", None, "[analise")))
check("mix CORRELACIONADO: merge sai com codigo !=0", results["bad_corr"][0] != 0)
print()
for r in results["bad_w"][1]:
    if r["status"] == "FAIL":
        print("   bad_w ->", r["name"], "|", r["detail"][:90])
check("pesos x2: pega soma dos pesos", any(r["status"] == "FAIL" for r in rows("bad_w", None, "soma dos pesos")))
check("pesos x2: pega fechamento sigma_jet", any(r["status"] == "FAIL" for r in rows("bad_w", None, "sigma_jet")))
print("\nTUDO OK" if ok else "\nHA FALHAS")
sys.exit(0 if ok else 1)
