#!/usr/bin/env python3
"""
extract_xsec_worker.py   (versao corrigida)

Processa UM arquivo HepMC e exporta contagens/pesos para a cross section
fiducial. Definicoes IDENTICAS ao ana_onoffmix_worker.py / PRD worker:
  Z:    EXATAMENTE 2 muons opostos, pT>20, |eta|<2.5, 60<m<120, pT(Z)<10
  Jets: anti-kt R=0.5, so' particulas carregadas, pT_jet>20, |eta_jet|<2.0
        (corte de eta so' no JATO, como o ana_onoffmix_worker; ver PART_ETA_MAX)
        -> os muons do Z sao EXCLUIDOS do clustering.

Labels:
  zonly     : sumw_sel = Z fiducial
  dijetonly : sumw_sel = >=2 jatos
  on        : sumw_z   = Z fiducial ; sumw_sel = Z fiducial E >=2 jatos
              (R_2j = sumw_sel / sumw_z)

Uso: python3 extract_xsec_worker.py FILEPATH LABEL JOB_TAG
"""
import sys
import json

import pyhepmc
import fastjet as fj
import vector

if len(sys.argv) != 4:
    print(f"ERRO: uso: {sys.argv[0]} FILEPATH LABEL JOB_TAG")
    sys.exit(1)

FILEPATH, LABEL, JOB_TAG = sys.argv[1], sys.argv[2], sys.argv[3]

if LABEL not in {"zonly", "dijetonly", "on"}:
    print(f"ERRO: LABEL invalido: {LABEL}")
    sys.exit(1)

JET_R, JET_PT_MIN, JET_ETA_MAX = 0.5, 20.0, 2.0
# None = sem corte na particula (IGUAL ao ana_onoffmix_worker.py, de onde vem R_2j).
# 2.0 = PRD estrito. Tem que ser o MESMO valor nos dois workers.
PART_ETA_MAX = None
MUON_PT_MIN, MUON_ETA_MAX = 20.0, 2.5
MASS_MIN, MASS_MAX, Z_PT_MAX = 60.0, 120.0, 10.0

NEUTRINO_PIDS = {12, -12, 14, -14, 16, -16}
CHARGED_STABLE = {11, 13, 211, 321, 2212, 3222, 3112, 3312, 3334}


def make_vector(p):
    return vector.obj(px=p.momentum.px, py=p.momentum.py,
                      pz=p.momentum.pz, E=p.momentum.e)


def select_z_to_mumu(event):
    """Retorna (passou, ids_dos_muons_do_Z)."""
    muons = []
    for p in event.particles:
        if p.status != 1 or abs(p.pid) != 13:
            continue
        v = make_vector(p)
        if v.pt > MUON_PT_MIN and abs(v.eta) < MUON_ETA_MAX:
            muons.append((p, v))

    if len(muons) != 2:                 # exatamente 2, como na analise
        return False, set()
    (p1, v1), (p2, v2) = muons
    if p1.pid + p2.pid != 0:
        return False, set()
    z = v1 + v2
    if not (MASS_MIN <= z.mass <= MASS_MAX) or z.pt >= Z_PT_MAX:
        return False, set()
    return True, {p1.id, p2.id}


def has_two_jets(event, jet_def, exclude_ids):
    """>=2 jatos de particulas carregadas, sem os muons do Z."""
    pj = []
    for p in event.particles:
        if p.status != 1 or p.id in exclude_ids:
            continue
        if abs(p.pid) in NEUTRINO_PIDS or abs(p.pid) not in CHARGED_STABLE:
            continue
        if PART_ETA_MAX is not None and abs(make_vector(p).eta) >= PART_ETA_MAX:
            continue
        pj.append(fj.PseudoJet(p.momentum.px, p.momentum.py,
                               p.momentum.pz, p.momentum.e))
    if len(pj) < 2:
        return False
    jets = fj.ClusterSequence(pj, jet_def).inclusive_jets(ptmin=JET_PT_MIN)
    return sum(1 for j in jets if abs(j.eta()) < JET_ETA_MAX) >= 2


sumw_gen = sumw_sel = sumw2_sel = 0.0
sumw_z = sumw2_z = 0.0
sigma_gen_pb = 0.0
n_events = n_selected = 0

jet_def = fj.JetDefinition(fj.antikt_algorithm, JET_R)

print(f"XSEC WORKER | {FILEPATH} | label={LABEL} | job={JOB_TAG}")

try:
    with pyhepmc.open(FILEPATH) as reader:
        for event in reader:
            n_events += 1
            try:
                w = float(event.weights[0]) if event.weights else 1.0
            except (TypeError, ValueError):
                w = 1.0
            sumw_gen += w

            # sigma: a estimativa do Pythia melhora com o tempo -> usa o ULTIMO
            if event.cross_section:
                try:
                    xs = float(event.cross_section.xsec())
                    if xs > 0:
                        sigma_gen_pb = xs
                except Exception:
                    pass

            selected = False
            if LABEL == "zonly":
                selected, _ = select_z_to_mumu(event)
            elif LABEL == "dijetonly":
                selected = has_two_jets(event, jet_def, set())
            else:  # on
                z_ok, mu_ids = select_z_to_mumu(event)
                if z_ok:
                    sumw_z += w
                    sumw2_z += w * w
                    selected = has_two_jets(event, jet_def, mu_ids)

            if selected:
                n_selected += 1
                sumw_sel += w
                sumw2_sel += w * w

except Exception as exc:
    print(f"ERRO durante processamento do HepMC: {type(exc).__name__}: {exc}")
    sys.exit(1)

out = {
    "label": LABEL, "job_tag": JOB_TAG, "input_file": FILEPATH,
    "n_events": n_events, "n_selected": n_selected,
    "sumw_gen": sumw_gen, "sumw_sel": sumw_sel, "sumw2_sel": sumw2_sel,
    "sumw_z": sumw_z, "sumw2_z": sumw2_z,
    "sigma_gen_pb": sigma_gen_pb,
}
out_name = f"partial_xsec_{LABEL}_{JOB_TAG}.json"
with open(out_name, "w") as fh:
    json.dump(out, fh, indent=2)

print(f"events={n_events} selected={n_selected} sumw_gen={sumw_gen} "
      f"sumw_sel={sumw_sel} sumw_z={sumw_z} sigma_gen_pb={sigma_gen_pb}")
print(f"Output: {out_name}")