#!/usr/bin/env python3
"""
ana_onoffmix_worker.py

Processa UM arquivo HepMC (on, off ou mix) e acumula os histogramas
para a comparacao on x off x mix.

Convencoes:

  Z:
      2 muons opostos,
      pT > 20 GeV,
      |eta| < 2.5,
      60 < m_mumu < 120 GeV

  Jets:
      anti-kt R=0.5,
      somente particulas carregadas,
      pT > 20 GeV,
      |eta_jet| < 2.0

Uso:

  python3 ana_onoffmix_worker.py <filepath> <on|off|mix> <job_tag>
"""

import sys
import os

import pyhepmc
import fastjet as fj
import vector
import numpy as np

vector.register_awkward()


# =============================================================================
# ARGUMENTOS
# =============================================================================

if len(sys.argv) != 4:
    print(
        "Uso: python3 ana_onoffmix_worker.py "
        "<filepath> <on|off|mix> <job_tag>"
    )
    sys.exit(1)

FILEPATH = sys.argv[1]
LABEL = sys.argv[2]
JOB_TAG = sys.argv[3]

if not os.path.isfile(FILEPATH):
    print(f"ERROR: file not found: {FILEPATH}")
    sys.exit(1)

if LABEL not in ("on", "off", "mix"):
    print(
        f"ERROR: label must be 'on', 'off' or 'mix', got {LABEL}"
    )
    sys.exit(1)

print(
    f"Worker started | file: {FILEPATH} | "
    f"label: {LABEL} | job: {JOB_TAG}"
)


# =============================================================================
# SELECAO
# =============================================================================

Z_MASS_WINDOW = (60.0, 120.0)

MUON_PT_MIN = 20.0
MUON_ETA_MAX = 2.5

JET_PT_MIN = 20.0
JET_ETA_MAX = 2.0
JET_R = 0.5

CZ_CUT_10 = 10.0
CZ_CUT_2 = 2.0

# --- contagem cumulativa de jatos por limiar (Eq. 5 do PRL) ---
NJ_ABOVE_GRID = np.array(
    [float(x) for x in os.environ.get("NJ_ABOVE_GRID", "15 18 20 25 30 35 40 45 50 60 70 80").split()]
)
NJA = {
    k: {"sumw": np.zeros(len(NJ_ABOVE_GRID)), "sumw2": np.zeros(len(NJ_ABOVE_GRID))}
    for k in ("incl", "cz10", "cz2")
}


CHARGED_STABLE_PIDS = {
    11, -11,
    13, -13,
    211, -211,
    321, -321,
    2212, -2212,
    3222, -3222,
    3112, -3112,
    3312, -3312,
    3334, -3334,
}

NEUTRINO_PIDS = {
    12, -12,
    14, -14,
    16, -16,
}


def is_charged_stable(pid):
    return abs(pid) in CHARGED_STABLE_PIDS


jet_def = fj.JetDefinition(
    fj.antikt_algorithm,
    JET_R,
)


# =============================================================================
# BINNING
# =============================================================================

BINS = {

    "ptz_incl":
        np.linspace(0, 150, 31),

    "ptz_cz10":
        np.linspace(0, 10, 21),

    "ptz_cz2":
        np.linspace(0, 2, 21),

    "dptrel":
        np.linspace(0, 1, 11),

    "ds":
        np.linspace(0, np.pi, 11),

    "ptj1":
        np.linspace(0, 150, 31),

    "ptj2":
        np.linspace(0, 150, 31),

    "dphijj":
        np.linspace(0, np.pi, 21),

    "dphijj_cz10":
        np.linspace(0, np.pi, 21),

    "dphijj_cz2":
        np.linspace(0, np.pi, 21),

    "ptjj":
        np.linspace(0, 150, 31),

    # bins para n = 0,1,...,9
    "njets":
        np.arange(-0.5, 10.5, 1.0),
}


# =============================================================================
# HISTOGRAMAS
# =============================================================================

HIST_KEYS = [

    ("ptz_incl", "ptz_incl"),
    ("ptz_cz10", "ptz_cz10"),
    ("ptz_cz2", "ptz_cz2"),

    ("dptrel", "dptrel"),
    ("dptrel_cz10", "dptrel"),
    ("dptrel_cz2", "dptrel"),

    ("ds", "ds"),
    ("ds_cz10", "ds"),
    ("ds_cz2", "ds"),

    ("ptj1_incl", "ptj1"),
    ("ptj1_cz10", "ptj1"),
    ("ptj1_cz2", "ptj1"),

    ("ptj2_incl", "ptj2"),
    ("ptj2_cz10", "ptj2"),
    ("ptj2_cz2", "ptj2"),

    ("dphijj", "dphijj"),
    ("dphijj_cz10", "dphijj_cz10"),
    ("dphijj_cz2", "dphijj_cz2"),

    ("ptjj", "ptjj"),

    ("njets_incl", "njets"),
    ("njets_cz10", "njets"),
    ("njets_cz2", "njets"),
]


HIST_KEYS_MAP = {
    out_key: bin_key
    for out_key, bin_key in HIST_KEYS
}


acc = {}
norm = {}

for out_key, bin_key in HIST_KEYS:

    n = len(BINS[bin_key]) - 1

    acc[out_key] = {

        "sumw":
            np.zeros(n, dtype=float),

        "sumw2":
            np.zeros(n, dtype=float),

        "underflow":
            0.0,

        "overflow":
            0.0,
    }

    norm[out_key] = 0.0


# =============================================================================
# HELPERS
# =============================================================================

def wrap_pi(phi):
    return (
        (phi + np.pi)
        % (2.0 * np.pi)
    ) - np.pi


def wrap_dphi(phi1, phi2):
    return abs(
        wrap_pi(phi1 - phi2)
    )


def fill(out_key, val, w):
    """
    Preenche um histograma SEM clipping.

    Importante:
      - valores abaixo do primeiro bin -> underflow
      - valores acima/iguais ao ultimo edge -> overflow
      - nenhum evento e jogado artificialmente para o primeiro
        ou ultimo bin.

    Retorna:
      True  -> entrou em um bin fisico
      False -> underflow, overflow ou valor invalido
    """

    bins = BINS[
        HIST_KEYS_MAP[out_key]
    ]

    if not np.isfinite(val):
        return False

    # Underflow
    if val < bins[0]:
        acc[out_key]["underflow"] += w
        return False

    # Overflow
    if val >= bins[-1]:
        acc[out_key]["overflow"] += w
        return False

    idx = (
        np.searchsorted(
            bins,
            val,
            side="right",
        )
        - 1
    )

    # Protecao adicional.
    if idx < 0:
        acc[out_key]["underflow"] += w
        return False

    if idx >= len(
        acc[out_key]["sumw"]
    ):
        acc[out_key]["overflow"] += w
        return False

    acc[out_key]["sumw"][idx] += w
    acc[out_key]["sumw2"][idx] += w * w

    return True


# =============================================================================
# EVENT LOOP
# =============================================================================

n_events_total = 0

with pyhepmc.open(FILEPATH) as f:

    for event in f:

        w = (
            event.weights[0]
            if event.weights
            else 1.0
        )

        # =====================================================================
        # SELECAO DO Z
        # =====================================================================

        muon_cands = []

        for p in event.particles:

            if p.status != 1:
                continue

            if abs(p.pid) != 13:
                continue

            v = vector.obj(
                px=p.momentum.px,
                py=p.momentum.py,
                pz=p.momentum.pz,
                E=p.momentum.e,
            )

            if v.pt <= MUON_PT_MIN:
                continue

            if abs(v.eta) >= MUON_ETA_MAX:
                continue

            muon_cands.append({
                "vec": v,
                "pid": p.pid,
                "id": p.id,
            })

        # Exatamente dois muons candidatos
        if len(muon_cands) != 2:
            continue

        # Opposite sign
        if (
            muon_cands[0]["pid"]
            + muon_cands[1]["pid"]
            != 0
        ):
            continue

        # Leading/subleading
        muon_cands.sort(
            key=lambda x: x["vec"].pt,
            reverse=True,
        )

        m1v = muon_cands[0]["vec"]
        m2v = muon_cands[1]["vec"]

        z_mu_ids = {
            muon_cands[0]["id"],
            muon_cands[1]["id"],
        }

        z_boson = m1v + m2v

        if not (
            Z_MASS_WINDOW[0]
            <= z_boson.mass
            <= Z_MASS_WINDOW[1]
        ):
            continue

        n_events_total += 1

        pt_z = z_boson.pt

        in_cz10 = (
            pt_z < CZ_CUT_10
        )

        in_cz2 = (
            pt_z < CZ_CUT_2
        )

        # =====================================================================
        # pT(Z)
        # =====================================================================

        fill(
            "ptz_incl",
            pt_z,
            w,
        )

        norm["ptz_incl"] += w

        if in_cz10:

            fill(
                "ptz_cz10",
                pt_z,
                w,
            )

            norm["ptz_cz10"] += w

        if in_cz2:

            fill(
                "ptz_cz2",
                pt_z,
                w,
            )

            norm["ptz_cz2"] += w

        # =====================================================================
        # CLUSTERING DOS JETS
        # =====================================================================

        pj_parts = []

        for p in event.particles:

            if p.status != 1:
                continue

            # Remove os dois muons do Z
            if p.id in z_mu_ids:
                continue

            # Remove neutrinos
            if abs(p.pid) in NEUTRINO_PIDS:
                continue

            # Somente charged stable
            if not is_charged_stable(
                p.pid
            ):
                continue

            pj_parts.append(
                fj.PseudoJet(
                    p.momentum.px,
                    p.momentum.py,
                    p.momentum.pz,
                    p.momentum.e,
                )
            )

        jets = []
        jets_for_nja = []

        if pj_parts:

            cs = fj.ClusterSequence(
                pj_parts,
                jet_def,
            )

            _ptmin = min(JET_PT_MIN, NJ_ABOVE_GRID.min())
            _all_jets = list(cs.inclusive_jets(ptmin=_ptmin))

            # Para os plots do PRD: corte em eta
            jets = sorted(
                [j for j in _all_jets if abs(j.eta()) < JET_ETA_MAX],
                key=lambda x: x.pt(), reverse=True,
            )

            # Para a Eq. (5) do PRL: corte em rapidez
            jets_for_nja = sorted(
                [j for j in _all_jets if abs(j.rap()) < JET_ETA_MAX],
                key=lambda x: x.pt(), reverse=True,
            )

        # jatos (|y|<JET_ETA_MAX) com pT acima de cada limiar -- para a Eq. (5) do PRL
        _n_above = np.array(
            [sum(1 for j in jets_for_nja if j.pt() > t) for t in NJ_ABOVE_GRID],
            dtype=float,
        )
        for _k, _ok in (("incl", True), ("cz10", in_cz10), ("cz2", in_cz2)):
            if _ok:
                NJA[_k]["sumw"] += w * _n_above
                NJA[_k]["sumw2"] += (w * w) * _n_above ** 2
        # a analise continua usando so jatos com pT >= JET_PT_MIN
        jets = [j for j in jets if j.pt() >= JET_PT_MIN]
        njets = len(jets)

        # =====================================================================
        # JET MULTIPLICITY
        # =====================================================================

        fill(
            "njets_incl",
            njets,
            w,
        )

        norm["njets_incl"] += w

        if in_cz10:

            fill(
                "njets_cz10",
                njets,
                w,
            )

            norm["njets_cz10"] += w

        if in_cz2:

            fill(
                "njets_cz2",
                njets,
                w,
            )

            norm["njets_cz2"] += w

        # =====================================================================
        # LEADING JET
        # =====================================================================

        if njets >= 1:

            j1 = jets[0]

            fill(
                "ptj1_incl",
                j1.pt(),
                w,
            )

            norm["ptj1_incl"] += w

            if in_cz10:

                fill(
                    "ptj1_cz10",
                    j1.pt(),
                    w,
                )

                norm["ptj1_cz10"] += w

            if in_cz2:

                fill(
                    "ptj1_cz2",
                    j1.pt(),
                    w,
                )

                norm["ptj1_cz2"] += w

        # =====================================================================
        # SUBLEADING JET + DIJET OBSERVABLES
        # =====================================================================

        if njets >= 2:

            j1 = jets[0]
            j2 = jets[1]

            # -----------------------------------------------------------------
            # pT(j2)
            # -----------------------------------------------------------------

            fill(
                "ptj2_incl",
                j2.pt(),
                w,
            )

            norm["ptj2_incl"] += w

            if in_cz10:

                fill(
                    "ptj2_cz10",
                    j2.pt(),
                    w,
                )

                norm["ptj2_cz10"] += w

            if in_cz2:

                fill(
                    "ptj2_cz2",
                    j2.pt(),
                    w,
                )

                norm["ptj2_cz2"] += w

            # -----------------------------------------------------------------
            # Delta pT rel
            # -----------------------------------------------------------------

            denominator = (
                j1.pt()
                + j2.pt()
            )

            if denominator > 0.0:

                dpt = (
                    np.hypot(
                        j1.px() + j2.px(),
                        j1.py() + j2.py(),
                    )
                    / denominator
                )

                fill(
                    "dptrel",
                    dpt,
                    w,
                )

                norm["dptrel"] += w

                if in_cz10:

                    fill(
                        "dptrel_cz10",
                        dpt,
                        w,
                    )

                    norm[
                        "dptrel_cz10"
                    ] += w

                if in_cz2:

                    fill(
                        "dptrel_cz2",
                        dpt,
                        w,
                    )

                    norm[
                        "dptrel_cz2"
                    ] += w

            # -----------------------------------------------------------------
            # Delta phi(j1,j2)
            # -----------------------------------------------------------------

            dphi_jj = wrap_dphi(
                j1.phi(),
                j2.phi(),
            )

            # -----------------------------------------------------------------
            # pT(JJ)
            # -----------------------------------------------------------------

            px_jj = (
                j1.px()
                + j2.px()
            )

            py_jj = (
                j1.py()
                + j2.py()
            )

            pt_jj = np.hypot(
                px_jj,
                py_jj,
            )

            fill(
                "dphijj",
                dphi_jj,
                w,
            )

            norm["dphijj"] += w

            if in_cz10:

                fill(
                    "dphijj_cz10",
                    dphi_jj,
                    w,
                )

                norm[
                    "dphijj_cz10"
                ] += w

            if in_cz2:

                fill(
                    "dphijj_cz2",
                    dphi_jj,
                    w,
                )

                norm[
                    "dphijj_cz2"
                ] += w

            fill(
                "ptjj",
                pt_jj,
                w,
            )

            norm["ptjj"] += w

            # -----------------------------------------------------------------
            # Delta S
            # -----------------------------------------------------------------

            mag = (
                z_boson.pt
                * pt_jj
            )

            # Evita instabilidade numerica quando pT(Z)*pT(JJ) ~ 0
            if mag > 1.0:

                dot = (
                    z_boson.px
                    * px_jj
                    +
                    z_boson.py
                    * py_jj
                )

                ds = float(
                    np.arccos(
                        np.clip(
                            dot / mag,
                            -1.0,
                            1.0,
                        )
                    )
                )

                fill(
                    "ds",
                    ds,
                    w,
                )

                norm["ds"] += w

                if in_cz10:

                    fill(
                        "ds_cz10",
                        ds,
                        w,
                    )

                    norm[
                        "ds_cz10"
                    ] += w

                if in_cz2:

                    fill(
                        "ds_cz2",
                        ds,
                        w,
                    )

                    norm[
                        "ds_cz2"
                    ] += w


# =============================================================================
# SAVE
# =============================================================================

out = (
    f"partial_onoffmix_"
    f"{LABEL}_{JOB_TAG}.npz"
)

save_dict = {
    f"bins_{k}": v
    for k, v in BINS.items()
}

for out_key, _ in HIST_KEYS:

    save_dict[
        f"{out_key}_sumw"
    ] = acc[out_key]["sumw"]

    save_dict[
        f"{out_key}_sumw2"
    ] = acc[out_key]["sumw2"]

    save_dict[
        f"{out_key}_norm"
    ] = np.array([
        norm[out_key]
    ])

    # Importante:
    # nao fazemos clipping. Guardamos o que ficou fora.
    save_dict[
        f"{out_key}_underflow"
    ] = np.array([
        acc[out_key]["underflow"]
    ])

    save_dict[
        f"{out_key}_overflow"
    ] = np.array([
        acc[out_key]["overflow"]
    ])


save_dict[
    "n_events_total"
] = np.array([
    n_events_total
])


save_dict["bins_njets_above"] = NJ_ABOVE_GRID
for _k in ("incl", "cz10", "cz2"):
    save_dict[f"njets_above_{_k}_sumw"] = NJA[_k]["sumw"]
    save_dict[f"njets_above_{_k}_sumw2"] = NJA[_k]["sumw2"]

np.savez(
    out,
    **save_dict,
)


print(
    f"Saved: {out}"
)

print(
    f"  {n_events_total} "
    f"eventos com Z valido"
)

for out_key, _ in HIST_KEYS:

    print(
        f"  {out_key:16s}: "
        f"norm={norm[out_key]:.3g}  "
        f"under={acc[out_key]['underflow']:.3g}  "
        f"over={acc[out_key]['overflow']:.3g}"
    )
