#!/usr/bin/env python3
"""
ana_onoffmix_merge.py

Junta:

    partial_onoffmix_{on,off,mix}_*.npz

e gera os plots comparando:

    MPI On
    MPI Off
    Mixed
    On - Off

Definicao:

    R_x(bin) = sumw_x(bin) / N_Z^x

onde N_Z^x e a soma dos pesos dos eventos Z selecionados na
mesma regiao de pT(Z).

Para observaveis de forma:

    dptrel
    ds
    dphijj
    ptjj
    ptj1
    ptj2

define-se:

    P_i = R_on,i - R_off,i

e depois:

    I = sum_i P_i * Delta_i

    q_i = P_i / (I * Delta_i)

onde q e a forma normalizada para area 1.

O erro de q NAO e simplesmente:

    sigma(P_i) / I

porque I tambem e uma quantidade estatistica.

A covariancia induzida pela normalizacao e propagada usando:

    Cov(q) = J Cov(P) J^T

com o Jacobiano completo da normalizacao.

A matriz completa pure_cov e salva no NPZ final.

Para njets:

    P_n = R_on,n - R_off,n

fica como taxa signed por Z.

Para pT(Z):

    nao e mostrado pure, pois MPI nao produz diretamente o Z.

Uso:

    python3 ana_onoffmix_merge.py <dir_com_npz>
"""

import sys
import os
import glob

import numpy as np

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from matplotlib.ticker import (
    FixedLocator,
    FuncFormatter,
)


# =============================================================================
# ARGUMENTOS
# =============================================================================

if len(sys.argv) < 2:

    print(
        "Uso: python3 "
        "ana_onoffmix_merge.py "
        "<dir_com_npz>"
    )

    sys.exit(1)


NPZ_DIR = sys.argv[1]

PLOT_DIR = (
    "/afs/cern.ch/user/m/mgeralde/"
    "MPI_Z+jets/analysis/mix/plots/analysis"
)

# =============================================================================
# CONFIGURACAO DOS PLOTS
# =============================================================================

plt.rcParams.update({
    "font.size": 10,
    "font.family": "serif",
})


# Titulo comum a TODOS os plots.
PLOT_TITLE = (
    r"Work in Progress    "
    r"$pp \rightarrow Z + \mathrm{jets}$    "
    r"$\sqrt{s} = 13$ TeV"
)


# =============================================================================
# ESTILOS
# =============================================================================

LABELS = [
    "on",
    "off",
    "mix",
]


STYLES = {

    "on": (
        "#c0392b",
        "o",
        "MPI On",
    ),

    "off": (
        "#2980b9",
        "^",
        "MPI Off",
    ),

    "mix": (
        "#16a085",
        "s",
        "Mixed (DPS template)",
    ),

    "pure_raw": (
        "#6c3483",
        "D",
        r"On $-$ Off",
    ),
}


# =============================================================================
# OBSERVAVEIS ANGULARES
# =============================================================================

PI_OBS = {

    "ds",
    "ds_cz10",
    "ds_cz2",

    "dphijj",
    "dphijj_cz10",
    "dphijj_cz2",
}


def set_pi_ticks(ax):

    ticks = [
        0,
        np.pi / 4,
        np.pi / 2,
        3 * np.pi / 4,
        np.pi,
    ]

    labels = [
        "0",
        r"$\pi/4$",
        r"$\pi/2$",
        r"$3\pi/4$",
        r"$\pi$",
    ]

    ax.xaxis.set_major_locator(
        FixedLocator(ticks)
    )

    def formatter(v, pos):

        i = np.argmin(
            np.abs(
                np.array(ticks) - v
            )
        )

        if np.isclose(
            v,
            ticks[i],
            atol=1e-6,
        ):

            return labels[i]

        return ""

    ax.xaxis.set_major_formatter(
        FuncFormatter(formatter)
    )


# =============================================================================
# TEXTO DOS CORTES
#
# EDITE AQUI.
# =============================================================================

BASE_CUTS = (
    r"$60 < m_{\mu\mu} < 120$ GeV"
    "\n"
    r"$p_T^\mu > 20$ GeV, "
    r"$|\eta^\mu| < 2.5$"
    "\n"
    r"Anti-$k_t$, $R=0.5$ (charged), "
    r"$p_T^{\rm jet} > 20$ GeV, "
    r"$|\eta^{\rm jet}| < 2.0$"
)


# =============================================================================
# CORTES CUSTOMIZADOS
#
# Para mudar um plot individualmente, coloque aqui:
#
# "nome_do_out_key": texto
#
# Exemplo:
#
# "ds_cz2": (
#     r"$60 < m_{\mu\mu} < 120$ GeV"
#     "\n"
#     r"$p_T^\mu > 20$ GeV, $|\eta^\mu|<2.5$"
#     "\n"
#     r"$p_T^Z < 2$ GeV"
# ),
#
# Se a chave nao estiver aqui, BASE_CUTS sera usada.
# =============================================================================

CUSTOM_CUT_TEXT = {

    "ptz_incl": (
        r"$60 < m_{\mu\mu} < 120$ GeV"
        "\n"
        r"$p_T^\mu > 20$ GeV, $|\eta^\mu| < 2.5$"
    ),

    "ptz_cz10": (
        r"$60 < m_{\mu\mu} < 120$ GeV"
        "\n"
        r"$p_T^\mu > 20$ GeV, $|\eta^\mu| < 2.5$"
    ),

    "ptz_cz2": (
        r"$60 < m_{\mu\mu} < 120$ GeV"
        "\n"
        r"$p_T^\mu > 20$ GeV, $|\eta^\mu| < 2.5$"
    ),
}

CUSTOM_CUT_POS = {

    "ptz_incl": (0.02, 0.02),

    "ptz_cz10": (0.02, 0.02),

    "ptz_cz2": (0.02, 0.02),

    "dptrel": (0.02, 0.20),

    "dptrel_cz10": (0.02, 0.02),

    "dptrel_cz2": (0.02, 0.02),

    "ds": (0.02, 0.20),

    "ds_cz10": (0.02, 0.02),

    "ds_cz2": (0.02, 0.02),

    "ptj1_incl": (0.02, 0.02),

    "ptj1_cz10": (0.02, 0.02),

    "ptj1_cz2": (0.02, 0.02),

    "ptj2_incl": (0.02, 0.02),

    "ptj2_cz10": (0.02, 0.02),

    "ptj2_cz2": (0.02, 0.02),

    "dphijj": (0.02, 0.70),

    "dphijj_cz10": (0.02, 0.70),

    "dphijj_cz2": (0.02, 0.70),

    "ptjj": (0.02, 0.02),

    "njets_incl": (0.02, 0.02),

    "njets_cz10": (0.02, 0.02),

    "njets_cz2": (0.02, 0.02),
}

def get_cut_pos(out_key):

    return CUSTOM_CUT_POS.get(
        out_key,
        (0.02, 0.02),
    )


def extra_cut_text(out_key):

    if out_key.endswith("_cz10"):

        return r"$p_T^Z < 10$ GeV"

    if out_key.endswith("_cz2"):

        return r"$p_T^Z < 2$ GeV"

    return None


def get_cut_text(out_key):

    # Se houver texto customizado, ele ganha prioridade.
    if out_key in CUSTOM_CUT_TEXT:

        return CUSTOM_CUT_TEXT[
            out_key
        ]

    extra = extra_cut_text(
        out_key
    )

    if extra:

        return (
            BASE_CUTS
            + "\n"
            + extra
        )

    return BASE_CUTS


# =============================================================================
# INPUT / MERGE
# =============================================================================

def collect(label):

    files = sorted(
        glob.glob(
            os.path.join(
                NPZ_DIR,
                f"partial_onoffmix_"
                f"{label}_*.npz",
            )
        )
    )

    if not files:

        raise FileNotFoundError(
            f"Nenhum arquivo "
            f"partial_onoffmix_{label}_*.npz "
            f"em {NPZ_DIR}"
        )

    print(
        f"  {label}: "
        f"{len(files)} file(s)"
    )

    return files


def merge_npz(files):

    acc = {}
    bins = {}

    for fp in files:

        d = np.load(fp)

        for k in d.files:

            if k.startswith(
                "bins_"
            ):

                bins[k] = d[k]

            elif k in acc:

                acc[k] = (
                    acc[k]
                    + d[k]
                )

            else:

                acc[k] = (
                    d[k]
                    .astype(float)
                    .copy()
                )

    acc["bins"] = bins

    return acc


print(
    "Coletando arquivos..."
)


merged = {
    lab: merge_npz(
        collect(lab)
    )
    for lab in LABELS
}


# =============================================================================
# PLOT SPECS
# =============================================================================

PLOTS = [

    (
        "ptz_incl",
        "bins_ptz_incl",
        r"$p_T^Z$ [GeV]",
        False,
        None,
    ),

    (
        "ptz_cz10",
        "bins_ptz_cz10",
        r"$p_T^Z$ [GeV]",
        False,
        None,
    ),

    (
        "ptz_cz2",
        "bins_ptz_cz2",
        r"$p_T^Z$ [GeV]",
        False,
        None,
    ),

    (
        "dptrel",
        "bins_dptrel",
        r"$\Delta p_T^{\rm rel}(j_1,j_2)$",
        False,
        None,
    ),

    (
        "dptrel_cz10",
        "bins_dptrel",
        r"$\Delta p_T^{\rm rel}(j_1,j_2)$",
        False,
        None,
    ),

    (
        "dptrel_cz2",
        "bins_dptrel",
        r"$\Delta p_T^{\rm rel}(j_1,j_2)$",
        False,
        None,
    ),

    (
        "ds",
        "bins_ds",
        r"$\Delta S(Z,\mathrm{dijet})$ [rad]",
        False,
        None,
    ),

    (
        "ds_cz10",
        "bins_ds",
        r"$\Delta S(Z,\mathrm{dijet})$ [rad]",
        False,
        None,
    ),

    (
        "ds_cz2",
        "bins_ds",
        r"$\Delta S(Z,\mathrm{dijet})$ [rad]",
        False,
        None,
    ),

    (
        "ptj1_incl",
        "bins_ptj1",
        r"$p_T(j_1)$ [GeV]",
        False,
        None,
    ),

    (
        "ptj1_cz10",
        "bins_ptj1",
        r"$p_T(j_1)$ [GeV]",
        False,
        100,
    ),

    (
        "ptj1_cz2",
        "bins_ptj1",
        r"$p_T(j_1)$ [GeV]",
        False,
        80,
    ),

    (
        "ptj2_incl",
        "bins_ptj2",
        r"$p_T(j_2)$ [GeV]",
        False,
        None,
    ),

    (
        "ptj2_cz10",
        "bins_ptj2",
        r"$p_T(j_2)$ [GeV]",
        False,
        80,
    ),

    (
        "ptj2_cz2",
        "bins_ptj2",
        r"$p_T(j_2)$ [GeV]",
        False,
        60,
    ),

    (
        "dphijj",
        "bins_dphijj",
        r"$\Delta\phi(j_1,j_2)$ [rad]",
        False,
        None,
    ),

    (
        "dphijj_cz10",
        "bins_dphijj_cz10",
        r"$\Delta\phi(j_1,j_2)$ [rad]",
        False,
        None,
    ),

    (
        "dphijj_cz2",
        "bins_dphijj_cz2",
        r"$\Delta\phi(j_1,j_2)$ [rad]",
        False,
        None,
    ),

    (
        "ptjj",
        "bins_ptjj",
        r"$p_T(JJ)$ [GeV]",
        False,
        None,
    ),

    (
        "njets_incl",
        "bins_njets",
        "Jet Multiplicity",
        True,
        None,
    ),

    (
        "njets_cz10",
        "bins_njets",
        "Jet Multiplicity",
        True,
        None,
    ),

    (
        "njets_cz2",
        "bins_njets",
        "Jet Multiplicity",
        True,
        None,
    ),
]


BINS_KEY_OF = {
    spec[0]: spec[1]
    for spec in PLOTS
}


# =============================================================================
# OBSERVAVEIS QUE PODEM SER NORMALIZADAS PARA AREA 1
# =============================================================================

AREA_NORMALIZE_KEYS = {

    "dptrel",
    "dptrel_cz10",
    "dptrel_cz2",

    "ds",
    "ds_cz10",
    "ds_cz2",

    "dphijj",
    "dphijj_cz10",
    "dphijj_cz2",

    "ptj1_incl",
    "ptj1_cz10",
    "ptj1_cz2",

    "ptj2_incl",
    "ptj2_cz10",
    "ptj2_cz2",

    "ptjj",
}


# =============================================================================
# HISTOGRAMA NORMALIZADO POR POPULACAO
# =============================================================================

def get_hist(
    m,
    out_key,
    discrete,
):

    sw = m[
        f"{out_key}_sumw"
    ]

    sw2 = m[
        f"{out_key}_sumw2"
    ]

    n = float(
        m[
            f"{out_key}_norm"
        ][0]
    )

    if n <= 0.0:

        return (
            np.zeros_like(sw),
            np.zeros_like(sw),
        )

    c = sw / n

    e = (
        np.sqrt(
            np.maximum(
                sw2,
                0.0,
            )
        )
        / n
    )

    # Histogramas continuos -> densidade.
    if not discrete:

        bins = m[
            "bins"
        ][
            BINS_KEY_OF[
                out_key
            ]
        ]

        widths = np.diff(
            bins
        )

        c = c / widths
        e = e / widths

    return c, e


# =============================================================================
# QUAL POPULACAO DE Z USAR
# =============================================================================

def z_norm_key(out_key):

    if out_key.endswith(
        "_cz10"
    ):

        return "ptz_cz10"

    if out_key.endswith(
        "_cz2"
    ):

        return "ptz_cz2"

    return "ptz_incl"


# =============================================================================
# PURE MPI
# =============================================================================

def pure_mpi(
    out_key,
    discrete,
):

    """
    Calcula:

        R_on,i  = ON_i  / N_Z,on
        R_off,i = OFF_i / N_Z,off

        P_i = R_on,i - R_off,i

    Para observaveis continuas:

        I = sum_i P_i Delta_i

        q_i = P_i / (I Delta_i)

    e propaga:

        Cov(q) = J Cov(P) J^T

    Retorna:

        pure_raw_sumw
        pure_raw_error
        pure_integral
        pure_sumw
        pure_error
        pure_cov
    """

    # -------------------------------------------------------------------------
    # pT(Z): nao ha pure MPI
    # -------------------------------------------------------------------------

    if out_key.startswith(
        "ptz_"
    ):

        return None

    zk = z_norm_key(
        out_key
    )

    on = merged["on"]
    off = merged["off"]

    nz_on = float(
        on[
            f"{zk}_norm"
        ][0]
    )

    nz_off = float(
        off[
            f"{zk}_norm"
        ][0]
    )

    if (
        nz_on <= 0.0
        or nz_off <= 0.0
    ):

        return None

    # -------------------------------------------------------------------------
    # ON / OFF
    # -------------------------------------------------------------------------

    on_sw = on[
        f"{out_key}_sumw"
    ]

    off_sw = off[
        f"{out_key}_sumw"
    ]

    on_sw2 = on[
        f"{out_key}_sumw2"
    ]

    off_sw2 = off[
        f"{out_key}_sumw2"
    ]

    r_on = (
        on_sw
        / nz_on
    )

    r_off = (
        off_sw
        / nz_off
    )

    var_on = (
        np.maximum(
            on_sw2,
            0.0,
        )
        / nz_on**2
    )

    var_off = (
        np.maximum(
            off_sw2,
            0.0,
        )
        / nz_off**2
    )

    # -------------------------------------------------------------------------
    # PURE RAW
    # -------------------------------------------------------------------------

    pure_raw = (
        r_on
        - r_off
    )

    pure_raw_var = (
        var_on
        + var_off
    )

    pure_raw_error = np.sqrt(
        np.maximum(
            pure_raw_var,
            0.0,
        )
    )

    # -------------------------------------------------------------------------
    # NJETS
    #
    # Nao normalizar para area 1.
    # -------------------------------------------------------------------------

    if discrete:

        pure_cov = np.diag(
            pure_raw_var
        )

        return {

            "pure_raw_sumw":
                pure_raw,

            "pure_raw_error":
                pure_raw_error,

            "pure_integral":
                np.sum(
                    pure_raw
                ),

            "pure_sumw":
                pure_raw.copy(),

            "pure_error":
                pure_raw_error.copy(),

            "pure_cov":
                pure_cov,
        }

    # -------------------------------------------------------------------------
    # BINS / WIDTHS
    # -------------------------------------------------------------------------

    bins = on[
        "bins"
    ][
        BINS_KEY_OF[
            out_key
        ]
    ]

    widths = np.diff(
        bins
    )

    # -------------------------------------------------------------------------
    # INTEGRAL DO PURE RAW
    # -------------------------------------------------------------------------

    pure_integral = np.sum(
        pure_raw
        * widths
    )

    if not np.isfinite(
        pure_integral
    ):

        print(
            f"  [aviso] {out_key}: "
            f"integral nao finita; "
            f"pure omitido"
        )

        return None

    if pure_integral <= 0.0:

        print(
            f"  [aviso] {out_key}: "
            f"integral de (on-off) <= 0 "
            f"({pure_integral:.3e}); "
            f"pure omitido"
        )

        return None

    # -------------------------------------------------------------------------
    # COVARIANCIA RAW
    #
    # Aqui ON e OFF sao tratados como amostras independentes.
    #
    # Cov(P_i,P_j) = delta_ij Var(P_i)
    #
    # A correlacao entre bins sera introduzida pela normalizacao.
    # -------------------------------------------------------------------------

    cov_raw = np.diag(
        pure_raw_var
    )

    # -------------------------------------------------------------------------
    # JACOBIANO DA NORMALIZACAO
    #
    # q_i = P_i / (I Delta_i)
    #
    # I = sum_j P_j Delta_j
    #
    # dq_i/dP_j =
    #
    #   delta_ij / (I Delta_i)
    #
    #   - P_i Delta_j / (I^2 Delta_i)
    # -------------------------------------------------------------------------

    nbin = len(
        pure_raw
    )

    jac = np.zeros(
        (nbin, nbin),
        dtype=float,
    )

    inv_I = (
        1.0
        / pure_integral
    )

    for i in range(nbin):

        for j in range(nbin):

            direct = (
                (1.0 if i == j else 0.0)
                * inv_I
                / widths[i]
            )

            normalization = (
                pure_raw[i]
                * widths[j]
                * inv_I**2
                / widths[i]
            )

            jac[i, j] = (
                direct
                - normalization
            )

    # -------------------------------------------------------------------------
    # COVARIANCIA NORMALIZADA
    # -------------------------------------------------------------------------

    pure_cov = (
        jac
        @ cov_raw
        @ jac.T
    )

    # Remove pequenas assimetrias numericas.
    pure_cov = 0.5 * (
        pure_cov
        + pure_cov.T
    )

    pure_var = np.diag(
        pure_cov
    )

    pure_var = np.maximum(
        pure_var,
        0.0,
    )

    pure_error = np.sqrt(
        pure_var
    )

    # -------------------------------------------------------------------------
    # PURE FINAL
    # -------------------------------------------------------------------------

    pure = (
        pure_raw
        / pure_integral
        / widths
    )

    return {

        # Antes da normalizacao.
        "pure_raw_sumw":
            pure_raw,

        "pure_raw_error":
            pure_raw_error,

        "pure_integral":
            pure_integral,

        # Depois da normalizacao.
        "pure_sumw":
            pure,

        "pure_error":
            pure_error,

        # Covariancia completa.
        "pure_cov":
            pure_cov,
    }


# =============================================================================
# RAZAO
# =============================================================================

def ratio(
    a,
    ea,
    b,
    eb,
):

    """
    Calcula a/b com propagacao de erro em quadratura.

    Nota:
      este painel e apenas visualizacao.
      Nao e uma matriz de covariancia para um fit final.
    """

    a = np.asarray(
        a,
        dtype=float,
    )

    ea = np.asarray(
        ea,
        dtype=float,
    )

    b = np.asarray(
        b,
        dtype=float,
    )

    eb = np.asarray(
        eb,
        dtype=float,
    )

    ok = (
        np.isfinite(a)
        & np.isfinite(ea)
        & np.isfinite(b)
        & np.isfinite(eb)
        & (a > 0.0)
        & (b > 0.0)
    )

    r = np.full(
        a.shape,
        np.nan,
    )

    er = np.full(
        a.shape,
        np.nan,
    )

    r[ok] = (
        a[ok]
        / b[ok]
    )

    er[ok] = (
        r[ok]
        * np.sqrt(
            (ea[ok] / a[ok])**2
            + (eb[ok] / b[ok])**2
        )
    )

    return r, er


def pos(c):

    """
    Remove valores <=0 para plots em escala log.
    """

    return np.where(
        c > 0.0,
        c,
        np.nan,
    )


# =============================================================================
# SALVAR RESULTADO MERGED
# =============================================================================

save_merged = {

    "plot_title":
        np.array([
            PLOT_TITLE
        ]),
}


# Salva tambem os histogramas merged ON/OFF/MIX.
for lab in LABELS:

    m = merged[lab]

    for k, v in m.items():

        if k == "bins":
            continue

        save_merged[
            f"{lab}_{k}"
        ] = v


for bkey, bval in merged["off"]["bins"].items():
    save_merged[bkey] = bval

# Calcula e salva todas as informacoes do pure.
for (
    out_key,
    bins_key,
    xlabel,
    discrete,
    xlim_hi,
) in PLOTS:

    pure = pure_mpi(
        out_key,
        discrete,
    )

    if pure is None:
        continue

    save_merged[
        f"{out_key}_pure_raw_sumw"
    ] = pure[
        "pure_raw_sumw"
    ]

    save_merged[
        f"{out_key}_pure_raw_error"
    ] = pure[
        "pure_raw_error"
    ]

    save_merged[
        f"{out_key}_pure_integral"
    ] = np.array([
        pure[
            "pure_integral"
        ]
    ])

    save_merged[
        f"{out_key}_pure_sumw"
    ] = pure[
        "pure_sumw"
    ]

    save_merged[
        f"{out_key}_pure_error"
    ] = pure[
        "pure_error"
    ]

    save_merged[
        f"{out_key}_pure_cov"
    ] = pure[
        "pure_cov"
    ]


save_path = os.path.join(
    NPZ_DIR,
    "merged_onoffmix.npz",
)


np.savez(
    save_path,
    **save_merged,
)


print(
    f"\nMerged data saved: "
    f"{save_path}"
)


# =============================================================================
# PLOTS
# =============================================================================

for (
    out_key,
    bins_key,
    xlabel,
    discrete,
    xlim_hi,
) in PLOTS:

    bins = merged[
        "off"
    ][
        "bins"
    ][
        bins_key
    ]

    centers = 0.5 * (
        bins[:-1]
        + bins[1:]
    )

    # -------------------------------------------------------------------------
    # ON / OFF / MIX
    # -------------------------------------------------------------------------

    hists = {
        lab:
            get_hist(
                merged[lab],
                out_key,
                discrete,
            )
        for lab in LABELS
    }

    # -------------------------------------------------------------------------
    # PURE
    # -------------------------------------------------------------------------

    pure_data = pure_mpi(
        out_key,
        discrete,
    )

    if pure_data is not None:

        hists["pure_raw"] = (
            pure_data[
                "pure_raw_sumw"
            ],
            pure_data[
                "pure_raw_error"
            ],
        )

    #para comparação de forma
    #if pure_data is not None:

     #   hists["pure"] = (
      #      pure_data[
       #         "pure_sumw"
        #    ],
         #   pure_data[
          #      "pure_error"
           # ],
        #)

    # -------------------------------------------------------------------------
    # FIGURE
    # -------------------------------------------------------------------------

    fig, (
        ax,
        axr,
        axc,
    ) = plt.subplots(

        3,
        1,

        figsize=(
            7.5,
            9.5,
        ),

        sharex=True,

        gridspec_kw={
            "height_ratios": [
                3,
                1,
                1,
            ]
        },

        constrained_layout=True,
    )

    # =====================================================================
    # PAINEL PRINCIPAL
    # =====================================================================

    labs_to_plot = (
        LABELS
        + (
            ["pure_raw"]
            if pure_data is not None
            else []
        )
    )

    for lab in labs_to_plot:

        color, fmt, name = STYLES[
            lab
        ]

        c, e = hists[
            lab
        ]

        if lab == "pure_raw":
            label = name
            #if discrete:

                #label = (
                    #name
                    #+ " [por Z]"
                #)

            #else:

                #label = (
                    #name
                    #+ " [forma, area=1]"
                #)

        else:

            n_ev = float(
                merged[lab][
                    f"{out_key}_norm"
                ][0]
            )

            label = (
                f"{name} "
                f"(N={n_ev:.0f})"
            )

        cp = pos(c)

        ls = (
            "--"
            if lab == "pure_raw"
            else "-"
        )

        ax.errorbar(

            centers,

            cp,

            yerr=e,

            fmt=fmt,

            color=color,

            ms=4.5,

            capsize=2,

            label=label,

            ls="none",
        )

        ax.step(

            bins,

            np.append(
                cp,
                cp[-1],
            ),

            where="post",

            color=color,

            lw=1.5,

            ls=ls,
        )

    if discrete:

        ax.set_ylabel(
            "dN/N (por Z)"
        )

    else:

        ax.set_ylabel(
            r"$1/N\,dN/dX$"
        )

    # ---------------------------------------------------------------------
    # Escala log
    # ---------------------------------------------------------------------

    if out_key not in {
        "dphijj",
        "dphijj_cz10",
        "dphijj_cz2",
    }:

        off_values = pos(
            hists["off"][0]
        )

        if np.isfinite(
            off_values
        ).any():

            ax.set_yscale(
                "log"
            )

    # ---------------------------------------------------------------------
    # X range
    # ---------------------------------------------------------------------

    ax.set_xlim(

        bins[0],

        (
            xlim_hi
            if xlim_hi is not None
            else bins[-1]
        ),
    )

    # ---------------------------------------------------------------------
    # Titulo comum
    # ---------------------------------------------------------------------

    ax.set_title(
        PLOT_TITLE,
        loc="left",
        fontsize=13,
        pad=10,
    )

    ax.legend(
        frameon=False,
        fontsize=8.5,
    )

    ax.grid(
        True,
        which="both",
        alpha=0.15,
    )

    # =====================================================================
    # TEXTO DOS CORTES
    # =====================================================================

    cut_txt = get_cut_text(
        out_key
    )

    cut_x, cut_y = get_cut_pos(out_key)

    ax.text(

        cut_x,
        cut_y,

        cut_txt,

        transform=ax.transAxes,

        fontsize=8,

        va="bottom",

        ha="left",

        bbox={
            "boxstyle":
                "round,pad=0.3",

            "edgecolor":
                "gray",

            "facecolor":
                "white",

            "alpha":
                0.85,
        },
    )

    # =====================================================================
    # PAINEL 1: RAZAO / OFF
    # =====================================================================

    c_off, e_off = hists[
        "off"
    ]

    top = 2.0

    for lab in (
        ["on", "mix"]
        + (
            ["pure_raw"]
            if pure_data is not None
            else []
        )
    ):

        c, e = hists[
            lab
        ]

        r, er = ratio(

            c,
            e,

            c_off,
            e_off,
        )

        axr.errorbar(

            centers,

            r,

            yerr=er,

            fmt=STYLES[
                lab
            ][1],

            color=STYLES[
                lab
            ][0],

            ms=3.5,

            capsize=2,

            label=f"{lab}/off",
        )

        if np.isfinite(
            r
        ).any():

            top = max(
                top,
                1.3
                * np.nanmax(r),
            )

    axr.axhline(
        1,
        color="k",
        ls="--",
        lw=0.8,
    )

    axr.set_ylim(
        0,
        min(
            top,
            10.0,
        ),
    )

    axr.set_ylabel(
        "ratio to off"
    )

    axr.legend(
        frameon=False,
        fontsize=8,
        ncol=3,
    )

    axr.grid(
        True,
        alpha=0.3,
    )

    # =====================================================================
    # PAINEL 2: CLOSURE MIX / PURE
    # =====================================================================

    if pure_data is not None:

        c_mx, e_mx = hists[
            "mix"
        ]

        c_pu, e_pu = hists[
            "pure_raw"
        ]

        r, er = ratio(

            c_mx,
            e_mx,

            c_pu,
            e_pu,
        )

        axc.errorbar(

            centers,

            r,

            yerr=er,

            fmt="s",

            color=STYLES[
                "mix"
            ][0],

            ms=3.5,

            capsize=2,
        )

        # -----------------------------------------------------------------
        # NJETS
        # -----------------------------------------------------------------

        if discrete:

            sel = (

                (centers >= 0.9)

                & np.isfinite(r)

                & (r > 0.0)
            )

            if sel.any():

                inv_k = np.nanmedian(
                    r[sel]
                )

                axc.axhline(

                    inv_k,

                    color="gray",

                    ls=":",

                    lw=1,

                    label=(
                        rf"mediana($n\geq1$): "
                        rf"mix/pure={inv_k:.3f}"
                        rf"  "
                        rf"($\kappa$={1/inv_k:.2f})"
                    ),
                )

                axc.legend(
                    frameon=False,
                    fontsize=8,
                    loc="upper right",
                )

                print(
                    f"  {out_key}: "
                    f"kappa(n) = pure/mix = "
                    +
                    ", ".join(

                        f"n={int(round(x))}: "
                        f"{1/v:.2f}"

                        for x, v in zip(
                            centers[sel],
                            r[sel],
                        )
                    )
                )

            axc.set_ylabel(
                r"mix / pure  (=1/$\kappa$)"
            )

        # -----------------------------------------------------------------
        # OBSERVAVEIS DE FORMA
        # -----------------------------------------------------------------

        else:

            axc.axhline(

                1,

                color="k",

                ls="--",

                lw=0.8,
            )

            axc.set_ylabel(
                "mix / (on-off)"
            )

        if np.isfinite(
            r
        ).any():

            axc.set_ylim(

                0,

                min(

                    max(
                        2.0,
                        1.3
                        * np.nanmax(r),
                    ),

                    6.0,
                ),
            )

    else:

        axc.text(

            0.5,
            0.5,

            "sem (on-off) "
            "para este observavel",

            transform=axc.transAxes,

            ha="center",

            va="center",

            fontsize=9,

            color="gray",
        )

        axc.set_ylabel(
            "mix / (on-off)"
        )

    # -------------------------------------------------------------------------
    # X axis
    # -------------------------------------------------------------------------

    axc.set_xlabel(
        xlabel
    )

    axc.grid(
        True,
        alpha=0.3,
    )

    if out_key in PI_OBS:

        set_pi_ticks(
            axc
        )

    # -------------------------------------------------------------------------
    # SAVE
    # -------------------------------------------------------------------------

    fname = os.path.join(

        PLOT_DIR,

        f"ONOFFMIX_{out_key}.png",
    )


    fig.savefig(

        fname,

        dpi=180,

        bbox_inches="tight",
    )

    plt.close(fig)

    print(
        f"Saved: {fname}"
    )


print(
    f"\nTodos os "
    f"{len(PLOTS)} plots "
    f"foram gerados."
)
