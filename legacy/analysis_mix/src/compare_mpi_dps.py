#!/usr/bin/env python3

"""
compare_mpi_dps.py

Compara:

    MIX = template DPS independente

contra:

    PURE MPI = ON - OFF do PYTHIA

Definicoes
----------

Para cada observavel continuo:

    R_ON(x)  = (1/NZ_ON)  dN_ON/dx
    R_OFF(x) = (1/NZ_OFF) dN_OFF/dx

    P_MPI(x) = R_ON(x) - R_OFF(x)

A forma MPI normalizada e:

    T_MPI(x) = P_MPI(x) / integral(P_MPI dx)

O MIX e normalizado para:

    integral(T_DPS dx) = 1

Comparacao principal:

    T_MPI(x) vs T_DPS(x)

Residual:

    Delta(x) = T_MPI(x) - T_DPS(x)

IMPORTANTE
----------

Delta(x) NAO e um template de 3HS.

Ele contem qualquer diferenca entre o MPI completo
do PYTHIA e o modelo DPS independente.

Uso:

    python3 compare_mpi_dps.py <merged_onoffmix.npz> <output_dir>
"""

import sys
import os

import numpy as np

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt


# =============================================================================
# ARGUMENTOS
# =============================================================================

if len(sys.argv) != 3:
    print(
        "Uso:"
        "\n  python3 compare_mpi_dps.py "
        "<merged_onoffmix.npz> <output_dir>"
    )
    sys.exit(1)


INPUT = sys.argv[1]
OUTDIR = sys.argv[2]

os.makedirs(
    OUTDIR,
    exist_ok=True,
)


# =============================================================================
# CONFIGURACAO
# =============================================================================

TITLE = (
    r"Work in Progress    "
    r"$pp \rightarrow Z + \mathrm{jets}$    "
    r"$\sqrt{s}=13$ TeV"
)

BASE_CUTS = (
    r"$60 < m_{\mu\mu} < 120$ GeV"
    "\n"
    r"$p_T^\mu > 20$ GeV, "
    r"$|\eta^\mu| < 2.5$"
    "\n"
    r"Anti-$k_t$, $R=0.5$ (charged), "
    r"$p_T^{\rm jet}>20$ GeV, "
    r"$|\eta^{\rm jet}|<2.0$"
)

OBS = {

    "dptrel": {
        "bins": "bins_dptrel",
        "xlabel": r"$\Delta p_T^{\rm rel}(j_1,j_2)$",
    },

    "dptrel_cz10": {
        "bins": "bins_dptrel",
        "xlabel": r"$\Delta p_T^{\rm rel}(j_1,j_2)$",
        "cut": r"$p_T^Z<10$ GeV",
    },

    "dptrel_cz2": {
        "bins": "bins_dptrel",
        "xlabel": r"$\Delta p_T^{\rm rel}(j_1,j_2)$",
        "cut": r"$p_T^Z<2$ GeV",
    },

    "ds": {
        "bins": "bins_ds",
        "xlabel": r"$\Delta S(Z,\mathrm{dijet})$ [rad]",
    },

    "ds_cz10": {
        "bins": "bins_ds",
        "xlabel": r"$\Delta S(Z,\mathrm{dijet})$ [rad]",
        "cut": r"$p_T^Z<10$ GeV",
    },

    "ds_cz2": {
        "bins": "bins_ds",
        "xlabel": r"$\Delta S(Z,\mathrm{dijet})$ [rad]",
        "cut": r"$p_T^Z<2$ GeV",
    },

    "ptj1_incl": {
        "bins": "bins_ptj1",
        "xlabel": r"$p_T(j_1)$ [GeV]",
    },

    "ptj1_cz10": {
        "bins": "bins_ptj1",
        "xlabel": r"$p_T(j_1)$ [GeV]",
        "cut": r"$p_T^Z<10$ GeV",
    },

    "ptj1_cz2": {
        "bins": "bins_ptj1",
        "xlabel": r"$p_T(j_1)$ [GeV]",
        "cut": r"$p_T^Z<2$ GeV",
    },

    "ptj2_incl": {
        "bins": "bins_ptj2",
        "xlabel": r"$p_T(j_2)$ [GeV]",
    },

    "ptj2_cz10": {
        "bins": "bins_ptj2",
        "xlabel": r"$p_T(j_2)$ [GeV]",
        "cut": r"$p_T^Z<10$ GeV",
    },

    "ptj2_cz2": {
        "bins": "bins_ptj2",
        "xlabel": r"$p_T(j_2)$ [GeV]",
        "cut": r"$p_T^Z<2$ GeV",
    },

    "dphijj": {
        "bins": "bins_dphijj",
        "xlabel": r"$\Delta\phi(j_1,j_2)$ [rad]",
    },

    "dphijj_cz10": {
        "bins": "bins_dphijj_cz10",
        "xlabel": r"$\Delta\phi(j_1,j_2)$ [rad]",
        "cut": r"$p_T^Z<10$ GeV",
    },

    "dphijj_cz2": {
        "bins": "bins_dphijj_cz2",
        "xlabel": r"$\Delta\phi(j_1,j_2)$ [rad]",
        "cut": r"$p_T^Z<2$ GeV",
    },

    "ptjj": {
        "bins": "bins_ptjj",
        "xlabel": r"$p_T(JJ)$ [GeV]",
    },
}


# =============================================================================
# FUNCOES
# =============================================================================

def load_density(data, prefix, key):
    """
    Recupera uma distribuicao normalizada por N_Z
    e converte para densidade por unidade de x.
    """

    sw = np.asarray(
        data[f"{prefix}_{key}_sumw"],
        dtype=float,
    )

    sw2 = np.asarray(
        data[f"{prefix}_{key}_sumw2"],
        dtype=float,
    )

    norm = float(
        np.asarray(
            data[f"{prefix}_{key}_norm"],
            dtype=float,
        ).ravel()[0]
    )

    bins = np.asarray(
        data[OBS[key]["bins"]],
        dtype=float,
    )

    widths = np.diff(bins)

    if norm <= 0:
        raise RuntimeError(
            f"Norm <= 0 para {prefix}/{key}: {norm}"
        )

    if len(sw) != len(widths):
        raise RuntimeError(
            f"Numero de bins inconsistente para {prefix}/{key}: "
            f"len(sumw)={len(sw)}, len(widths)={len(widths)}"
        )

    if len(sw2) != len(sw):
        raise RuntimeError(
            f"sumw2 inconsistente para {prefix}/{key}"
        )

    if np.any(widths <= 0):
        raise RuntimeError(
            f"Larguras de bins invalidas para {key}"
        )

    density = (
        sw
        / norm
        / widths
    )

    error = (
        np.sqrt(
            np.maximum(sw2, 0.0)
        )
        / norm
        / widths
    )

    return density, error, bins


def normalize_shape(density, bins):
    """
    Normaliza uma densidade para area 1.

        shape = density / integral(density dx)

    Retorna:

        shape, integral
    """

    widths = np.diff(bins)

    integral = np.sum(
        density * widths
    )

    if not np.isfinite(integral):
        raise RuntimeError(
            "Integral nao finita."
        )

    if integral <= 0:
        raise RuntimeError(
            f"Integral <= 0: {integral}"
        )

    shape = density / integral

    return shape, integral


def pure_shape(data, key):
    """
    Constroi a forma MPI:

        P = ON - OFF

    e normaliza para area 1.

    O resultado e uma densidade.
    """

    on, onerr, bins = load_density(
        data,
        "on",
        key,
    )

    off, offerr, _ = load_density(
        data,
        "off",
        key,
    )

    # -------------------------------------------------------------------------
    # MPI puro = ON - OFF
    # -------------------------------------------------------------------------

    raw = on - off

    # Erro estatistico diagonal aproximado para ON - OFF.
    #
    # Se ON e OFF forem estatisticamente independentes:
    #
    #   sigma^2(ON-OFF) = sigma^2(ON) + sigma^2(OFF)
    #
    rawerr = np.sqrt(
        onerr**2 + offerr**2
    )

    # -------------------------------------------------------------------------
    # Normalizacao
    # -------------------------------------------------------------------------

    shape, integral = normalize_shape(
        raw,
        bins,
    )

    # -------------------------------------------------------------------------
    # Propagacao aproximada do erro da normalizacao.
    #
    # Aqui tratamos a integral como uma quantidade com incerteza.
    #
    # Para um tratamento rigoroso, seria necessario manter a matriz
    # de covariancia entre os bins.
    # -------------------------------------------------------------------------

    widths = np.diff(bins)

    integral_error = np.sqrt(
        np.sum(
            (rawerr * widths)**2
        )
    )

    if integral > 0 and integral_error > 0:
        relative_norm_error = (
            integral_error / integral
        )

        shapeerr = shape * np.sqrt(
            (
                rawerr
                / np.maximum(
                    np.abs(raw),
                    1e-30,
                )
            )**2
            +
            relative_norm_error**2
        )

    else:
        shapeerr = np.zeros_like(
            shape
        )

    return (
        shape,
        shapeerr,
        raw,
        integral,
        bins,
    )


def mix_shape(data, key):
    """
    Recupera a forma MIX.

    O merge fornece a densidade normalizada por populacao.
    Normalizamos novamente explicitamente para garantir:

        integral = 1

    Retorna:

        shape, erro, bins
    """

    mix, mixerr, bins = load_density(
        data,
        "mix",
        key,
    )

    shape, integral = normalize_shape(
        mix,
        bins,
    )

    # -------------------------------------------------------------------------
    # Erro aproximado da normalizacao
    # -------------------------------------------------------------------------

    widths = np.diff(bins)

    integral_error = np.sqrt(
        np.sum(
            (mixerr * widths)**2
        )
    )

    if integral > 0 and integral_error > 0:
        relative_norm_error = (
            integral_error / integral
        )

        shapeerr = shape * np.sqrt(
            (
                mixerr
                / np.maximum(
                    np.abs(mix),
                    1e-30,
                )
            )**2
            +
            relative_norm_error**2
        )

    else:
        shapeerr = np.zeros_like(
            shape
        )

    return (
        shape,
        shapeerr,
        bins,
    )


def chi2_diagonal(a, ea, b, eb):
    """
    Chi2 simples usando apenas variancias diagonais.

    NAO e o teste final para um fit.

    Serve como diagnostico inicial.

    Como as distribuicoes sao normalizadas para area 1,
    os bins possuem correlacoes. Portanto este chi2
    ignora a matriz de covariancia.
    """

    var = (
        ea**2
        + eb**2
    )

    ok = (
        np.isfinite(a)
        & np.isfinite(b)
        & np.isfinite(ea)
        & np.isfinite(eb)
        & np.isfinite(var)
        & (var > 0)
    )

    if not np.any(ok):
        return np.nan, 0

    chi2 = np.sum(
        (
            a[ok] - b[ok]
        )**2
        / var[ok]
    )

    ndf = int(
        np.count_nonzero(ok)
    )

    return chi2, ndf


# =============================================================================
# CARREGA
# =============================================================================

print(
    f"Lendo: {INPUT}"
)

data = np.load(
    INPUT
)


# =============================================================================
# RESULTADOS
# =============================================================================

summary = []


# =============================================================================
# LOOP PRINCIPAL
# =============================================================================

for key, spec in OBS.items():

    print(
        f"\nProcessando {key}"
    )

    try:

        (
            pure,
            pureerr_calc,
            raw,
            raw_integral,
            bins,
        ) = pure_shape(
            data,
            key,
        )

        mix, mixerr, _ = mix_shape(
            data,
            key,
        )

    except Exception as exc:

        print(
            f"  [SKIP] {exc}"
        )

        continue


    # -------------------------------------------------------------------------
    # Erro estatistico do PURE
    #
    # Se o merge ja salvou pure_error, usamos esse valor.
    #
    # Caso contrario, usamos o erro propagado calculado acima.
    # -------------------------------------------------------------------------

    pureerr_key = (
        f"{key}_pure_error"
    )

    if pureerr_key in data:

        pureerr = np.asarray(
            data[pureerr_key],
            dtype=float,
        )

        if pureerr.shape != pure.shape:
            print(
                f"  [WARN] {pureerr_key} possui shape "
                f"{pureerr.shape}, esperado {pure.shape}."
            )
            print(
                "  Usando erro calculado diretamente de ON/OFF."
            )
            pureerr = pureerr_calc

    else:

        pureerr = pureerr_calc

        print(
            f"  [INFO] {pureerr_key} nao encontrado; "
            "usando erro propagado de ON/OFF."
        )


    # -------------------------------------------------------------------------
    # Residual
    # -------------------------------------------------------------------------

    residual = (
        pure - mix
    )

    residualerr = np.sqrt(
        pureerr**2
        + mixerr**2
    )


    # -------------------------------------------------------------------------
    # CHI2
    # -------------------------------------------------------------------------

    chi2, ndf = chi2_diagonal(
        pure,
        pureerr,
        mix,
        mixerr,
    )

    chi2ndf = (
        chi2 / ndf
        if ndf > 0
        else np.nan
    )


    # -------------------------------------------------------------------------
    # Integrals
    # -------------------------------------------------------------------------

    widths = np.diff(bins)

    area_pure = np.sum(
        pure * widths
    )

    area_mix = np.sum(
        mix * widths
    )


    # -------------------------------------------------------------------------
    # Residual RMS
    #
    # RMS ponderado pela largura dos bins.
    # -------------------------------------------------------------------------

    total_width = np.sum(
        widths
    )

    if total_width > 0:

        rms = np.sqrt(
            np.sum(
                residual**2
                * widths
            )
            / total_width
        )

    else:

        rms = np.nan


    # -------------------------------------------------------------------------
    # SUMMARY
    # -------------------------------------------------------------------------

    summary.append(
        (
            key,
            chi2,
            ndf,
            chi2ndf,
            raw_integral,
            rms,
        )
    )


    # =========================================================================
    # PLOT
    # =========================================================================

    centers = 0.5 * (
        bins[:-1]
        + bins[1:]
    )

    fig, (
        ax,
        axratio,
        axres,
    ) = plt.subplots(
        3,
        1,
        figsize=(7.5, 9.0),
        sharex=True,
        gridspec_kw={
            "height_ratios": [
                3.0,
                1.0,
                1.0,
            ]
        },
        constrained_layout=True,
    )


    # -------------------------------------------------------------------------
    # MAIN
    # -------------------------------------------------------------------------

    ax.step(
        bins,
        np.append(
            pure,
            pure[-1],
        ),
        where="post",
        lw=1.8,
        label="MPI completo: ON $-$ OFF",
    )

    ax.errorbar(
        centers,
        pure,
        yerr=pureerr,
        fmt="o",
        ms=3.5,
        capsize=2,
        label="ON $-$ OFF",
    )

    ax.step(
        bins,
        np.append(
            mix,
            mix[-1],
        ),
        where="post",
        lw=1.8,
        ls="--",
        label="MIX: DPS independente",
    )

    ax.set_ylabel(
        r"$1/N\,dN/dx$"
    )

    ax.set_title(
        TITLE,
        loc="left",
        fontsize=13,
    )


    # -------------------------------------------------------------------------
    # TEXTO DOS CUTS
    # -------------------------------------------------------------------------

    cuttxt = BASE_CUTS

    if "cut" in spec:

        cuttxt += (
            "\n"
            + spec["cut"]
        )

    ax.text(
        0.02,
        0.02,
        cuttxt,
        transform=ax.transAxes,
        fontsize=8,
        va="bottom",
        ha="left",
        bbox={
            "boxstyle": "round,pad=0.3",
            "edgecolor": "gray",
            "facecolor": "white",
            "alpha": 0.85,
        },
    )

    ax.legend(
        frameon=False,
        fontsize=8.5,
    )

    ax.grid(
        True,
        alpha=0.2,
    )


    # -------------------------------------------------------------------------
    # RATIO
    #
    # MPI completo / DPS
    # -------------------------------------------------------------------------

    ratio = np.full_like(
        pure,
        np.nan,
    )

    ratioerr = np.full_like(
        pure,
        np.nan,
    )

    ok = (
        np.isfinite(pure)
        & np.isfinite(mix)
        & np.isfinite(pureerr)
        & np.isfinite(mixerr)
        & (mix != 0)
    )

    ratio[ok] = (
        pure[ok]
        / mix[ok]
    )

    # Propagacao diagonal aproximada:
    #
    # sigma_R/R =
    # sqrt[
    #   (sigma_MPI/MPI)^2
    #   +
    #   (sigma_DPS/DPS)^2
    # ]

    ratioerr[ok] = (
        np.abs(
            ratio[ok]
        )
        * np.sqrt(
            (
                pureerr[ok]
                / np.maximum(
                    np.abs(pure[ok]),
                    1e-30,
                )
            )**2
            +
            (
                mixerr[ok]
                / np.maximum(
                    np.abs(mix[ok]),
                    1e-30,
                )
            )**2
        )
    )

    axratio.errorbar(
        centers,
        ratio,
        yerr=ratioerr,
        fmt="o",
        ms=3.5,
        capsize=2,
    )

    axratio.axhline(
        1.0,
        ls="--",
        lw=0.8,
    )

    axratio.set_ylabel(
        "MPI / DPS"
    )

    axratio.grid(
        True,
        alpha=0.2,
    )


    # -------------------------------------------------------------------------
    # RESIDUAL
    # -------------------------------------------------------------------------

    axres.axhline(
        0.0,
        ls="--",
        lw=0.8,
    )

    axres.errorbar(
        centers,
        residual,
        yerr=residualerr,
        fmt="o",
        ms=3.5,
        capsize=2,
    )

    axres.set_ylabel(
        "MPI $-$ DPS"
    )

    axres.set_xlabel(
        spec["xlabel"]
    )

    axres.grid(
        True,
        alpha=0.2,
    )


    # -------------------------------------------------------------------------
    # X LIMIT
    # -------------------------------------------------------------------------

    if "ptj1" in key:

        if "cz10" in key:
            xmax = 100.0

        elif "cz2" in key:
            xmax = 80.0

        else:
            xmax = bins[-1]

        ax.set_xlim(
            bins[0],
            min(
                bins[-1],
                xmax,
            ),
        )

    elif "ptj2" in key:

        if "cz10" in key:
            xmax = 80.0

        elif "cz2" in key:
            xmax = 60.0

        else:
            xmax = bins[-1]

        ax.set_xlim(
            bins[0],
            min(
                bins[-1],
                xmax,
            ),
        )

    else:

        ax.set_xlim(
            bins[0],
            bins[-1],
        )


    # -------------------------------------------------------------------------
    # SAVE
    # -------------------------------------------------------------------------

    output = os.path.join(
        OUTDIR,
        f"MPI_vs_DPS_{key}.png",
    )

    fig.savefig(
        output,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(fig)


    # -------------------------------------------------------------------------
    # PRINT
    # -------------------------------------------------------------------------

    print(
        f"  area(MPI) = {area_pure:.6f}"
    )

    print(
        f"  area(DPS) = {area_mix:.6f}"
    )

    print(
        f"  raw integral (ON-OFF) = "
        f"{raw_integral:.6g}"
    )

    print(
        f"  chi2/ndf = "
        f"{chi2:.3f}/{ndf}"
        f" = {chi2ndf:.3f}"
    )

    print(
        f"  residual RMS = {rms:.6g}"
    )

    print(
        f"  Saved: {output}"
    )


# =============================================================================
# SUMMARY
# =============================================================================

summary_file = os.path.join(
    OUTDIR,
    "mpi_vs_dps_summary.txt",
)

with open(
    summary_file,
    "w",
) as f:

    f.write(
        "# observable "
        "chi2 ndf chi2_ndf "
        "raw_integral residual_RMS\n"
    )

    for row in summary:

        (
            key,
            chi2,
            ndf,
            chi2ndf,
            integral,
            rms,
        ) = row

        f.write(
            f"{key:20s} "
            f"{chi2:.8g} "
            f"{ndf:d} "
            f"{chi2ndf:.8g} "
            f"{integral:.8g} "
            f"{rms:.8g}\n"
        )


print(
    "\nResumo salvo em:"
)

print(
    summary_file
)

print(
    "\nComparacao concluida."
)
