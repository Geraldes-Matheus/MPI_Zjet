"""Estilos padrão de visualização científica (PRL / dissertação)."""

from __future__ import annotations

from typing import Any

PRL_PURPLE = "#6a1b7a"
DEFAULT_DPI = 170
PAPER_DPI = 200


def apply_prl_axes_style(ax: Any) -> None:
    """Aplica formatação padrão de eixos no estilo Physical Review Letters."""
    ax.minorticks_on()
    ax.tick_params(which="both", direction="in", top=True, right=True, labelsize=15)
    ax.tick_params(which="major", length=7, width=1.2)
    ax.tick_params(which="minor", length=3.5)
    ax.grid(True, which="major", ls=":", color="0.65", lw=0.9)
