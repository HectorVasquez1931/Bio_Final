"""Comparación del mejor individuo contra las líneas base (semillas de prueba)."""
from __future__ import annotations

import numpy as np

from simulador.politicas import (PESOS_POR_DEFECTO, PoliticaAleatoria, PoliticaBLB,
                                 PoliticaHeuristica)

from .aptitud import FuncionAptitud


def comparar(funcion: FuncionAptitud, mejor: np.ndarray, semillas_prueba: list[int]) -> dict:
    """Evalúa GA vs líneas base con semillas que el GA nunca vio durante el entrenamiento."""
    politicas = {
        "GA (mejor individuo)": PoliticaHeuristica(mejor),
        "Heurística por defecto": PoliticaHeuristica(PESOS_POR_DEFECTO),
        "Más abajo-fondo-izquierda": PoliticaBLB(),
        "Aleatoria": PoliticaAleatoria(),
    }
    return {n: funcion.detalle_politica(p, semillas_prueba) for n, p in politicas.items()}


def tabla_texto(tabla: dict) -> str:
    enc = f"{'Política':28s} {'Aptitud':>8s} {'Utiliz.':>8s} {'Huecos':>7s} {'Pes/lig':>8s} {'CG z':>6s} {'Rech.':>6s}"
    lineas = [enc, "-" * len(enc)]
    for n, m in tabla.items():
        lineas.append(f"{n:28s} {m['aptitud']:8.4f} {m['utilizacion']:8.1%} {m['huecos_rel']:7.1%} "
                      f"{m['pesado_sobre_ligero']:8.1f} {m['altura_cg_rel']:6.2f} {m['rechazadas']:6.1f}")
    return "\n".join(lineas)
