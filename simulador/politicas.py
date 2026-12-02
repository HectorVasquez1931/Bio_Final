"""Políticas de colocación (patrón Strategy).

Una política recibe todas las colocaciones válidas de la caja actual y elige una.
- PoliticaAleatoria: línea base mínima.
- PoliticaBLB: heurística clásica "más abajo, al fondo, a la izquierda".
- PoliticaHeuristica: suma ponderada de características. Los pesos son el
  cromosoma que optimizará el algoritmo bioinspirado (GA / PSO / ES).
"""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from .contenedor import CARACTERISTICAS, Candidatos, Contenedor
from .piezas import Item

# Pesos ajustados a mano como punto de partida (el GA debe mejorarlos).
PESOS_POR_DEFECTO: dict[str, float] = {
    "altura_tope": -2.0,
    "altura_base": -1.0,
    "huecos_creados": -4.0,
    "soporte": 1.0,
    "contacto_lateral": 1.5,
    "pesado_sobre_ligero": -1.0,
    "momento_peso": -1.0,
    "dist_esquina": -0.2,
    "aumento_altura": -2.0,
}


class Politica(ABC):
    nombre = "política"

    @abstractmethod
    def elegir(self, candidatos: Candidatos, contenedor: Contenedor, item: Item,
               rng: np.random.Generator) -> int:
        """Devuelve el índice del candidato elegido (hay al menos uno)."""


class PoliticaAleatoria(Politica):
    nombre = "Aleatoria"

    def elegir(self, candidatos, contenedor, item, rng):
        return int(rng.integers(len(candidatos)))


class PoliticaBLB(Politica):
    """Bottom-Left-Back: la posición más baja; desempata por y, luego x."""

    nombre = "Más abajo-fondo-izquierda"

    def elegir(self, candidatos, contenedor, item, rng):
        orden = np.lexsort((candidatos.x, candidatos.y, candidatos.z))
        return int(orden[0])


class PoliticaHeuristica(Politica):
    nombre = "Heurística (pesos)"

    def __init__(self, pesos: dict[str, float] | np.ndarray | None = None):
        self.pesos = pesos

    @property
    def pesos(self) -> dict[str, float]:
        return dict(zip(CARACTERISTICAS, self._w.tolist()))

    @pesos.setter
    def pesos(self, valor) -> None:
        if valor is None:
            valor = PESOS_POR_DEFECTO
        if isinstance(valor, dict):
            faltan = set(CARACTERISTICAS) - set(valor)
            if faltan:
                raise ValueError(f"Faltan pesos para: {', '.join(sorted(faltan))}")
            self._w = np.array([float(valor[k]) for k in CARACTERISTICAS])
        else:
            w = np.asarray(valor, dtype=float).ravel()
            if w.size != len(CARACTERISTICAS):
                raise ValueError(f"Se esperaban {len(CARACTERISTICAS)} pesos, llegaron {w.size}")
            self._w = w

    @property
    def vector(self) -> np.ndarray:
        return self._w.copy()

    def puntuaciones(self, candidatos: Candidatos) -> np.ndarray:
        return candidatos.caracteristicas @ self._w

    def elegir(self, candidatos, contenedor, item, rng):
        return int(np.argmax(self.puntuaciones(candidatos)))

    # Persistencia de pesos (para cargar el mejor individuo del GA en la GUI)
    def guardar(self, ruta: str | Path) -> None:
        Path(ruta).write_text(json.dumps(self.pesos, indent=2), encoding="utf-8")

    @classmethod
    def cargar(cls, ruta: str | Path) -> "PoliticaHeuristica":
        return cls(json.loads(Path(ruta).read_text(encoding="utf-8")))


POLITICAS: dict[str, type[Politica]] = {
    PoliticaHeuristica.nombre: PoliticaHeuristica,
    PoliticaBLB.nombre: PoliticaBLB,
    PoliticaAleatoria.nombre: PoliticaAleatoria,
}


def crear_politica(nombre: str, **kwargs) -> Politica:
    return POLITICAS[nombre](**kwargs)
