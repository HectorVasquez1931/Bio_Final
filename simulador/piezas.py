"""Catálogo de piezas (cajas) y cálculo de orientaciones.

Una pieza se representa como un conjunto de vóxeles (cubos unitarios) con
coordenadas enteras (x, y, z). Esto permite modelar tanto cajas rectangulares
(cuboides) como piezas tipo Tetris (polycubos en forma de L, T, S, ...).

Para cada pieza se precalculan sus orientaciones válidas. Cada orientación
guarda, por cada columna (x, y) que ocupa, el desplazamiento inferior y
superior; con eso la caída de la pieza se calcula en O(columnas) sin recorrer
el volumen completo.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from itertools import permutations, product

import numpy as np

# Modos de rotación disponibles en la simulación.
ROT_NINGUNA = "ninguna"        # la pieza se coloca tal cual
ROT_HORIZONTAL = "horizontal"  # solo giros sobre el eje vertical ("este lado arriba")
ROT_TODAS = "todas"            # las 24 rotaciones de un cubo
MODOS_ROTACION = (ROT_NINGUNA, ROT_HORIZONTAL, ROT_TODAS)


@dataclass(frozen=True)
class Orientacion:
    """Una orientación concreta de una pieza, normalizada al origen."""

    celdas: np.ndarray        # (k, 3) coordenadas de los vóxeles
    dims: tuple[int, int, int]  # (dx, dy, dz) caja envolvente
    col_x: np.ndarray         # (c,) columnas ocupadas
    col_y: np.ndarray
    fondo: np.ndarray         # (c,) z mínima de la pieza en cada columna
    tope: np.ndarray          # (c,) z máxima + 1 en cada columna
    huecos_internos: int      # celdas vacías dentro de columnas de la pieza
    vecinos_lat: np.ndarray   # (m, 3) celdas laterales adyacentes (fuera de la pieza)

    @property
    def volumen(self) -> int:
        return len(self.celdas)


@dataclass(frozen=True)
class TipoPieza:
    """Forma predeterminada del catálogo."""

    nombre: str
    voxeles: tuple[tuple[int, int, int], ...]
    color: str
    descripcion: str = ""

    @property
    def volumen(self) -> int:
        return len(self.voxeles)

    @property
    def dims(self) -> tuple[int, int, int]:
        a = np.array(self.voxeles)
        return tuple(int(v) for v in (a.max(axis=0) - a.min(axis=0) + 1))

    def orientaciones(self, modo: str) -> tuple[Orientacion, ...]:
        return _orientaciones(self.voxeles, modo)


# ---------------------------------------------------------------------------
# Rotaciones
# ---------------------------------------------------------------------------

def _matrices_rotacion() -> list[np.ndarray]:
    """Las 24 matrices de rotación propias del cubo (det = +1)."""
    mats = []
    for perm in permutations(range(3)):
        for signos in product((1, -1), repeat=3):
            m = np.zeros((3, 3), dtype=int)
            for fila, (col, s) in enumerate(zip(perm, signos)):
                m[fila, col] = s
            if round(np.linalg.det(m)) == 1:
                mats.append(m)
    return mats


_ROT_TODAS = _matrices_rotacion()
# Rotaciones que dejan fijo el eje z (giros de 0, 90, 180, 270 grados).
_ROT_Z = [m for m in _ROT_TODAS if m[2, 2] == 1]


def _normalizar(celdas: np.ndarray) -> np.ndarray:
    celdas = celdas - celdas.min(axis=0)
    orden = np.lexsort((celdas[:, 2], celdas[:, 1], celdas[:, 0]))
    return celdas[orden]


def _construir(celdas: np.ndarray) -> Orientacion:
    dims = tuple(int(v) for v in celdas.max(axis=0) + 1)
    columnas: dict[tuple[int, int], list[int]] = {}
    for x, y, z in celdas:
        columnas.setdefault((int(x), int(y)), []).append(int(z))
    claves = sorted(columnas)
    col_x = np.array([c[0] for c in claves], dtype=np.int64)
    col_y = np.array([c[1] for c in claves], dtype=np.int64)
    fondo = np.array([min(columnas[c]) for c in claves], dtype=np.int64)
    tope = np.array([max(columnas[c]) + 1 for c in claves], dtype=np.int64)
    huecos = int(sum((tope - fondo)) - len(celdas))

    ocupadas = {tuple(int(v) for v in c) for c in celdas}
    vecinos = set()
    for x, y, z in ocupadas:
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            v = (x + dx, y + dy, z)
            if v not in ocupadas:
                vecinos.add(v)
    vecinos_lat = np.array(sorted(vecinos), dtype=np.int64).reshape(-1, 3)
    return Orientacion(celdas, dims, col_x, col_y, fondo, tope, huecos, vecinos_lat)


@lru_cache(maxsize=None)
def _orientaciones(voxeles: tuple, modo: str) -> tuple[Orientacion, ...]:
    base = np.array(voxeles, dtype=np.int64)
    if modo == ROT_NINGUNA:
        mats = [np.eye(3, dtype=int)]
    elif modo == ROT_HORIZONTAL:
        mats = _ROT_Z
    elif modo == ROT_TODAS:
        mats = _ROT_TODAS
    else:
        raise ValueError(f"Modo de rotación desconocido: {modo}")
    vistas, resultado = set(), []
    for m in mats:
        celdas = _normalizar(base @ m.T)
        clave = celdas.tobytes()
        if clave not in vistas:
            vistas.add(clave)
            resultado.append(_construir(celdas))
    return tuple(resultado)


# ---------------------------------------------------------------------------
# Catálogo predeterminado (Factory de formas)
# ---------------------------------------------------------------------------

def cuboide(l: int, w: int, h: int) -> tuple[tuple[int, int, int], ...]:
    return tuple((x, y, z) for x in range(l) for y in range(w) for z in range(h))


def _crear_catalogo() -> dict[str, TipoPieza]:
    tipos = [
        TipoPieza("Cubo 1x1x1", cuboide(1, 1, 1), "#4E79A7", "Caja pequeña"),
        TipoPieza("Caja 2x1x1", cuboide(2, 1, 1), "#F28E2B", "Caja alargada"),
        TipoPieza("Caja 3x1x1", cuboide(3, 1, 1), "#E15759", "Caja larga"),
        TipoPieza("Caja 2x2x1", cuboide(2, 2, 1), "#76B7B2", "Caja plana"),
        TipoPieza("Caja 3x2x1", cuboide(3, 2, 1), "#59A14F", "Caja plana grande"),
        TipoPieza("Caja 2x2x2", cuboide(2, 2, 2), "#EDC948", "Caja cúbica grande"),
        TipoPieza("Pieza L", ((0, 0, 0), (1, 0, 0), (2, 0, 0), (2, 1, 0)), "#B07AA1", "Tetracubo L"),
        TipoPieza("Pieza T", ((0, 0, 0), (1, 0, 0), (2, 0, 0), (1, 1, 0)), "#FF9DA7", "Tetracubo T"),
        TipoPieza("Pieza S", ((0, 0, 0), (1, 0, 0), (1, 1, 0), (2, 1, 0)), "#9C755F", "Tetracubo S"),
        TipoPieza("Esquina 3D", ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)), "#BAB0AC", "Tetracubo trípode"),
    ]
    return {t.nombre: t for t in tipos}


CATALOGO: dict[str, TipoPieza] = _crear_catalogo()


def obtener_tipo(nombre: str) -> TipoPieza:
    try:
        return CATALOGO[nombre]
    except KeyError as e:
        raise KeyError(f"La forma '{nombre}' no existe en el catálogo") from e


@dataclass
class Item:
    """Una caja concreta que llega para ser acomodada."""

    tipo: TipoPieza
    peso: float = 1.0
    fragil: bool = False
    mantener_vertical: bool = False
    meta: dict = field(default_factory=dict)

    def orientaciones(self, modo: str) -> tuple[Orientacion, ...]:
        if self.mantener_vertical and modo == ROT_TODAS:
            modo = ROT_HORIZONTAL
        return self.tipo.orientaciones(modo)
