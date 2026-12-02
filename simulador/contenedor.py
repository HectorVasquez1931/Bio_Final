"""Modelo del área de acomodo: una cuadrícula de vóxeles ancho x profundidad x alto.

Las cajas "caen" verticalmente (como en Tetris): para una orientación y una
posición (x, y) la altura z de descanso queda determinada por el mapa de alturas.
Así, la decisión del agente se reduce a (orientación, x, y).

La generación de candidatos está vectorizada con numpy: para cada orientación
se evalúan de una sola vez todas las posiciones (x, y) posibles.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .piezas import Item, Orientacion

# Nombres de las características que describen cada colocación candidata.
# La política heurística (y después el algoritmo genético) asigna un peso a cada una.
CARACTERISTICAS = (
    "altura_tope",        # z + alto de la pieza, normalizado por la altura del contenedor
    "altura_base",        # z donde descansa la pieza
    "huecos_creados",     # celdas vacías que quedan atrapadas debajo / dentro de la pieza
    "soporte",            # fracción de la base de la pieza que está apoyada
    "contacto_lateral",   # fracción de caras laterales que tocan pared u otra caja
    "pesado_sobre_ligero",# fracción de la base apoyada sobre cajas más ligeras
    "momento_peso",       # peso relativo x altura del centro de la pieza
    "dist_esquina",       # distancia al rincón (0, 0)
    "aumento_altura",     # cuánto crece la altura máxima de la pila
)


@dataclass
class Candidatos:
    """Todas las colocaciones válidas para un item (arreglos paralelos)."""

    orientaciones: tuple[Orientacion, ...]
    idx_orient: np.ndarray
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    soporte: np.ndarray
    caracteristicas: np.ndarray  # (n, len(CARACTERISTICAS))

    def __len__(self) -> int:
        return len(self.x)


@dataclass
class CajaColocada:
    id: int
    item: Item
    orientacion: Orientacion
    x: int
    y: int
    z: int

    @property
    def celdas(self) -> np.ndarray:
        return self.orientacion.celdas + np.array([self.x, self.y, self.z])


class Contenedor:
    def __init__(self, ancho: int, profundidad: int, alto: int):
        self.W, self.D, self.H = ancho, profundidad, alto
        self.ocupacion = np.zeros((ancho, profundidad, alto), dtype=np.int32)  # 0 = vacío
        self.altura = np.zeros((ancho, profundidad), dtype=np.int64)            # mapa de alturas
        self.tope_id = np.zeros((ancho, profundidad), dtype=np.int32)           # caja en la cima
        cap = ancho * profundidad * alto + 1
        self._pesos = np.zeros(cap, dtype=np.float64)
        self._fragil = np.zeros(cap, dtype=bool)
        self.cajas: list[CajaColocada] = []

    # ------------------------------------------------------------------
    @property
    def volumen_total(self) -> int:
        return self.W * self.D * self.H

    @property
    def volumen_ocupado(self) -> int:
        return int(np.count_nonzero(self.ocupacion))

    @property
    def altura_maxima(self) -> int:
        return int(self.altura.max())

    # ------------------------------------------------------------------
    def candidatos(self, item: Item, modo_rotacion: str, *, soporte_minimo: float = 0.5,
                   prohibir_pesado_sobre_ligero: bool = False, respetar_fragiles: bool = True,
                   peso_ref: float | None = None) -> Candidatos:
        """Calcula todas las colocaciones válidas de `item` y sus características."""
        orients = item.orientaciones(modo_rotacion)
        peso_ref = peso_ref or max(item.peso, 1e-9)
        h_max_actual = self.altura_maxima
        bloques = []
        for i, o in enumerate(orients):
            dx, dy, dz = o.dims
            if dx > self.W or dy > self.D or dz > self.H:
                continue
            ox, oy = np.meshgrid(np.arange(self.W - dx + 1), np.arange(self.D - dy + 1), indexing="ij")
            ox, oy = ox.ravel(), oy.ravel()
            ax = ox[:, None] + o.col_x            # (P, c)
            ay = oy[:, None] + o.col_y
            alturas = self.altura[ax, ay]         # (P, c)
            z = (alturas - o.fondo).max(axis=1)   # altura de descanso
            ok = z + dz <= self.H
            if not ok.any():
                continue
            nivel = z[:, None] + o.fondo
            contacto = alturas == nivel
            soporte = contacto.mean(axis=1)
            ok &= soporte + 1e-9 >= soporte_minimo

            ids = self.tope_id[ax, ay]
            sobre_caja = contacto & (ids > 0)
            if respetar_fragiles:
                ok &= ~(sobre_caja & self._fragil[ids]).any(axis=1)
            ligeras = sobre_caja & (self._pesos[ids] < item.peso)
            if prohibir_pesado_sobre_ligero:
                ok &= ~ligeras.any(axis=1)
            if not ok.any():
                continue

            ox, oy, z, soporte = ox[ok], oy[ok], z[ok], soporte[ok]
            alturas, nivel, ligeras = alturas[ok], nivel[ok], ligeras[ok]

            huecos = (nivel - alturas).sum(axis=1) + o.huecos_internos

            v = o.vecinos_lat
            vx = ox[:, None] + v[:, 0]
            vy = oy[:, None] + v[:, 1]
            vz = z[:, None] + v[:, 2]
            pared = (vx < 0) | (vx >= self.W) | (vy < 0) | (vy >= self.D)
            ocup = self.ocupacion[np.clip(vx, 0, self.W - 1), np.clip(vy, 0, self.D - 1),
                                  np.clip(vz, 0, self.H - 1)] > 0
            contacto_lat = (pared | ocup).mean(axis=1) if v.size else np.zeros(len(z))

            tope = z + dz
            n = len(z)
            feats = np.empty((n, len(CARACTERISTICAS)))
            feats[:, 0] = tope / self.H
            feats[:, 1] = z / self.H
            feats[:, 2] = huecos / (self.W * self.D)
            feats[:, 3] = soporte
            feats[:, 4] = contacto_lat
            feats[:, 5] = ligeras.mean(axis=1)
            feats[:, 6] = (item.peso / peso_ref) * (z + dz / 2) / self.H
            feats[:, 7] = (ox + oy) / max(1, self.W + self.D - 2)
            feats[:, 8] = np.maximum(0, tope - h_max_actual) / self.H
            bloques.append((np.full(n, i), ox, oy, z, soporte, feats))

        if not bloques:
            vacio = np.zeros(0, dtype=np.int64)
            return Candidatos(orients, vacio, vacio, vacio, vacio, np.zeros(0),
                              np.zeros((0, len(CARACTERISTICAS))))
        cols = list(zip(*bloques))
        return Candidatos(orients, *(np.concatenate(c) for c in cols[:5]), np.vstack(cols[5]))

    # ------------------------------------------------------------------
    def colocar(self, item: Item, orientacion: Orientacion, x: int, y: int, z: int) -> CajaColocada:
        celdas = orientacion.celdas + np.array([x, y, z])
        if (celdas < 0).any() or (celdas[:, 0] >= self.W).any() or (celdas[:, 1] >= self.D).any() \
                or (celdas[:, 2] >= self.H).any():
            raise ValueError("La caja queda fuera del contenedor")
        if self.ocupacion[celdas[:, 0], celdas[:, 1], celdas[:, 2]].any():
            raise ValueError("La caja choca con otra caja")
        caja = CajaColocada(len(self.cajas) + 1, item, orientacion, x, y, z)
        self.ocupacion[celdas[:, 0], celdas[:, 1], celdas[:, 2]] = caja.id
        cx, cy = orientacion.col_x + x, orientacion.col_y + y
        self.altura[cx, cy] = np.maximum(self.altura[cx, cy], z + orientacion.tope)
        self.tope_id[cx, cy] = caja.id
        self._pesos[caja.id] = item.peso
        self._fragil[caja.id] = item.fragil
        self.cajas.append(caja)
        return caja

    # ------------------------------------------------------------------
    def centro_gravedad(self) -> tuple[float, float, float] | None:
        if not self.cajas:
            return None
        total, acum = 0.0, np.zeros(3)
        for c in self.cajas:
            centro = c.celdas.mean(axis=0) + 0.5
            acum += centro * c.item.peso
            total += c.item.peso
        if total == 0:
            return None
        return tuple(float(v) for v in acum / total)

    def huecos_totales(self) -> int:
        """Celdas vacías que quedan por debajo del mapa de alturas (inaccesibles desde arriba)."""
        return int(self.altura.sum()) - self.volumen_ocupado

    def cajas_pesadas_sobre_ligeras(self) -> int:
        """Número de pares (caja, caja de abajo) donde la de arriba pesa más."""
        cuenta = 0
        for c in self.cajas:
            celdas = c.celdas
            debajo = celdas[celdas[:, 2] > 0] - np.array([0, 0, 1])
            ids = set(int(v) for v in self.ocupacion[debajo[:, 0], debajo[:, 1], debajo[:, 2]]) - {0, c.id}
            cuenta += sum(1 for i in ids if self._pesos[i] < c.item.peso)
        return cuenta
