"""Generadores de la secuencia de cajas que llegan al área de acomodo (patrón Factory)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque

import numpy as np

from .config import (MODO_ALMACEN, ORDEN_ALEATORIO, ORDEN_GRANDES, ORDEN_LISTA,
                     ORDEN_PESADAS, ConfigSimulacion)
from .piezas import Item, obtener_tipo


class GeneradorCajas(ABC):
    """Interfaz común: entregar la siguiente caja y permitir ver las próximas."""

    @abstractmethod
    def siguiente(self) -> Item | None: ...

    @abstractmethod
    def vista_previa(self, n: int = 3) -> list[Item]: ...

    @property
    @abstractmethod
    def total(self) -> int | None: ...


class GeneradorPedido(GeneradorCajas):
    """Modo almacén: una lista finita de cajas en cierto orden de llegada."""

    def __init__(self, items: list[Item]):
        self._cola = deque(items)
        self._total = len(items)

    def siguiente(self) -> Item | None:
        return self._cola.popleft() if self._cola else None

    def vista_previa(self, n: int = 3) -> list[Item]:
        return list(self._cola)[:n]

    @property
    def total(self) -> int:
        return self._total

    @property
    def restantes(self) -> int:
        return len(self._cola)


class GeneradorAleatorio(GeneradorCajas):
    """Modo Tetris: piezas aleatorias (proporcionales a la cantidad indicada) sin fin."""

    def __init__(self, plantillas: list[Item], probabilidades: np.ndarray,
                 rng: np.random.Generator, maximo: int):
        self._plantillas, self._p, self._rng, self._max = plantillas, probabilidades, rng, maximo
        self._entregadas = 0
        self._buffer: deque[Item] = deque()

    def _nuevo(self) -> Item:
        base = self._plantillas[self._rng.choice(len(self._plantillas), p=self._p)]
        return Item(base.tipo, base.peso, base.fragil, base.mantener_vertical)

    def _llenar(self, n: int) -> None:
        while len(self._buffer) < n and self._entregadas + len(self._buffer) < self._max:
            self._buffer.append(self._nuevo())

    def siguiente(self) -> Item | None:
        self._llenar(1)
        if not self._buffer:
            return None
        self._entregadas += 1
        return self._buffer.popleft()

    def vista_previa(self, n: int = 3) -> list[Item]:
        self._llenar(n)
        return list(self._buffer)[:n]

    @property
    def total(self) -> None:
        return None


def crear_generador(config: ConfigSimulacion, rng: np.random.Generator) -> GeneradorCajas:
    """Factory: construye el generador adecuado según el modo de la configuración."""
    renglones = [p for p in config.pedido if p.cantidad > 0]
    if config.modo == MODO_ALMACEN:
        items = [Item(obtener_tipo(p.tipo), p.peso, p.fragil, p.mantener_vertical)
                 for p in renglones for _ in range(p.cantidad)]
        if config.orden == ORDEN_ALEATORIO:
            rng.shuffle(items)
        elif config.orden == ORDEN_PESADAS:
            items.sort(key=lambda it: (-it.peso, -it.tipo.volumen))
        elif config.orden == ORDEN_GRANDES:
            items.sort(key=lambda it: (-it.tipo.volumen, -it.peso))
        elif config.orden == ORDEN_LISTA:
            pass
        return GeneradorPedido(items)

    plantillas = [Item(obtener_tipo(p.tipo), p.peso, p.fragil, p.mantener_vertical) for p in renglones]
    cant = np.array([p.cantidad for p in renglones], dtype=float)
    return GeneradorAleatorio(plantillas, cant / cant.sum(), rng, config.max_piezas_tetris)
