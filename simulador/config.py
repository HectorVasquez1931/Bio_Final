"""Configuración de la simulación (parámetros de entrada del usuario)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .piezas import CATALOGO, ROT_HORIZONTAL

MODO_ALMACEN = "almacen"   # lista finita de cajas (pedido)
MODO_TETRIS = "tetris"     # piezas aleatorias hasta que ya no quepan
MODOS = (MODO_ALMACEN, MODO_TETRIS)

ORDEN_ALEATORIO = "aleatorio"
ORDEN_LISTA = "como_lista"
ORDEN_PESADAS = "pesadas_primero"
ORDEN_GRANDES = "grandes_primero"
ORDENES = (ORDEN_ALEATORIO, ORDEN_LISTA, ORDEN_PESADAS, ORDEN_GRANDES)


@dataclass
class ItemPedido:
    """Renglón del pedido: cuántas cajas de cierto tipo y sus propiedades."""

    tipo: str
    cantidad: int = 0
    peso: float = 1.0          # kg por caja
    fragil: bool = False       # no se puede apilar nada encima
    mantener_vertical: bool = False  # solo giros horizontales


@dataclass
class ConfigSimulacion:
    ancho: int = 4        # eje X (casillas)
    profundidad: int = 4  # eje Y (casillas)
    alto: int = 6         # eje Z (casillas)
    modo: str = MODO_ALMACEN
    orden: str = ORDEN_ALEATORIO
    rotaciones: str = ROT_HORIZONTAL
    soporte_minimo: float = 0.5           # fracción mínima de la base apoyada
    prohibir_pesado_sobre_ligero: bool = False
    respetar_fragiles: bool = True
    terminar_al_fallar: bool = False      # en modo almacén: parar en la 1a caja que no cabe
    max_piezas_tetris: int = 1000
    semilla: int | None = 42
    pedido: list[ItemPedido] = field(default_factory=list)

    # ------------------------------------------------------------------
    def validar(self) -> None:
        for nombre, v, lo, hi in (("ancho", self.ancho, 1, 30),
                                  ("profundidad", self.profundidad, 1, 30),
                                  ("alto", self.alto, 1, 40)):
            if not lo <= v <= hi:
                raise ValueError(f"{nombre} debe estar entre {lo} y {hi}")
        if self.modo not in MODOS:
            raise ValueError(f"Modo inválido: {self.modo}")
        if self.orden not in ORDENES:
            raise ValueError(f"Orden inválido: {self.orden}")
        if not 0.0 <= self.soporte_minimo <= 1.0:
            raise ValueError("El soporte mínimo debe estar entre 0 y 1")
        for it in self.pedido:
            if it.tipo not in CATALOGO:
                raise ValueError(f"Forma desconocida: {it.tipo}")
            if it.cantidad < 0 or it.peso < 0:
                raise ValueError("Cantidades y pesos deben ser positivos")
        if not any(it.cantidad > 0 for it in self.pedido):
            raise ValueError("El pedido no tiene cajas (todas las cantidades son 0)")

    @property
    def volumen_contenedor(self) -> int:
        return self.ancho * self.profundidad * self.alto

    # ------------------------------------------------------------------
    def a_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def desde_dict(cls, d: dict) -> "ConfigSimulacion":
        d = dict(d)
        d["pedido"] = [ItemPedido(**p) for p in d.get("pedido", [])]
        return cls(**d)

    def guardar(self, ruta: str | Path) -> None:
        Path(ruta).write_text(json.dumps(self.a_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def cargar(cls, ruta: str | Path) -> "ConfigSimulacion":
        return cls.desde_dict(json.loads(Path(ruta).read_text(encoding="utf-8")))


def config_por_defecto() -> ConfigSimulacion:
    """Escenario de ejemplo: un pedido mixto en una base de 4x4."""
    pedido = [
        ItemPedido("Cubo 1x1x1", 8, 2.0),
        ItemPedido("Caja 2x1x1", 8, 4.0),
        ItemPedido("Caja 3x1x1", 2, 6.0),
        ItemPedido("Caja 2x2x1", 6, 8.0),
        ItemPedido("Caja 3x2x1", 2, 10.0),
        ItemPedido("Caja 2x2x2", 3, 15.0),
        ItemPedido("Pieza L", 2, 5.0),
        ItemPedido("Pieza T", 2, 5.0),
        ItemPedido("Pieza S", 0, 5.0),
        ItemPedido("Esquina 3D", 0, 3.0, fragil=True),
    ]
    return ConfigSimulacion(pedido=pedido)
