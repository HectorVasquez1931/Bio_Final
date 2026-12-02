"""Simulador: fachada que une contenedor, generador de cajas y política.

Funciona sin interfaz gráfica (para entrenar rápido) y notifica cada evento a
los observadores suscritos (patrón Observer), que es como la GUI se actualiza.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .config import MODO_TETRIS, ConfigSimulacion
from .contenedor import CajaColocada, Contenedor
from .generador import GeneradorCajas, crear_generador
from .piezas import Item
from .politicas import Politica, PoliticaHeuristica

EV_REINICIO = "reinicio"
EV_COLOCADA = "colocada"
EV_RECHAZADA = "rechazada"
EV_FIN = "fin"


@dataclass
class Evento:
    tipo: str
    paso: int
    item: Item | None = None
    caja: CajaColocada | None = None
    mensaje: str = ""
    datos: dict = field(default_factory=dict)


Observador = Callable[[Evento], None]


class Simulador:
    def __init__(self, config: ConfigSimulacion, politica: Politica | None = None,
                 observadores: list[Observador] | None = None):
        config.validar()
        self.config = config
        self.politica = politica or PoliticaHeuristica()
        self._observadores: list[Observador] = list(observadores or [])
        self.reiniciar()

    # -- Observer -------------------------------------------------------
    def suscribir(self, obs: Observador) -> None:
        self._observadores.append(obs)

    def desuscribir(self, obs: Observador) -> None:
        if obs in self._observadores:
            self._observadores.remove(obs)

    def _notificar(self, ev: Evento) -> None:
        for obs in list(self._observadores):
            obs(ev)

    # -- Ciclo de simulación -------------------------------------------
    def reiniciar(self, semilla: int | None = None) -> None:
        c = self.config
        s = c.semilla if semilla is None else semilla
        self.rng = np.random.default_rng(s)
        self.contenedor = Contenedor(c.ancho, c.profundidad, c.alto)
        self.generador: GeneradorCajas = crear_generador(c, self.rng)
        self.peso_ref = max((p.peso for p in c.pedido if p.cantidad > 0), default=1.0) or 1.0
        self.pasos = 0
        self.rechazadas: list[Item] = []
        self.terminado = False
        self.motivo_fin = ""
        self._notificar(Evento(EV_REINICIO, 0, mensaje="Simulación reiniciada"))

    def paso(self) -> Evento:
        """Toma la siguiente caja, pide a la política dónde ponerla y la coloca."""
        if self.terminado:
            return Evento(EV_FIN, self.pasos, mensaje=self.motivo_fin)
        item = self.generador.siguiente()
        if item is None:
            return self._terminar("Se acomodaron todas las cajas del pedido"
                                  if not self.rechazadas else "Pedido terminado (algunas cajas no cupieron)")
        self.pasos += 1
        c = self.config
        cand = self.contenedor.candidatos(
            item, c.rotaciones, soporte_minimo=c.soporte_minimo,
            prohibir_pesado_sobre_ligero=c.prohibir_pesado_sobre_ligero,
            respetar_fragiles=c.respetar_fragiles, peso_ref=self.peso_ref)

        if len(cand) == 0:
            self.rechazadas.append(item)
            ev = Evento(EV_RECHAZADA, self.pasos, item, mensaje=f"No cabe: {item.tipo.nombre}")
            self._notificar(ev)
            if c.modo == MODO_TETRIS or c.terminar_al_fallar:
                return self._terminar("Ya no cabe la siguiente pieza")
            return ev

        i = self.politica.elegir(cand, self.contenedor, item, self.rng)
        o = cand.orientaciones[int(cand.idx_orient[i])]
        caja = self.contenedor.colocar(item, o, int(cand.x[i]), int(cand.y[i]), int(cand.z[i]))
        ev = Evento(EV_COLOCADA, self.pasos, item, caja,
                    mensaje=f"{item.tipo.nombre} ({item.peso:g} kg) en x={caja.x}, y={caja.y}, z={caja.z}",
                    datos={"n_candidatos": len(cand), "soporte": float(cand.soporte[i])})
        self._notificar(ev)
        return ev

    def ejecutar(self, max_pasos: int | None = None) -> dict:
        n = 0
        while not self.terminado and (max_pasos is None or n < max_pasos):
            self.paso()
            n += 1
        return self.resumen()

    def _terminar(self, motivo: str) -> Evento:
        self.terminado, self.motivo_fin = True, motivo
        ev = Evento(EV_FIN, self.pasos, mensaje=motivo, datos=self.resumen())
        self._notificar(ev)
        return ev

    # -- Métricas -------------------------------------------------------
    def resumen(self) -> dict:
        cont = self.contenedor
        cg = cont.centro_gravedad()
        hmax = cont.altura_maxima
        vol = cont.volumen_ocupado
        r = {
            "colocadas": len(cont.cajas),
            "rechazadas": len(self.rechazadas),
            "total": self.generador.total,
            "volumen_ocupado": vol,
            "utilizacion": vol / cont.volumen_total,
            "densidad": vol / (cont.W * cont.D * hmax) if hmax else 0.0,
            "altura_maxima": hmax,
            "huecos": cont.huecos_totales(),
            "peso_total": float(sum(c.item.peso for c in cont.cajas)),
            "centro_gravedad": cg,
            "pesado_sobre_ligero": cont.cajas_pesadas_sobre_ligeras(),
        }
        if cg is not None:
            r["desvio_cg"] = float(np.hypot(cg[0] - cont.W / 2, cg[1] - cont.D / 2))
            r["altura_cg_rel"] = cg[2] / cont.H
        return r


def evaluar_politica(config: ConfigSimulacion, politica: Politica, semillas: list[int]) -> dict:
    """Corre varios episodios sin GUI y promedia las métricas.

    Esta es la función que usará el algoritmo bioinspirado como base de la aptitud.
    """
    resultados = []
    for s in semillas:
        sim = Simulador(config, politica)
        sim.reiniciar(semilla=s)
        resultados.append(sim.ejecutar())
    claves = ("utilizacion", "densidad", "colocadas", "rechazadas", "huecos", "pesado_sobre_ligero")
    return {k: float(np.mean([r[k] for r in resultados])) for k in claves} | {"episodios": len(resultados)}
