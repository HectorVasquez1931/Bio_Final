"""Función de aptitud: qué tan bien acomoda cajas un vector de pesos.

Cada individuo del GA es un vector de pesos para la PoliticaHeuristica. Para
medirlo se juegan varios episodios (semillas) sin GUI y se combinan las métricas:

    aptitud = utilización
              - c_huecos   * huecos / volumen_total
              - c_pesado   * (pares pesada-sobre-ligera / cajas colocadas)
              - c_altura_cg * altura del centro de gravedad / alto del área

Todas las semillas son las mismas para todos los individuos (números aleatorios
comunes), así la comparación entre individuos es justa y la evaluación es
determinista. Para medir si el resultado generaliza se usan semillas de prueba
distintas a las de entrenamiento.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from simulador.config import ConfigSimulacion
from simulador.entorno import Simulador
from simulador.politicas import Politica, PoliticaHeuristica


@dataclass
class CoefAptitud:
    huecos: float = 0.5
    pesado: float = 0.3
    altura_cg: float = 0.2


class FuncionAptitud:
    """Objeto invocable (y serializable con pickle para multiprocessing)."""

    def __init__(self, config: ConfigSimulacion, semillas: list[int], coef: CoefAptitud | None = None):
        config.validar()
        self.config = config
        self.semillas = list(semillas)
        self.coef = coef or CoefAptitud()

    def detalle(self, vector: np.ndarray, semillas: list[int] | None = None) -> dict:
        """Métricas promedio de los episodios + aptitud de un vector de pesos."""
        return self.detalle_politica(PoliticaHeuristica(np.asarray(vector, dtype=float)), semillas)

    def detalle_politica(self, politica: Politica, semillas: list[int] | None = None) -> dict:
        """Igual que detalle() pero para cualquier política (sirve para comparar líneas base)."""
        sim = Simulador(self.config, politica)
        filas = []
        for s in (self.semillas if semillas is None else semillas):
            sim.reiniciar(semilla=s)
            r = sim.ejecutar()
            colocadas = max(1, r["colocadas"])
            filas.append({
                "utilizacion": r["utilizacion"],
                "huecos_rel": r["huecos"] / sim.contenedor.volumen_total,
                "pesado_rel": r["pesado_sobre_ligero"] / colocadas,
                "altura_cg_rel": r.get("altura_cg_rel", 0.0),
                "colocadas": r["colocadas"],
                "rechazadas": r["rechazadas"],
                "pesado_sobre_ligero": r["pesado_sobre_ligero"],
            })
        m = {k: float(np.mean([f[k] for f in filas])) for k in filas[0]}
        c = self.coef
        m["aptitud"] = (m["utilizacion"] - c.huecos * m["huecos_rel"]
                        - c.pesado * m["pesado_rel"] - c.altura_cg * m["altura_cg_rel"])
        return m

    def __call__(self, vector: np.ndarray) -> float:
        return self.detalle(vector)["aptitud"]

    def describir(self) -> dict:
        return {"semillas": self.semillas, "coeficientes": asdict(self.coef)}
