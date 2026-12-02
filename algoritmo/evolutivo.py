"""Ciclo evolutivo.

- AlgoritmoEvolutivo: esqueleto común (patrón Template Method). Define el orden
  fijo de los pasos (inicializar → evaluar → [registrar → parar? → siguiente
  generación]) y deja a las subclases los pasos que cambian. Una futura PSO o ES
  heredaría de aquí y reutilizaría evaluación, historial, observadores y guardado.
- AlgoritmoGenetico: implementación concreta con elitismo, selección, cruce y
  mutación intercambiables (Strategy).
- Observadores: funciones que reciben un registro por generación (para la GUI
  o la consola) (patrón Observer).
"""
from __future__ import annotations

import csv
import json
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from simulador.contenedor import CARACTERISTICAS

from .operadores import (Cruce, CruceBLX, Mutacion, MutacionGaussiana, Seleccion,
                         SeleccionTorneo)

ObservadorGen = Callable[[dict], None]


@dataclass
class ResultadoEvolucion:
    mejor_vector: np.ndarray
    mejor_aptitud: float
    historial: list[dict]
    parametros: dict
    duracion_s: float
    cancelado: bool = False
    extra: dict = field(default_factory=dict)

    @property
    def mejores_pesos(self) -> dict[str, float]:
        return {k: round(float(v), 6) for k, v in zip(CARACTERISTICAS, self.mejor_vector)}

    def guardar(self, directorio: str | Path) -> Path:
        """Guarda mejores_pesos.json, historial.csv, resultado.json y convergencia.png."""
        d = Path(directorio)
        d.mkdir(parents=True, exist_ok=True)
        (d / "mejores_pesos.json").write_text(json.dumps(self.mejores_pesos, indent=2), encoding="utf-8")
        with open(d / "historial.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(self.historial[0]))
            w.writeheader()
            w.writerows(self.historial)
        info = {"mejor_aptitud": self.mejor_aptitud, "mejores_pesos": self.mejores_pesos,
                "parametros": self.parametros, "duracion_s": round(self.duracion_s, 2),
                "generaciones_ejecutadas": len(self.historial) - 1, "cancelado": self.cancelado,
                **self.extra}
        (d / "resultado.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
        graficar_convergencia(self.historial, d / "convergencia.png")
        return d


def graficar_convergencia(historial: list[dict], ruta: str | Path | None = None, ax=None):
    """Curva mejor / promedio / peor por generación (+ diversidad en eje secundario)."""
    import matplotlib
    if ax is None:
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 4.5))
    else:
        fig = ax.figure
    g = [h["generacion"] for h in historial]
    ax.fill_between(g, [h["peor"] for h in historial], [h["mejor"] for h in historial],
                    color="#4E79A7", alpha=0.12, label="rango de la población")
    ax.plot(g, [h["mejor_global"] for h in historial], color="#E15759", lw=2, label="mejor global")
    ax.plot(g, [h["promedio"] for h in historial], color="#4E79A7", lw=1.5, label="promedio")
    ax.set_xlabel("Generación")
    ax.set_ylabel("Aptitud")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("Convergencia del algoritmo genético")
    if ruta is not None:
        fig.tight_layout()
        fig.savefig(ruta, dpi=150)
        import matplotlib.pyplot as plt
        plt.close(fig)
    return ax


class AlgoritmoEvolutivo(ABC):
    nombre = "evolutivo"

    def __init__(self, aptitud: Callable[[np.ndarray], float], n_genes: int, *,
                 generaciones: int = 30, limites: tuple[float, float] = (-1.0, 1.0),
                 semilla: int | None = None, n_procesos: int = 1,
                 cancelar: threading.Event | None = None):
        self.aptitud = aptitud
        self.n_genes = n_genes
        self.generaciones = generaciones
        self.limites = limites
        self.semilla = semilla
        self.n_procesos = max(1, int(n_procesos))
        self.cancelar = cancelar or threading.Event()
        self._observadores: list[ObservadorGen] = []

    # -- Observer -------------------------------------------------------
    def suscribir(self, obs: ObservadorGen) -> None:
        self._observadores.append(obs)

    # -- Pasos que definen las subclases -------------------------------
    @abstractmethod
    def inicializar(self) -> np.ndarray:
        """Población inicial (n, genes)."""

    @abstractmethod
    def siguiente_generacion(self, pob: np.ndarray, apt: np.ndarray, gen: int) -> tuple[np.ndarray, np.ndarray]:
        """Produce la nueva población y sus aptitudes."""

    def parametros(self) -> dict:
        return {"algoritmo": self.nombre, "generaciones": self.generaciones,
                "limites": list(self.limites), "semilla": self.semilla}

    # -- Utilidades comunes --------------------------------------------
    def recortar(self, pob: np.ndarray) -> np.ndarray:
        return np.clip(pob, *self.limites)

    def evaluar(self, pob: np.ndarray) -> np.ndarray:
        if self._pool is not None:
            return np.array(self._pool.map(self.aptitud, list(pob)))
        apt = np.empty(len(pob))
        for i, ind in enumerate(pob):
            if self.cancelar.is_set():
                apt[i:] = -np.inf
                break
            apt[i] = self.aptitud(ind)
        return apt

    # -- Método plantilla ----------------------------------------------
    def ejecutar(self) -> ResultadoEvolucion:
        self.rng = np.random.default_rng(self.semilla)
        self._pool = None
        t0 = time.perf_counter()
        historial: list[dict] = []
        mejor_vec, mejor_apt = None, -np.inf
        try:
            if self.n_procesos > 1:
                import multiprocessing as mp
                self._pool = mp.get_context("spawn").Pool(self.n_procesos)
            pob = self.recortar(self.inicializar())
            apt = self.evaluar(pob)
            for gen in range(self.generaciones + 1):
                if not np.isfinite(apt).any():   # cancelado antes de evaluar a alguien
                    break
                i = int(np.argmax(apt))
                if apt[i] > mejor_apt:
                    mejor_apt, mejor_vec = float(apt[i]), pob[i].copy()
                validas = apt[np.isfinite(apt)]
                registro = {
                    "generacion": gen,
                    "mejor": float(validas.max()),
                    "promedio": float(validas.mean()),
                    "peor": float(validas.min()),
                    "desv": float(validas.std()),
                    "diversidad": float(pob.std(axis=0).mean()),
                    "mejor_global": mejor_apt,
                    "tiempo_s": round(time.perf_counter() - t0, 3),
                }
                historial.append(registro)
                for obs in self._observadores:
                    obs(registro | {"mejor_vector": mejor_vec.copy(), "total": self.generaciones})
                if gen == self.generaciones or self.cancelar.is_set():
                    break
                pob, apt = self.siguiente_generacion(pob, apt, gen + 1)
        finally:
            if self._pool is not None:
                self._pool.close()
                self._pool.join()
                self._pool = None
        if mejor_vec is None:
            raise RuntimeError("El entrenamiento se canceló antes de evaluar la primera generación")
        return ResultadoEvolucion(mejor_vec, mejor_apt, historial, self.parametros(),
                                  time.perf_counter() - t0, self.cancelar.is_set())


class AlgoritmoGenetico(AlgoritmoEvolutivo):
    nombre = "Algoritmo genético"

    def __init__(self, aptitud, n_genes, *, poblacion: int = 40, elitismo: int = 2,
                 prob_cruce: float = 0.9, seleccion: Seleccion | None = None,
                 cruce: Cruce | None = None, mutacion: Mutacion | None = None,
                 vectores_iniciales: list[np.ndarray] | None = None, **kw):
        super().__init__(aptitud, n_genes, **kw)
        if poblacion < 2 or not 0 <= elitismo < poblacion:
            raise ValueError("La población debe ser ≥ 2 y el elitismo menor que la población")
        self.poblacion = poblacion
        self.elitismo = elitismo
        self.prob_cruce = prob_cruce
        self.seleccion = seleccion or SeleccionTorneo(3)
        self.cruce = cruce or CruceBLX(0.5)
        self.mutacion = mutacion or MutacionGaussiana()
        self.vectores_iniciales = vectores_iniciales or []

    def parametros(self) -> dict:
        return super().parametros() | {
            "poblacion": self.poblacion, "elitismo": self.elitismo, "prob_cruce": self.prob_cruce,
            "seleccion": self.seleccion.nombre, "cruce": self.cruce.nombre,
            "mutacion": self.mutacion.nombre, **{f"mutacion_{k}": v for k, v in vars(self.mutacion).items()
                                                  if isinstance(v, (int, float))},
        }

    def inicializar(self):
        pob = self.rng.uniform(*self.limites, size=(self.poblacion, self.n_genes))
        for i, v in enumerate(self.vectores_iniciales[: self.poblacion]):
            pob[i] = v
        return pob

    def siguiente_generacion(self, pob, apt, gen):
        orden = np.argsort(apt)[::-1]
        elite = pob[orden[: self.elitismo]].copy()
        elite_apt = apt[orden[: self.elitismo]].copy()   # evaluación determinista: no se repite

        n_hijos = self.poblacion - self.elitismo
        padres = self.seleccion.seleccionar(apt, n_hijos + (n_hijos % 2), self.rng)
        hijos = []
        for a, b in zip(padres[0::2], padres[1::2]):
            p1, p2 = pob[a], pob[b]
            if self.rng.random() < self.prob_cruce:
                h1, h2 = self.cruce.cruzar(p1, p2, self.rng)
            else:
                h1, h2 = p1.copy(), p2.copy()
            hijos += [self.mutacion.mutar(h1, gen, self.generaciones, self.rng),
                      self.mutacion.mutar(h2, gen, self.generaciones, self.rng)]
        hijos = self.recortar(np.array(hijos[:n_hijos]))
        return np.vstack([elite, hijos]), np.concatenate([elite_apt, self.evaluar(hijos)])
