"""Operadores genéticos intercambiables (patrón Strategy).

Cada familia (selección, cruce, mutación) define una interfaz común; el
algoritmo genético recibe una instancia de cada una, así se pueden comparar
variantes sin modificar el ciclo evolutivo.
Los individuos son vectores reales en [lim_inf, lim_sup].
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


# ---------------------------------------------------------------------------
# Selección
# ---------------------------------------------------------------------------
class Seleccion(ABC):
    nombre = ""

    @abstractmethod
    def seleccionar(self, aptitudes: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
        """Devuelve los índices de n padres."""


class SeleccionTorneo(Seleccion):
    nombre = "torneo"

    def __init__(self, k: int = 3):
        self.k = k

    def seleccionar(self, aptitudes, n, rng):
        competidores = rng.integers(len(aptitudes), size=(n, self.k))
        ganadores = np.argmax(aptitudes[competidores], axis=1)
        return competidores[np.arange(n), ganadores]


class SeleccionRuleta(Seleccion):
    nombre = "ruleta"

    def seleccionar(self, aptitudes, n, rng):
        a = aptitudes - aptitudes.min() + 1e-9   # desplazar para que todo sea positivo
        return rng.choice(len(aptitudes), size=n, p=a / a.sum())


class SeleccionRanking(Seleccion):
    """Probabilidad proporcional a la posición (evita que un súper individuo domine)."""

    nombre = "ranking"

    def seleccionar(self, aptitudes, n, rng):
        rangos = np.empty(len(aptitudes))
        rangos[np.argsort(aptitudes)] = np.arange(1, len(aptitudes) + 1)
        return rng.choice(len(aptitudes), size=n, p=rangos / rangos.sum())


# ---------------------------------------------------------------------------
# Cruce
# ---------------------------------------------------------------------------
class Cruce(ABC):
    nombre = ""

    @abstractmethod
    def cruzar(self, p1: np.ndarray, p2: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        ...


class CruceBLX(Cruce):
    """BLX-α: cada gen hijo se toma al azar del intervalo de los padres extendido α."""

    nombre = "blx"

    def __init__(self, alfa: float = 0.5):
        self.alfa = alfa

    def cruzar(self, p1, p2, rng):
        lo, hi = np.minimum(p1, p2), np.maximum(p1, p2)
        d = hi - lo
        return (rng.uniform(lo - self.alfa * d, hi + self.alfa * d),
                rng.uniform(lo - self.alfa * d, hi + self.alfa * d))


class CruceAritmetico(Cruce):
    """Combinación convexa: h1 = λ·p1 + (1-λ)·p2, h2 = (1-λ)·p1 + λ·p2."""

    nombre = "aritmetico"

    def cruzar(self, p1, p2, rng):
        lam = rng.random(p1.shape)
        return lam * p1 + (1 - lam) * p2, (1 - lam) * p1 + lam * p2


class CruceUnPunto(Cruce):
    nombre = "un_punto"

    def cruzar(self, p1, p2, rng):
        c = rng.integers(1, len(p1))
        return np.concatenate([p1[:c], p2[c:]]), np.concatenate([p2[:c], p1[c:]])


# ---------------------------------------------------------------------------
# Mutación
# ---------------------------------------------------------------------------
class Mutacion(ABC):
    nombre = ""

    @abstractmethod
    def mutar(self, ind: np.ndarray, generacion: int, total: int, rng: np.random.Generator) -> np.ndarray:
        ...


class MutacionGaussiana(Mutacion):
    """Suma ruido N(0, σ) a cada gen con probabilidad `prob`; σ decrece linealmente
    de `sigma` a `sigma_final` a lo largo de las generaciones (explorar → refinar)."""

    nombre = "gaussiana"

    def __init__(self, prob: float = 0.2, sigma: float = 0.3, sigma_final: float = 0.05):
        self.prob, self.sigma, self.sigma_final = prob, sigma, sigma_final

    def sigma_actual(self, generacion: int, total: int) -> float:
        t = generacion / max(1, total)
        return self.sigma + (self.sigma_final - self.sigma) * t

    def mutar(self, ind, generacion, total, rng):
        mascara = rng.random(ind.shape) < self.prob
        return ind + mascara * rng.normal(0, self.sigma_actual(generacion, total), ind.shape)


class MutacionUniforme(Mutacion):
    """Reemplaza el gen por un valor aleatorio del rango."""

    nombre = "uniforme"

    def __init__(self, prob: float = 0.1, limites: tuple[float, float] = (-1.0, 1.0)):
        self.prob, self.limites = prob, limites

    def mutar(self, ind, generacion, total, rng):
        mascara = rng.random(ind.shape) < self.prob
        return np.where(mascara, rng.uniform(*self.limites, ind.shape), ind)


SELECCIONES = {c.nombre: c for c in (SeleccionTorneo, SeleccionRuleta, SeleccionRanking)}
CRUCES = {c.nombre: c for c in (CruceBLX, CruceAritmetico, CruceUnPunto)}
MUTACIONES = {c.nombre: c for c in (MutacionGaussiana, MutacionUniforme)}
