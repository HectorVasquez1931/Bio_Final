import threading

import numpy as np
import pytest

from algoritmo.aptitud import FuncionAptitud
from algoritmo.evolutivo import AlgoritmoGenetico
from algoritmo.operadores import (CRUCES, MUTACIONES, SELECCIONES, CruceBLX, MutacionGaussiana,
                                  SeleccionTorneo)
from simulador.config import config_por_defecto
from simulador.contenedor import CARACTERISTICAS


def esfera(v):
    """Función de prueba: máximo en (0.5, 0.5, ...)."""
    return -float(np.sum((np.asarray(v) - 0.5) ** 2))


def test_torneo_con_k_igual_a_poblacion_elige_al_mejor():
    apt = np.array([0.1, 0.9, 0.3])
    sel = SeleccionTorneo(k=50).seleccionar(apt, 20, np.random.default_rng(0))
    assert (sel == 1).all()


@pytest.mark.parametrize("nombre", list(SELECCIONES))
def test_selecciones_devuelven_indices_validos(nombre):
    idx = SELECCIONES[nombre]().seleccionar(np.array([-1.0, 0.0, 2.0, 5.0]), 10, np.random.default_rng(1))
    assert idx.shape == (10,) and idx.min() >= 0 and idx.max() < 4


@pytest.mark.parametrize("nombre", list(CRUCES))
def test_cruces_conservan_dimension(nombre):
    rng = np.random.default_rng(2)
    h1, h2 = CRUCES[nombre]().cruzar(np.zeros(9), np.ones(9), rng)
    assert h1.shape == h2.shape == (9,)


def test_cruce_aritmetico_queda_entre_los_padres():
    h1, h2 = CRUCES["aritmetico"]().cruzar(np.zeros(9), np.ones(9), np.random.default_rng(3))
    assert ((h1 >= 0) & (h1 <= 1)).all() and np.allclose(h1 + h2, 1)


@pytest.mark.parametrize("nombre", list(MUTACIONES))
def test_mutaciones_conservan_dimension(nombre):
    m = MUTACIONES[nombre]()
    assert m.mutar(np.zeros(9), 1, 10, np.random.default_rng(4)).shape == (9,)


def test_sigma_decrece():
    m = MutacionGaussiana(sigma=0.3, sigma_final=0.05)
    assert m.sigma_actual(0, 10) > m.sigma_actual(10, 10) == pytest.approx(0.05)


def test_ga_converge_en_funcion_esfera_y_elitismo_es_monotono():
    ga = AlgoritmoGenetico(esfera, 5, poblacion=30, generaciones=40, semilla=0)
    res = ga.ejecutar()
    globales = [h["mejor_global"] for h in res.historial]
    assert all(b >= a for a, b in zip(globales, globales[1:]))
    assert res.mejor_aptitud > -0.01
    assert np.all(np.abs(res.mejor_vector) <= 1.0)


def test_ga_reproducible_con_semilla():
    a = AlgoritmoGenetico(esfera, 4, poblacion=10, generaciones=5, semilla=7).ejecutar()
    b = AlgoritmoGenetico(esfera, 4, poblacion=10, generaciones=5, semilla=7).ejecutar()
    assert np.allclose(a.mejor_vector, b.mejor_vector)


def test_cancelacion_detiene_el_ciclo():
    ev = threading.Event()
    ga = AlgoritmoGenetico(esfera, 3, poblacion=8, generaciones=100, semilla=0, cancelar=ev)
    ga.suscribir(lambda r: ev.set() if r["generacion"] == 2 else None)
    res = ga.ejecutar()
    assert res.cancelado and len(res.historial) == 3


def test_aptitud_del_simulador_es_determinista():
    f = FuncionAptitud(config_por_defecto(), [1, 2])
    v = np.random.default_rng(0).uniform(-1, 1, len(CARACTERISTICAS))
    assert f(v) == f(v)
    d = f.detalle(v)
    assert 0 <= d["utilizacion"] <= 1 and "aptitud" in d


def test_guardar_resultados(tmp_path):
    res = AlgoritmoGenetico(esfera, len(CARACTERISTICAS), poblacion=6, generaciones=2, semilla=0).ejecutar()
    d = res.guardar(tmp_path / "r")
    for nombre in ("mejores_pesos.json", "historial.csv", "resultado.json", "convergencia.png"):
        assert (d / nombre).exists()
