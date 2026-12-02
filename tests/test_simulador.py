import numpy as np
import pytest

from simulador.config import ConfigSimulacion, ItemPedido, MODO_TETRIS, config_por_defecto
from simulador.contenedor import Contenedor
from simulador.entorno import Simulador, EV_COLOCADA, EV_FIN
from simulador.piezas import CATALOGO, Item, ROT_TODAS, ROT_HORIZONTAL, ROT_NINGUNA, obtener_tipo
from simulador.politicas import PoliticaBLB, PoliticaHeuristica


def item(nombre, peso=1.0, fragil=False):
    return Item(obtener_tipo(nombre), peso, fragil)


def test_numero_de_orientaciones():
    assert len(obtener_tipo("Cubo 1x1x1").orientaciones(ROT_TODAS)) == 1
    assert len(obtener_tipo("Caja 2x1x1").orientaciones(ROT_TODAS)) == 3
    assert len(obtener_tipo("Caja 3x2x1").orientaciones(ROT_TODAS)) == 6
    assert len(obtener_tipo("Pieza L").orientaciones(ROT_TODAS)) == 24
    assert len(obtener_tipo("Pieza L").orientaciones(ROT_HORIZONTAL)) == 4
    assert len(obtener_tipo("Pieza L").orientaciones(ROT_NINGUNA)) == 1


def test_caida_y_mapa_de_alturas():
    c = Contenedor(3, 3, 4)
    it = item("Caja 2x2x1")
    o = it.orientaciones(ROT_NINGUNA)[0]
    c.colocar(it, o, 0, 0, 0)
    cand = c.candidatos(item("Cubo 1x1x1"), ROT_NINGUNA, soporte_minimo=0.0)
    z = {(int(x), int(y)): int(zz) for x, y, zz in zip(cand.x, cand.y, cand.z)}
    assert z[(0, 0)] == 1 and z[(2, 2)] == 0
    assert c.altura[0, 0] == 1 and c.altura[2, 2] == 0


def test_soporte_minimo_y_fragiles():
    c = Contenedor(3, 1, 3)
    base = item("Cubo 1x1x1", fragil=True)
    c.colocar(base, base.orientaciones(ROT_NINGUNA)[0], 0, 0, 0)
    larga = item("Caja 2x1x1")
    cand = c.candidatos(larga, ROT_NINGUNA, soporte_minimo=0.0, respetar_fragiles=True)
    # no puede apoyarse sobre la caja frágil
    assert all(not (x == 0 and z == 1) for x, z in zip(cand.x, cand.z))
    cand = c.candidatos(larga, ROT_NINGUNA, soporte_minimo=1.0, respetar_fragiles=False)
    # con soporte 100 % no puede quedar medio colgada en x=0 (apoyaría solo 1 de 2 columnas)
    assert all(not (x == 0 and z == 1) for x, z in zip(cand.x, cand.z))


def test_prohibir_pesado_sobre_ligero():
    c = Contenedor(1, 1, 3)
    ligera = item("Cubo 1x1x1", peso=1)
    c.colocar(ligera, ligera.orientaciones(ROT_NINGUNA)[0], 0, 0, 0)
    pesada = item("Cubo 1x1x1", peso=10)
    assert len(c.candidatos(pesada, ROT_NINGUNA, prohibir_pesado_sobre_ligero=True)) == 0
    assert len(c.candidatos(pesada, ROT_NINGUNA, prohibir_pesado_sobre_ligero=False)) == 1


def test_no_hay_colisiones_en_episodio_completo():
    for pol in (PoliticaBLB(), PoliticaHeuristica()):
        cfg = config_por_defecto()
        cfg.rotaciones = ROT_TODAS
        sim = Simulador(cfg, pol)
        sim.ejecutar()
        cont = sim.contenedor
        assert cont.volumen_ocupado == sum(c.orientacion.volumen for c in cont.cajas)
        assert (cont.altura <= cont.H).all()
        r = sim.resumen()
        assert r["colocadas"] + r["rechazadas"] == r["total"]


def test_reproducible_con_semilla():
    cfg = config_por_defecto()
    a = Simulador(cfg).ejecutar()
    b = Simulador(cfg).ejecutar()
    assert a["utilizacion"] == b["utilizacion"] and a["colocadas"] == b["colocadas"]


def test_modo_tetris_termina_cuando_no_cabe():
    cfg = config_por_defecto()
    cfg.modo, cfg.ancho, cfg.profundidad, cfg.alto = MODO_TETRIS, 3, 3, 4
    sim = Simulador(cfg)
    eventos = []
    sim.suscribir(lambda ev: eventos.append(ev.tipo))
    sim.ejecutar()
    assert sim.terminado and eventos[-1] == EV_FIN and EV_COLOCADA in eventos


def test_guardar_y_cargar_config(tmp_path):
    cfg = config_por_defecto()
    ruta = tmp_path / "esc.json"
    cfg.guardar(ruta)
    assert ConfigSimulacion.cargar(ruta) == cfg


def test_pesos_heuristica_vector_y_validacion():
    p = PoliticaHeuristica(np.zeros(9))
    assert p.vector.shape == (9,)
    with pytest.raises(ValueError):
        PoliticaHeuristica(np.zeros(3))
