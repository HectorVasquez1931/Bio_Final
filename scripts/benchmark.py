"""Compara las políticas sin GUI y mide la velocidad del simulador.

Uso:  python scripts/benchmark.py
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulador.config import config_por_defecto, MODO_TETRIS, ItemPedido
from simulador.entorno import evaluar_politica
from simulador.piezas import ROT_TODAS, ROT_HORIZONTAL
from simulador.politicas import PoliticaAleatoria, PoliticaBLB, PoliticaHeuristica

def correr(titulo, cfg, semillas=range(10)):
    print(f"\n== {titulo} ({cfg.ancho}x{cfg.profundidad}x{cfg.alto}, modo={cfg.modo}, rot={cfg.rotaciones})")
    for pol in (PoliticaAleatoria(), PoliticaBLB(), PoliticaHeuristica()):
        t = time.perf_counter()
        r = evaluar_politica(cfg, pol, list(semillas))
        dt = (time.perf_counter() - t) / r["episodios"]
        print(f"  {pol.nombre:28s} util={r['utilizacion']:.3f} dens={r['densidad']:.3f} "
              f"coloc={r['colocadas']:.1f} rech={r['rechazadas']:.1f} huecos={r['huecos']:.1f} "
              f"pes/lig={r['pesado_sobre_ligero']:.1f}  {dt*1000:.0f} ms/episodio")

if __name__ == "__main__":
    cfg = config_por_defecto()
    correr("Almacén, pedido por defecto", cfg)
    cfg.rotaciones = ROT_TODAS
    correr("Almacén, todas las rotaciones", cfg)
    for n in (3, 4, 5):
        t = config_por_defecto()
        t.modo, t.ancho, t.profundidad, t.alto = MODO_TETRIS, n, n, 10
        t.max_piezas_tetris = 300
        correr(f"Tetris {n}x{n}", t, range(5))
