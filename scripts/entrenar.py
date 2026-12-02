"""Entrena el algoritmo genético sin interfaz y compara contra las líneas base.

Ejemplos:
    python scripts/entrenar.py
    python scripts/entrenar.py --escenario escenarios/almacen_5x5_restricciones.json --generaciones 40
    python scripts/entrenar.py --poblacion 60 --procesos 4 --cruce aritmetico --seleccion ranking

Salida (en resultados/<fecha>_<escenario>/):
    mejores_pesos.json  -> cargar en la GUI con "Editar pesos → Cargar JSON"
    historial.csv       -> mejor / promedio / peor / diversidad por generación
    convergencia.png    -> gráfica para el reporte
    resultado.json      -> parámetros, tiempos y comparación con semillas de prueba
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from algoritmo.aptitud import CoefAptitud, FuncionAptitud
from algoritmo.comparacion import comparar, tabla_texto
from algoritmo.evolutivo import AlgoritmoGenetico
from algoritmo.operadores import CRUCES, MUTACIONES, SELECCIONES
from simulador.config import ConfigSimulacion, config_por_defecto
from simulador.contenedor import CARACTERISTICAS


def main(argv=None):
    ap = argparse.ArgumentParser(description="Entrenamiento del GA para acomodo 3D")
    ap.add_argument("--escenario", help="JSON de escenario (por defecto: el de la GUI)")
    ap.add_argument("--poblacion", type=int, default=40)
    ap.add_argument("--generaciones", type=int, default=30)
    ap.add_argument("--episodios", type=int, default=5, help="semillas de entrenamiento por individuo")
    ap.add_argument("--episodios-prueba", type=int, default=20)
    ap.add_argument("--elitismo", type=int, default=2)
    ap.add_argument("--prob-cruce", type=float, default=0.9)
    ap.add_argument("--prob-mutacion", type=float, default=0.2)
    ap.add_argument("--sigma", type=float, default=0.3)
    ap.add_argument("--seleccion", choices=list(SELECCIONES), default="torneo")
    ap.add_argument("--cruce", choices=list(CRUCES), default="blx")
    ap.add_argument("--mutacion", choices=list(MUTACIONES), default="gaussiana")
    ap.add_argument("--c-huecos", type=float, default=CoefAptitud.huecos)
    ap.add_argument("--c-pesado", type=float, default=CoefAptitud.pesado)
    ap.add_argument("--c-altura-cg", type=float, default=CoefAptitud.altura_cg)
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--procesos", type=int, default=1)
    ap.add_argument("--salida", help="carpeta de resultados")
    a = ap.parse_args(argv)

    cfg = ConfigSimulacion.cargar(a.escenario) if a.escenario else config_por_defecto()
    nombre_esc = Path(a.escenario).stem if a.escenario else "por_defecto"
    coef = CoefAptitud(a.c_huecos, a.c_pesado, a.c_altura_cg)
    sem_entrenamiento = list(range(1000, 1000 + a.episodios))
    sem_prueba = list(range(5000, 5000 + a.episodios_prueba))
    funcion = FuncionAptitud(cfg, sem_entrenamiento, coef)

    mut = (MUTACIONES[a.mutacion](a.prob_mutacion, a.sigma) if a.mutacion == "gaussiana"
           else MUTACIONES[a.mutacion](a.prob_mutacion))
    ga = AlgoritmoGenetico(funcion, len(CARACTERISTICAS), poblacion=a.poblacion, elitismo=a.elitismo,
                           prob_cruce=a.prob_cruce, seleccion=SELECCIONES[a.seleccion](),
                           cruce=CRUCES[a.cruce](), mutacion=mut, generaciones=a.generaciones,
                           semilla=a.semilla, n_procesos=a.procesos)
    ga.suscribir(lambda r: print(f"gen {r['generacion']:3d}/{r['total']}  mejor={r['mejor']:.4f}  "
                                 f"prom={r['promedio']:.4f}  global={r['mejor_global']:.4f}  "
                                 f"div={r['diversidad']:.3f}  t={r['tiempo_s']:.1f}s", flush=True))
    print(f"Escenario: {nombre_esc} ({cfg.ancho}x{cfg.profundidad}x{cfg.alto}, modo {cfg.modo})")
    print(f"Parámetros: {ga.parametros()}\n")
    res = ga.ejecutar()

    print(f"\nTerminado en {res.duracion_s:.1f} s. Comparando con {len(sem_prueba)} semillas de prueba…")
    tabla = comparar(funcion, res.mejor_vector, sem_prueba)
    texto = tabla_texto(tabla)
    print("\n" + texto)
    res.extra = {"escenario": cfg.a_dict(), "aptitud": funcion.describir(),
                 "semillas_prueba": sem_prueba, "comparacion_prueba": tabla}
    salida = Path(a.salida) if a.salida else Path("resultados") / f"{time.strftime('%Y%m%d_%H%M%S')}_{nombre_esc}"
    res.guardar(salida)
    (salida / "comparacion.txt").write_text(texto + "\n", encoding="utf-8")
    print(f"\nResultados guardados en: {salida}")
    print("Mejores pesos:", res.mejores_pesos)
    return res


if __name__ == "__main__":
    main()
