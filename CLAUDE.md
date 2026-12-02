# CLAUDE.md — Contexto del proyecto "Tetris 3D para acomodo de almacén"

> **Instrucciones para Claude:** lee este archivo antes de responder cualquier cosa sobre el
> proyecto. **Actualízalo cada vez que cambie algo** (código, decisiones, resultados, pendientes)
> y agrega una entrada en la *Bitácora de cambios*. Responde siempre en español.

## 1. Contexto académico
- **Materia:** Cómputo Bioinspirado 2026-2 — UABC, FIAD, Ing. en Software y Tecnologías Emergentes.
- **Profesor:** Dr. Héctor Zatarain Aceves.
- **Usuario:** Kuro (estudiante; trabaja en Python y desarrollo de videojuegos).
- **Objetivo del curso:** desarrollar software que integre un algoritmo bioinspirado para resolver
  o mejorar un proceso.
- **Algoritmos permitidos:** GA, Memético, Programación Genética, Estrategias Evolutivas, ACO,
  PSO, GWO, ALO, ABC, Cuckoo (COA), Redes Neuronales Artificiales.
- **Entregables:** (1) software; (2) reporte técnico con la plantilla oficial: portada, introducción,
  planteamiento del problema, marco teórico, desarrollo de la implementación, resultados,
  conclusiones, páginas numeradas, referencias APA; (3) presentación en equipo de 20 min + 10 min
  de preguntas (todos hablan lo mismo; diapositivas numeradas con portada, intro, problema,
  marco teórico, implementación, resultados, conclusiones y referencias APA).
- **Equipos** de 1 a 4 integrantes. El PDF de especificación fijaba la entrega para el miércoles
  25 de noviembre a las 23:59 (ya había pasado al 30-nov-2026; confirmar la fecha real con el profesor).

## 2. Propuesta
Un algoritmo bioinspirado que **aprende a jugar Tetris 3D**, justificado como apoyo para
**organizar almacenes** (acomodar cajas en un área). El problema formal es el
**empaquetado 3D en línea (Online 3D Bin Packing)**: las cajas llegan una a una y se decide dónde
ponerlas sin conocer todas las siguientes.

Requisitos que pidió el usuario:
- Tamaño de cuadrícula configurable (3x3, 4x4, 5x5, …) → ancho × profundidad × alto.
- **Interfaz gráfica obligatoria** (para la presentación; el entrenamiento puede ser sin GUI):
  modificar los parámetros de entrada y visualizar el acomodo de las cajas.
- El usuario ingresa la cantidad de cajas, el área disponible y las formas (de un catálogo
  predeterminado), con **pesos y tamaños**.

Decisión de diseño importante: en el **modo almacén NO se eliminan capas** (las cajas no
desaparecen). El episodio se mide por % de volumen ocupado + penalizaciones físicas.

## 3. Algoritmo bioinspirado (implementado)
- **Algoritmo Genético con codificación real.** Individuo = vector de **9 pesos** en [-1, 1]
  para la función heurística (uno por característica). Enfoque de Böhm et al. (2005) para Tetris.
  El rango [-1, 1] no pierde generalidad: la política elige con `argmax(pesos · características)`,
  que no cambia si los pesos se multiplican por una constante positiva.
- **Aptitud** (`algoritmo/aptitud.py`), promedio sobre varias semillas (episodios):
  `aptitud = utilización − 0.5·huecos/volumen − 0.3·(pesada_sobre_ligera/colocadas) − 0.2·altura_CG/alto`
  (coeficientes configurables en la GUI y en el script).
- **Números aleatorios comunes:** todos los individuos se evalúan con las mismas semillas de
  entrenamiento (1000…), así la aptitud es determinista y la élite no se reevalúa.
  La generalización se mide con **semillas de prueba distintas** (5000…).
- **Operadores (intercambiables):** selección torneo (k=3, por defecto), ruleta o ranking;
  cruce BLX-α (α=0.5, por defecto), aritmético o de un punto; mutación gaussiana (prob. 0.2 por gen,
  σ que baja linealmente de 0.3 a 0.05) o uniforme; elitismo de 2; prob. de cruce 0.9;
  recorte a [-1, 1].
- Valores por defecto en el script: población 40, 30 generaciones, 5 episodios por individuo.
  En la GUI: 30 × 20 × 6 (para que la demo en vivo dure menos de 1 min).
- Alternativas para comparar (pendiente opcional): PSO o ES heredando de `AlgoritmoEvolutivo`.

### Referencias (para el marco teórico; verificar formato APA final)
- Böhm, N., Kókai, G., & Mandl, S. (2005). An evolutionary approach to Tetris. *6th Metaheuristics International Conference (MIC 2005)*, Viena.
- Szita, I., & Lőrincz, A. (2006). Learning Tetris using the noisy cross-entropy method. *Neural Computation, 18*(12).
- Erkalkan, E. (2026). Heuristic optimization of a Tetris bot using genetic algorithms: An adaptive evolutionary approach. *Turkish Journal of Mathematics and Computer Science, 18*(1), 220–247.
- Zhao, H., She, Q., Zhu, C., Yang, Y., & Xu, K. (2021). Online 3D bin packing with constrained deep reinforcement learning. *AAAI 2021*.
- Nishiyama, S., Lee, C., & Mashita, T. (2021). Solving 3D container loading problems using physics simulation for genetic algorithm evaluation. *IEICE Trans. Inf. & Syst., E104-D*(11), 1913–1922.
- Gonçalves, J. F., & Resende, M. G. C. (2012). A parallel multi-population biased random-key genetic algorithm for a container loading problem. *Computers & Operations Research, 39*(2), 179–190.
- Poolavaram, D., et al. (2026). GENPACK: KPI-guided multi-objective genetic algorithm for industrial 3D bin packing. arXiv:2601.11325.

## 4. Arquitectura (`tetris3d_almacen/`)
Python 3.10+, **numpy**, **matplotlib** (3D y gráficas), **Tkinter** (GUI, incluido en Python), pytest.

| Módulo | Responsabilidad | Patrón |
|---|---|---|
| `simulador/piezas.py` | `TipoPieza` (vóxeles), catálogo de 10 formas, 24 rotaciones, `Item` | Factory (catálogo) + caché de orientaciones |
| `simulador/contenedor.py` | Cuadrícula de vóxeles, mapa de alturas, caída tipo Tetris, restricciones, candidatos y características vectorizados | Modelo |
| `simulador/config.py` | `ConfigSimulacion`, `ItemPedido`, validación, JSON | DTO |
| `simulador/generador.py` | Secuencia de cajas: `GeneradorPedido` (almacén) y `GeneradorAleatorio` (Tetris) | Factory Method |
| `simulador/politicas.py` | `PoliticaHeuristica(pesos)`, `PoliticaBLB`, `PoliticaAleatoria` | Strategy |
| `simulador/entorno.py` | `Simulador` (reiniciar/paso/ejecutar/resumen), eventos, `evaluar_politica()` | Facade + Observer |
| `algoritmo/aptitud.py` | `FuncionAptitud` (invocable y serializable para multiprocessing), `CoefAptitud`, `detalle_politica()` | — |
| `algoritmo/operadores.py` | Selección (torneo, ruleta, ranking), cruce (BLX, aritmético, un punto), mutación (gaussiana, uniforme); registros `SELECCIONES/CRUCES/MUTACIONES` | Strategy |
| `algoritmo/evolutivo.py` | `AlgoritmoEvolutivo` (esqueleto: inicializar → evaluar → registrar → siguiente generación; pool de procesos; cancelación con `threading.Event`), `AlgoritmoGenetico`, `ResultadoEvolucion.guardar()`, `graficar_convergencia()` | Template Method + Observer |
| `algoritmo/comparacion.py` | GA vs heurística por defecto vs BLB vs aleatoria con semillas de prueba | — |
| `scripts/entrenar.py` | Entrenamiento por consola (argparse) → carpeta en `resultados/` | — |
| `scripts/benchmark.py` | Velocidad y líneas base sin GUI | — |
| `gui/app.py` | Ventana principal y controlador; menús *Archivo* y *Algoritmo genético* | MVC (controlador) + Observer |
| `gui/panel_parametros.py` | Parámetros de entrada + catálogo (cantidad, peso, frágil, vertical) | Vista |
| `gui/vista_3d.py` | Render 3D con `ax.voxels`; color por tipo o por peso; resalta la última caja | Vista |
| `gui/panel_estadisticas.py` | Métricas, próximas cajas, bitácora | Vista |
| `gui/dialogo_pesos.py` | Editar, cargar y guardar los pesos en JSON | Vista |
| `gui/ventana_entrenamiento.py` | Entrenar el GA en un hilo; gráfica de convergencia en vivo (cola + `after`), detener, usar mejores pesos, guardar resultados, tabla de comparación | Vista + Observer |

**Reglas del simulador**
- La decisión del agente es (orientación, x, y); la caja cae hasta apoyarse (z la fija el mapa de alturas).
- Válida si: cabe en altura; soporte de la base ≥ `soporte_minimo`; no se apoya en cajas frágiles
  (si `respetar_fragiles`); opcionalmente no se apoya en cajas más ligeras.
- Rotaciones: `ninguna`, `horizontal` (4 giros en z), `todas` (24). `mantener_vertical` por tipo limita a horizontal.
- Modo almacén: si una caja no cabe se rechaza y se sigue (o se detiene con `terminar_al_fallar`).
  Modo Tetris: termina en la primera pieza que no cabe.

**Características (genes) en orden:** `altura_tope, altura_base, huecos_creados, soporte,
contacto_lateral, pesado_sobre_ligero, momento_peso, dist_esquina, aumento_altura`
(todas normalizadas ~[0, 1]). Pesos hechos a mano en `PESOS_POR_DEFECTO`.

**Salida de un entrenamiento** (`resultados/<carpeta>/`): `mejores_pesos.json` (se carga en la GUI
con *Algoritmo genético → Cargar pesos entrenados*), `historial.csv` (mejor/promedio/peor/desv/
diversidad/tiempo por generación), `convergencia.png`, `resultado.json` (parámetros, escenario,
semillas, comparación), `comparacion.txt`.

## 5. Resultados medidos (1-dic-2026, CPU de 2 núcleos)
- Simulador: 5–16 ms por episodio. GA 40 × 30 × 5 episodios ≈ 39 s con 1 proceso.
  Con 12 episodios y 4 procesos (2 núcleos) ≈ 49 s. En la GUI, 24 × 15 × 5 ≈ 21 s.
- **Escenario almacén 4x4x6** (`resultados/ejemplo_almacen_4x4`, 12 episodios, 20 semillas de prueba):
  GA aptitud 0.697 · utilización 92.4 % · 10.2 pares pesada/ligera.
  Heurística por defecto 0.692 · 94.0 % · 13.1. BLB 0.628 · 90.5 % · 13.8. Aleatoria 0.293 · 62.2 %.
  → El GA iguala o supera la heurística hecha a mano y **reduce 22 % las cajas pesadas sobre ligeras**
  a cambio de ~1.6 puntos de utilización (escenario casi lleno: poco margen).
- **Escenario 5x5x5 con restricciones** (`resultados/ejemplo_almacen_5x5_restricciones`, 8 episodios):
  GA 0.555 · **64.8 %** de utilización. Heurística por defecto 0.516 · 58.9 %. BLB 0.501 · 57.6 %.
  Aleatoria 0.375 · 44.4 %. → **+5.9 puntos sobre la heurística a mano y +7.2 sobre BLB.**
- **Sobreajuste observado:** con 3 episodios por individuo la aptitud de entrenamiento (0.74) fue muy
  superior a la de prueba (0.58). Con 5 → 0.744 vs 0.693; con 12 → mejor generalización.
  Buen punto para la discusión del reporte: más episodios = aptitud más confiable pero más lenta.
- Curiosidad para discutir: en el escenario con "prohibir pesada sobre ligera", el GA asignó peso
  positivo a `momento_peso` (la regla dura ya ordena por peso y el GA prioriza llenar).

## 6. Estado y pendientes
- [x] Simulador con GUI, parámetros editables, visualización 3D, escenarios JSON.
- [x] GA completo (aptitud, operadores intercambiables, elitismo, paralelismo, cancelación).
- [x] Script de entrenamiento con historial CSV, gráfica de convergencia y comparación con semillas de prueba.
- [x] Ventana de entrenamiento en la GUI + usar o cargar los pesos entrenados.
- [x] 25 pruebas (pytest) pasan.
- [ ] (Opcional) PSO o ES heredando de `AlgoritmoEvolutivo` para comparar contra el GA.
- [ ] (Opcional) Experimentos para el reporte: comparar operadores (torneo vs ranking, BLX vs aritmético),
      tamaños 3x3/4x4/5x5, varias semillas del GA (media ± desviación).
- [ ] (Opcional) Modo offline BRKGA (orden + rotación de una lista conocida).
- [ ] Reporte técnico (plantilla oficial) y presentación.

## 7. Convenciones
- Código e identificadores en español (sin acentos en nombres), docstrings en español.
- `simulador/` y `algoritmo/` **no** importan Tkinter (matplotlib solo dentro de `graficar_convergencia`).
- Ejecutar `python -m pytest` tras cada cambio; `python scripts/benchmark.py` si cambia el núcleo.
- `multiprocessing` usa contexto `spawn` (compatible con Windows); `main.py` tiene `if __name__ == "__main__"`.

## 8. Bitácora de cambios
- **2026-11-30** — Investigación inicial: trabajos previos, elección de GA, estimación de tiempos,
  propuesta de pesos/tamaños/entrada del usuario.
- **2026-12-01** — v0.1 del simulador: núcleo vectorizado, 3 políticas, GUI Tkinter + matplotlib 3D,
  menú Archivo (escenarios, exportar imagen), diálogo de pesos, 3 escenarios de ejemplo,
  benchmark y 9 pruebas. Creado este CLAUDE.md.
- **2026-12-01** — v0.2 algoritmo genético: paquete `algoritmo/` (aptitud, operadores con Strategy,
  ciclo con Template Method + Observer, paralelismo, cancelación), `scripts/entrenar.py`,
  `algoritmo/comparacion.py`, ventana de entrenamiento en la GUI (menú *Algoritmo genético*),
  2 resultados de ejemplo en `resultados/`, 16 pruebas nuevas (25 en total). Medidos los resultados de la sección 5.
