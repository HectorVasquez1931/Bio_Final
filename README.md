# Tetris 3D para acomodo de almacén — Simulador

Proyecto final de **Cómputo Bioinspirado 2026-2** (UABC, FIAD). Un algoritmo bioinspirado
aprende a "jugar" Tetris 3D; la aplicación práctica es acomodar cajas en un área de almacén
(problema de empaquetado 3D en línea, *online 3D bin packing*).

Incluye el **simulador** (motor de reglas + interfaz gráfica) y un **algoritmo genético** que
aprende los pesos de la función heurística con la que se decide dónde va cada caja.

## Instalación y uso

```bash
pip install -r requirements.txt
python main.py                                   # abre la interfaz
python main.py escenarios/almacen_4x4_mixto.json # abre con un escenario
python scripts/entrenar.py                       # entrena el GA por consola
python scripts/entrenar.py --escenario escenarios/almacen_5x5_restricciones.json --procesos 4
python scripts/benchmark.py                      # compara políticas sin interfaz
python -m pytest                                 # pruebas
```

Requiere Python 3.10+. Tkinter ya viene con Python en Windows y macOS; en Linux: `sudo apt install python3-tk`.

## Qué se puede hacer en la interfaz

- Definir el área: **ancho × profundidad × alto** en casillas (botones rápidos 3x3, 4x4, 5x5…).
- Elegir el **modo**: *Almacén* (lista finita de cajas) o *Tetris* (piezas aleatorias hasta que ya no quepan).
- Por cada **forma predeterminada**: cantidad, peso (kg), si es frágil y si debe ir siempre vertical.
- **Orden de llegada**, **rotaciones** permitidas, **soporte mínimo** de la base, prohibir pesada sobre ligera.
- **Política** de colocación: heurística con pesos editables, "más abajo-fondo-izquierda" o aleatoria.
- Ejecutar paso a paso, animado o directo al final; ver en 3D (girar con el mouse), colorear por tipo o por peso.
- Métricas: utilización, densidad, huecos, centro de gravedad, pares de caja pesada sobre ligera.
- Archivo → guardar o cargar escenarios (JSON) y exportar la imagen del acomodo.
- **Algoritmo genético → Entrenar…**: ajusta población, generaciones, episodios, operadores y
  coeficientes de aptitud; muestra la convergencia en vivo y compara contra las líneas base.
  "Usar mejores pesos" pasa el mejor individuo al simulador para verlo acomodar.
- **Algoritmo genético → Cargar pesos entrenados…**: abre un `mejores_pesos.json` de `resultados/`.

## Algoritmo genético

- Individuo: 9 pesos reales en [-1, 1], uno por característica de la colocación.
- Aptitud: utilización − penalizaciones (huecos, pesada sobre ligera, altura del centro de gravedad),
  promediada en varios episodios con las mismas semillas para todos los individuos.
- Operadores intercambiables: selección torneo/ruleta/ranking, cruce BLX-α/aritmético/un punto,
  mutación gaussiana (σ decreciente)/uniforme, elitismo.
- Resultados de ejemplo en `resultados/` (pesos, historial CSV, gráfica de convergencia, comparación).

## Estructura

```
simulador/   núcleo sin interfaz (se usa para entrenar)
  piezas.py       formas, catálogo, 24 rotaciones
  contenedor.py   cuadrícula de vóxeles, caída, restricciones, características
  config.py       parámetros de entrada (+ JSON)
  generador.py    secuencia de cajas (Factory)
  politicas.py    estrategias de colocación (Strategy)
  entorno.py      Simulador (Facade + Observer) y evaluar_politica()
algoritmo/   algoritmo genético
  aptitud.py      función de aptitud
  operadores.py   selección, cruce, mutación (Strategy)
  evolutivo.py    ciclo evolutivo (Template Method + Observer)
  comparacion.py  GA vs líneas base con semillas de prueba
gui/         interfaz Tkinter + matplotlib 3D (+ ventana de entrenamiento)
scripts/     entrenar.py, benchmark.py
resultados/  entrenamientos de ejemplo
tests/       pruebas con pytest
escenarios/  escenarios de ejemplo
```
