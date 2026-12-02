"""Punto de entrada: abre el simulador con interfaz gráfica.

Uso:
    python main.py                       # escenario por defecto
    python main.py escenarios/x.json     # cargar un escenario guardado
"""
import sys

from simulador.config import ConfigSimulacion


def main() -> None:
    from gui.app import AppSimulador  # importa Tkinter solo si se usa la GUI

    cfg = ConfigSimulacion.cargar(sys.argv[1]) if len(sys.argv) > 1 else None
    AppSimulador(cfg).mainloop()


if __name__ == "__main__":
    main()
