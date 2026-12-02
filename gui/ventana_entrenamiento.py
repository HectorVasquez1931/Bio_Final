"""Ventana para entrenar el algoritmo genético desde la interfaz.

El GA corre en un hilo de fondo para no congelar la ventana. El hilo publica
cada generación en una cola (Observer → cola) y la ventana la lee con after().
"""
from __future__ import annotations

import os
import queue
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from algoritmo.aptitud import CoefAptitud, FuncionAptitud
from algoritmo.comparacion import comparar
from algoritmo.evolutivo import AlgoritmoGenetico, ResultadoEvolucion, graficar_convergencia
from algoritmo.operadores import CRUCES, MUTACIONES, SELECCIONES
from simulador.config import ConfigSimulacion
from simulador.contenedor import CARACTERISTICAS

CAMPOS = (  # (clave, etiqueta, valor inicial, tipo)
    ("poblacion", "Tamaño de población", 30, int),
    ("generaciones", "Generaciones", 20, int),
    ("episodios", "Episodios por individuo", 6, int),
    ("episodios_prueba", "Episodios de prueba", 15, int),
    ("elitismo", "Elitismo (individuos)", 2, int),
    ("prob_cruce", "Probabilidad de cruce", 0.9, float),
    ("prob_mutacion", "Probabilidad de mutación (gen)", 0.2, float),
    ("sigma", "σ inicial de mutación", 0.3, float),
    ("semilla", "Semilla del GA", 0, int),
    ("procesos", "Procesos en paralelo", 1, int),
    ("c_huecos", "Coef. penalización huecos", CoefAptitud.huecos, float),
    ("c_pesado", "Coef. pesada sobre ligera", CoefAptitud.pesado, float),
    ("c_altura_cg", "Coef. altura del CG", CoefAptitud.altura_cg, float),
)


class VentanaEntrenamiento(tk.Toplevel):
    def __init__(self, master, obtener_config, al_usar_pesos):
        super().__init__(master)
        self.title("Entrenamiento — Algoritmo genético")
        self.geometry("1180x780")
        self.transient(master)
        self._obtener_config = obtener_config
        self._al_usar_pesos = al_usar_pesos
        self._cola: queue.Queue = queue.Queue()
        self._cancelar = threading.Event()
        self._hilo: threading.Thread | None = None
        self._historial: list[dict] = []
        self.resultado: ResultadoEvolucion | None = None
        self._config_usada: ConfigSimulacion | None = None
        self._construir()
        self.protocol("WM_DELETE_WINDOW", self._cerrar)

    # ------------------------------------------------------------------
    def _construir(self):
        izq = ttk.Frame(self, padding=8)
        izq.pack(side="left", fill="y")
        par = ttk.LabelFrame(izq, text="Parámetros del GA", padding=6)
        par.pack(fill="x")
        self._vars = {}
        for r, (k, txt, ini, _t) in enumerate(CAMPOS):
            ttk.Label(par, text=txt).grid(row=r, column=0, sticky="w", pady=1)
            v = tk.StringVar(value=str(ini))
            ttk.Entry(par, textvariable=v, width=8).grid(row=r, column=1, padx=4, pady=1)
            self._vars[k] = v
        r = len(CAMPOS)
        self._op = {}
        for i, (k, txt, opciones, ini) in enumerate((("seleccion", "Selección", SELECCIONES, "torneo"),
                                                      ("cruce", "Cruce", CRUCES, "blx"),
                                                      ("mutacion", "Mutación", MUTACIONES, "gaussiana"))):
            ttk.Label(par, text=txt).grid(row=r + i, column=0, sticky="w", pady=1)
            v = tk.StringVar(value=ini)
            ttk.Combobox(par, textvariable=v, values=list(opciones), state="readonly", width=11).grid(
                row=r + i, column=1, padx=4, pady=1)
            self._op[k] = v
        ttk.Label(izq, text=f"Núcleos disponibles: {os.cpu_count()}\n"
                            "Se entrena con el escenario actual\nde la ventana principal.",
                  foreground="gray30").pack(anchor="w", pady=6)

        bot = ttk.Frame(izq)
        bot.pack(fill="x", pady=4)
        self.btn_iniciar = ttk.Button(bot, text="▶ Iniciar", command=self.iniciar)
        self.btn_iniciar.pack(fill="x")
        self.btn_detener = ttk.Button(bot, text="■ Detener", command=self.detener, state="disabled")
        self.btn_detener.pack(fill="x", pady=2)
        self.btn_usar = ttk.Button(bot, text="Usar mejores pesos en el simulador", command=self.usar,
                                   state="disabled")
        self.btn_usar.pack(fill="x", pady=(10, 2))
        self.btn_guardar = ttk.Button(bot, text="Guardar resultados…", command=self.guardar, state="disabled")
        self.btn_guardar.pack(fill="x")

        der = ttk.Frame(self, padding=(0, 8, 8, 8))
        der.pack(side="left", fill="both", expand=True)
        self.fig = Figure(figsize=(7, 3.3), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=der)
        self._dibujar()

        self.progreso = ttk.Progressbar(der, maximum=100, style="Util.Horizontal.TProgressbar")
        self.lbl_estado = ttk.Label(der, text="Listo para entrenar.")
        abajo = ttk.Frame(der)
        abajo.pack(side="bottom", fill="x", pady=(6, 0))
        self.lbl_estado.pack(side="bottom", anchor="w")
        self.progreso.pack(side="bottom", fill="x", pady=4)
        self.canvas.get_tk_widget().pack(side="top", fill="both", expand=True)
        genes = ttk.LabelFrame(abajo, text="Mejor individuo (pesos)", padding=4)
        genes.pack(side="left", fill="y")
        self.lbl_genes = {}
        for i, k in enumerate(CARACTERISTICAS):
            ttk.Label(genes, text=k).grid(row=i, column=0, sticky="w")
            l = ttk.Label(genes, text="—", width=8, anchor="e", font=("TkFixedFont", 9))
            l.grid(row=i, column=1)
            self.lbl_genes[k] = l
        comp = ttk.LabelFrame(abajo, text="Comparación con semillas de prueba", padding=4)
        comp.pack(side="left", fill="both", expand=True, padx=(6, 0))
        cols = ("aptitud", "utilizacion", "huecos", "pesado", "rechazadas")
        self.tabla = ttk.Treeview(comp, columns=cols, height=5)
        self.tabla.heading("#0", text="Política")
        self.tabla.column("#0", width=165)
        for c, t in zip(cols, ("Aptitud", "Utiliz.", "Huecos", "Pes./lig.", "No caben")):
            self.tabla.heading(c, text=t)
            self.tabla.column(c, width=70, anchor="e")
        self.tabla.pack(fill="both", expand=True)

    # ------------------------------------------------------------------
    def _leer(self) -> dict:
        p = {}
        for k, txt, _ini, tipo in CAMPOS:
            try:
                p[k] = tipo(self._vars[k].get())
            except ValueError:
                raise ValueError(f"'{txt}' debe ser {'entero' if tipo is int else 'número'}")
        if p["poblacion"] < 4 or p["generaciones"] < 1 or p["episodios"] < 1:
            raise ValueError("Población ≥ 4, generaciones ≥ 1 y episodios ≥ 1")
        if not 0 <= p["elitismo"] < p["poblacion"]:
            raise ValueError("El elitismo debe ser menor que la población")
        return p | {k: v.get() for k, v in self._op.items()}

    def iniciar(self):
        try:
            cfg = self._obtener_config()
            p = self._leer()
        except ValueError as e:
            messagebox.showerror("Parámetros", str(e), parent=self)
            return
        self._config_usada = cfg
        self._historial.clear()
        self.resultado = None
        self.tabla.delete(*self.tabla.get_children())
        self._cancelar.clear()
        for b, est in ((self.btn_iniciar, "disabled"), (self.btn_detener, "normal"),
                       (self.btn_usar, "disabled"), (self.btn_guardar, "disabled")):
            b.configure(state=est)
        self._t0 = time.perf_counter()
        self._hilo = threading.Thread(target=self._trabajo, args=(cfg, p), daemon=True)
        self._hilo.start()
        self.after(100, self._revisar_cola)

    def _trabajo(self, cfg: ConfigSimulacion, p: dict):
        """Se ejecuta en el hilo de fondo. Solo se comunica a través de la cola."""
        try:
            coef = CoefAptitud(p["c_huecos"], p["c_pesado"], p["c_altura_cg"])
            funcion = FuncionAptitud(cfg, list(range(1000, 1000 + p["episodios"])), coef)
            mut = MUTACIONES[p["mutacion"]]
            mut = mut(p["prob_mutacion"], p["sigma"]) if p["mutacion"] == "gaussiana" else mut(p["prob_mutacion"])
            ga = AlgoritmoGenetico(funcion, len(CARACTERISTICAS), poblacion=p["poblacion"],
                                   elitismo=p["elitismo"], prob_cruce=p["prob_cruce"],
                                   seleccion=SELECCIONES[p["seleccion"]](), cruce=CRUCES[p["cruce"]](),
                                   mutacion=mut, generaciones=p["generaciones"], semilla=p["semilla"],
                                   n_procesos=p["procesos"], cancelar=self._cancelar)
            ga.suscribir(lambda r: self._cola.put(("gen", r)))
            res = ga.ejecutar()
            self._cola.put(("estado", "Comparando con semillas de prueba…"))
            sem_prueba = list(range(5000, 5000 + p["episodios_prueba"]))
            tabla = comparar(funcion, res.mejor_vector, sem_prueba)
            res.extra = {"escenario": cfg.a_dict(), "aptitud": funcion.describir(),
                         "semillas_prueba": sem_prueba, "comparacion_prueba": tabla}
            self._cola.put(("fin", (res, tabla)))
        except Exception as e:  # noqa: BLE001  (se reporta en la GUI)
            self._cola.put(("error", str(e)))

    def _revisar_cola(self):
        ultimo_gen = None
        try:
            while True:
                tipo, dato = self._cola.get_nowait()
                if tipo == "gen":
                    self._historial.append({k: v for k, v in dato.items() if k != "mejor_vector"})
                    ultimo_gen = dato
                elif tipo == "estado":
                    self.lbl_estado.configure(text=dato)
                elif tipo == "fin":
                    self._terminar(*dato)
                    return
                elif tipo == "error":
                    self._restablecer_botones()
                    messagebox.showerror("Entrenamiento", dato, parent=self)
                    return
        except queue.Empty:
            pass
        if ultimo_gen is not None:
            self._mostrar_generacion(ultimo_gen)
        if self.winfo_exists():
            self.after(150, self._revisar_cola)

    def _mostrar_generacion(self, r: dict):
        g, total = r["generacion"], r["total"]
        self.progreso["value"] = 100 * g / max(1, total)
        self.lbl_estado.configure(
            text=f"Generación {g}/{total} · mejor {r['mejor']:.4f} · promedio {r['promedio']:.4f} · "
                 f"diversidad {r['diversidad']:.3f} · {time.perf_counter() - self._t0:.1f} s")
        for k, v in zip(CARACTERISTICAS, r["mejor_vector"]):
            self.lbl_genes[k].configure(text=f"{v:+.3f}")
        self._dibujar()

    def _dibujar(self):
        self.ax.cla()
        if self._historial:
            graficar_convergencia(self._historial, ax=self.ax)
        else:
            self.ax.set_title("Convergencia del algoritmo genético")
            self.ax.set_xlabel("Generación"); self.ax.set_ylabel("Aptitud")
            self.ax.grid(alpha=0.3)
        self.fig.tight_layout()
        self.canvas.draw_idle()

    def _terminar(self, res: ResultadoEvolucion, tabla: dict):
        self.resultado = res
        self._historial = list(res.historial)
        self._dibujar()
        for n, m in tabla.items():
            self.tabla.insert("", "end", text=n, values=(
                f"{m['aptitud']:.4f}", f"{m['utilizacion']:.1%}", f"{m['huecos_rel']:.1%}",
                f"{m['pesado_sobre_ligero']:.1f}", f"{m['rechazadas']:.1f}"))
        self.progreso["value"] = 100
        estado = "Detenido" if res.cancelado else "Terminado"
        self.lbl_estado.configure(text=f"{estado} en {res.duracion_s:.1f} s · mejor aptitud "
                                       f"(entrenamiento) {res.mejor_aptitud:.4f}")
        self._restablecer_botones()
        self.btn_usar.configure(state="normal")
        self.btn_guardar.configure(state="normal")

    def _restablecer_botones(self):
        self.btn_iniciar.configure(state="normal")
        self.btn_detener.configure(state="disabled")

    # ------------------------------------------------------------------
    def detener(self):
        self._cancelar.set()
        self.lbl_estado.configure(text="Deteniendo al terminar la evaluación actual…")

    def usar(self):
        if self.resultado is not None:
            self._al_usar_pesos(self.resultado.mejores_pesos)

    def guardar(self):
        if self.resultado is None:
            return
        Path("resultados").mkdir(exist_ok=True)
        ruta = filedialog.askdirectory(parent=self, initialdir="resultados",
                                       title="Carpeta donde guardar los resultados")
        if ruta:
            d = self.resultado.guardar(Path(ruta) / time.strftime("ga_%Y%m%d_%H%M%S"))
            messagebox.showinfo("Resultados", f"Guardados en:\n{d}", parent=self)

    def _cerrar(self):
        self._cancelar.set()
        self.destroy()
