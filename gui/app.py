"""Ventana principal: controlador que conecta los paneles (vista) con el Simulador (modelo)."""
from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from simulador.config import ConfigSimulacion, config_por_defecto
from simulador.entorno import EV_COLOCADA, EV_FIN, EV_RECHAZADA, EV_REINICIO, Evento, Simulador
from simulador.politicas import PESOS_POR_DEFECTO, PoliticaHeuristica, crear_politica

from .dialogo_pesos import DialogoPesos
from .panel_estadisticas import PanelEstadisticas
from .panel_parametros import PanelParametros
from .ventana_entrenamiento import VentanaEntrenamiento
from .vista_3d import VISTAS, Vista3D


class AppSimulador(tk.Tk):
    def __init__(self, config: ConfigSimulacion | None = None):
        super().__init__()
        self.title("Tetris 3D para acomodo de almacén — Simulador")
        self.geometry("1440x860")
        self.minsize(1100, 700)
        try:
            ttk.Style(self).theme_use("clam")
        except tk.TclError:
            pass

        self.sim: Simulador | None = None
        self.pesos = dict(PESOS_POR_DEFECTO)
        self.origen_pesos = "por defecto"
        self._ventana_ga = None
        self._corriendo = False
        self._silencioso = False
        self._ultima_id: int | None = None

        self._construir()
        self.parametros.cargar(config or config_por_defecto())
        self.aplicar()

    # ------------------------------------------------------------------
    def _construir(self):
        barra_menu = tk.Menu(self)
        archivo = tk.Menu(barra_menu, tearoff=False)
        archivo.add_command(label="Cargar escenario…", command=self.cargar_escenario)
        archivo.add_command(label="Guardar escenario…", command=self.guardar_escenario)
        archivo.add_separator()
        archivo.add_command(label="Exportar imagen del acomodo…", command=self.exportar_imagen)
        archivo.add_separator()
        archivo.add_command(label="Salir", command=self.destroy)
        barra_menu.add_cascade(label="Archivo", menu=archivo)
        ga = tk.Menu(barra_menu, tearoff=False)
        ga.add_command(label="Entrenar algoritmo genético…", command=self.abrir_entrenamiento)
        ga.add_command(label="Cargar pesos entrenados (JSON)…", command=self.cargar_pesos)
        ga.add_command(label="Restaurar pesos por defecto", command=lambda: self.usar_pesos(
            dict(PESOS_POR_DEFECTO), "por defecto"))
        barra_menu.add_cascade(label="Algoritmo genético", menu=ga)
        self.config(menu=barra_menu)

        izq = ttk.Frame(self)
        izq.pack(side="left", fill="y")
        self.parametros = PanelParametros(izq, al_editar_pesos=self.editar_pesos)
        self.parametros.pack(fill="both", expand=True)

        der = ttk.Frame(self)
        der.pack(side="right", fill="y")
        self.estadisticas = PanelEstadisticas(der, width=300)
        self.estadisticas.pack(fill="both", expand=True)

        centro = ttk.Frame(self)
        centro.pack(side="left", fill="both", expand=True)
        controles = ttk.Frame(centro, padding=(4, 4))
        controles.pack(side="top", fill="x")
        ttk.Button(controles, text="⟳ Aplicar y reiniciar", command=self.aplicar).pack(side="left")
        ttk.Button(controles, text="▶| Paso", command=self.un_paso).pack(side="left", padx=2)
        self.btn_ejecutar = ttk.Button(controles, text="▶ Ejecutar", command=self.alternar_ejecucion)
        self.btn_ejecutar.pack(side="left", padx=2)
        ttk.Button(controles, text="⏭ Hasta el final", command=self.hasta_el_final).pack(side="left", padx=2)
        ttk.Label(controles, text="  Velocidad").pack(side="left")
        self.v_vel = tk.IntVar(value=60)
        ttk.Scale(controles, from_=1, to=100, variable=self.v_vel, length=110).pack(side="left")

        ver = ttk.Frame(centro, padding=(4, 0))
        ver.pack(side="top", fill="x")
        ttk.Label(ver, text="Colorear por:").pack(side="left")
        self.v_color = tk.StringVar(value="tipo")
        for txt, val in (("Tipo", "tipo"), ("Peso", "peso")):
            ttk.Radiobutton(ver, text=txt, value=val, variable=self.v_color,
                            command=self.redibujar).pack(side="left")
        ttk.Label(ver, text="   Vista:").pack(side="left")
        for nombre in VISTAS:
            ttk.Button(ver, text=nombre, width=10,
                       command=lambda n=nombre: self.vista.poner_vista(n)).pack(side="left", padx=1)

        self.vista = Vista3D(centro)
        self.vista.pack(side="top", fill="both", expand=True)

        self.estado = ttk.Label(self, relief="sunken", anchor="w", padding=(6, 2))
        self.estado.pack(side="bottom", fill="x", before=izq)

    # -- Construcción del simulador ------------------------------------
    def _crear_politica(self):
        nombre = self.parametros.politica_seleccionada
        if nombre == PoliticaHeuristica.nombre:
            return PoliticaHeuristica(self.pesos)
        return crear_politica(nombre)

    def aplicar(self):
        self.detener()
        try:
            cfg = self.parametros.leer()
        except ValueError as e:
            messagebox.showerror("Parámetros inválidos", str(e), parent=self)
            return
        if self.sim is not None:
            self.sim.desuscribir(self._al_evento)
        self.estadisticas.limpiar_bitacora()
        self._ultima_id = None
        self.sim = Simulador(cfg, self._crear_politica(), observadores=[self._al_evento])
        self._al_evento(Evento(EV_REINICIO, 0, mensaje="Simulación lista"))

    # -- Observer: reacciona a cada evento del simulador --------------
    def _al_evento(self, ev: Evento):
        if ev.tipo == EV_COLOCADA:
            self._ultima_id = ev.caja.id
            self.estadisticas.registrar(f"{ev.paso:>4}  ✔ {ev.mensaje}")
        elif ev.tipo == EV_RECHAZADA:
            self.estadisticas.registrar(f"{ev.paso:>4}  ✘ {ev.mensaje}", "firebrick")
        elif ev.tipo == EV_FIN:
            self.estadisticas.registrar(f"■ {ev.mensaje}", "navy")
            self.detener()
        elif ev.tipo == EV_REINICIO:
            self.estadisticas.registrar(f"— {ev.mensaje} —", "gray40")
        if not self._silencioso:
            self.refrescar()

    def refrescar(self):
        if self.sim is None:
            return
        r = self.sim.resumen()
        self.estadisticas.mostrar(r)
        self.estadisticas.mostrar_proximas(self.sim.generador.vista_previa(4))
        self.redibujar()
        c = self.sim.config
        estado = "terminada: " + self.sim.motivo_fin if self.sim.terminado else "en curso"
        self.estado.configure(text=f"Área {c.ancho}x{c.profundidad}x{c.alto} · modo {c.modo} · "
                                   f"política: {self._desc_politica()} · semilla {c.semilla} · {estado}")

    def _desc_politica(self) -> str:
        if isinstance(self.sim.politica, PoliticaHeuristica):
            return f"{self.sim.politica.nombre} — pesos {self.origen_pesos}"
        return self.sim.politica.nombre

    def redibujar(self):
        if self.sim is None:
            return
        r = self.sim.resumen()
        titulo = f"Utilización {r['utilizacion']:.1%} · {r['colocadas']} cajas"
        self.vista.dibujar(self.sim.contenedor, self.v_color.get(), self._ultima_id,
                           self.sim.peso_ref, titulo)

    # -- Controles ------------------------------------------------------
    def un_paso(self):
        if self.sim is None:
            self.aplicar()
        if self.sim and not self.sim.terminado:
            self.sim.paso()

    def alternar_ejecucion(self):
        if self._corriendo:
            self.detener()
        else:
            if self.sim is None or self.sim.terminado:
                self.aplicar()
            self._corriendo = True
            self.btn_ejecutar.configure(text="❚❚ Pausa")
            self._tick()

    def _tick(self):
        if not self._corriendo or self.sim is None:
            return
        self.sim.paso()
        if self._corriendo and not self.sim.terminado:
            espera = int(1000 - 9.9 * self.v_vel.get())  # 1 → ~1 s, 100 → ~10 ms
            self.after(max(10, espera), self._tick)

    def detener(self):
        self._corriendo = False
        if hasattr(self, "btn_ejecutar"):
            self.btn_ejecutar.configure(text="▶ Ejecutar")

    def hasta_el_final(self):
        if self.sim is None:
            self.aplicar()
        self.detener()
        self._silencioso = True
        try:
            self.config(cursor="watch"); self.update_idletasks()
            self.sim.ejecutar()
        finally:
            self._silencioso = False
            self.config(cursor="")
        self.refrescar()

    # -- Pesos y archivos ----------------------------------------------
    def editar_pesos(self):
        DialogoPesos(self, self.pesos, lambda p: self.usar_pesos(p, "editados a mano"))

    def usar_pesos(self, pesos: dict, origen: str):
        """Aplica un vector de pesos a la política heurística y reinicia la simulación."""
        self.pesos = dict(pesos)
        self.origen_pesos = origen
        self.parametros.v_pol.set(PoliticaHeuristica.nombre)
        self.aplicar()
        self.estadisticas.registrar(f"— Pesos {origen} cargados —", "darkgreen")

    def cargar_pesos(self):
        ruta = filedialog.askopenfilename(parent=self, initialdir="resultados",
                                          filetypes=[("Pesos JSON", "*.json")])
        if not ruta:
            return
        try:
            pol = PoliticaHeuristica.cargar(ruta)
        except (OSError, ValueError) as e:
            messagebox.showerror("Pesos", f"No se pudo cargar:\n{e}", parent=self)
            return
        self.usar_pesos(pol.pesos, f"de {Path(ruta).name}")

    def abrir_entrenamiento(self):
        if self._ventana_ga is not None and self._ventana_ga.winfo_exists():
            self._ventana_ga.lift()
            return
        self._ventana_ga = VentanaEntrenamiento(
            self, obtener_config=self.parametros.leer,
            al_usar_pesos=lambda p: (self.usar_pesos(p, "del GA"), self.lift()))

    def guardar_escenario(self):
        try:
            cfg = self.parametros.leer()
        except ValueError as e:
            messagebox.showerror("Parámetros inválidos", str(e), parent=self)
            return
        ruta = filedialog.asksaveasfilename(parent=self, defaultextension=".json",
                                            initialdir="escenarios", filetypes=[("Escenario JSON", "*.json")])
        if ruta:
            cfg.guardar(ruta)

    def cargar_escenario(self):
        ruta = filedialog.askopenfilename(parent=self, initialdir="escenarios",
                                          filetypes=[("Escenario JSON", "*.json")])
        if not ruta:
            return
        try:
            self.parametros.cargar(ConfigSimulacion.cargar(ruta))
        except (OSError, ValueError, TypeError, KeyError) as e:
            messagebox.showerror("Escenario", f"No se pudo cargar:\n{e}", parent=self)
            return
        self.aplicar()

    def exportar_imagen(self):
        ruta = filedialog.asksaveasfilename(parent=self, defaultextension=".png",
                                            filetypes=[("PNG", "*.png"), ("PDF", "*.pdf"), ("SVG", "*.svg")])
        if ruta:
            self.vista.guardar_imagen(ruta)
