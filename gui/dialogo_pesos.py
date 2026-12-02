"""Diálogo para ver/editar los pesos de la política heurística (cromosoma del GA)."""
from __future__ import annotations

import json
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from simulador.contenedor import CARACTERISTICAS
from simulador.politicas import PESOS_POR_DEFECTO

DESCRIPCIONES = {
    "altura_tope": "Altura a la que queda la parte superior de la caja",
    "altura_base": "Altura a la que descansa la caja",
    "huecos_creados": "Espacios vacíos que quedan atrapados",
    "soporte": "Qué tanto de la base queda apoyada",
    "contacto_lateral": "Contacto con paredes u otras cajas",
    "pesado_sobre_ligero": "Apoyarse sobre cajas más ligeras",
    "momento_peso": "Caja pesada colocada alto",
    "dist_esquina": "Distancia al rincón (0, 0)",
    "aumento_altura": "Cuánto crece la pila",
}


class DialogoPesos(tk.Toplevel):
    def __init__(self, master, pesos: dict[str, float], al_aceptar):
        super().__init__(master)
        self.title("Pesos de la política heurística")
        self.transient(master)
        self.resizable(False, False)
        self._al_aceptar = al_aceptar
        marco = ttk.Frame(self, padding=10)
        marco.pack(fill="both", expand=True)
        ttk.Label(marco, text="Valor positivo = se prefiere; negativo = se evita.\n"
                              "Estos pesos son los genes que optimizará el algoritmo bioinspirado.",
                  foreground="gray25").grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 8))
        self._vars = {}
        for r, k in enumerate(CARACTERISTICAS, start=1):
            ttk.Label(marco, text=k, font=("TkDefaultFont", 9, "bold")).grid(row=r, column=0, sticky="w")
            v = tk.StringVar(value=f"{pesos.get(k, 0.0):g}")
            ttk.Entry(marco, textvariable=v, width=8).grid(row=r, column=1, padx=6)
            ttk.Label(marco, text=DESCRIPCIONES.get(k, ""), foreground="gray30").grid(row=r, column=2, sticky="w")
            self._vars[k] = v
        bot = ttk.Frame(marco)
        bot.grid(row=99, column=0, columnspan=3, pady=(10, 0), sticky="ew")
        ttk.Button(bot, text="Valores por defecto", command=self._defecto).pack(side="left")
        ttk.Button(bot, text="Cargar JSON…", command=self._cargar).pack(side="left", padx=4)
        ttk.Button(bot, text="Guardar JSON…", command=self._guardar).pack(side="left")
        ttk.Button(bot, text="Aceptar", command=self._aceptar).pack(side="right")
        ttk.Button(bot, text="Cancelar", command=self.destroy).pack(side="right", padx=4)
        self.grab_set()

    def _poner(self, pesos):
        for k, v in self._vars.items():
            v.set(f"{float(pesos.get(k, 0.0)):g}")

    def _leer(self) -> dict[str, float] | None:
        try:
            return {k: float(v.get()) for k, v in self._vars.items()}
        except ValueError:
            messagebox.showerror("Pesos", "Todos los pesos deben ser números.", parent=self)
            return None

    def _defecto(self):
        self._poner(PESOS_POR_DEFECTO)

    def _cargar(self):
        ruta = filedialog.askopenfilename(parent=self, filetypes=[("JSON", "*.json")])
        if ruta:
            try:
                with open(ruta, encoding="utf-8") as f:
                    self._poner(json.load(f))
            except (OSError, ValueError) as e:
                messagebox.showerror("Pesos", f"No se pudo leer el archivo:\n{e}", parent=self)

    def _guardar(self):
        p = self._leer()
        if p is None:
            return
        ruta = filedialog.asksaveasfilename(parent=self, defaultextension=".json",
                                            filetypes=[("JSON", "*.json")])
        if ruta:
            with open(ruta, "w", encoding="utf-8") as f:
                json.dump(p, f, indent=2)

    def _aceptar(self):
        p = self._leer()
        if p is not None:
            self._al_aceptar(p)
            self.destroy()
