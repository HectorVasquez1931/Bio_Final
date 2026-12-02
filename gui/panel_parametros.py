"""Panel con los parámetros de entrada editables por el usuario."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from simulador.config import (MODO_ALMACEN, MODO_TETRIS, ORDEN_ALEATORIO, ORDEN_GRANDES,
                              ORDEN_LISTA, ORDEN_PESADAS, ConfigSimulacion, ItemPedido)
from simulador.piezas import CATALOGO, ROT_HORIZONTAL, ROT_NINGUNA, ROT_TODAS
from simulador.politicas import POLITICAS

ETQ_ORDEN = {"Aleatorio (llegada en línea)": ORDEN_ALEATORIO, "Como la lista": ORDEN_LISTA,
             "Pesadas primero": ORDEN_PESADAS, "Grandes primero": ORDEN_GRANDES}
ETQ_ROT = {"Sin rotación": ROT_NINGUNA, "Solo horizontal": ROT_HORIZONTAL,
           "Todas (24 giros)": ROT_TODAS}


def _inv(d: dict) -> dict:
    return {v: k for k, v in d.items()}


class MarcoDesplazable(ttk.Frame):
    """Frame con barra de desplazamiento vertical."""

    def __init__(self, master, ancho=380, **kw):
        super().__init__(master, **kw)
        self._lienzo = tk.Canvas(self, width=ancho, highlightthickness=0)
        barra = ttk.Scrollbar(self, orient="vertical", command=self._lienzo.yview)
        self.interior = ttk.Frame(self._lienzo)
        self.interior.bind("<Configure>", self._ajustar)
        self._lienzo.create_window((0, 0), window=self.interior, anchor="nw")
        self._lienzo.configure(yscrollcommand=barra.set)
        self._lienzo.pack(side="left", fill="both", expand=True)
        barra.pack(side="right", fill="y")
        for sec in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self._lienzo.bind_all(sec, self._rueda, add="+")

    def _ajustar(self, _e=None):
        self._lienzo.configure(scrollregion=self._lienzo.bbox("all"),
                               width=self.interior.winfo_reqwidth())

    def _rueda(self, e):
        w = self.winfo_containing(e.x_root, e.y_root)
        while w is not None and w is not self:
            w = w.master
        if w is None:
            return
        paso = -1 if (getattr(e, "num", 0) == 4 or getattr(e, "delta", 0) > 0) else 1
        self._lienzo.yview_scroll(paso, "units")


class PanelParametros(MarcoDesplazable):
    def __init__(self, master, al_cambiar_politica=None, al_editar_pesos=None, **kw):
        super().__init__(master, **kw)
        f = self.interior
        self._al_cambiar_politica = al_cambiar_politica

        # --- Área de acomodo ------------------------------------------
        area = ttk.LabelFrame(f, text="Área de acomodo (casillas)", padding=6)
        area.pack(fill="x", padx=4, pady=4)
        self.v_ancho, self.v_prof, self.v_alto = tk.IntVar(), tk.IntVar(), tk.IntVar()
        for i, (txt, var, hi) in enumerate((("Ancho X", self.v_ancho, 30), ("Profundidad Y", self.v_prof, 30),
                                            ("Alto Z", self.v_alto, 40))):
            ttk.Label(area, text=txt).grid(row=0, column=i, sticky="w")
            ttk.Spinbox(area, from_=1, to=hi, width=6, textvariable=var).grid(row=1, column=i, padx=2)
        pres = ttk.Frame(area)
        pres.grid(row=2, column=0, columnspan=3, pady=(6, 0), sticky="w")
        ttk.Label(pres, text="Base rápida:").pack(side="left")
        for n in (3, 4, 5, 6, 8):
            ttk.Button(pres, text=f"{n}x{n}", width=4,
                       command=lambda n=n: (self.v_ancho.set(n), self.v_prof.set(n))).pack(side="left", padx=1)

        # --- Simulación -----------------------------------------------
        sim = ttk.LabelFrame(f, text="Simulación", padding=6)
        sim.pack(fill="x", padx=4, pady=4)
        self.v_modo = tk.StringVar()
        ttk.Radiobutton(sim, text="Almacén (lista de cajas)", value=MODO_ALMACEN,
                        variable=self.v_modo).grid(row=0, column=0, columnspan=2, sticky="w")
        ttk.Radiobutton(sim, text="Tetris (piezas aleatorias hasta llenar)", value=MODO_TETRIS,
                        variable=self.v_modo).grid(row=1, column=0, columnspan=2, sticky="w")
        self.v_orden, self.v_rot, self.v_pol = tk.StringVar(), tk.StringVar(), tk.StringVar()
        filas = (("Orden de llegada", self.v_orden, list(ETQ_ORDEN)),
                 ("Rotaciones", self.v_rot, list(ETQ_ROT)),
                 ("Política", self.v_pol, list(POLITICAS)))
        for r, (txt, var, vals) in enumerate(filas, start=2):
            ttk.Label(sim, text=txt).grid(row=r, column=0, sticky="w", pady=1)
            ttk.Combobox(sim, textvariable=var, values=vals, state="readonly", width=24).grid(
                row=r, column=1, sticky="ew", pady=1)
        self.btn_pesos = ttk.Button(sim, text="Editar pesos de la heurística…", command=al_editar_pesos)
        self.btn_pesos.grid(row=5, column=0, columnspan=2, sticky="ew", pady=(2, 4))
        self.v_pol.trace_add("write", lambda *_: self._pol_cambio())
        self.v_semilla, self.v_max = tk.StringVar(), tk.IntVar()
        ttk.Label(sim, text="Semilla (vacío = azar)").grid(row=6, column=0, sticky="w")
        ttk.Entry(sim, textvariable=self.v_semilla, width=10).grid(row=6, column=1, sticky="w")
        ttk.Label(sim, text="Máx. piezas (Tetris)").grid(row=7, column=0, sticky="w")
        ttk.Spinbox(sim, from_=1, to=100000, width=8, textvariable=self.v_max).grid(row=7, column=1, sticky="w")

        # --- Restricciones --------------------------------------------
        res = ttk.LabelFrame(f, text="Restricciones físicas", padding=6)
        res.pack(fill="x", padx=4, pady=4)
        self.v_soporte = tk.DoubleVar()
        ttk.Label(res, text="Soporte mínimo de la base").grid(row=0, column=0, sticky="w")
        self.lbl_soporte = ttk.Label(res, width=5)
        self.lbl_soporte.grid(row=0, column=1, sticky="e")
        ttk.Scale(res, from_=0, to=1, variable=self.v_soporte,
                  command=lambda v: self.lbl_soporte.configure(text=f"{float(v):.0%}")).grid(
            row=1, column=0, columnspan=2, sticky="ew")
        self.v_prohibir, self.v_fragiles, self.v_term = tk.BooleanVar(), tk.BooleanVar(), tk.BooleanVar()
        ttk.Checkbutton(res, text="Prohibir caja pesada sobre ligera", variable=self.v_prohibir).grid(
            row=2, column=0, columnspan=2, sticky="w")
        ttk.Checkbutton(res, text="No apilar sobre cajas frágiles", variable=self.v_fragiles).grid(
            row=3, column=0, columnspan=2, sticky="w")
        ttk.Checkbutton(res, text="Detener en la primera caja que no quepa", variable=self.v_term).grid(
            row=4, column=0, columnspan=2, sticky="w")
        res.columnconfigure(0, weight=1)

        # --- Catálogo / pedido ----------------------------------------
        cat = ttk.LabelFrame(f, text="Cajas a acomodar (formas predeterminadas)", padding=6)
        cat.pack(fill="x", padx=4, pady=4)
        for c, txt in enumerate(("", "Forma", "Cant.", "Peso kg", "Frágil", "Vertical")):
            ttk.Label(cat, text=txt, font=("TkDefaultFont", 8, "bold")).grid(row=0, column=c, sticky="w")
        self.filas: dict[str, dict] = {}
        for r, (nombre, tipo) in enumerate(CATALOGO.items(), start=1):
            vars_ = {"cantidad": tk.IntVar(value=0), "peso": tk.DoubleVar(value=1.0),
                     "fragil": tk.BooleanVar(), "vertical": tk.BooleanVar()}
            tk.Label(cat, bg=tipo.color, width=2).grid(row=r, column=0, padx=(0, 3), pady=1)
            l, w, h = tipo.dims
            ttk.Label(cat, text=nombre).grid(row=r, column=1, sticky="w")
            ttk.Spinbox(cat, from_=0, to=999, width=4, textvariable=vars_["cantidad"]).grid(row=r, column=2)
            ttk.Spinbox(cat, from_=0, to=10000, increment=0.5, width=6,
                        textvariable=vars_["peso"]).grid(row=r, column=3)
            ttk.Checkbutton(cat, variable=vars_["fragil"]).grid(row=r, column=4)
            ttk.Checkbutton(cat, variable=vars_["vertical"]).grid(row=r, column=5)
            self.filas[nombre] = vars_
        ttk.Label(cat, text="Frágil: no se apila nada encima. Vertical: no se acuesta.",
                  font=("TkDefaultFont", 8), foreground="gray30").grid(row=99, column=0, columnspan=6,
                                                                        sticky="w", pady=(4, 0))
        self.lbl_volumen = ttk.Label(cat, font=("TkDefaultFont", 8))
        self.lbl_volumen.grid(row=100, column=0, columnspan=6, sticky="w")
        for v in [self.v_ancho, self.v_prof, self.v_alto] + [fv["cantidad"] for fv in self.filas.values()]:
            v.trace_add("write", lambda *_: self._actualizar_volumen())

    # ------------------------------------------------------------------
    def _pol_cambio(self):
        es_heur = self.v_pol.get() == "Heurística (pesos)"
        self.btn_pesos.state(["!disabled"] if es_heur else ["disabled"])
        if self._al_cambiar_politica:
            self._al_cambiar_politica(self.v_pol.get())

    def _actualizar_volumen(self):
        try:
            vol_cajas = sum(CATALOGO[n].volumen * int(fv["cantidad"].get()) for n, fv in self.filas.items())
            vol_area = int(self.v_ancho.get()) * int(self.v_prof.get()) * int(self.v_alto.get())
        except (tk.TclError, ValueError):
            return
        pct = vol_cajas / vol_area if vol_area else 0
        self.lbl_volumen.configure(
            text=f"Volumen de cajas: {vol_cajas} / área: {vol_area} casillas ({pct:.0%})",
            foreground="firebrick" if pct > 1 else "gray20")

    def cargar(self, cfg: ConfigSimulacion) -> None:
        self.v_ancho.set(cfg.ancho); self.v_prof.set(cfg.profundidad); self.v_alto.set(cfg.alto)
        self.v_modo.set(cfg.modo)
        self.v_orden.set(_inv(ETQ_ORDEN)[cfg.orden])
        self.v_rot.set(_inv(ETQ_ROT)[cfg.rotaciones])
        if not self.v_pol.get():
            self.v_pol.set(next(iter(POLITICAS)))
        self.v_semilla.set("" if cfg.semilla is None else str(cfg.semilla))
        self.v_max.set(cfg.max_piezas_tetris)
        self.v_soporte.set(cfg.soporte_minimo)
        self.lbl_soporte.configure(text=f"{cfg.soporte_minimo:.0%}")
        self.v_prohibir.set(cfg.prohibir_pesado_sobre_ligero)
        self.v_fragiles.set(cfg.respetar_fragiles)
        self.v_term.set(cfg.terminar_al_fallar)
        por_tipo = {p.tipo: p for p in cfg.pedido}
        for nombre, fv in self.filas.items():
            p = por_tipo.get(nombre, ItemPedido(nombre))
            fv["cantidad"].set(p.cantidad); fv["peso"].set(p.peso)
            fv["fragil"].set(p.fragil); fv["vertical"].set(p.mantener_vertical)
        self._actualizar_volumen()

    def leer(self) -> ConfigSimulacion:
        """Lee los widgets y construye la configuración (lanza ValueError si hay datos inválidos)."""
        try:
            semilla_txt = self.v_semilla.get().strip()
            pedido = [ItemPedido(n, int(fv["cantidad"].get()), float(fv["peso"].get()),
                                 bool(fv["fragil"].get()), bool(fv["vertical"].get()))
                      for n, fv in self.filas.items()]
            cfg = ConfigSimulacion(
                ancho=int(self.v_ancho.get()), profundidad=int(self.v_prof.get()), alto=int(self.v_alto.get()),
                modo=self.v_modo.get(), orden=ETQ_ORDEN[self.v_orden.get()],
                rotaciones=ETQ_ROT[self.v_rot.get()],
                soporte_minimo=round(float(self.v_soporte.get()), 2),
                prohibir_pesado_sobre_ligero=bool(self.v_prohibir.get()),
                respetar_fragiles=bool(self.v_fragiles.get()),
                terminar_al_fallar=bool(self.v_term.get()),
                max_piezas_tetris=int(self.v_max.get()),
                semilla=int(semilla_txt) if semilla_txt else None,
                pedido=pedido)
        except (tk.TclError, ValueError) as e:
            raise ValueError(f"Revisa los valores numéricos: {e}") from e
        cfg.validar()
        return cfg

    @property
    def politica_seleccionada(self) -> str:
        return self.v_pol.get()
