"""Panel de métricas, vista previa de las próximas cajas y bitácora de eventos."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from simulador.piezas import Item

METRICAS = (
    ("colocadas", "Cajas colocadas"),
    ("rechazadas", "Cajas que no cupieron"),
    ("utilizacion", "Utilización del área"),
    ("densidad", "Densidad (hasta altura máx.)"),
    ("altura_maxima", "Altura máxima"),
    ("huecos", "Huecos atrapados"),
    ("peso_total", "Peso total"),
    ("centro_gravedad", "Centro de gravedad"),
    ("pesado_sobre_ligero", "Pesada sobre ligera (pares)"),
)


class PanelEstadisticas(ttk.Frame):
    def __init__(self, master, **kw):
        super().__init__(master, **kw)
        met = ttk.LabelFrame(self, text="Resultados", padding=6)
        met.pack(fill="x", padx=4, pady=4)
        self._lbl = {}
        for r, (k, txt) in enumerate(METRICAS):
            ttk.Label(met, text=txt + ":").grid(row=r, column=0, sticky="w")
            lbl = ttk.Label(met, text="—", font=("TkDefaultFont", 9, "bold"))
            lbl.grid(row=r, column=1, sticky="e")
            self._lbl[k] = lbl
        met.columnconfigure(1, weight=1)
        self.v_barra = tk.DoubleVar()
        estilo = ttk.Style(self)
        estilo.configure("Util.Horizontal.TProgressbar", background="#59A14F", troughcolor="#e6e6e6")
        self.barra = ttk.Progressbar(met, maximum=100, variable=self.v_barra,
                                     style="Util.Horizontal.TProgressbar")
        self.barra.grid(row=len(METRICAS), column=0, columnspan=2, sticky="ew", pady=(6, 0))

        prev = ttk.LabelFrame(self, text="Próximas cajas", padding=6)
        prev.pack(fill="x", padx=4, pady=4)
        self._prev = []
        for i in range(4):
            fila = ttk.Frame(prev)
            fila.pack(fill="x")
            muestra = tk.Label(fila, width=2, bg="#dddddd")
            muestra.pack(side="left", padx=(0, 4), pady=1)
            txt = ttk.Label(fila, text="", font=("TkDefaultFont", 9, "bold" if i == 0 else "normal"))
            txt.pack(side="left")
            self._prev.append((muestra, txt))

        log = ttk.LabelFrame(self, text="Bitácora", padding=4)
        log.pack(fill="both", expand=True, padx=4, pady=4)
        self.lista = tk.Listbox(log, height=10, font=("TkFixedFont", 8), activestyle="none")
        sb = ttk.Scrollbar(log, orient="vertical", command=self.lista.yview)
        self.lista.configure(yscrollcommand=sb.set)
        self.lista.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

    # ------------------------------------------------------------------
    def mostrar(self, r: dict) -> None:
        total = r.get("total")
        fmt = {
            "colocadas": f"{r['colocadas']}" + (f" / {total}" if total else ""),
            "rechazadas": str(r["rechazadas"]),
            "utilizacion": f"{r['utilizacion']:.1%}",
            "densidad": f"{r['densidad']:.1%}",
            "altura_maxima": str(r["altura_maxima"]),
            "huecos": str(r["huecos"]),
            "peso_total": f"{r['peso_total']:g} kg",
            "centro_gravedad": ("—" if r["centro_gravedad"] is None
                                else "({:.1f}, {:.1f}, {:.1f})".format(*r["centro_gravedad"])),
            "pesado_sobre_ligero": str(r["pesado_sobre_ligero"]),
        }
        for k, v in fmt.items():
            self._lbl[k].configure(text=v)
        self.v_barra.set(round(100 * r["utilizacion"], 1))

    def mostrar_proximas(self, items: list[Item]) -> None:
        for i, (muestra, txt) in enumerate(self._prev):
            if i < len(items):
                it = items[i]
                extra = " · frágil" if it.fragil else ""
                muestra.configure(bg=it.tipo.color)
                txt.configure(text=f"{'► ' if i == 0 else ''}{it.tipo.nombre}  ({it.peso:g} kg{extra})")
            else:
                muestra.configure(bg="#eeeeee")
                txt.configure(text="")

    def registrar(self, texto: str, color: str | None = None) -> None:
        self.lista.insert("end", texto)
        if color:
            self.lista.itemconfigure("end", foreground=color)
        self.lista.see("end")

    def limpiar_bitacora(self) -> None:
        self.lista.delete(0, "end")
