"""Vista 3D del acomodo (matplotlib incrustado en Tkinter)."""
from __future__ import annotations

import tkinter as tk

import matplotlib
matplotlib.use("TkAgg")
import numpy as np
from matplotlib import cm, colors as mcolors
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from simulador.contenedor import Contenedor

COLOR_RESALTE = (0.85, 0.05, 0.05, 1.0)
VISTAS = {"Isométrica": (25, -55), "Superior": (90, -90), "Frontal": (0, -90), "Lateral": (0, 0)}


class Vista3D(tk.Frame):
    def __init__(self, master, **kw):
        super().__init__(master, **kw)
        self.fig = Figure(figsize=(7, 6), dpi=100)
        self.fig.subplots_adjust(left=0.0, right=0.88, top=0.93, bottom=0.02)
        self.ax = self.fig.add_subplot(111, projection="3d")
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        barra = NavigationToolbar2Tk(self.canvas, self, pack_toolbar=False)
        barra.update()
        barra.pack(side=tk.BOTTOM, fill=tk.X)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self._cbar = None
        self._vista = VISTAS["Isométrica"]
        self.ax.view_init(*self._vista)

    def poner_vista(self, nombre: str) -> None:
        self._vista = VISTAS[nombre]
        self.ax.view_init(*self._vista)
        self.canvas.draw_idle()

    def guardar_imagen(self, ruta: str) -> None:
        self.fig.savefig(ruta, dpi=150, bbox_inches="tight")

    # ------------------------------------------------------------------
    def dibujar(self, cont: Contenedor | None, modo_color: str = "tipo",
                resaltar_id: int | None = None, peso_max: float = 1.0, titulo: str = "") -> None:
        elev, azim = self.ax.elev, self.ax.azim
        self.ax.cla()
        if self._cbar is not None:
            self._cbar.remove()
            self._cbar = None
        if cont is None:
            self.canvas.draw_idle()
            return
        W, D, H = cont.W, cont.D, cont.H
        relleno = cont.ocupacion > 0
        caras = np.zeros(relleno.shape + (4,))
        bordes = np.zeros(relleno.shape + (4,))
        bordes[...] = (0.1, 0.1, 0.1, 0.55)
        mapa = cm.get_cmap("YlOrRd") if hasattr(cm, "get_cmap") else matplotlib.colormaps["YlOrRd"]
        norma = mcolors.Normalize(vmin=0, vmax=max(peso_max, 1e-9))
        tipos_presentes = {}
        for c in cont.cajas:
            ce = c.celdas
            if modo_color == "peso":
                rgba = mapa(0.15 + 0.85 * norma(c.item.peso))
            else:
                rgba = mcolors.to_rgba(c.item.tipo.color)
                tipos_presentes[c.item.tipo.nombre] = c.item.tipo.color
            alfa = 0.45 if c.item.fragil else 0.95
            caras[ce[:, 0], ce[:, 1], ce[:, 2]] = (*rgba[:3], alfa)
            if c.id == resaltar_id:
                bordes[ce[:, 0], ce[:, 1], ce[:, 2]] = COLOR_RESALTE
        if relleno.any():
            self.ax.voxels(relleno, facecolors=caras, edgecolors=bordes, linewidth=0.6)

        self._contorno(W, D, H)
        self.ax.set_xlim(0, W); self.ax.set_ylim(0, D); self.ax.set_zlim(0, H)
        self.ax.set_box_aspect((W, D, H))
        self.ax.set_xticks(range(W + 1)); self.ax.set_yticks(range(D + 1))
        self.ax.set_zticks(range(0, H + 1, max(1, H // 8)))
        self.ax.tick_params(labelsize=7)
        self.ax.set_xlabel("X (ancho)", fontsize=8)
        self.ax.set_ylabel("Y (profundidad)", fontsize=8)
        self.ax.set_zlabel("Z (alto)", fontsize=8)
        self.ax.set_title(titulo, fontsize=10)
        self.ax.view_init(elev, azim)

        if modo_color == "peso":
            sm = cm.ScalarMappable(norm=norma, cmap=mapa)
            self._cbar = self.fig.colorbar(sm, ax=self.ax, shrink=0.55, pad=0.02)
            self._cbar.set_label("Peso (kg)", fontsize=8)
        elif tipos_presentes:
            handles = [Patch(color=col, label=n) for n, col in tipos_presentes.items()]
            self.ax.legend(handles=handles, loc="upper left", fontsize=7, framealpha=0.8,
                           bbox_to_anchor=(0.0, 1.0))
        self.canvas.draw_idle()

    def _contorno(self, W: int, D: int, H: int) -> None:
        """Dibuja las aristas del área de acomodo y la cuadrícula del piso."""
        esquinas = np.array([[x, y, z] for x in (0, W) for y in (0, D) for z in (0, H)])
        for i in range(8):
            for j in range(i + 1, 8):
                if np.count_nonzero(esquinas[i] != esquinas[j]) == 1:
                    p = esquinas[[i, j]].T
                    self.ax.plot(*p, color="0.35", linewidth=1.0)
        for x in range(1, W):
            self.ax.plot([x, x], [0, D], [0, 0], color="0.8", linewidth=0.5)
        for y in range(1, D):
            self.ax.plot([0, W], [y, y], [0, 0], color="0.8", linewidth=0.5)
