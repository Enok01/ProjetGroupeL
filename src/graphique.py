"""Visualisation (membre D).

Contient GraphiqueFrame (vue matplotlib 2D ou 3D des astres, orbites et trajectoires),
PanneauProjectile (infos + graphique v(t)) et FormulaireProjectile (lancement).
Les panneaux ne parlent qu'à App (main.py) par des fonctions de rappel ;
ce fichier n'importe jamais main.py.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

import customtkinter as ctk
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.colors import is_color_like
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from astre import Projectile


# ============================================================================
# GraphiqueFrame : vue de la simulation
# ============================================================================

FOND = "#0B0E1A"
GRILLE = "#2A2F45"
TEXTE = "#C8CCDA"
COULEUR_COLLISION = "#FF4D4D"
MARGE = 1.15


class GraphiqueFrame(ctk.CTkFrame):
    """Vue graphique de la simulation.

    Les objets matplotlib sont créés une fois dans :meth:`configurer`, puis
    :meth:`rafraichir` met seulement à jour leurs données (``set_data`` ou
    ``set_data_3d``) avant ``canvas.draw_idle()``. La barre d'outils matplotlib donne
    le zoom et le déplacement (P3). Un clic sur une trajectoire
    appelle ``on_selection(nom)`` (P3).

    Le bouton « Vue 3D » / « Vue 2D » bascule entre la vue de dessus (plan x, y)
    et une vue en perspective que l'on fait tourner à la souris. La simulation est
    toujours calculée en 3D : seule la vue change.
    """

    def __init__(self, parent, on_selection: Callable[[str], None] | None = None, **kwargs) -> None:
        super().__init__(parent, **kwargs)
        self._on_selection = on_selection
        self.figure = Figure(figsize=(7, 6), dpi=100, facecolor=FOND)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        barre = ctk.CTkFrame(self, fg_color="transparent")
        barre.pack(side="bottom", fill="x")
        self.toolbar = NavigationToolbar2Tk(self.canvas, barre, pack_toolbar=False)
        self.toolbar.pack(side="left", fill="x")
        ctk.CTkButton(barre, text="Recentrer", width=90, command=self.recentrer).pack(side="right", padx=6, pady=4)
        self.mode_3d = False
        self.var_noms = ctk.BooleanVar(value=True)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.canvas.mpl_connect("pick_event", self._sur_pick)
        self._sim = None
        self._selection: str | None = None
        self.ax = None

    # ------------------------------------------------------------ création
    def configurer(self, sim) -> None:
        """(Re)crée les axes et tous les tracés pour ``sim`` (au chargement ou quand les objets changent)."""
        self._sim = sim
        self.figure.clear()
        if self.mode_3d:
            self.ax = self.figure.add_subplot(111, projection="3d", facecolor=FOND)
            for axe in (self.ax.xaxis, self.ax.yaxis, self.ax.zaxis):
                axe.set_pane_color((1, 1, 1, 0.03))
                axe.line.set_color(GRILLE)
                axe._axinfo["grid"].update(color=GRILLE, linewidth=0.5)
            self.ax.set_zlabel("z (UA)", color=TEXTE)
            self.figure.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
            vide = ([], [], [])
        else:
            self.ax = self.figure.add_subplot(111, facecolor=FOND)
            self.ax.set_aspect("equal", adjustable="box")
            self.ax.grid(color=GRILLE, linewidth=0.5)
            for cote in self.ax.spines.values():
                cote.set_color(GRILLE)
            self.figure.subplots_adjust(left=0.08, right=0.98, top=0.95, bottom=0.07)
            vide = ([], [])
        self.ax.set_xlabel("x (UA)", color=TEXTE)
        self.ax.set_ylabel("y (UA)", color=TEXTE)
        self.ax.tick_params(colors=TEXTE, labelsize=8)

        self._orbites, self._marqueurs, self._noms = {}, {}, {}
        for a in sim.astres:
            if a.distance > 0:
                (self._orbites[a.nom],) = self.ax.plot(*vide, color=a.couleur, lw=0.7, alpha=0.35)
                self._poser(self._orbites[a.nom], a.orbite(sim.temps()))   # fixe, sauf pour une lune
            (self._marqueurs[a.nom],) = self.ax.plot(*vide, "o", color=a.couleur, markersize=a.taille,
                                                     markeredgecolor=a.couleur, zorder=5)
            self._noms[a.nom] = self._texte(a.nom, TEXTE)
        self._trainees, self._tetes = {}, {}
        for p in sim.projectiles:
            (self._trainees[p.nom],) = self.ax.plot(*vide, "-", color=p.couleur, lw=1.2, picker=True, pickradius=6)
            (self._tetes[p.nom],) = self.ax.plot(*vide, "o", color=p.couleur, markersize=p.taille + 2,
                                                 picker=True, pickradius=8, zorder=6)
            self._noms[p.nom] = self._texte(p.nom, p.couleur)
            self._trainees[p.nom].nom_projectile = self._tetes[p.nom].nom_projectile = p.nom

        poignees = [Line2D([], [], marker="o", ls="", color=o.couleur, markersize=6, label=o.nom) for o in sim.objets()]
        legende = self.ax.legend(handles=poignees, loc="upper right", fontsize=7, framealpha=0.3,
                                 facecolor=FOND, edgecolor=GRILLE, labelcolor=TEXTE, ncols=1 if len(poignees) < 12 else 2)
        legende.set_zorder(20)
        self._label_temps = self.figure.text(0.01, 0.985, "", color=TEXTE, fontsize=9, va="top")
        self.recentrer()
        self.rafraichir(sim)

    def _texte(self, texte: str, couleur: str):
        origine = (0, 0, 0) if self.mode_3d else (0, 0)
        return self.ax.text(*origine, " " + texte, color=couleur, fontsize=7, clip_on=True)

    def _poser(self, artiste, points: np.ndarray) -> None:
        """Met à jour les données d'un tracé à partir d'un tableau (n, 3).

        En 2D, on garde x et y (vue de dessus) ; en 3D, on garde x, y et z.
        """
        if self.mode_3d:
            artiste.set_data_3d(points[:, 0], points[:, 1], points[:, 2])
        else:
            artiste.set_data(points[:, 0], points[:, 1])

    def _poser_texte(self, texte, point: np.ndarray, visible: bool) -> None:
        texte.set_visible(visible and self.var_noms.get())
        if visible:
            if self.mode_3d:
                texte.set_position_3d(tuple(point))
            else:
                texte.set_position(tuple(point[:2]))

    # ---------------------------------------------------------- mise à jour
    def rafraichir(self, sim) -> None:
        """Met à jour astres, orbites et trajectoires au pas courant de ``sim``."""
        if self.ax is None:
            return
        t, pas = sim.temps(), sim.pas
        for a in sim.astres:
            alpha = 1.0 if a.actif else 0.25
            pos = a.position(t)
            if a.nom in self._orbites:
                if a.parent is not None:
                    self._poser(self._orbites[a.nom], a.orbite(t))
                self._orbites[a.nom].set_alpha(0.35 if a.actif else 0.1)
            m = self._marqueurs[a.nom]
            self._poser(m, pos[None, :])
            m.set_alpha(alpha)
            m.set_markerfacecolor(a.couleur if a.actif else "none")
            self._poser_texte(self._noms[a.nom], pos, True)

        for p in sim.projectiles:
            trainee, tete = self._trainees[p.nom], self._tetes[p.nom]
            traj = p.trajectoire(pas)
            visible = p.actif and len(traj) > 0
            trainee.set_visible(visible)
            tete.set_visible(visible)
            self._poser_texte(self._noms[p.nom], traj[-1] if visible else None, visible)
            if not visible:
                continue
            self._poser(trainee, traj)
            self._poser(tete, traj[-1:])
            etat = p.etat_au_pas(pas)
            choisi = p.nom == self._selection
            trainee.set_linewidth(2.4 if choisi else 1.2)
            if etat == "collision":
                tete.set_marker("X")
                tete.set_color(COULEUR_COLLISION)
            elif etat == "expire":
                tete.set_marker("o")
                tete.set_color(p.couleur)
                tete.set_markerfacecolor("none")
            else:
                tete.set_marker("o")
                tete.set_color(p.couleur)
                tete.set_markerfacecolor(p.couleur)
            tete.set_markeredgecolor("#FFD700" if choisi else tete.get_color())

        self._label_temps.set_text(f"t = {t:.1f} j  ·  pas {pas}")
        self.canvas.draw_idle()

    def recentrer(self) -> None:
        """Cadre la vue sur tout le système (orbites et points de départ des projectiles)."""
        if self._sim is None or self.ax is None:
            return
        rayons = [a.distance * (1 + getattr(a, "excentricite", 0.0)) + (a.parent.distance if a.parent else 0)
                  for a in self._sim.astres]      # aphélie pour une ellipse
        rayons += [p.distance_initiale() for p in self._sim.projectiles]
        lim = (max(rayons, default=0.0) or 1.0) * MARGE
        self.ax.set_xlim(-lim, lim)
        self.ax.set_ylim(-lim, lim)
        if self.mode_3d:                         # z deux fois moins haut, à la même échelle que x et y
            self.ax.set_zlim(-lim / 2, lim / 2)
            self.ax.set_box_aspect((1, 1, 0.5))
            self.ax.view_init(elev=25, azim=-60)
        self.toolbar.update()                    # le bouton « Maison » revient à ce cadrage
        self.canvas.draw_idle()

    def maj_noms(self) -> None:
        """Affiche ou cache les noms des astres selon la case « Noms »."""
        if self._sim is not None:
            self.rafraichir(self._sim)

    def basculer_vue(self) -> None:
        """Passe de la vue 2D à la vue 3D (ou l'inverse) et redessine tout."""
        self.mode_3d = not self.mode_3d
        if self._sim is not None:
            self.configurer(self._sim)

    def selectionner(self, nom: str | None) -> None:
        """Met en évidence la trajectoire du projectile ``nom``."""
        self._selection = nom
        if self._sim is not None:
            self.rafraichir(self._sim)

    def _sur_pick(self, evenement) -> None:
        nom = getattr(evenement.artist, "nom_projectile", None)
        if nom and self._on_selection is not None:
            self._on_selection(nom)
