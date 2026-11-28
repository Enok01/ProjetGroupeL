"""Affichage : vue matplotlib 2D ou 3D (GraphiqueFrame), panneau Projectile et formulaire de lancement."""

from __future__ import annotations

from typing import Any, Callable, Sequence

import customtkinter as ctk
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.colors import is_color_like
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from astre import Projectile


# GraphiqueFrame : vue de la simulation

FOND = "#0B0E1A"
GRILLE = "#2A2F45"
TEXTE = "#C8CCDA"
COULEUR_COLLISION = "#FF4D4D"
MARGE = 1.15


class GraphiqueFrame(ctk.CTkFrame):
    """
    Vue graphique de la simulation.

    Les tracés matplotlib sont créés une fois dans configurer, puis rafraichir change seulement
    leurs données avant de redessiner. La barre d'outils matplotlib donne le zoom et le déplacement.
    Un clic sur une trajectoire appelle on_selection(nom). La simulation est toujours calculée
    en 3D : le bouton Vue 3D ne change que la vue.
    """

    def __init__(self, parent, on_selection: Callable[[str], None] | None = None, **kwargs) -> None:
        # matplotlib dans tkinter (Figure, FigureCanvasTkAgg, NavigationToolbar2Tk) : https://matplotlib.org/stable/gallery/user_interfaces/embedding_in_tk_sgskip.html
        # CTkFrame (cadre qui regroupe des widgets) : https://customtkinter.tomschimansky.com/documentation/widgets/frame
        # CTkButton : https://customtkinter.tomschimansky.com/documentation/widgets/button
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
        # mpl_connect("pick_event") : appelle _sur_pick quand on clique sur un tracé « picker »
        # https://matplotlib.org/stable/users/explain/figure/event_handling.html#object-picking
        self.canvas.mpl_connect("pick_event", self._sur_pick)
        self._sim = None
        self._selection: str | None = None
        self.ax = None

    # création
    def configurer(self, sim) -> None:
        """
        Crée les axes et tous les tracés (au chargement ou quand la liste des objets change).

        :param sim: la simulation à afficher
        """
        # Figure.add_subplot (axes 2D, ou 3D avec projection="3d") : https://matplotlib.org/stable/api/_as_gen/matplotlib.figure.Figure.add_subplot.html
        # Axes 3D (mplot3d) : https://matplotlib.org/stable/api/toolkits/mplot3d.html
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
            # Axes.set_aspect("equal") : une UA a la même longueur en x et en y
            # https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.set_aspect.html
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

        # Axes.plot (crée une ligne ou des marqueurs) : https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.plot.html
        # picker=True : la ligne réagit au clic (pick_event)
        self._orbites, self._marqueurs, self._noms = {}, {}, {}
        for a in sim.astres:
            if a.distance > 0:
                (self._orbites[a.nom],) = self.ax.plot(*vide, color=a.couleur, lw=0.7, alpha=0.35)
                self._poser(self._orbites[a.nom], a.orbite(sim.temps()))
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

        # Line2D (une entrée de légende par objet) : https://matplotlib.org/stable/api/_as_gen/matplotlib.lines.Line2D.html
        # Axes.legend : https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.legend.html
        poignees = [Line2D([], [], marker="o", ls="", color=o.couleur, markersize=6, label=o.nom) for o in sim.objets()]
        legende = self.ax.legend(handles=poignees, loc="upper right", fontsize=7, framealpha=0.3,
                                 facecolor=FOND, edgecolor=GRILLE, labelcolor=TEXTE, ncols=1 if len(poignees) < 12 else 2)
        legende.set_zorder(20)
        # Figure.text (texte placé sur la figure) : https://matplotlib.org/stable/api/_as_gen/matplotlib.figure.Figure.text.html
        self._label_temps = self.figure.text(0.01, 0.985, "", color=TEXTE, fontsize=9, va="top")
        self.recentrer()
        self.rafraichir(sim)

    def _texte(self, texte: str, couleur: str):
        """
        Crée le nom affiché à côté d'un objet.

        :param texte: le nom
        :param couleur: couleur du texte
        :return: l'objet texte matplotlib
        """
        # Axes.text : https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.text.html
        origine = (0, 0, 0) if self.mode_3d else (0, 0)
        return self.ax.text(*origine, " " + texte, color=couleur, fontsize=7, clip_on=True)

    def _poser(self, artiste, points: np.ndarray) -> None:
        """
        Met à jour les données d'un tracé. En 2D on garde x et y (vue de dessus), en 3D x, y et z.

        :param artiste: la ligne matplotlib
        :param points: les points, forme (n, 3)
        """
        # Line2D.set_data : https://matplotlib.org/stable/api/_as_gen/matplotlib.lines.Line2D.html#matplotlib.lines.Line2D.set_data
        # Line3D.set_data_3d : https://matplotlib.org/stable/api/_as_gen/mpl_toolkits.mplot3d.art3d.Line3D.html
        if self.mode_3d:
            artiste.set_data_3d(points[:, 0], points[:, 1], points[:, 2])
        else:
            artiste.set_data(points[:, 0], points[:, 1])

    def _poser_texte(self, texte, point: np.ndarray, visible: bool) -> None:
        """
        Place un nom à côté de son objet, ou le cache.

        :param texte: l'objet texte matplotlib
        :param point: position de l'objet, forme (3,)
        :param visible: False pour cacher le nom
        """
        texte.set_visible(visible and self.var_noms.get())
        if visible:
            if self.mode_3d:
                texte.set_position_3d(tuple(point))
            else:
                texte.set_position(tuple(point[:2]))

    # mise à jour
    def rafraichir(self, sim) -> None:
        """
        Met à jour astres, orbites et trajectoires au pas courant.

        :param sim: la simulation
        """
        # FigureCanvasBase.draw_idle (redessine dès que tkinter est libre) : https://matplotlib.org/stable/api/backend_bases_api.html#matplotlib.backend_bases.FigureCanvasBase.draw_idle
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
        """Cadre la vue sur tout le système : orbites (aphélie pour une ellipse) et départs des projectiles."""
        # Axes.set_xlim : https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.set_xlim.html
        # Axes3D.set_box_aspect (proportions de la boîte 3D) : https://matplotlib.org/stable/api/_as_gen/mpl_toolkits.mplot3d.axes3d.Axes3D.set_box_aspect.html
        # Axes3D.view_init (angle de vue de départ) : https://matplotlib.org/stable/api/_as_gen/mpl_toolkits.mplot3d.axes3d.Axes3D.view_init.html
        if self._sim is None or self.ax is None:
            return
        rayons = [a.distance * (1 + getattr(a, "excentricite", 0.0)) + (a.parent.distance if a.parent else 0)
                  for a in self._sim.astres]
        rayons += [p.distance_initiale() for p in self._sim.projectiles]
        lim = (max(rayons, default=0.0) or 1.0) * MARGE
        self.ax.set_xlim(-lim, lim)
        self.ax.set_ylim(-lim, lim)
        if self.mode_3d:
            # z deux fois moins haut, à la même échelle que x et y
            self.ax.set_zlim(-lim / 2, lim / 2)
            self.ax.set_box_aspect((1, 1, 0.5))
            self.ax.view_init(elev=25, azim=-60)
        # Le bouton « Maison » de la barre d'outils revient à ce cadrage
        self.toolbar.update()
        self.canvas.draw_idle()

    def maj_noms(self) -> None:
        """Affiche ou cache les noms selon la case Noms."""
        if self._sim is not None:
            self.rafraichir(self._sim)

    def basculer_vue(self) -> None:
        """Passe de la vue 2D à la vue 3D, ou l'inverse, et redessine tout."""
        self.mode_3d = not self.mode_3d
        if self._sim is not None:
            self.configurer(self._sim)

    def selectionner(self, nom: str | None) -> None:
        """
        Met en évidence la trajectoire d'un projectile.

        :param nom: nom du projectile, ou None
        """
        self._selection = nom
        if self._sim is not None:
            self.rafraichir(self._sim)

    def _sur_pick(self, evenement) -> None:
        """
        Clic sur une trajectoire ou une tête de projectile.

        :param evenement: l'événement PickEvent de matplotlib
        """
        nom = getattr(evenement.artist, "nom_projectile", None)
        if nom and self._on_selection is not None:
            self._on_selection(nom)


# PanneauProjectile

FOND_PANNEAU = "#1D1E26"
AUCUN = "(aucun)"


def _vecteur(v: np.ndarray | None, fmt: str = ".4f") -> str:
    """
    Écrit un vecteur sous la forme (x, y, z).

    :param v: le vecteur, ou None
    :param fmt: format de chaque nombre
    :return: le texte
    """
    return "—" if v is None else "(" + ", ".join(format(x, fmt) for x in v) + ")"


class PanneauProjectile(ctk.CTkFrame):
    """
    Panneau de droite : informations sur le projectile choisi et graphique v(t).

    Choisir un nom dans la liste appelle on_selection(nom) ; le bouton d'export appelle on_exporter().
    """

    LIGNES = [("etat", "État"), ("cible", "Cible"), ("age", "Âge"), ("position", "Position (UA)"),
              ("vitesse", "Vitesse (UA/j)"), ("v", "|v|"), ("a", "|a|"), ("masse", "Masse")]

    def __init__(
        self,
        parent,
        on_selection: Callable[[str], None],
        on_exporter: Callable[[], None] | None = None,
        **kwargs,
    ) -> None:
        # CTkComboBox (liste déroulante) : https://customtkinter.tomschimansky.com/documentation/widgets/combobox
        # CTkLabel : https://customtkinter.tomschimansky.com/documentation/widgets/label
        # Axes.axvline (ligne verticale du temps courant) : https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.axvline.html
        super().__init__(parent, **kwargs)
        self._on_selection = on_selection
        ctk.CTkLabel(self, text="Projectile", font=ctk.CTkFont(size=15, weight="bold")).pack(anchor="w", padx=10, pady=(8, 4))
        self.choix = ctk.CTkComboBox(self, values=[AUCUN], state="readonly", command=self._choisir)
        self.choix.set(AUCUN)
        self.choix.pack(fill="x", padx=10)

        grille = ctk.CTkFrame(self, fg_color="transparent")
        grille.pack(fill="x", padx=10, pady=8)
        self._valeurs: dict[str, ctk.CTkLabel] = {}
        for i, (cle, titre) in enumerate(self.LIGNES):
            ctk.CTkLabel(grille, text=titre, text_color="gray65", anchor="w").grid(row=i, column=0, sticky="w")
            self._valeurs[cle] = ctk.CTkLabel(grille, text="—", anchor="w", justify="left")
            self._valeurs[cle].grid(row=i, column=1, sticky="w", padx=(8, 0))

        self.figure = Figure(figsize=(3.2, 2.4), dpi=100, facecolor=FOND_PANNEAU)
        self.ax = self.figure.add_subplot(111, facecolor=FOND_PANNEAU)
        self.ax.set_title("Vitesse v(t)", color=TEXTE, fontsize=9)
        self.ax.set_xlabel("t (j)", color=TEXTE, fontsize=8)
        self.ax.set_ylabel("|v| (UA/j)", color=TEXTE, fontsize=8)
        self.ax.tick_params(colors=TEXTE, labelsize=7)
        for cote in self.ax.spines.values():
            cote.set_color("#3A3D4D")
        self.figure.subplots_adjust(left=0.24, right=0.96, top=0.88, bottom=0.2)
        (self._courbe,) = self.ax.plot([], [], color="#4FC3F7", lw=1.2)
        self._curseur = self.ax.axvline(0, color="#FFD700", lw=0.8, alpha=0.8)
        (self._point,) = self.ax.plot([], [], "o", color="#FFD700", markersize=4)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=6, pady=(0, 6))

        if on_exporter is not None:
            ctk.CTkButton(self, text="Exporter la trajectoire (CSV)", command=on_exporter).pack(fill="x", padx=10, pady=(0, 10))
        self._nb_points = -1

    def _choisir(self, nom: str) -> None:
        """
        Choix d'un nom dans la liste déroulante.

        :param nom: nom choisi
        """
        if nom != AUCUN:
            self._on_selection(nom)

    def maj_liste(self, noms: Sequence[str], selection: str | None) -> None:
        """
        Met à jour la liste déroulante des projectiles.

        :param noms: noms des projectiles
        :param selection: nom à afficher comme choisi
        """
        self.choix.configure(values=list(noms) or [AUCUN])
        self.choix.set(selection if selection in noms else AUCUN)
        self._nb_points = -1

    def afficher_infos(self, infos: dict[str, Any] | None) -> None:
        """
        Affiche les informations renvoyées par Simulation.infos_projectile, ou les efface.

        :param infos: le dictionnaire d'informations, ou None
        """
        infos = infos or {}
        textes = {
            "etat": infos.get("etat", "—"),
            "cible": infos.get("cible") or "—",
            "age": "—" if infos.get("age") is None else f"{infos['age']:.1f} j",
            "position": _vecteur(infos.get("position"), ".3f"),
            "vitesse": _vecteur(infos.get("vitesse"), ".4f"),
            "v": "—" if infos.get("v") is None else f"{infos['v']:.5f} UA/j",
            "a": "—" if infos.get("a") is None else f"{infos['a']:.3e} UA/j²",
            "masse": "—" if infos.get("masse") is None else f"{infos['masse']:.3g} M☉",
        }
        for cle, texte in textes.items():
            self._valeurs[cle].configure(text=texte)
        couleurs = {"actif": "#5BD67A", "collision": "#FF6B6B", "expire": "#F4B860"}
        self._valeurs["etat"].configure(text_color=couleurs.get(textes["etat"], TEXTE))

    def maj_graphique(self, t: np.ndarray, v: np.ndarray, t_courant: float) -> None:
        """
        Trace |v|(t) sur tout l'historique calculé, avec un repère au temps courant.

        :param t: temps (jours)
        :param v: norme de la vitesse (UA/j)
        :param t_courant: temps courant (jours)
        """
        # Line2D.set_data (nouvelles données de la courbe) : https://matplotlib.org/stable/api/_as_gen/matplotlib.lines.Line2D.html#matplotlib.lines.Line2D.set_data
        # numpy.searchsorted (indice du temps courant dans les temps triés) : https://numpy.org/doc/stable/reference/generated/numpy.searchsorted.html
        # On ne recadre les axes que si de nouveaux points existent
        if len(t) != self._nb_points:
            self._courbe.set_data(t, v)
            if len(t):
                self.ax.set_xlim(t[0], max(t[-1], t[0] + 1e-9))
                marge = 0.05 * (v.max() - v.min()) or 0.05 * max(v.max(), 1e-6)
                self.ax.set_ylim(v.min() - marge, v.max() + marge)
            self._nb_points = len(t)
        self._curseur.set_xdata([t_courant, t_courant])
        if len(t):
            i = min(int(np.searchsorted(t, t_courant, side="right")) - 1, len(t) - 1)
            self._point.set_data([t[max(i, 0)]], [v[max(i, 0)]])
        else:
            self._point.set_data([], [])
        self.canvas.draw_idle()


# ============================================================================
# FormulaireProjectile
# ============================================================================

class FormulaireProjectile(ctk.CTkToplevel):
    """
    Fenêtre Lancer un projectile.

    Lancer valide les champs puis appelle on_lancer(projectile), qui renvoie un message
    d'erreur ou None ; la fenêtre se ferme en cas de succès.
    """

    def __init__(
        self,
        parent,
        on_lancer: Callable[[Projectile], str | None],
        nom_propose: str = "Projectile 1",
    ) -> None:
        # CTkToplevel (fenêtre secondaire) : https://customtkinter.tomschimansky.com/documentation/windows/toplevel
        # CTkEntry (champ de saisie) : https://customtkinter.tomschimansky.com/documentation/widgets/entry
        # placement grid : https://tkdocs.com/tutorial/grid.html
        super().__init__(parent)
        self.title("Lancer un projectile")
        self.resizable(False, False)
        self._on_lancer = on_lancer

        champs = [("nom", "Nom", nom_propose), ("x", "x (UA)", "1.5"), ("y", "y (UA)", "0"),
                  ("z", "z (UA)", "0"), ("vx", "vx (UA/j)", "0"), ("vy", "vy (UA/j)", "0.014"),
                  ("vz", "vz (UA/j)", "0"),
                  ("masse", "Masse (M☉)", "1e-12"), ("duree_vie", "Durée de vie (j)", "1000"),
                  ("couleur", "Couleur", "#FF66CC"), ("taille", "Taille (pt)", "3")]

        self.entrees: dict[str, ctk.CTkEntry] = {}
        for i, (cle, titre, defaut) in enumerate(champs):
            ctk.CTkLabel(self, text=titre, anchor="w").grid(row=i, column=0, sticky="w", padx=(14, 6), pady=3)
            e = ctk.CTkEntry(self, width=160)
            e.insert(0, defaut)
            e.grid(row=i, column=1, padx=(0, 14), pady=3)
            self.entrees[cle] = e

        n = len(champs)
        ctk.CTkLabel(self, text="Repère : vitesse circulaire à 1 UA ≈ 0,0172 UA/j", text_color="gray60",
                     font=ctk.CTkFont(size=11)).grid(row=n, column=0, columnspan=2, padx=14, pady=(4, 0))
        self.label_erreur = ctk.CTkLabel(self, text="", text_color="#FF6B6B", justify="left", wraplength=300)
        self.label_erreur.grid(row=n + 1, column=0, columnspan=2, padx=14)
        boutons = ctk.CTkFrame(self, fg_color="transparent")
        boutons.grid(row=n + 2, column=0, columnspan=2, pady=(4, 12))
        ctk.CTkButton(boutons, text="Annuler", width=100, fg_color="gray40", command=self.annuler).pack(side="left", padx=6)
        ctk.CTkButton(boutons, text="Lancer", width=100, command=self._lancer).pack(side="left", padx=6)
        self.bind("<Return>", lambda _e: self._lancer())
        self.bind("<Escape>", lambda _e: self.annuler())
        self.after(100, self._premier_plan)

    def _premier_plan(self) -> None:
        """Met la fenêtre devant la fenêtre principale et bloque celle-ci tant qu'elle est ouverte."""
        self.lift()
        self.focus_force()
        self.grab_set()

    def valider(self) -> Projectile | list[str]:
        """
        Construit le projectile à partir des champs.

        :return: le projectile, ou la liste des erreurs
        """
        # numpy.isfinite (refuse inf et nan) : https://numpy.org/doc/stable/reference/generated/numpy.isfinite.html
        # matplotlib.colors.is_color_like : https://matplotlib.org/stable/api/_as_gen/matplotlib.colors.is_color_like.html
        erreurs: list[str] = []
        valeurs: dict[str, float] = {}
        nom = self.entrees["nom"].get().strip()
        if not nom:
            erreurs.append("Le nom est obligatoire.")
        for cle, e in self.entrees.items():
            if cle in ("nom", "couleur"):
                continue
            try:
                valeurs[cle] = float(e.get().replace(",", "."))
                if not np.isfinite(valeurs[cle]):
                    raise ValueError
            except ValueError:
                erreurs.append(f"« {cle} » doit être un nombre.")
        if valeurs.get("masse", 0) < 0:
            erreurs.append("La masse doit être ≥ 0.")
        for cle in ("duree_vie", "taille"):
            if cle in valeurs and valeurs[cle] <= 0:
                erreurs.append(f"« {cle} » doit être > 0.")
        couleur = self.entrees["couleur"].get().strip()
        if not is_color_like(couleur):
            erreurs.append(f"« {couleur} » n'est pas une couleur valide.")
        if erreurs:
            return erreurs
        return Projectile(
            nom=nom, masse=valeurs["masse"],
            pos0=np.array([valeurs["x"], valeurs["y"], valeurs["z"]]),
            vit0=np.array([valeurs["vx"], valeurs["vy"], valeurs["vz"]]),
            duree_vie=valeurs["duree_vie"], couleur=couleur, taille=valeurs["taille"],
        )

    def _lancer(self) -> None:
        """Bouton Lancer : valide les champs, puis transmet le projectile à la fenêtre principale."""
        resultat = self.valider()
        if isinstance(resultat, list):
            self.label_erreur.configure(text="\n".join(resultat))
            return
        erreur = self._on_lancer(resultat)
        if erreur:
            self.label_erreur.configure(text=erreur)
        else:
            self.destroy()

    def annuler(self) -> None:
        """Ferme la fenêtre sans rien lancer."""
        self.destroy()
