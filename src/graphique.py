"""Affichage : vue matplotlib 2D ou 3D (GraphiqueFrame), panneau Projectile et formulaire de lancement."""

from __future__ import annotations

# Annotations de type
from typing import Any, Callable, Sequence

# Widgets customtkinter
import customtkinter as ctk
# Calcul sur les tableaux de positions
import numpy as np
# Pont entre matplotlib et tkinter : zone de dessin et barre d'outils
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
# Vérifie qu'un texte est une couleur reconnue
from matplotlib.colors import is_color_like
# Figure créée sans pyplot, pour être placée dans la fenêtre
from matplotlib.figure import Figure
# Lignes vides servant d'entrées de légende
from matplotlib.lines import Line2D

# Créé par le formulaire de lancement
from astre import Projectile


# GraphiqueFrame : vue de la simulation

# Couleurs du thème sombre de la vue : fond, grille, texte, impact
FOND = "#0B0E1A"
GRILLE = "#2A2F45"
TEXTE = "#C8CCDA"
COULEUR_COLLISION = "#FF4D4D"
# Marge de cadrage : 15 % autour du système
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
        # Construit le cadre customtkinter
        super().__init__(parent, **kwargs)
        # App.on_selection, appelée par _sur_pick
        self._on_selection = on_selection
        # Figure de 7 × 6 pouces à 100 points par pouce, sur fond sombre
        self.figure = Figure(figsize=(7, 6), dpi=100, facecolor=FOND)
        # Zone tkinter dans laquelle matplotlib dessine la figure
        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        # Bande du bas : barre d'outils et Recentrer
        barre = ctk.CTkFrame(self, fg_color="transparent")
        # Placée en premier, en bas, pour que le dessin prenne le reste
        barre.pack(side="bottom", fill="x")
        # Barre d'outils matplotlib (maison, déplacer, zoom, enregistrer) ; pack_toolbar=False pour la placer nous-mêmes
        self.toolbar = NavigationToolbar2Tk(self.canvas, barre, pack_toolbar=False)
        # À gauche de la bande
        self.toolbar.pack(side="left", fill="x")
        # Recentrer, à droite de la bande, appelle directement recentrer
        ctk.CTkButton(barre, text="Recentrer", width=90, command=self.recentrer).pack(side="right", padx=6, pady=4)
        # La vue démarre en 2D
        self.mode_3d = False
        # Variable de la case Noms, cochée au départ
        self.var_noms = ctk.BooleanVar(value=True)
        # Le dessin occupe toute la place restante
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        # mpl_connect("pick_event") : appelle _sur_pick quand on clique sur un tracé « picker »
        # https://matplotlib.org/stable/users/explain/figure/event_handling.html#object-picking
        self.canvas.mpl_connect("pick_event", self._sur_pick)
        # Simulation affichée, connue après configurer
        self._sim = None
        # Nom du projectile mis en évidence
        self._selection: str | None = None
        # Axes créés par configurer
        self.ax = None

    # création
    def configurer(self, sim) -> None:
        """
        Crée les axes et tous les tracés (au chargement ou quand la liste des objets change).

        :param sim: la simulation à afficher
        """
        # Figure.add_subplot (axes 2D, ou 3D avec projection="3d") : https://matplotlib.org/stable/api/_as_gen/matplotlib.figure.Figure.add_subplot.html
        # Axes 3D (mplot3d) : https://matplotlib.org/stable/api/toolkits/mplot3d.html
        # Garde la simulation pour recentrer, maj_noms et basculer_vue, appelées plus tard sans argument
        self._sim = sim
        # Supprime les anciens axes et tout ce qui était dessiné dessus
        self.figure.clear()
        if self.mode_3d:
            # Axes 3D sur toute la figure (111 : une ligne, une colonne, première case)
            self.ax = self.figure.add_subplot(111, projection="3d", facecolor=FOND)
            # Les trois axes d'une vue 3D ont chacun un fond (pane), une ligne et une grille
            for axe in (self.ax.xaxis, self.ax.yaxis, self.ax.zaxis):
                # Fond blanc à 3 % d'opacité : on devine la boîte sans cacher le fond sombre
                axe.set_pane_color((1, 1, 1, 0.03))
                # Ligne de l'axe de la même couleur que la grille
                axe.line.set_color(GRILLE)
                # Grille fine et discrète (_axinfo est le seul moyen de la régler en 3D)
                axe._axinfo["grid"].update(color=GRILLE, linewidth=0.5)
            # Seul l'axe z a besoin d'un libellé propre à la 3D ; x et y sont nommés plus bas
            self.ax.set_zlabel("z (UA)", color=TEXTE)
            # La boîte 3D occupe toute la figure, sans marge
            self.figure.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
            # Données vides à trois listes : un tracé 3D attend x, y et z
            vide = ([], [], [])
        else:
            # Axes.set_aspect("equal") : une UA a la même longueur en x et en y
            # https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.set_aspect.html
            # Axes 2D sur toute la figure
            self.ax = self.figure.add_subplot(111, facecolor=FOND)
            # Même échelle en x et en y : un cercle reste un cercle ; la boîte s'adapte à la fenêtre
            self.ax.set_aspect("equal", adjustable="box")
            # Grille fine dans la couleur discrète du thème
            self.ax.grid(color=GRILLE, linewidth=0.5)
            # Les quatre bords du cadre prennent aussi la couleur de la grille
            for cote in self.ax.spines.values():
                cote.set_color(GRILLE)
            # Marges autour des axes, en fraction de la figure, pour laisser la place aux graduations
            self.figure.subplots_adjust(left=0.08, right=0.98, top=0.95, bottom=0.07)
            # Données vides à deux listes : un tracé 2D attend x et y
            vide = ([], [])
        # Libellés et graduations, communs aux deux vues
        self.ax.set_xlabel("x (UA)", color=TEXTE)
        self.ax.set_ylabel("y (UA)", color=TEXTE)
        self.ax.tick_params(colors=TEXTE, labelsize=8)

        # Axes.plot (crée une ligne ou des marqueurs) : https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.plot.html
        # picker=True : la ligne réagit au clic (pick_event)
        # Un dictionnaire par sorte de tracé, indexé par le nom de l'objet, pour les retrouver dans rafraichir
        self._orbites, self._marqueurs, self._noms = {}, {}, {}
        for a in sim.astres:
            # Un astre au centre (distance 0) n'a pas d'orbite à dessiner
            if a.distance > 0:
                # plot renvoie une liste d'une ligne ; la virgule dans (x,) la déballe
                (self._orbites[a.nom],) = self.ax.plot(*vide, color=a.couleur, lw=0.7, alpha=0.35)
                # L'orbite d'un astre sans parent ne bouge pas : on la remplit une fois ici
                self._poser(self._orbites[a.nom], a.orbite(sim.temps()))
            # Marqueur rond ("o") de la couleur et de la taille lues dans le CSV ; zorder 5 le place devant les orbites
            (self._marqueurs[a.nom],) = self.ax.plot(*vide, "o", color=a.couleur, markersize=a.taille,
                                                     markeredgecolor=a.couleur, zorder=5)
            # Nom de l'astre, placé à sa position par rafraichir
            self._noms[a.nom] = self._texte(a.nom, TEXTE)
        self._trainees, self._tetes = {}, {}
        for p in sim.projectiles:
            # Traînée : ligne continue ("-") ; cliquable à 6 pixels près
            (self._trainees[p.nom],) = self.ax.plot(*vide, "-", color=p.couleur, lw=1.2, picker=True, pickradius=6)
            # Tête : un rond un peu plus gros que la taille du projectile, devant les astres (zorder 6)
            (self._tetes[p.nom],) = self.ax.plot(*vide, "o", color=p.couleur, markersize=p.taille + 2,
                                                 picker=True, pickradius=8, zorder=6)
            # Le nom d'un projectile est écrit dans sa couleur
            self._noms[p.nom] = self._texte(p.nom, p.couleur)
            # On colle le nom sur les deux lignes : _sur_pick le relit sur la ligne cliquée
            self._trainees[p.nom].nom_projectile = self._tetes[p.nom].nom_projectile = p.nom

        # Line2D (une entrée de légende par objet) : https://matplotlib.org/stable/api/_as_gen/matplotlib.lines.Line2D.html
        # Axes.legend : https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.legend.html
        # Lignes vides qui ne servent qu'à la légende : un rond de la couleur de chaque objet, sans trait (ls="")
        poignees = [Line2D([], [], marker="o", ls="", color=o.couleur, markersize=6, label=o.nom) for o in sim.objets()]
        # Légende en haut à droite, fond semi-transparent ; deux colonnes à partir de 12 objets pour rester courte
        legende = self.ax.legend(handles=poignees, loc="upper right", fontsize=7, framealpha=0.3,
                                 facecolor=FOND, edgecolor=GRILLE, labelcolor=TEXTE, ncols=1 if len(poignees) < 12 else 2)
        # Au-dessus de tous les tracés (les têtes de projectiles sont à 6)
        legende.set_zorder(20)
        # Figure.text (texte placé sur la figure) : https://matplotlib.org/stable/api/_as_gen/matplotlib.figure.Figure.text.html
        # Texte du temps en haut à gauche ; coordonnées en fraction de la figure, donc fixe même en 3D
        self._label_temps = self.figure.text(0.01, 0.985, "", color=TEXTE, fontsize=9, va="top")
        # Cadre la vue sur le nouveau système
        self.recentrer()
        # Remplit les tracés vides avec les positions du pas courant
        self.rafraichir(sim)

    def _texte(self, texte: str, couleur: str):
        """
        Crée le nom affiché à côté d'un objet.

        :param texte: le nom
        :param couleur: couleur du texte
        :return: l'objet texte matplotlib
        """
        # Axes.text : https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.text.html
        # Position provisoire ; un texte 3D demande trois coordonnées
        origine = (0, 0, 0) if self.mode_3d else (0, 0)
        # L'espace devant le nom l'écarte du marqueur ; clip_on cache le nom s'il sort des axes après un zoom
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
            # Colonnes 0, 1 et 2 du tableau : toutes les coordonnées x, puis y, puis z
            artiste.set_data_3d(points[:, 0], points[:, 1], points[:, 2])
        else:
            # Vue de dessus : on laisse tomber z
            artiste.set_data(points[:, 0], points[:, 1])

    def _poser_texte(self, texte, point: np.ndarray, visible: bool) -> None:
        """
        Place un nom à côté de son objet, ou le cache.

        :param texte: l'objet texte matplotlib
        :param point: position de l'objet, forme (3,)
        :param visible: False pour cacher le nom
        """
        # Le nom n'apparaît que si l'objet est visible et que la case Noms est cochée
        texte.set_visible(visible and self.var_noms.get())
        # Objet caché : point peut valoir None, on ne déplace donc rien
        if visible:
            if self.mode_3d:
                texte.set_position_3d(tuple(point))
            else:
                # Seulement x et y en vue de dessus
                texte.set_position(tuple(point[:2]))

    # mise à jour
    def rafraichir(self, sim) -> None:
        """
        Met à jour astres, orbites et trajectoires au pas courant.

        :param sim: la simulation
        """
        # FigureCanvasBase.draw_idle (redessine dès que tkinter est libre) : https://matplotlib.org/stable/api/backend_bases_api.html#matplotlib.backend_bases.FigureCanvasBase.draw_idle
        # Rien à mettre à jour tant que configurer n'a pas créé les axes
        if self.ax is None:
            return
        # Temps (jours) et numéro du pas affichés
        t, pas = sim.temps(), sim.pas
        for a in sim.astres:
            # Astre décoché : marqueur pâle
            alpha = 1.0 if a.actif else 0.25
            # Position donnée par la formule d'orbite au temps t
            pos = a.position(t)
            if a.nom in self._orbites:
                # Une lune tourne autour d'un parent qui bouge : son orbite est redessinée à chaque pas
                if a.parent is not None:
                    self._poser(self._orbites[a.nom], a.orbite(t))
                # Orbite d'un astre décoché presque effacée
                self._orbites[a.nom].set_alpha(0.35 if a.actif else 0.1)
            m = self._marqueurs[a.nom]
            # pos a la forme (3,) ; pos[None, :] en fait un tableau (1, 3) d'un seul point, comme attend _poser
            self._poser(m, pos[None, :])
            m.set_alpha(alpha)
            # Astre décoché : rond creux
            m.set_markerfacecolor(a.couleur if a.actif else "none")
            # Le nom d'un astre est toujours placé (il reste visible même décoché)
            self._poser_texte(self._noms[a.nom], pos, True)

        for p in sim.projectiles:
            trainee, tete = self._trainees[p.nom], self._tetes[p.nom]
            # Positions de l'apparition jusqu'au pas affiché ; vide si le projectile n'est pas encore apparu
            traj = p.trajectoire(pas)
            # On cache un projectile décoché ou pas encore apparu
            visible = p.actif and len(traj) > 0
            trainee.set_visible(visible)
            tete.set_visible(visible)
            # Le nom suit la tête, c'est-à-dire le dernier point de la trajectoire
            self._poser_texte(self._noms[p.nom], traj[-1] if visible else None, visible)
            # Inutile de mettre à jour les données d'un tracé caché
            if not visible:
                continue
            # Toute la trajectoire pour la traînée, le dernier point seulement pour la tête
            self._poser(trainee, traj)
            self._poser(tete, traj[-1:])
            # État au pas affiché, pas au dernier pas calculé : utile après avoir reculé
            etat = p.etat_au_pas(pas)
            # Vrai pour le projectile choisi dans le panneau ou par un clic
            choisi = p.nom == self._selection
            # Traînée deux fois plus épaisse pour le projectile choisi
            trainee.set_linewidth(2.4 if choisi else 1.2)
            if etat == "collision":
                # Croix rouge à l'endroit de l'impact
                tete.set_marker("X")
                tete.set_color(COULEUR_COLLISION)
            elif etat == "expire":
                # Rond creux : le projectile a atteint sa durée de vie
                tete.set_marker("o")
                tete.set_color(p.couleur)
                tete.set_markerfacecolor("none")
            else:
                # En vol : rond plein. On remet marqueur et couleur, car on a pu reculer après une collision
                tete.set_marker("o")
                tete.set_color(p.couleur)
                tete.set_markerfacecolor(p.couleur)
            # Contour doré pour le projectile choisi, sinon contour de la couleur de la tête
            tete.set_markeredgecolor("#FFD700" if choisi else tete.get_color())

        # Texte en haut à gauche de la vue : temps en jours et numéro du pas
        self._label_temps.set_text(f"t = {t:.1f} j  ·  pas {pas}")
        # Redessine une seule fois quand tkinter est libre, même si rafraichir est appelée plusieurs fois de suite
        self.canvas.draw_idle()

    def recentrer(self) -> None:
        """Cadre la vue sur tout le système : orbites (aphélie pour une ellipse) et départs des projectiles."""
        # Axes.set_xlim : https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.set_xlim.html
        # Axes3D.set_box_aspect (proportions de la boîte 3D) : https://matplotlib.org/stable/api/_as_gen/mpl_toolkits.mplot3d.axes3d.Axes3D.set_box_aspect.html
        # Axes3D.view_init (angle de vue de départ) : https://matplotlib.org/stable/api/_as_gen/mpl_toolkits.mplot3d.axes3d.Axes3D.view_init.html
        # Le bouton Recentrer peut être cliqué avant le premier chargement
        if self._sim is None or self.ax is None:
            return
        # Distance la plus éloignée de chaque astre : a(1 + e) est l'aphélie d'une ellipse (e = 0 pour un cercle) ;
        # une lune s'éloigne en plus de la distance de son parent
        rayons = [a.distance * (1 + getattr(a, "excentricite", 0.0)) + (a.parent.distance if a.parent else 0)
                  for a in self._sim.astres]
        # Les points de départ des projectiles doivent aussi être dans le cadre
        rayons += [p.distance_initiale() for p in self._sim.projectiles]
        # Plus grand rayon plus 15 % de marge ; 1 UA seulement si tous les rayons sont nuls
        lim = (max(rayons, default=0.0) or 1.0) * MARGE
        # Vue carrée centrée sur l'origine
        self.ax.set_xlim(-lim, lim)
        self.ax.set_ylim(-lim, lim)
        if self.mode_3d:
            # z deux fois moins haut, à la même échelle que x et y
            self.ax.set_zlim(-lim / 2, lim / 2)
            # Boîte deux fois moins haute que large : avec les limites ci-dessus, une UA a la même longueur sur les trois axes
            self.ax.set_box_aspect((1, 1, 0.5))
            # Vue plongeante de 25° au-dessus du plan, tournée de -60° autour de z
            self.ax.view_init(elev=25, azim=-60)
        # Le bouton « Maison » de la barre d'outils revient à ce cadrage
        self.toolbar.update()
        self.canvas.draw_idle()

    def maj_noms(self) -> None:
        """Affiche ou cache les noms selon la case Noms."""
        # Rien à faire avant le premier chargement
        if self._sim is not None:
            # rafraichir relit la case Noms pour chaque nom
            self.rafraichir(self._sim)

    def basculer_vue(self) -> None:
        """Passe de la vue 2D à la vue 3D, ou l'inverse, et redessine tout."""
        # Passe de 2D à 3D ou l'inverse
        self.mode_3d = not self.mode_3d
        # Recrée les axes et tous les tracés dans le nouveau mode
        if self._sim is not None:
            self.configurer(self._sim)

    def selectionner(self, nom: str | None) -> None:
        """
        Met en évidence la trajectoire d'un projectile.

        :param nom: nom du projectile, ou None
        """
        # Lu par rafraichir pour épaissir la trajectoire
        self._selection = nom
        # Redessine avec la nouvelle sélection
        if self._sim is not None:
            self.rafraichir(self._sim)

    def _sur_pick(self, evenement) -> None:
        """
        Clic sur une trajectoire ou une tête de projectile.

        :param evenement: l'événement PickEvent de matplotlib
        """
        # evenement.artist est la ligne cliquée ; on relit le nom collé dessus dans configurer
        nom = getattr(evenement.artist, "nom_projectile", None)
        # Transmet le choix à App
        if nom and self._on_selection is not None:
            self._on_selection(nom)


# PanneauProjectile

# Fond du panneau, assorti à customtkinter
FOND_PANNEAU = "#1D1E26"
# Texte de la liste quand aucun projectile n'existe
AUCUN = "(aucun)"


def _vecteur(v: np.ndarray | None, fmt: str = ".4f") -> str:
    """
    Écrit un vecteur sous la forme (x, y, z).

    :param v: le vecteur, ou None
    :param fmt: format de chaque nombre
    :return: le texte
    """
    # Chaque composante au format fmt, séparées par des virgules ; tiret s'il n'y a pas de valeur
    return "—" if v is None else "(" + ", ".join(format(x, fmt) for x in v) + ")"


class PanneauProjectile(ctk.CTkFrame):
    """
    Panneau de droite : informations sur le projectile choisi et graphique v(t).

    Choisir un nom dans la liste appelle on_selection(nom) ; le bouton d'export appelle on_exporter().
    """

    # Clé du dictionnaire d'informations et titre affiché, dans l'ordre des lignes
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
        # Construit le cadre
        super().__init__(parent, **kwargs)
        # App.on_selection, appelée par _choisir
        self._on_selection = on_selection
        # Titre du panneau
        ctk.CTkLabel(self, text="Projectile", font=ctk.CTkFont(size=15, weight="bold")).pack(anchor="w", padx=10, pady=(8, 4))
        # Liste déroulante en lecture seule ; command est appelée à chaque choix
        self.choix = ctk.CTkComboBox(self, values=[AUCUN], state="readonly", command=self._choisir)
        # Valeur affichée au départ
        self.choix.set(AUCUN)
        # Toute la largeur du panneau
        self.choix.pack(fill="x", padx=10)

        # Cadre des informations, en grille titre / valeur
        grille = ctk.CTkFrame(self, fg_color="transparent")
        # Sous la liste
        grille.pack(fill="x", padx=10, pady=8)
        # Étiquette de chaque valeur, par clé, pour la changer dans afficher_infos
        self._valeurs: dict[str, ctk.CTkLabel] = {}
        # Une ligne de grille par information : titre gris en colonne 0, valeur en colonne 1
        for i, (cle, titre) in enumerate(self.LIGNES):
            ctk.CTkLabel(grille, text=titre, text_color="gray65", anchor="w").grid(row=i, column=0, sticky="w")
            self._valeurs[cle] = ctk.CTkLabel(grille, text="—", anchor="w", justify="left")
            self._valeurs[cle].grid(row=i, column=1, sticky="w", padx=(8, 0))

        # Petite figure du graphique v(t)
        self.figure = Figure(figsize=(3.2, 2.4), dpi=100, facecolor=FOND_PANNEAU)
        # Un seul axe 2D
        self.ax = self.figure.add_subplot(111, facecolor=FOND_PANNEAU)
        # Titre et libellés des axes
        self.ax.set_title("Vitesse v(t)", color=TEXTE, fontsize=9)
        self.ax.set_xlabel("t (j)", color=TEXTE, fontsize=8)
        self.ax.set_ylabel("|v| (UA/j)", color=TEXTE, fontsize=8)
        # Graduations claires et petites
        self.ax.tick_params(colors=TEXTE, labelsize=7)
        # Cadre discret
        for cote in self.ax.spines.values():
            cote.set_color("#3A3D4D")
        # Marges pour que les libellés ne soient pas coupés
        self.figure.subplots_adjust(left=0.24, right=0.96, top=0.88, bottom=0.2)
        # Courbe |v|(t), vide au départ et remplie par maj_graphique
        (self._courbe,) = self.ax.plot([], [], color="#4FC3F7", lw=1.2)
        # Ligne verticale dorée au temps courant
        self._curseur = self.ax.axvline(0, color="#FFD700", lw=0.8, alpha=0.8)
        # Point doré sur la courbe au temps courant
        (self._point,) = self.ax.plot([], [], "o", color="#FFD700", markersize=4)
        # Zone tkinter du graphique
        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        # Prend la hauteur restante du panneau
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=6, pady=(0, 6))

        # Bouton Exporter seulement si App fournit la méthode
        if on_exporter is not None:
            ctk.CTkButton(self, text="Exporter la trajectoire (CSV)", command=on_exporter).pack(fill="x", padx=10, pady=(0, 10))
        # Nombre de points déjà tracés ; -1 force le premier tracé
        self._nb_points = -1

    def _choisir(self, nom: str) -> None:
        """
        Choix d'un nom dans la liste déroulante.

        :param nom: nom choisi
        """
        # Choisir « (aucun) » ne fait rien
        if nom != AUCUN:
            self._on_selection(nom)

    def maj_liste(self, noms: Sequence[str], selection: str | None) -> None:
        """
        Met à jour la liste déroulante des projectiles.

        :param noms: noms des projectiles
        :param selection: nom à afficher comme choisi
        """
        # Nouvelle liste, ou « (aucun) » si elle est vide
        self.choix.configure(values=list(noms) or [AUCUN])
        # Affiche la sélection si elle existe encore
        self.choix.set(selection if selection in noms else AUCUN)
        # Force le recadrage du graphique sur le nouveau projectile
        self._nb_points = -1

    def afficher_infos(self, infos: dict[str, Any] | None) -> None:
        """
        Affiche les informations renvoyées par Simulation.infos_projectile, ou les efface.

        :param infos: le dictionnaire d'informations, ou None
        """
        # None devient un dictionnaire vide : tous les get donnent un tiret
        infos = infos or {}
        # Texte de chaque ligne avec son unité ; .3e : notation scientifique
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
        # Écrit chaque texte dans son étiquette
        for cle, texte in textes.items():
            self._valeurs[cle].configure(text=texte)
        # Couleur de l'état : vert en vol, rouge en collision, orange expiré
        couleurs = {"actif": "#5BD67A", "collision": "#FF6B6B", "expire": "#F4B860"}
        # Couleur par défaut pour « en attente » ou un tiret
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
            # Nouvelle courbe complète
            self._courbe.set_data(t, v)
            # Recadrage seulement s'il y a des points
            if len(t):
                # De la première à la dernière date ; 1e-9 évite deux bornes égales avec un seul point
                self.ax.set_xlim(t[0], max(t[-1], t[0] + 1e-9))
                # 5 % de marge en hauteur ; si la vitesse est constante, 5 % de sa valeur
                marge = 0.05 * (v.max() - v.min()) or 0.05 * max(v.max(), 1e-6)
                self.ax.set_ylim(v.min() - marge, v.max() + marge)
            # Mémorisé pour le prochain appel
            self._nb_points = len(t)
        # Déplace la ligne verticale au temps courant
        self._curseur.set_xdata([t_courant, t_courant])
        # Place le point sur la courbe
        if len(t):
            # Indice du dernier temps ≤ t_courant, borné à la fin de la courbe
            i = min(int(np.searchsorted(t, t_courant, side="right")) - 1, len(t) - 1)
            # max(i, 0) évite l'indice -1 avant le premier point
            self._point.set_data([t[max(i, 0)]], [v[max(i, 0)]])
        else:
            # Pas de courbe : pas de point
            self._point.set_data([], [])
        # Redessine quand tkinter est libre
        self.canvas.draw_idle()

# FormulaireProjectile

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
        # Fenêtre secondaire rattachée à la fenêtre principale
        super().__init__(parent)
        # Titre de la fenêtre
        self.title("Lancer un projectile")
        # Taille fixe
        self.resizable(False, False)
        # App.on_lancer
        self._on_lancer = on_lancer

        # (clé, titre affiché, valeur par défaut) de chaque champ ; z et vz pour la 3D
        champs = [("nom", "Nom", nom_propose), ("x", "x (UA)", "1.5"), ("y", "y (UA)", "0"),
                  ("z", "z (UA)", "0"), ("vx", "vx (UA/j)", "0"), ("vy", "vy (UA/j)", "0.014"),
                  ("vz", "vz (UA/j)", "0"),
                  ("masse", "Masse (M☉)", "1e-12"), ("duree_vie", "Durée de vie (j)", "1000"),
                  ("couleur", "Couleur", "#FF66CC"), ("taille", "Taille (pt)", "3")]

        # Champ de saisie de chaque clé
        self.entrees: dict[str, ctk.CTkEntry] = {}
        # Une ligne par champ : titre à gauche, saisie préremplie à droite
        for i, (cle, titre, defaut) in enumerate(champs):
            ctk.CTkLabel(self, text=titre, anchor="w").grid(row=i, column=0, sticky="w", padx=(14, 6), pady=3)
            e = ctk.CTkEntry(self, width=160)
            e.insert(0, defaut)
            e.grid(row=i, column=1, padx=(0, 14), pady=3)
            self.entrees[cle] = e

        # Première ligne libre sous les champs
        n = len(champs)
        # Aide : vitesse d'une orbite circulaire à 1 UA
        ctk.CTkLabel(self, text="Repère : vitesse circulaire à 1 UA ≈ 0,0172 UA/j", text_color="gray60",
                     font=ctk.CTkFont(size=11)).grid(row=n, column=0, columnspan=2, padx=14, pady=(4, 0))
        # Zone des erreurs en rouge, vide au départ
        self.label_erreur = ctk.CTkLabel(self, text="", text_color="#FF6B6B", justify="left", wraplength=300)
        self.label_erreur.grid(row=n + 1, column=0, columnspan=2, padx=14)
        # Cadre des deux boutons, sous le formulaire
        boutons = ctk.CTkFrame(self, fg_color="transparent")
        boutons.grid(row=n + 2, column=0, columnspan=2, pady=(4, 12))
        # Annuler ferme la fenêtre
        ctk.CTkButton(boutons, text="Annuler", width=100, fg_color="gray40", command=self.annuler).pack(side="left", padx=6)
        # Lancer valide puis transmet le projectile
        ctk.CTkButton(boutons, text="Lancer", width=100, command=self._lancer).pack(side="left", padx=6)
        # Entrée vaut Lancer, Échap vaut Annuler
        self.bind("<Return>", lambda _e: self._lancer())
        self.bind("<Escape>", lambda _e: self.annuler())
        # Attend que la fenêtre soit affichée avant de la mettre devant
        self.after(100, self._premier_plan)

    def _premier_plan(self) -> None:
        """Met la fenêtre devant la fenêtre principale et bloque celle-ci tant qu'elle est ouverte."""
        # Au-dessus de la fenêtre principale
        self.lift()
        # Le clavier va dans le formulaire
        self.focus_force()
        # Bloque les clics sur la fenêtre principale tant que le formulaire est ouvert
        self.grab_set()

    def valider(self) -> Projectile | list[str]:
        """
        Construit le projectile à partir des champs.

        :return: le projectile, ou la liste des erreurs
        """
        # numpy.isfinite (refuse inf et nan) : https://numpy.org/doc/stable/reference/generated/numpy.isfinite.html
        # matplotlib.colors.is_color_like : https://matplotlib.org/stable/api/_as_gen/matplotlib.colors.is_color_like.html
        # Toutes les erreurs trouvées, affichées ensemble
        erreurs: list[str] = []
        # Nombres lus, par clé
        valeurs: dict[str, float] = {}
        # Nom sans espaces autour
        nom = self.entrees["nom"].get().strip()
        # Nom vide refusé
        if not nom:
            erreurs.append("Le nom est obligatoire.")
        # Tous les champs numériques
        for cle, e in self.entrees.items():
            # Le nom et la couleur sont du texte
            if cle in ("nom", "couleur"):
                continue
            try:
                # Virgule acceptée comme séparateur décimal
                valeurs[cle] = float(e.get().replace(",", "."))
                # float accepte « inf » et « nan » : on les refuse
                if not np.isfinite(valeurs[cle]):
                    raise ValueError
            except ValueError:
                erreurs.append(f"« {cle} » doit être un nombre.")
        # Masse nulle permise, négative refusée
        if valeurs.get("masse", 0) < 0:
            erreurs.append("La masse doit être ≥ 0.")
        # Durée de vie et taille strictement positives
        for cle in ("duree_vie", "taille"):
            if cle in valeurs and valeurs[cle] <= 0:
                erreurs.append(f"« {cle} » doit être > 0.")
        # Couleur : un nom (red) ou un code (#FF66CC) reconnu par matplotlib
        couleur = self.entrees["couleur"].get().strip()
        if not is_color_like(couleur):
            erreurs.append(f"« {couleur} » n'est pas une couleur valide.")
        # Au moins une erreur : on renvoie la liste au lieu d'un projectile
        if erreurs:
            return erreurs
        # Tout est valide : position et vitesse en vecteurs numpy (x, y, z)
        return Projectile(
            nom=nom, masse=valeurs["masse"],
            pos0=np.array([valeurs["x"], valeurs["y"], valeurs["z"]]),
            vit0=np.array([valeurs["vx"], valeurs["vy"], valeurs["vz"]]),
            duree_vie=valeurs["duree_vie"], couleur=couleur, taille=valeurs["taille"],
        )

    def _lancer(self) -> None:
        """Bouton Lancer : valide les champs, puis transmet le projectile à la fenêtre principale."""
        # Projectile ou liste d'erreurs
        resultat = self.valider()
        # Erreurs : affichées une par ligne, la fenêtre reste ouverte
        if isinstance(resultat, list):
            self.label_erreur.configure(text="\n".join(resultat))
            return
        # App ajoute le projectile et renvoie None ou un message
        erreur = self._on_lancer(resultat)
        # Refus de la Simulation, par exemple un nom déjà pris
        if erreur:
            self.label_erreur.configure(text=erreur)
        else:
            # Succès : ferme la fenêtre
            self.destroy()

    def annuler(self) -> None:
        """Ferme la fenêtre sans rien lancer."""
        # Ferme sans rien créer
        self.destroy()
