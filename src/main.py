"""Interface principale et intégration .

Contient App (fenêtre principale, seul contrôleur de la Simulation),
LigneDuTemps et GestionnaireObjets.


"""

from __future__ import annotations

# argparse : lit le nom du fichier CSV passé en ligne de commande
import argparse
# tkinter : BooleanVar des cases à cocher (customtkinter est construit dessus)
import tkinter as tk
# Path : chemins de fichiers, quel que soit le système
from pathlib import Path
# Boîtes de dialogue standard : choix de fichier et messages
from tkinter import filedialog, messagebox
# Annotations de type des callbacks et des listes
from typing import Callable, Sequence

# customtkinter : widgets tkinter au style moderne (thème sombre)
import customtkinter as ctk

# Projectile : type du paramètre de on_lancer
from astre import Projectile
# Les trois éléments d'affichage définis dans graphique.py
from graphique import FormulaireProjectile, GraphiqueFrame, PanneauProjectile
# Simulation et fonctions de lecture, d'écriture et de validation des fichiers
from simulation import (DT_DEFAUT, ErreurCSV, Simulation, charger, exporter_trajectoire,
                        sauvegarder, valider_valeur)



# LigneDuTemps

# Valeurs du menu Vitesse, en texte car CTkOptionMenu affiche des chaînes
VITESSES = ["1", "2", "5", "10", "20", "50"]
"""Choix du nombre de pas calculés par image pendant la lecture."""


class LigneDuTemps(ctk.CTkFrame):
    """Commandes du temps. Ne connaît que les callbacks reçus de App.

    Callbacks : ``on_avancer(n)``, ``on_reculer(n)``, ``on_jouer()``, ``on_arreter()``,
    ``on_reinitialiser()`` (après confirmation), ``on_dt(texte)``.
    """

    def __init__(
        self,
        parent,
        on_avancer: Callable[[int], None],
        on_reculer: Callable[[int], None],
        on_jouer: Callable[[], None],
        on_arreter: Callable[[], None],
        on_reinitialiser: Callable[[], None],
        on_dt: Callable[[str], None],
        **kwargs,
    ) -> None:
        # Construit le cadre customtkinter ; kwargs transmet les options de mise en page
        super().__init__(parent, **kwargs)
        # Callbacks gardés pour _avec_n, qui doit d'abord lire n
        self._on_avancer, self._on_reculer = on_avancer, on_reculer
        # Gardé pour _confirmer_reinit, qui demande confirmation avant de l'appeler
        self._on_reinitialiser = on_reinitialiser

        # Réinitialiser passe d'abord par une confirmation
        self.bouton_reinit = ctk.CTkButton(self, text="↺ Réinitialiser", width=110, command=self._confirmer_reinit)
        # −n lit n avant d'appeler App ; lambda retarde l'appel jusqu'au clic
        self.bouton_reculer = ctk.CTkButton(self, text="−n ◀", width=60, command=lambda: self._avec_n(self._on_reculer))
        # Jouer et Arrêter n'ont pas de paramètre : ils appellent App directement (vert et rouge)
        self.bouton_jouer = ctk.CTkButton(self, text="▶ Jouer", width=80, command=on_jouer, fg_color="#2E8B57", hover_color="#246B44")
        self.bouton_arreter = ctk.CTkButton(self, text="■ Arrêter", width=80, command=on_arreter, fg_color="#B03A2E", hover_color="#8A2D24")
        # +n : même principe que −n, avec on_avancer
        self.bouton_avancer = ctk.CTkButton(self, text="▶ +n", width=60, command=lambda: self._avec_n(self._on_avancer))

        # Étiquette du champ n, colonne 0 de la grille
        ctk.CTkLabel(self, text="n =").grid(row=0, column=0, padx=(10, 2), pady=8)
        # Champ du nombre de pas pour −n et +n
        self.entree_n = ctk.CTkEntry(self, width=60)
        # 10 pas au départ
        self.entree_n.insert(0, "10")
        # Colonne 1, juste après l'étiquette
        self.entree_n.grid(row=0, column=1, padx=(0, 8))
        # Les cinq boutons dans l'ordre, colonnes 2 à 6
        for col, b in enumerate((self.bouton_reinit, self.bouton_reculer, self.bouton_jouer,
                                 self.bouton_arreter, self.bouton_avancer), start=2):
            b.grid(row=0, column=col, padx=3)

        # Étiquette du menu Vitesse
        ctk.CTkLabel(self, text="Vitesse (pas/image)").grid(row=0, column=7, padx=(14, 2))
        # Menu du nombre de pas calculés à chaque image de la lecture
        self.menu_vitesse = ctk.CTkOptionMenu(self, values=VITESSES, width=70)
        # 5 pas par image au départ
        self.menu_vitesse.set("5")
        # Colonne 8, après son étiquette
        self.menu_vitesse.grid(row=0, column=8)

        # Étiquette du champ dt
        ctk.CTkLabel(self, text="dt (j)").grid(row=0, column=9, padx=(14, 2))
        # Champ du pas de temps, rempli par set_dt au chargement
        self.entree_dt = ctk.CTkEntry(self, width=60)
        # Colonne 10
        self.entree_dt.grid(row=0, column=10)
        # Entrée dans le champ fait comme Appliquer ; _e reçoit l'événement, inutile ici
        self.entree_dt.bind("<Return>", lambda _e: on_dt(self.entree_dt.get()))
        # Appliquer envoie le texte brut à App, qui le vérifie
        self.bouton_dt = ctk.CTkButton(self, text="Appliquer", width=80, command=lambda: on_dt(self.entree_dt.get()))
        # Colonne 11
        self.bouton_dt.grid(row=0, column=11, padx=4)

        # Texte du temps en gras, aligné à droite (anchor="e" : est)
        self.label_temps = ctk.CTkLabel(self, text="", font=ctk.CTkFont(size=14, weight="bold"), anchor="e")
        # Dernière colonne, collée à droite
        self.label_temps.grid(row=0, column=12, padx=12, sticky="e")
        # Seule la colonne 12 s'élargit avec la fenêtre : le temps reste à droite
        self.grid_columnconfigure(12, weight=1)
        # Au départ, la lecture est arrêtée et Arrêter est grisé
        self.set_lecture(False)

    def _avec_n(self, rappel: Callable[[int], None]) -> None:
        """Lit n (entier ≥ 1) puis appelle ``rappel(n)`` ; signale une saisie invalide."""
        # int() lève ValueError si le texte n'est pas un entier
        try:
            # Texte du champ converti en entier
            n = int(self.entree_n.get())
            # 0 ou négatif : refusé comme un texte invalide
            if n < 1:
                # Envoie vers le même message d'erreur
                raise ValueError
        except ValueError:
            # Fenêtre d'erreur, puis arrêt sans rien faire
            messagebox.showerror("Valeur invalide", "n doit être un entier supérieur ou égal à 1.")
            return
        # n valide : App.on_avancer(n) ou App.on_reculer(n)
        rappel(n)

    def _confirmer_reinit(self) -> None:
        # askyesno renvoie True si l'utilisateur clique sur Oui
        if messagebox.askyesno("Réinitialiser", "Revenir au pas 0 et effacer les trajectoires calculées ?"):
            # App.on_reinitialiser
            self._on_reinitialiser()

    def vitesse(self) -> int:
        """Nombre de pas à calculer par image pendant la lecture."""
        # Le menu renvoie le texte choisi, converti en entier
        return int(self.menu_vitesse.get())

    def maj_temps(self, t: float, pas: int, pas_max: int) -> None:
        """Affiche le temps simulé (jours et années)."""
        # Jours avec une décimale et séparateur de milliers (la virgule devient une espace), puis années de 365,25 j
        self.label_temps.configure(text=f"t = {t:,.1f} j  ({t / 365.25:.2f} an)".replace(",", " "))

    def set_dt(self, dt: float) -> None:
        """Affiche le pas de temps en vigueur dans le champ dt."""
        # Vide le champ du premier au dernier caractère
        self.entree_dt.delete(0, "end")
        # Format g : 0.5 plutôt que 0.500000
        self.entree_dt.insert(0, f"{dt:g}")

    def set_lecture(self, en_cours: bool) -> None:
        """Pendant la lecture, seul « Arrêter » (et la vitesse) reste utilisable."""
        # État des commandes interdites pendant la lecture
        etat_hors_lecture = "disabled" if en_cours else "normal"
        # Le menu Vitesse n'est pas dans la liste : il reste réglable pendant la lecture
        for b in (self.bouton_reinit, self.bouton_reculer, self.bouton_jouer, self.bouton_avancer, self.bouton_dt):
            b.configure(state=etat_hors_lecture)
        # Le champ dt suit les boutons
        self.entree_dt.configure(state=etat_hors_lecture)
        # Arrêter fait l'inverse : actif seulement pendant la lecture
        self.bouton_arreter.configure(state="normal" if en_cours else "disabled")


# GestionnaireObjets

# Titres des colonnes du tableau, dans l'ordre
COLONNES = ["Actif", "Nom", "Type", "Masse", "Distance", "Période", "Couleur", "Taille"]
# Seules ces colonnes réagissent au double-clic
CHAMPS_MODIFIABLES = {"Masse": "masse", "Distance": "distance", "Période": "periode",
                      "Couleur": "couleur", "Taille": "taille"}
"""Colonne affichée → attribut modifiable par double-clic (P3)."""
# Largeur en pixels de chaque colonne, dans l'ordre de COLONNES
LARGEURS = [44, 92, 66, 70, 62, 62, 52, 40]


class GestionnaireObjets(ctk.CTkFrame):
    """Tableau des objets de la simulation.

    Cocher / décocher une case appelle ``on_activation(nom, actif)``. Un double-clic sur
    Masse, Distance, Période, Couleur ou Taille appelle ``on_modification(nom, champ, texte)``,
    qui renvoie un message d'erreur ou None (P3).
    """

    def __init__(
        self,
        parent,
        on_activation: Callable[[str, bool], None],
        on_modification: Callable[[str, str, str], str | None] | None = None,
        **kwargs,
    ) -> None:
        # Construit le cadre customtkinter
        super().__init__(parent, **kwargs)
        # Callbacks de App : case cochée et valeur modifiée
        self._on_activation = on_activation
        self._on_modification = on_modification
        # Variable de chaque case, par nom d'objet, pour relire ou forcer son état
        self.cases: dict[str, tk.BooleanVar] = {}
        # Widget de chaque case, pour les griser pendant la lecture
        self._checkboxes: dict[str, ctk.CTkCheckBox] = {}
        # Vrai pendant la lecture : bloque les cases et le double-clic
        self._verrouille = False

        # Titre du panneau, aligné à gauche (anchor="w" : ouest)
        ctk.CTkLabel(self, text="Gestionnaire d'objets", font=ctk.CTkFont(size=15, weight="bold")).pack(anchor="w", padx=10, pady=(8, 2))
        # Aide en gris sous le titre
        ctk.CTkLabel(self, text="Double-clic sur une valeur pour la modifier", text_color="gray60",
                     font=ctk.CTkFont(size=11)).pack(anchor="w", padx=10)
        # En-tête séparé du tableau : il ne défile pas avec lui
        entete = ctk.CTkFrame(self, fg_color="transparent")
        # 22 pixels à droite pour s'aligner sur le tableau, qui a une barre de défilement
        entete.pack(fill="x", padx=(10, 22), pady=(6, 0))
        # Un titre par colonne, de la même largeur que les cellules
        for j, (titre, l) in enumerate(zip(COLONNES, LARGEURS)):
            ctk.CTkLabel(entete, text=titre, width=l, anchor="w", font=ctk.CTkFont(size=12, weight="bold")).grid(row=0, column=j, padx=1)
        # Cadre avec barre de défilement : la liste peut dépasser la hauteur du panneau
        self.tableau = ctk.CTkScrollableFrame(self)
        # Prend toute la place restante du panneau
        self.tableau.pack(fill="both", expand=True, padx=6, pady=6)

    @staticmethod
    def _format(valeur: float | None, fmt: str) -> str:
        # Tiret pour une valeur absente, sinon le nombre au format demandé (".3g" : 3 chiffres significatifs)
        return "—" if valeur is None else format(valeur, fmt)

    def afficher(self, astres: Sequence, projectiles: Sequence) -> None:
        """Reconstruit le tableau (au chargement et après l'ajout d'un projectile)."""
        # Supprime toutes les cellules de l'ancien tableau
        for w in self.tableau.winfo_children():
            w.destroy()
        # Oublie les anciennes cases
        self.cases.clear()
        self._checkboxes.clear()
        # Une ligne par objet, astres puis projectiles ; i est le numéro de ligne
        for i, objet in enumerate([*astres, *projectiles]):
            # Seuls les astres ont une période : c'est ce qui les distingue des projectiles
            est_astre = hasattr(objet, "periode")
            # Texte de chaque colonne ; pour un projectile, la distance est celle de son point de départ
            valeurs = {
                "Nom": objet.nom,
                "Type": "astre" if est_astre else "projectile",
                "Masse": self._format(objet.masse, ".3g"),
                "Distance": self._format(objet.distance if est_astre else objet.distance_initiale(), ".3f"),
                "Période": self._format(objet.periode, ".1f") if est_astre and objet.periode > 0 else "—",
                "Taille": self._format(objet.taille, "g"),
            }
            # Variable de la case, cochée si l'objet est actif
            var = tk.BooleanVar(value=objet.actif)
            # Au clic, appelle App.on_activation ; n=... et v=... figent les valeurs de cette ligne
            case = ctk.CTkCheckBox(self.tableau, text="", variable=var, width=LARGEURS[0], checkbox_width=18, checkbox_height=18,
                                   command=lambda n=objet.nom, v=var: self._on_activation(n, v.get()))
            # Première colonne de la ligne i
            case.grid(row=i, column=0, padx=1, pady=1)
            # Tableau reconstruit pendant la lecture : la nouvelle case naît grisée
            if self._verrouille:
                case.configure(state="disabled")
            # Gardés pour maj_cases et verrouiller
            self.cases[objet.nom], self._checkboxes[objet.nom] = var, case
            # Les autres colonnes ; start=1 garde le bon indice dans LARGEURS
            for j, colonne in enumerate(COLONNES[1:], start=1):
                # La couleur est un petit rectangle coloré, pas du texte
                if colonne == "Couleur":
                    cellule = ctk.CTkLabel(self.tableau, text="", width=LARGEURS[j] - 20, height=16,
                                           fg_color=objet.couleur, corner_radius=4)
                    # Marge à droite pour garder la même largeur que les autres cellules
                    cellule.grid(row=i, column=j, padx=(1, 19), pady=1)
                else:
                    # Texte aligné à gauche
                    cellule = ctk.CTkLabel(self.tableau, text=valeurs[colonne], width=LARGEURS[j], anchor="w")
                    cellule.grid(row=i, column=j, padx=1, pady=1)
                # Nom de l'attribut modifiable, ou None pour Nom et Type
                champ = CHAMPS_MODIFIABLES.get(colonne)
                # Un projectile n'a ni distance ni période modifiables
                if champ and self._on_modification and (est_astre or champ in ("masse", "couleur", "taille")):
                    # Double-clic gauche : ouvre la saisie ; n=... et c=... figent l'objet et le champ de cette cellule
                    cellule.bind("<Double-Button-1>", lambda _e, n=objet.nom, c=champ: self.modifier(n, c))

    def maj_cases(self, objets: Sequence) -> None:
        """Synchronise les cases avec l'état ``actif`` des objets."""
        # Ne change que les cases qui ne correspondent plus à l'objet
        for o in objets:
            if o.nom in self.cases and self.cases[o.nom].get() != o.actif:
                # set ne déclenche pas command : pas de nouvel appel à App
                self.cases[o.nom].set(o.actif)

    def verrouiller(self, actif: bool) -> None:
        """Bloque les cases (et l'édition) pendant la lecture."""
        # Lu par modifier et par afficher
        self._verrouille = actif
        # Grise ou réactive toutes les cases
        for case in self._checkboxes.values():
            case.configure(state="disabled" if actif else "normal")

    def modifier(self, nom: str, champ: str) -> None:
        """Demande une nouvelle valeur pour ``champ`` de ``nom`` (P3)."""
        # Pas de modification pendant la lecture
        if self._verrouille or self._on_modification is None:
            return
        # Redemande tant que la valeur est refusée
        while True:
            # Fenêtre de saisie modale ; get_input attend la réponse et renvoie None si on annule
            texte = ctk.CTkInputDialog(title="Modifier", text=f"Nouvelle valeur de « {champ} » pour {nom} :").get_input()
            # Annuler : on abandonne
            if texte is None:
                return
            # App.on_modification vérifie et applique ; renvoie None ou un message
            erreur = self._on_modification(nom, champ, texte)
            # Valeur acceptée
            if erreur is None:
                return
            # Explique le refus, puis la boucle rouvre la saisie
            messagebox.showerror("Valeur refusée", erreur)


# App : fenêtre principale

# Dossier donnees à côté de src : parent de main.py, puis son parent
DOSSIER_DONNEES = Path(__file__).resolve().parent.parent / "donnees"
# Fichier ouvert au lancement sans argument
CSV_DEFAUT = DOSSIER_DONNEES / "systeme_solaire.csv"
# Attente entre deux images de la lecture (ms), environ 30 images par seconde
DELAI_MS = 30


class App(ctk.CTk):
    """Fenêtre principale : seul objet qui pilote la Simulation.

    Les panneaux reçoivent à leur création les méthodes ``on_*`` à appeler ; après
    chaque action, App modifie la Simulation puis appelle :meth:`_rafraichir`.
    """

    def __init__(self, chemin: str | Path | None = None) -> None:
        # Crée la fenêtre principale customtkinter
        super().__init__()
        # Titre de la fenêtre
        self.title("Simulateur de projectiles spatiaux")
        # Taille de départ en pixels
        self.geometry("1560x900")
        # Taille minimale pour que tout reste lisible
        self.minsize(1200, 700)
        # Simulation chargée, remplie par charger_csv
        self.simulation: Simulation | None = None
        # Fichier ouvert, affiché en haut à droite
        self.chemin: Path | None = None
        # Vrai pendant la lecture automatique
        self.en_lecture = False
        # Nom du projectile choisi
        self.selection: str | None = None
        # Identifiant renvoyé par after(), pour annuler la prochaine image
        self._id_boucle: str | None = None

        # La colonne de la vue et la ligne des panneaux prennent la place libre quand on agrandit
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(1, weight=1)

        # -- barre du haut
        # Cadre de la barre du haut, sur les trois colonnes
        haut = ctk.CTkFrame(self)
        haut.grid(row=0, column=0, columnspan=3, sticky="ew", padx=8, pady=(8, 4))
        # Boutons désactivés pendant la lecture
        self.boutons_fichier = [
            ctk.CTkButton(haut, text="Ouvrir un CSV", width=140, command=self.on_ouvrir),
            ctk.CTkButton(haut, text="Enregistrer la situation", width=180, command=self.on_sauvegarder),
            ctk.CTkButton(haut, text="Lancer un projectile", width=170, command=self.on_ouvrir_formulaire),
        ]
        # Vue 3D est à part : il reste actif pendant la lecture
        self.bouton_vue = ctk.CTkButton(haut, text="Vue 3D", width=80, command=self.on_basculer_vue)
        # Placés de gauche à droite
        for b in self.boutons_fichier:
            b.pack(side="left", padx=4, pady=6)
        self.bouton_vue.pack(side="left", padx=4, pady=6)  # reste actif pendant la lecture
        # Nom du fichier et nombre d'objets, en gris
        self.label_fichier = ctk.CTkLabel(haut, text="", text_color="gray65")
        # À droite de la barre
        self.label_fichier.pack(side="right", padx=10)

        # -- panneaux
        # Gestionnaire à gauche ; il reçoit les deux méthodes de App à appeler
        self.gestionnaire = GestionnaireObjets(self, on_activation=self.on_activation,
                                               on_modification=self.on_modification, width=560)
        # sticky="nsew" : le panneau remplit sa case dans les quatre directions
        self.gestionnaire.grid(row=1, column=0, sticky="nsew", padx=(8, 4), pady=4)
        # Vue au centre ; un clic sur une trajectoire appellera on_selection
        self.vue = GraphiqueFrame(self, on_selection=self.on_selection)
        # Colonne 1, celle qui s'élargit
        self.vue.grid(row=1, column=1, sticky="nsew", padx=4, pady=4)
        # Case Noms dans la barre du haut ; liée à la variable de la vue, elle appelle la vue directement
        ctk.CTkCheckBox(haut, text="Noms", variable=self.vue.var_noms, width=70,
                        command=self.vue.maj_noms).pack(side="left", padx=8, pady=6)
        # Panneau Projectile à droite : liste déroulante et bouton Exporter
        self.panneau = PanneauProjectile(self, on_selection=self.on_selection, on_exporter=self.on_exporter, width=320)
        # Colonne 2
        self.panneau.grid(row=1, column=2, sticky="nsew", padx=(4, 8), pady=4)
        # Ligne du temps en bas, avec les six méthodes de App
        self.ligne_temps = LigneDuTemps(
            self, on_avancer=self.on_avancer, on_reculer=self.on_reculer, on_jouer=self.on_jouer,
            on_arreter=self.on_arreter, on_reinitialiser=self.on_reinitialiser, on_dt=self.on_dt,
        )
        # Ligne 2 de la grille, sur les trois colonnes
        self.ligne_temps.grid(row=2, column=0, columnspan=3, sticky="ew", padx=8, pady=(4, 8))

        # Clic sur la croix de la fenêtre : _fermer arrête d'abord la lecture
        self.protocol("WM_DELETE_WINDOW", self._fermer)
        # Fichier de départ ; s'il est invalide, la fenêtre se ferme après le message d'erreur
        if not self.charger_csv(chemin or CSV_DEFAUT):
            # after(0) : ferme dès que mainloop démarre, car on est encore dans __init__
            self.after(0, self._fermer)

    # chargement
    def charger_csv(self, chemin: str | Path) -> bool:
        """Charge un CSV ; en cas d'erreur, l'affiche et garde la simulation actuelle."""
        # Garde le dt en cours quand on change de fichier
        dt = self.simulation.dt if self.simulation else DT_DEFAUT
        # charger lève ErreurCSV ou OSError en cas de problème
        try:
            # Lit, vérifie et construit la nouvelle Simulation
            sim = charger(chemin, dt)
        except ErreurCSV as e:
            # Au plus 20 erreurs, une par ligne
            messagebox.showerror("Fichier CSV invalide", f"{Path(chemin).name} :\n\n" + "\n".join(e.erreurs[:20]))
            # L'ancienne simulation reste en place
            return False
        except OSError as e:
            # Fichier introuvable ou illisible
            messagebox.showerror("Lecture impossible", str(e))
            return False
        # Arrête la lecture de l'ancienne simulation
        self.on_arreter()
        # Remplace la simulation
        self.simulation, self.chemin = sim, Path(chemin)
        # Premier projectile choisi d'office, s'il y en a un
        self.selection = sim.projectiles[0].nom if sim.projectiles else None
        # Nom du fichier et nombre d'objets dans la barre du haut
        self.label_fichier.configure(text=f"{self.chemin.name}  ·  {len(sim.astres)} astres, {len(sim.projectiles)} projectiles")
        # Affiche dt dans son champ
        self.ligne_temps.set_dt(sim.dt)
        # Nouveaux objets : tous les panneaux sont recréés
        self._reconstruire()
        return True

    def _reconstruire(self) -> None:
        """Recrée le contenu des panneaux quand la liste d'objets change."""
        # Raccourci
        sim = self.simulation
        # Nouveau tableau d'objets
        self.gestionnaire.afficher(sim.astres, sim.projectiles)
        # Liste déroulante des projectiles
        self.panneau.maj_liste([p.nom for p in sim.projectiles], self.selection)
        # Recrée tous les tracés
        self.vue.configurer(sim)
        # Remet en évidence le projectile choisi
        self.vue.selectionner(self.selection)
        # Remplit tous les panneaux au pas courant
        self._rafraichir()

    def _rafraichir(self) -> None:
        """Met à jour tous les panneaux d'après l'état de la Simulation."""
        # Raccourci
        sim = self.simulation
        # Texte du temps
        self.ligne_temps.maj_temps(sim.temps(), sim.pas, sim.pas_max)
        # Positions des astres et trajectoires
        self.vue.rafraichir(sim)
        # Un projectile est choisi : ses informations et sa courbe v(t)
        if self.selection is not None:
            # Dictionnaire préparé par la Simulation, mis en forme par le panneau
            self.panneau.afficher_infos(sim.infos_projectile(self.selection))
            # * passe les deux tableaux (temps, |v|) comme deux arguments
            self.panneau.maj_graphique(*sim.serie_vitesse(self.selection), sim.temps())
        else:
            # Aucun projectile : tirets et graphique vide
            self.panneau.afficher_infos(None)
            self.panneau.maj_graphique([], [], 0.0)

    # callbacks
    def on_ouvrir(self) -> None:
        # Fenêtre de choix de fichier, ouverte dans donnees ; renvoie "" si on annule
        chemin = filedialog.askopenfilename(title="Ouvrir une situation", initialdir=DOSSIER_DONNEES,
                                            filetypes=[("CSV", "*.csv"), ("Tous les fichiers", "*.*")])
        # Un fichier a été choisi
        if chemin:
            self.charger_csv(chemin)

    def on_sauvegarder(self) -> None:
        # Fenêtre d'enregistrement ; .csv est ajouté si on ne tape pas d'extension
        chemin = filedialog.asksaveasfilename(title="Enregistrer la situation initiale", defaultextension=".csv",
                                              initialdir=DOSSIER_DONNEES, filetypes=[("CSV", "*.csv")])
        # Pas annulé
        if chemin:
            # Écrit la situation initiale
            sauvegarder(self.simulation, chemin)

    def on_activation(self, nom: str, actif: bool) -> None:
        if self.en_lecture:                       # sécurité : les cases sont déjà verrouillées
            # Remet la case comme avant
            self.gestionnaire.maj_cases(self.simulation.objets())
            return
        # Change l'état et efface les pas calculés après le pas courant
        self.simulation.activer(nom, actif)
        # Même liste d'objets : un rafraîchissement suffit
        self._rafraichir()

    def on_modification(self, nom: str, champ: str, texte: str) -> str | None:
        """Modifie une propriété depuis le gestionnaire (P3) ; renvoie un message d'erreur ou None."""
        try:
            # Convertit et vérifie le texte saisi
            valeur = valider_valeur(champ, texte)
        except ValueError as e:
            # Message renvoyé au gestionnaire, qui l'affiche
            return str(e)
        # Applique et efface les pas calculés après le pas courant
        self.simulation.modifier(nom, champ, valeur)
        # Le tableau et les tracés affichent la nouvelle valeur
        self._reconstruire()
        # None : modification réussie
        return None

    def on_avancer(self, n: int) -> None:
        # Relit ou calcule n pas
        self.simulation.avancer(n)
        # Affiche le nouveau pas
        self._rafraichir()

    def on_reculer(self, n: int) -> None:
        # Recule de n pas, sans rien effacer
        self.simulation.reculer(n)
        # Affiche le pas atteint
        self._rafraichir()

    def on_jouer(self) -> None:
        # Déjà en lecture : un second clic ne lance pas une deuxième boucle
        if self.en_lecture:
            return
        # Lu par _boucle à chaque image
        self.en_lecture = True
        # Grise les commandes du temps, active Arrêter
        self.ligne_temps.set_lecture(True)
        # Bloque les cases et le double-clic
        self.gestionnaire.verrouiller(True)
        # Grise Ouvrir, Enregistrer et Lancer
        for b in self.boutons_fichier:
            b.configure(state="disabled")
        # Première image tout de suite ; les suivantes sont programmées par after
        self._boucle()

    def on_arreter(self) -> None:
        # Une image déjà programmée s'arrêtera d'elle-même
        self.en_lecture = False
        # Annule la prochaine image programmée
        if self._id_boucle is not None:
            self.after_cancel(self._id_boucle)
            self._id_boucle = None
        # Réactive les commandes du temps
        self.ligne_temps.set_lecture(False)
        # Réactive les cases et le double-clic
        self.gestionnaire.verrouiller(False)
        # Réactive les boutons de fichier
        for b in self.boutons_fichier:
            b.configure(state="normal")

    def _boucle(self) -> None:
        """Lecture : avance de quelques pas puis se reprogramme avec after()."""
        # Arrêter a été cliqué entre-temps
        if not self.en_lecture:
            return
        # Avance du nombre de pas choisi dans le menu Vitesse
        self.simulation.avancer(self.ligne_temps.vitesse())
        # Affiche le résultat
        self._rafraichir()
        # Se reprogramme dans DELAI_MS ms ; entre-temps tkinter traite les clics
        self._id_boucle = self.after(DELAI_MS, self._boucle)

    def on_reinitialiser(self) -> None:
        # Arrête la lecture si elle tourne
        self.on_arreter()
        # Pas 0 et historique effacé
        self.simulation.reinitialiser()
        # Affiche le pas 0
        self._rafraichir()

    def on_dt(self, texte: str) -> None:
        try:
            # Accepte la virgule décimale
            dt = float(texte.replace(",", "."))
            # Refuse 0, les négatifs et nan (nan > 0 est faux)
            if not dt > 0:
                raise ValueError
        except ValueError:
            # Explique le refus
            messagebox.showerror("Pas de temps invalide", "dt doit être un nombre de jours strictement positif.")
            # Remet la valeur en vigueur dans le champ
            self.ligne_temps.set_dt(self.simulation.dt)
            return
        # Nouveau dt pour les prochains pas ; les pas déjà calculés après le pas courant sont effacés
        self.simulation.definir_dt(dt)
        # Réécrit le champ au format court
        self.ligne_temps.set_dt(dt)
        # Met l'affichage à jour
        self._rafraichir()

    def on_basculer_vue(self) -> None:
        """Bascule la vue centrale entre 2D et 3D et met à jour le texte du bouton."""
        # La vue recrée ses axes en 2D ou en 3D
        self.vue.basculer_vue()
        # Le bouton annonce la vue suivante
        self.bouton_vue.configure(text="Vue 2D" if self.vue.mode_3d else "Vue 3D")

    def on_ouvrir_formulaire(self) -> None:
        # Ensemble des noms déjà pris
        noms = {o.nom for o in self.simulation.objets()}
        # Cherche le premier « Projectile i » libre
        i = 1
        while f"Projectile {i}" in noms:
            i += 1
        # Ouvre la fenêtre ; elle appellera on_lancer au clic sur Lancer
        FormulaireProjectile(self, on_lancer=self.on_lancer, nom_propose=f"Projectile {i}")

    def on_lancer(self, projectile: Projectile) -> str | None:
        """Ajoute un projectile au temps courant ; renvoie un message d'erreur ou None."""
        try:
            # Le projectile part au temps courant
            self.simulation.ajouter_projectile(projectile)
        except ValueError as e:
            # Nom déjà pris : message affiché dans le formulaire
            return str(e)
        # Le nouveau projectile devient le projectile choisi
        self.selection = projectile.nom
        # Nouvelle ligne dans le tableau, nouveaux tracés, liste mise à jour
        self._reconstruire()
        # None : le formulaire se ferme
        return None

    def on_selection(self, nom: str) -> None:
        # Mémorise le choix pour _rafraichir et on_exporter
        self.selection = nom
        # Affiche le nom dans la liste, utile après un clic sur la vue
        self.panneau.maj_liste([p.nom for p in self.simulation.projectiles], nom)
        # Épaissit la trajectoire choisie
        self.vue.selectionner(nom)
        # Informations et courbe du projectile choisi
        self._rafraichir()

    def on_exporter(self) -> None:
        # Rien à exporter sans projectile choisi
        if self.selection is None:
            messagebox.showinfo("Exporter", "Choisissez d'abord un projectile.")
            return
        # Nom proposé : trajectoire_<nom>.csv
        chemin = filedialog.asksaveasfilename(title="Exporter la trajectoire", defaultextension=".csv",
                                              initialfile=f"trajectoire_{self.selection}.csv", filetypes=[("CSV", "*.csv")])
        if chemin:
            # Écrit le fichier et renvoie le nombre de lignes
            n = exporter_trajectoire(self.simulation, self.selection, chemin)
            # Confirme l'export
            messagebox.showinfo("Exporter", f"{n} pas exportés dans {Path(chemin).name}.")

    def _fermer(self) -> None:
        # Empêche une dernière image de partir
        self.en_lecture = False
        # Annule l'image programmée
        if self._id_boucle is not None:
            self.after_cancel(self._id_boucle)
        # Sort de mainloop
        self.quit()
        # Détruit la fenêtre et ses widgets
        self.destroy()


def main() -> None:
    # Lecture des arguments de la ligne de commande
    parser = argparse.ArgumentParser(description="Simulateur de projectiles spatiaux")
    # Argument facultatif (nargs="?") : le fichier à ouvrir
    parser.add_argument("csv", nargs="?", help="situation initiale (défaut : système solaire)")
    # args.csv vaut None si aucun fichier n'est donné
    args = parser.parse_args()
    # Thème sombre de customtkinter
    ctk.set_appearance_mode("dark")
    # Crée la fenêtre et traite les événements jusqu'à la fermeture
    App(args.csv).mainloop()


# Seulement quand le fichier est lancé directement, pas quand il est importé
if __name__ == "__main__":
    main()
