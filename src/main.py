"""Interface principale et intégration (membre C).

Contient App (fenêtre principale, seul contrôleur de la Simulation),
LigneDuTemps et GestionnaireObjets.

Usage :
    python main.py                     # système solaire par défaut
    python main.py mon_fichier.csv     # autre situation initiale
"""

from __future__ import annotations

import argparse
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import Callable, Sequence

import customtkinter as ctk

from astre import Projectile
from graphique import FormulaireProjectile, GraphiqueFrame, PanneauProjectile
from simulation import (DT_DEFAUT, ErreurCSV, Simulation, charger, exporter_trajectoire,
                        sauvegarder, valider_valeur)


# ============================================================================
# LigneDuTemps
# ============================================================================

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
        super().__init__(parent, **kwargs)
        self._on_avancer, self._on_reculer = on_avancer, on_reculer
        self._on_reinitialiser = on_reinitialiser

        self.bouton_reinit = ctk.CTkButton(self, text="↺ Réinitialiser", width=110, command=self._confirmer_reinit)
        self.bouton_reculer = ctk.CTkButton(self, text="−n ◀", width=60, command=lambda: self._avec_n(self._on_reculer))
        self.bouton_jouer = ctk.CTkButton(self, text="▶ Jouer", width=80, command=on_jouer, fg_color="#2E8B57", hover_color="#246B44")
        self.bouton_arreter = ctk.CTkButton(self, text="■ Arrêter", width=80, command=on_arreter, fg_color="#B03A2E", hover_color="#8A2D24")
        self.bouton_avancer = ctk.CTkButton(self, text="▶ +n", width=60, command=lambda: self._avec_n(self._on_avancer))

        ctk.CTkLabel(self, text="n =").grid(row=0, column=0, padx=(10, 2), pady=8)
        self.entree_n = ctk.CTkEntry(self, width=60)
        self.entree_n.insert(0, "10")
        self.entree_n.grid(row=0, column=1, padx=(0, 8))
        for col, b in enumerate((self.bouton_reinit, self.bouton_reculer, self.bouton_jouer,
                                 self.bouton_arreter, self.bouton_avancer), start=2):
            b.grid(row=0, column=col, padx=3)

        ctk.CTkLabel(self, text="Vitesse (pas/image)").grid(row=0, column=7, padx=(14, 2))
        self.menu_vitesse = ctk.CTkOptionMenu(self, values=VITESSES, width=70)
        self.menu_vitesse.set("5")
        self.menu_vitesse.grid(row=0, column=8)

        ctk.CTkLabel(self, text="dt (j)").grid(row=0, column=9, padx=(14, 2))
        self.entree_dt = ctk.CTkEntry(self, width=60)
        self.entree_dt.grid(row=0, column=10)
        self.entree_dt.bind("<Return>", lambda _e: on_dt(self.entree_dt.get()))
        self.bouton_dt = ctk.CTkButton(self, text="Appliquer", width=80, command=lambda: on_dt(self.entree_dt.get()))
        self.bouton_dt.grid(row=0, column=11, padx=4)

        self.label_temps = ctk.CTkLabel(self, text="", font=ctk.CTkFont(size=14, weight="bold"), anchor="e")
        self.label_temps.grid(row=0, column=12, padx=12, sticky="e")
        self.grid_columnconfigure(12, weight=1)
        self.set_lecture(False)

    def _avec_n(self, rappel: Callable[[int], None]) -> None:
        """Lit n (entier ≥ 1) puis appelle ``rappel(n)`` ; signale une saisie invalide."""
        try:
            n = int(self.entree_n.get())
            if n < 1:
                raise ValueError
        except ValueError:
            messagebox.showerror("Valeur invalide", "n doit être un entier supérieur ou égal à 1.")
            return
        rappel(n)

    def _confirmer_reinit(self) -> None:
        if messagebox.askyesno("Réinitialiser", "Revenir au pas 0 et effacer les trajectoires calculées ?"):
            self._on_reinitialiser()

    def vitesse(self) -> int:
        """Nombre de pas à calculer par image pendant la lecture."""
        return int(self.menu_vitesse.get())

    def maj_temps(self, t: float, pas: int, pas_max: int) -> None:
        """Affiche le temps simulé (jours et années)."""
        self.label_temps.configure(text=f"t = {t:,.1f} j  ({t / 365.25:.2f} an)".replace(",", " "))

    def set_dt(self, dt: float) -> None:
        """Affiche le pas de temps en vigueur dans le champ dt."""
        self.entree_dt.delete(0, "end")
        self.entree_dt.insert(0, f"{dt:g}")

    def set_lecture(self, en_cours: bool) -> None:
        """Pendant la lecture, seul « Arrêter » (et la vitesse) reste utilisable."""
        etat_hors_lecture = "disabled" if en_cours else "normal"
        for b in (self.bouton_reinit, self.bouton_reculer, self.bouton_jouer, self.bouton_avancer, self.bouton_dt):
            b.configure(state=etat_hors_lecture)
        self.entree_dt.configure(state=etat_hors_lecture)
        self.bouton_arreter.configure(state="normal" if en_cours else "disabled")


# ============================================================================
# GestionnaireObjets
# ============================================================================

COLONNES = ["Actif", "Nom", "Type", "Masse", "Distance", "Période", "Couleur", "Taille"]
CHAMPS_MODIFIABLES = {"Masse": "masse", "Distance": "distance", "Période": "periode",
                      "Couleur": "couleur", "Taille": "taille"}
"""Colonne affichée → attribut modifiable par double-clic (P3)."""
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
        super().__init__(parent, **kwargs)
        self._on_activation = on_activation
        self._on_modification = on_modification
        self.cases: dict[str, tk.BooleanVar] = {}
        self._checkboxes: dict[str, ctk.CTkCheckBox] = {}
        self._verrouille = False

        ctk.CTkLabel(self, text="Gestionnaire d'objets", font=ctk.CTkFont(size=15, weight="bold")).pack(anchor="w", padx=10, pady=(8, 2))
        ctk.CTkLabel(self, text="Double-clic sur une valeur pour la modifier", text_color="gray60",
                     font=ctk.CTkFont(size=11)).pack(anchor="w", padx=10)
        entete = ctk.CTkFrame(self, fg_color="transparent")
        entete.pack(fill="x", padx=(10, 22), pady=(6, 0))
        for j, (titre, l) in enumerate(zip(COLONNES, LARGEURS)):
            ctk.CTkLabel(entete, text=titre, width=l, anchor="w", font=ctk.CTkFont(size=12, weight="bold")).grid(row=0, column=j, padx=1)
        self.tableau = ctk.CTkScrollableFrame(self)
        self.tableau.pack(fill="both", expand=True, padx=6, pady=6)

    @staticmethod
    def _format(valeur: float | None, fmt: str) -> str:
        return "—" if valeur is None else format(valeur, fmt)

    def afficher(self, astres: Sequence, projectiles: Sequence) -> None:
        """Reconstruit le tableau (au chargement et après l'ajout d'un projectile)."""
        for w in self.tableau.winfo_children():
            w.destroy()
        self.cases.clear()
        self._checkboxes.clear()
        for i, objet in enumerate([*astres, *projectiles]):
            est_astre = hasattr(objet, "periode")
            valeurs = {
                "Nom": objet.nom,
                "Type": "astre" if est_astre else "projectile",
                "Masse": self._format(objet.masse, ".3g"),
                "Distance": self._format(objet.distance if est_astre else objet.distance_initiale(), ".3f"),
                "Période": self._format(objet.periode, ".1f") if est_astre and objet.periode > 0 else "—",
                "Taille": self._format(objet.taille, "g"),
            }
            var = tk.BooleanVar(value=objet.actif)
            case = ctk.CTkCheckBox(self.tableau, text="", variable=var, width=LARGEURS[0], checkbox_width=18, checkbox_height=18,
                                   command=lambda n=objet.nom, v=var: self._on_activation(n, v.get()))
            case.grid(row=i, column=0, padx=1, pady=1)
            if self._verrouille:
                case.configure(state="disabled")
            self.cases[objet.nom], self._checkboxes[objet.nom] = var, case
            for j, colonne in enumerate(COLONNES[1:], start=1):
                if colonne == "Couleur":
                    cellule = ctk.CTkLabel(self.tableau, text="", width=LARGEURS[j] - 20, height=16,
                                           fg_color=objet.couleur, corner_radius=4)
                    cellule.grid(row=i, column=j, padx=(1, 19), pady=1)
                else:
                    cellule = ctk.CTkLabel(self.tableau, text=valeurs[colonne], width=LARGEURS[j], anchor="w")
                    cellule.grid(row=i, column=j, padx=1, pady=1)
                champ = CHAMPS_MODIFIABLES.get(colonne)
                if champ and self._on_modification and (est_astre or champ in ("masse", "couleur", "taille")):
                    cellule.bind("<Double-Button-1>", lambda _e, n=objet.nom, c=champ: self.modifier(n, c))

    def maj_cases(self, objets: Sequence) -> None:
        """Synchronise les cases avec l'état ``actif`` des objets."""
        for o in objets:
            if o.nom in self.cases and self.cases[o.nom].get() != o.actif:
                self.cases[o.nom].set(o.actif)

    def verrouiller(self, actif: bool) -> None:
        """Bloque les cases (et l'édition) pendant la lecture."""
        self._verrouille = actif
        for case in self._checkboxes.values():
            case.configure(state="disabled" if actif else "normal")

    def modifier(self, nom: str, champ: str) -> None:
        """Demande une nouvelle valeur pour ``champ`` de ``nom`` (P3)."""
        if self._verrouille or self._on_modification is None:
            return
        while True:
            texte = ctk.CTkInputDialog(title="Modifier", text=f"Nouvelle valeur de « {champ} » pour {nom} :").get_input()
            if texte is None:
                return
            erreur = self._on_modification(nom, champ, texte)
            if erreur is None:
                return
            messagebox.showerror("Valeur refusée", erreur)


# ============================================================================
# App : fenêtre principale
# ============================================================================

# Dans l'exécutable (PyInstaller), les données sont décompressées dans sys._MEIPASS
RACINE = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
DOSSIER_DONNEES = RACINE / "donnees"
CSV_DEFAUT = DOSSIER_DONNEES / "systeme_solaire.csv"
DELAI_MS = 30


class App(ctk.CTk):
    """Fenêtre principale : seul objet qui pilote la Simulation.

    Les panneaux reçoivent à leur création les méthodes ``on_*`` à appeler ; après
    chaque action, App modifie la Simulation puis appelle :meth:`_rafraichir`.
    """

    def __init__(self, chemin: str | Path | None = None) -> None:
        super().__init__()
        self.title("Simulateur de projectiles spatiaux")
        self.geometry("1560x900")
        self.minsize(1200, 700)
        self.simulation: Simulation | None = None
        self.chemin: Path | None = None
        self.en_lecture = False
        self.selection: str | None = None
        self._id_boucle: str | None = None

        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(1, weight=1)

        # -- barre du haut
        haut = ctk.CTkFrame(self)
        haut.grid(row=0, column=0, columnspan=3, sticky="ew", padx=8, pady=(8, 4))
        self.boutons_fichier = [
            ctk.CTkButton(haut, text="Ouvrir un CSV", width=140, command=self.on_ouvrir),
            ctk.CTkButton(haut, text="Enregistrer la situation", width=180, command=self.on_sauvegarder),
            ctk.CTkButton(haut, text="Lancer un projectile", width=170, command=self.on_ouvrir_formulaire),
        ]
        self.bouton_vue = ctk.CTkButton(haut, text="Vue 3D", width=80, command=self.on_basculer_vue)
        for b in self.boutons_fichier:
            b.pack(side="left", padx=4, pady=6)
        self.bouton_vue.pack(side="left", padx=4, pady=6)  # reste actif pendant la lecture
        self.label_fichier = ctk.CTkLabel(haut, text="", text_color="gray65")
        self.label_fichier.pack(side="right", padx=10)

        # -- panneaux
        self.gestionnaire = GestionnaireObjets(self, on_activation=self.on_activation,
                                               on_modification=self.on_modification, width=560)
        self.gestionnaire.grid(row=1, column=0, sticky="nsew", padx=(8, 4), pady=4)
        self.vue = GraphiqueFrame(self, on_selection=self.on_selection)
        self.vue.grid(row=1, column=1, sticky="nsew", padx=4, pady=4)
        ctk.CTkCheckBox(haut, text="Noms", variable=self.vue.var_noms, width=70,
                        command=self.vue.maj_noms).pack(side="left", padx=8, pady=6)
        self.panneau = PanneauProjectile(self, on_selection=self.on_selection, on_exporter=self.on_exporter, width=320)
        self.panneau.grid(row=1, column=2, sticky="nsew", padx=(4, 8), pady=4)
        self.ligne_temps = LigneDuTemps(
            self, on_avancer=self.on_avancer, on_reculer=self.on_reculer, on_jouer=self.on_jouer,
            on_arreter=self.on_arreter, on_reinitialiser=self.on_reinitialiser, on_dt=self.on_dt,
        )
        self.ligne_temps.grid(row=2, column=0, columnspan=3, sticky="ew", padx=8, pady=(4, 8))

        self.protocol("WM_DELETE_WINDOW", self._fermer)
        if not self.charger_csv(chemin or CSV_DEFAUT):
            self.after(0, self._fermer)

    # ----------------------------------------------------------- chargement
    def charger_csv(self, chemin: str | Path) -> bool:
        """Charge un CSV ; en cas d'erreur, l'affiche et garde la simulation actuelle."""
        dt = self.simulation.dt if self.simulation else DT_DEFAUT
        try:
            sim = charger(chemin, dt)
        except ErreurCSV as e:
            messagebox.showerror("Fichier CSV invalide", f"{Path(chemin).name} :\n\n" + "\n".join(e.erreurs[:20]))
            return False
        except OSError as e:
            messagebox.showerror("Lecture impossible", str(e))
            return False
        self.on_arreter()
        self.simulation, self.chemin = sim, Path(chemin)
        self.selection = sim.projectiles[0].nom if sim.projectiles else None
        self.label_fichier.configure(text=f"{self.chemin.name}  ·  {len(sim.astres)} astres, {len(sim.projectiles)} projectiles")
        self.ligne_temps.set_dt(sim.dt)
        self._reconstruire()
        return True

    def _reconstruire(self) -> None:
        """Recrée le contenu des panneaux quand la liste d'objets change."""
        sim = self.simulation
        self.gestionnaire.afficher(sim.astres, sim.projectiles)
        self.panneau.maj_liste([p.nom for p in sim.projectiles], self.selection)
        self.vue.configurer(sim)
        self.vue.selectionner(self.selection)
        self._rafraichir()

    def _rafraichir(self) -> None:
        """Met à jour tous les panneaux d'après l'état de la Simulation."""
        sim = self.simulation
        self.ligne_temps.maj_temps(sim.temps(), sim.pas, sim.pas_max)
        self.vue.rafraichir(sim)
        if self.selection is not None:
            self.panneau.afficher_infos(sim.infos_projectile(self.selection))
            self.panneau.maj_graphique(*sim.serie_vitesse(self.selection), sim.temps())
        else:
            self.panneau.afficher_infos(None)
            self.panneau.maj_graphique([], [], 0.0)

    # ------------------------------------------------------------ callbacks
    def on_ouvrir(self) -> None:
        chemin = filedialog.askopenfilename(title="Ouvrir une situation", initialdir=DOSSIER_DONNEES,
                                            filetypes=[("CSV", "*.csv"), ("Tous les fichiers", "*.*")])
        if chemin:
            self.charger_csv(chemin)

    def on_sauvegarder(self) -> None:
        chemin = filedialog.asksaveasfilename(title="Enregistrer la situation initiale", defaultextension=".csv",
                                              initialdir=DOSSIER_DONNEES, filetypes=[("CSV", "*.csv")])
        if chemin:
            sauvegarder(self.simulation, chemin)

    def on_activation(self, nom: str, actif: bool) -> None:
        if self.en_lecture:                       # sécurité : les cases sont déjà verrouillées
            self.gestionnaire.maj_cases(self.simulation.objets())
            return
        self.simulation.activer(nom, actif)
        self._rafraichir()

    def on_modification(self, nom: str, champ: str, texte: str) -> str | None:
        """Modifie une propriété depuis le gestionnaire (P3) ; renvoie un message d'erreur ou None."""
        try:
            valeur = valider_valeur(champ, texte)
        except ValueError as e:
            return str(e)
        self.simulation.modifier(nom, champ, valeur)
        self._reconstruire()
        return None

    def on_avancer(self, n: int) -> None:
        self.simulation.avancer(n)
        self._rafraichir()

    def on_reculer(self, n: int) -> None:
        self.simulation.reculer(n)
        self._rafraichir()

    def on_jouer(self) -> None:
        if self.en_lecture:
            return
        self.en_lecture = True
        self.ligne_temps.set_lecture(True)
        self.gestionnaire.verrouiller(True)
        for b in self.boutons_fichier:
            b.configure(state="disabled")
        self._boucle()

    def on_arreter(self) -> None:
        self.en_lecture = False
        if self._id_boucle is not None:
            self.after_cancel(self._id_boucle)
            self._id_boucle = None
        self.ligne_temps.set_lecture(False)
        self.gestionnaire.verrouiller(False)
        for b in self.boutons_fichier:
            b.configure(state="normal")

    def _boucle(self) -> None:
        """Lecture : avance de quelques pas puis se reprogramme avec after()."""
        if not self.en_lecture:
            return
        self.simulation.avancer(self.ligne_temps.vitesse())
        self._rafraichir()
        self._id_boucle = self.after(DELAI_MS, self._boucle)

    def on_reinitialiser(self) -> None:
        self.on_arreter()
        self.simulation.reinitialiser()
        self._rafraichir()

    def on_dt(self, texte: str) -> None:
        try:
            dt = float(texte.replace(",", "."))
            if not dt > 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Pas de temps invalide", "dt doit être un nombre de jours strictement positif.")
            self.ligne_temps.set_dt(self.simulation.dt)
            return
        self.simulation.definir_dt(dt)
        self.ligne_temps.set_dt(dt)
        self._rafraichir()

    def on_basculer_vue(self) -> None:
        """Bascule la vue centrale entre 2D et 3D et met à jour le texte du bouton."""
        self.vue.basculer_vue()
        self.bouton_vue.configure(text="Vue 2D" if self.vue.mode_3d else "Vue 3D")

    def on_ouvrir_formulaire(self) -> None:
        noms = {o.nom for o in self.simulation.objets()}
        i = 1
        while f"Projectile {i}" in noms:
            i += 1
        FormulaireProjectile(self, on_lancer=self.on_lancer, nom_propose=f"Projectile {i}")

    def on_lancer(self, projectile: Projectile) -> str | None:
        """Ajoute un projectile au temps courant ; renvoie un message d'erreur ou None."""
        try:
            self.simulation.ajouter_projectile(projectile)
        except ValueError as e:
            return str(e)
        self.selection = projectile.nom
        self._reconstruire()
        return None

    def on_selection(self, nom: str) -> None:
        self.selection = nom
        self.panneau.maj_liste([p.nom for p in self.simulation.projectiles], nom)
        self.vue.selectionner(nom)
        self._rafraichir()

    def on_exporter(self) -> None:
        if self.selection is None:
            messagebox.showinfo("Exporter", "Choisissez d'abord un projectile.")
            return
        chemin = filedialog.asksaveasfilename(title="Exporter la trajectoire", defaultextension=".csv",
                                              initialfile=f"trajectoire_{self.selection}.csv", filetypes=[("CSV", "*.csv")])
        if chemin:
            n = exporter_trajectoire(self.simulation, self.selection, chemin)
            messagebox.showinfo("Exporter", f"{n} pas exportés dans {Path(chemin).name}.")

    def _fermer(self) -> None:
        self.en_lecture = False
        if self._id_boucle is not None:
            self.after_cancel(self._id_boucle)
        self.quit()
        self.destroy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulateur de projectiles spatiaux")
    parser.add_argument("csv", nargs="?", help="situation initiale (défaut : système solaire)")
    args = parser.parse_args()
    ctk.set_appearance_mode("dark")
    App(args.csv).mainloop()


if __name__ == "__main__":
    main()
