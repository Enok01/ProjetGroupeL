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
