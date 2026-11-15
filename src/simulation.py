"""Simulation et données (membre B).

Contient la classe Simulation (temps, collisions, historique) et les fonctions
du chargeur CSV (charger, valider, sauvegarder, exporter_trajectoire).
Dépend seulement de astre.py.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from matplotlib.colors import is_color_like

from astre import (ACTIF, COLLISION, EN_ATTENTE, EXPIRE, Astre, AstreElliptique, AstreFixe, Projectile,
                   acceleration, pas_verlet, periode_kepler)


# ============================================================================
# Simulation
# ============================================================================

DT_DEFAUT: float = 0.5
"""Pas de temps par défaut (jours)."""

_EPS_T = 1e-9


class Simulation:
    """Simulation pas à pas en 3D (la 2D est le cas z = 0).

    Les astres suivent leur orbite par formule ; seuls les projectiles actifs
    sont intégrés. Chaque pas calculé est conservé : ``pas`` est le pas affiché,
    ``pas_max`` le dernier pas déjà calculé. Avancer quand ``pas < pas_max``
    relit l'historique ; toute modification (activation, dt, nouveau projectile…)
    efface d'abord le futur déjà calculé pour rester cohérente.

    Attributes:
        astres: astres fixes (positions analytiques).
        projectiles: projectiles intégrés numériquement.
        dt: pas de temps (jours) utilisé pour les prochains pas calculés.
        pas: pas courant.
        pas_max: dernier pas déjà calculé.
    """

    def __init__(
        self,
        astres: Iterable[AstreFixe],
        projectiles: Iterable[Projectile] = (),
        dt: float = DT_DEFAUT,
    ) -> None:
        if dt <= 0:
            raise ValueError("dt doit être strictement positif")
        self.astres: list[AstreFixe] = list(astres)
        self.projectiles: list[Projectile] = list(projectiles)
        self.dt = float(dt)
        noms = [o.nom for o in self.objets()]
        doublons = {n for n in noms if noms.count(n) > 1}
        if doublons:
            raise ValueError(f"Noms en double : {', '.join(sorted(doublons))}")
        self.reinitialiser()

    # ------------------------------------------------------------- temps
    def temps(self, pas: int | None = None) -> float:
        """Temps simulé (jours) au pas ``pas`` (par défaut le pas courant)."""
        return self._temps[self.pas if pas is None else pas]

    def avancer(self, n: int = 1) -> None:
        """Avance de ``n`` pas, en relisant l'historique s'il existe, sinon en calculant."""
        for _ in range(max(0, int(n))):
            if self.pas < self.pas_max:
                self.pas += 1
            else:
                self._calculer_pas()

    def reculer(self, n: int = 1) -> None:
        """Recule de ``n`` pas (sans descendre sous 0) ; rien n'est recalculé."""
        self.pas = max(0, self.pas - max(0, int(n)))

    def reinitialiser(self) -> None:
        """Revient au pas 0 et efface tout l'historique calculé."""
        self.pas = 0
        self.pas_max = 0
        self._temps: list[float] = [0.0]
        for p in self.projectiles:
            p.reinitialiser()
        self._demarrer_projectiles()

    def definir_dt(self, dt: float) -> None:
        """Change le pas de temps ; le futur déjà calculé est effacé."""
        if dt <= 0:
            raise ValueError("dt doit être strictement positif")
        self._tronquer()
        self.dt = float(dt)

    # ------------------------------------------------------------ objets
    def objets(self) -> list[Astre]:
        """Astres puis projectiles, dans l'ordre d'affichage."""
        return [*self.astres, *self.projectiles]

    def objet(self, nom: str) -> Astre:
        """Renvoie l'objet nommé ``nom`` (KeyError s'il n'existe pas)."""
        for o in self.objets():
            if o.nom == nom:
                return o
        raise KeyError(nom)

    def projectile(self, nom: str) -> Projectile:
        """Renvoie le projectile nommé ``nom`` (KeyError sinon)."""
        o = self.objet(nom)
        if not isinstance(o, Projectile):
            raise KeyError(f"{nom} n'est pas un projectile")
        return o

    def activer(self, nom: str, actif: bool) -> None:
        """Active ou désactive un objet ; le futur déjà calculé est effacé."""
        o = self.objet(nom)
        if o.actif != bool(actif):
            self._tronquer()
            o.actif = bool(actif)

    def modifier(self, nom: str, champ: str, valeur: Any) -> None:
        """Modifie une propriété (valeur déjà validée) ; le futur déjà calculé est effacé."""
        o = self.objet(nom)
        if not hasattr(o, champ):
            raise AttributeError(f"{nom} n'a pas de propriété « {champ} »")
        self._tronquer()
        setattr(o, champ, valeur)

    def ajouter_projectile(self, projectile: Projectile) -> None:
        """Lance un projectile au temps courant (formulaire P2)."""
        if any(o.nom == projectile.nom for o in self.objets()):
            raise ValueError(f"Le nom « {projectile.nom} » est déjà utilisé")
        self._tronquer()
        projectile.t_apparition = self.temps()
        self.projectiles.append(projectile)
        self._demarrer_projectiles()
