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

    # ---------------------------------------------------------- physique
    def positions_astres(self, t: float, seulement_actifs: bool = False) -> np.ndarray:
        """Positions des astres au temps ``t``, forme (k, 3)."""
        astres = [a for a in self.astres if a.actif or not seulement_actifs]
        if not astres:
            return np.empty((0, 3))
        return np.array([a.position(t) for a in astres])

    def _masses_actives(self) -> np.ndarray:
        return np.array([a.masse for a in self.astres if a.actif])

    def acceleration(self, p: np.ndarray, t: float) -> np.ndarray:
        """Accélération due aux astres actifs au point ``p`` et au temps ``t``."""
        return acceleration(p, self.positions_astres(t, True), self._masses_actives())

    def _calculer_pas(self) -> None:
        """Calcule le pas ``pas_max + 1`` pour tous les projectiles en vol."""
        t, dt = self.temps(), self.dt
        t1 = t + dt
        M = self._masses_actives()

        def acc(p: np.ndarray, tt: float) -> np.ndarray:
            return acceleration(p, self.positions_astres(tt, True), M)

        for p in self.projectiles:
            if not p.en_vol or p.dernier_pas != self.pas:
                continue
            etat = p.etat_a(self.pas)
            pos, vit = etat[:3], etat[3:]
            if p.actif:
                pos, vit = pas_verlet(pos, vit, dt, t, acc)
            p.ajouter_etat(pos, vit, t1)          # inactif : état figé, mais l'historique reste aligné
            cible = self._collision(pos, t1, p) if p.actif else None
            if cible is not None:
                p.terminer(COLLISION, cible)
            elif t1 - p.temps_historique[0] >= p.duree_vie - _EPS_T:
                p.terminer(EXPIRE)

        self._temps.append(t1)
        self.pas += 1
        self.pas_max = self.pas
        self._demarrer_projectiles()

    def _collision(self, p: np.ndarray, t: float, projectile: Projectile | None = None) -> str | None:
        """Nom de l'astre actif le plus proche dont le rayon de collision contient ``p``, sinon None."""
        rayon_proj = projectile.rayon if projectile is not None else 0.0
        meilleur, d_min = None, np.inf
        for a in self.astres:
            if not a.actif or a.rayon <= 0:
                continue
            d = float(np.linalg.norm(a.position(t) - p))
            if d < a.rayon + rayon_proj and d < d_min:
                meilleur, d_min = a.nom, d
        return meilleur

    # ------------------------------------------------------- historique
    def _tronquer(self) -> None:
        """Efface les pas calculés après le pas courant."""
        if self.pas < self.pas_max:
            for p in self.projectiles:
                p.tronquer(self.pas)
            del self._temps[self.pas + 1:]
            self.pas_max = self.pas

    def _demarrer_projectiles(self) -> None:
        """Fait apparaître les projectiles dont l'heure est venue (uniquement au dernier pas calculé)."""
        if self.pas != self.pas_max:
            return
        t = self.temps()
        for p in self.projectiles:
            if not p.est_apparu and p.t_apparition <= t + _EPS_T:
                p.demarrer(self.pas, t)

    # ---------------------------------------------------------- lecture
    def infos_projectile(self, nom: str, pas: int | None = None) -> dict[str, Any]:
        """Informations d'un projectile au pas ``pas`` (pas courant par défaut).

        Clés : nom, masse, etat, cible, t, age, position, vitesse, v, acceleration, a.
        Les grandeurs vectorielles valent None si le projectile n'est pas encore apparu.
        """
        p = self.projectile(nom)
        pas = self.pas if pas is None else pas
        etat = p.etat_au_pas(pas)
        infos: dict[str, Any] = {
            "nom": p.nom, "masse": p.masse, "etat": etat,
            "cible": p.cible if etat == COLLISION else None,
            "t": self.temps(pas), "age": None, "position": None, "vitesse": None,
            "v": None, "acceleration": None, "a": None,
        }
        ligne = p.etat_a(pas)
        if ligne is None or etat == EN_ATTENTE:
            return infos
        i = min(pas - p.pas_apparition, len(p.historique) - 1)
        t_obj = float(p.temps_historique[i])
        pos, vit = ligne[:3], ligne[3:]
        acc = self.acceleration(pos, t_obj) if etat == ACTIF and p.actif else np.zeros(3)
        infos.update(
            age=t_obj - float(p.temps_historique[0]), position=pos, vitesse=vit,
            v=float(np.linalg.norm(vit)), acceleration=acc, a=float(np.linalg.norm(acc)),
        )
        return infos

    def serie_vitesse(self, nom: str) -> tuple[np.ndarray, np.ndarray]:
        """Temps (jours) et norme de la vitesse (UA/j) de tout l'historique calculé du projectile."""
        p = self.projectile(nom)
        h = p.historique
        return p.temps_historique.copy(), np.linalg.norm(h[:, 3:], axis=1)
