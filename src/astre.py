"""Astres et physique (membre A).

Contient les formules physiques (gravitation de Newton, Velocity Verlet, Kepler)
et les classes Astre (abstraite), AstreFixe et Projectile.
Unités : distances en UA, temps en jours, masses en masses solaires.
Positions et vitesses sont des tableaux numpy de forme (3,) : (x, y, z).
Avec z = 0 et des inclinaisons nulles, on retrouve exactement la simulation 2D.
Ce fichier n'importe aucun autre fichier du projet.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Mapping

import numpy as np


# ============================================================================
# Physique : formules
# ============================================================================

G: float = 2.959e-4
"""Constante gravitationnelle en UA³ / (M☉ · j²)."""

DISTANCE_MIN: float = 1e-9
"""Distance plancher (UA) pour éviter une division par zéro au centre d'un astre."""


def acceleration(p: np.ndarray, P: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Accélération gravitationnelle subie au point ``p``.

    a(p) = Σᵢ G · Mᵢ · (Pᵢ − p) / ‖Pᵢ − p‖³

    Args:
        p: position du projectile, forme (3,).
        P: positions des astres actifs, forme (k, 3).
        M: masses des astres actifs, forme (k,).

    Returns:
        Le vecteur accélération (UA/j²), forme (3,). Vecteur nul si k = 0.
    """
    p = np.asarray(p, dtype=float)
    P = np.asarray(P, dtype=float).reshape(-1, 3)
    M = np.asarray(M, dtype=float).reshape(-1)
    if M.size == 0:
        return np.zeros(3)
    delta = P - p                                   # (k, 3) : du projectile vers chaque astre
    d = np.maximum(np.linalg.norm(delta, axis=1), DISTANCE_MIN)
    return (G * M / d**3) @ delta                   # somme vectorisée sur les astres


def pas_verlet(
    p: np.ndarray,
    v: np.ndarray,
    dt: float,
    t: float,
    acc: Callable[[np.ndarray, float], np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Avance d'un pas de temps avec la méthode Velocity Verlet.

    Args:
        p: position au temps t, forme (3,).
        v: vitesse au temps t, forme (3,).
        dt: pas de temps (jours).
        t: temps courant (jours).
        acc: fonction ``acc(position, temps) -> accélération``.

    Returns:
        Le couple (position, vitesse) au temps t + dt.
    """
    a0 = acc(p, t)
    p1 = p + v * dt + 0.5 * a0 * dt**2
    a1 = acc(p1, t + dt)
    v1 = v + 0.5 * (a0 + a1) * dt
    return p1, v1


def periode_kepler(a: float, M: float) -> float:
    """Période orbitale (jours) d'après la troisième loi de Kepler.

    T = 2π · √(a³ / (G · M))

    Args:
        a: demi-grand axe ou rayon de l'orbite (UA), > 0.
        M: masse de l'astre central (M☉), > 0.
    """
    if a <= 0 or M <= 0:
        raise ValueError("periode_kepler : a et M doivent être strictement positifs")
    return float(2 * np.pi * np.sqrt(a**3 / (G * M)))


def vitesse_circulaire(d: float, M: float) -> float:
    """Vitesse (UA/j) d'une orbite circulaire de rayon ``d`` autour d'une masse ``M``."""
    if d <= 0 or M <= 0:
        raise ValueError("vitesse_circulaire : d et M doivent être strictement positifs")
    return float(np.sqrt(G * M / d))


def point_cercle(distance: float, theta, inclinaison: float = 0.0) -> np.ndarray:
    """Point(s) d'un cercle de rayon ``distance`` centré sur l'origine, incliné de ``inclinaison``.

    Le plan de l'orbite est tourné autour de l'axe x :
    r = d · (cos θ, sin θ · cos i, sin θ · sin i). Avec i = 0, l'orbite reste dans le plan z = 0.
    ``theta`` peut être un nombre (forme (3,)) ou un tableau d'angles (forme (n, 3)).
    """
    c, s = np.cos(theta), np.sin(theta)
    return distance * np.stack([c, s * np.cos(inclinaison), s * np.sin(inclinaison)], axis=-1)


def position_orbitale(distance: float, periode: float, phase: float, t: float,
                      inclinaison: float = 0.0) -> np.ndarray:
    """Position sur une orbite circulaire (éventuellement inclinée) centrée sur l'origine.

    θ = 2πt/T + φ (θ = φ si T = 0 : astre immobile), puis voir :func:`point_cercle`.
    """
    theta = phase + (2 * np.pi * t / periode if periode > 0 else 0.0)
    return point_cercle(distance, theta, inclinaison)


def energie_specifique(p: np.ndarray, v: np.ndarray, P: np.ndarray, M: np.ndarray) -> float:
    """Énergie mécanique par unité de masse (UA²/j²) dans le champ d'astres immobiles.

    E = ½‖v‖² − Σᵢ G · Mᵢ / ‖Pᵢ − p‖. Sert à vérifier la stabilité de l'intégrateur.
    """
    P = np.asarray(P, dtype=float).reshape(-1, 3)
    d = np.maximum(np.linalg.norm(P - np.asarray(p, dtype=float), axis=1), DISTANCE_MIN)
    return float(0.5 * np.dot(v, v) - np.sum(G * np.asarray(M, dtype=float) / d))


# ============================================================================
# Astre et AstreFixe
# ============================================================================

class Astre(ABC):
    """Objet céleste affichable : propriétés communes aux astres et aux projectiles.

    Attributes:
        nom: identifiant unique de l'objet.
        masse: masse en masses solaires (M☉).
        couleur: couleur matplotlib (ex. ``"#FDB813"``).
        taille: taille d'affichage en points (sans lien avec l'échelle réelle).
        rayon: rayon de collision en UA (exagéré par rapport à la réalité).
        actif: un objet inactif n'attire pas / n'est pas simulé.
    """

    def __init__(
        self,
        nom: str,
        masse: float,
        couleur: str = "#FFFFFF",
        taille: float = 5.0,
        rayon: float = 0.0,
        actif: bool = True,
    ) -> None:
        self.nom = nom
        self.masse = float(masse)
        self.couleur = couleur
        self.taille = float(taille)
        self.rayon = float(rayon)
        self.actif = bool(actif)

    @abstractmethod
    def position(self, t: float) -> np.ndarray:
        """Position (UA) au temps ``t`` (jours), forme (3,)."""

    def __repr__(self) -> str:
        return f"{type(self).__name__}(nom={self.nom!r}, masse={self.masse}, actif={self.actif})"


def _valeur(ligne: Mapping[str, Any], cle: str, defaut: float = 0.0) -> float:
    """Lit un nombre dans une ligne du CSV (``defaut`` si absent, vide ou invalide)."""
    x = ligne.get(cle, defaut)
    try:
        x = float(x)
    except (TypeError, ValueError):
        return defaut
    return defaut if np.isnan(x) else x


class AstreFixe(Astre):
    """Astre dont la position est donnée par une formule d'orbite circulaire.

    L'orbite est centrée sur (0, 0, 0) ou, si ``parent`` est défini (lune, P3),
    sur la position du parent.

    Attributes:
        distance: rayon de l'orbite d (UA). 0 = immobile au centre.
        periode: période de révolution T (jours). 0 = immobile.
        phase: angle φ à t = 0 (radians).
        inclinaison: angle i entre le plan de l'orbite et le plan (x, y) (radians).
        parent: astre autour duquel on tourne, ou None.
    """

    def __init__(
        self,
        nom: str,
        masse: float,
        distance: float = 0.0,
        periode: float = 0.0,
        phase: float = 0.0,
        couleur: str = "#FFFFFF",
        taille: float = 5.0,
        rayon: float = 0.0,
        actif: bool = True,
        parent: AstreFixe | None = None,
        inclinaison: float = 0.0,
    ) -> None:
        super().__init__(nom, masse, couleur, taille, rayon, actif)
        self.distance = float(distance)
        self.periode = float(periode)
        self.phase = float(phase)
        self.inclinaison = float(inclinaison)
        self.parent = parent

    def _centre(self, t: float) -> np.ndarray:
        """Centre de l'orbite : origine ou position du parent."""
        return np.zeros(3) if self.parent is None else self.parent.position(t)

    def position(self, t: float) -> np.ndarray:
        """Position r(t) = centre + d · (cos θ, sin θ · cos i, sin θ · sin i) avec θ = 2πt/T + φ."""
        return self._centre(t) + position_orbitale(self.distance, self.periode, self.phase, t, self.inclinaison)

    def vitesse(self, t: float) -> np.ndarray:
        """Vitesse (UA/j) au temps ``t``, dérivée exacte de :meth:`position`.

        dr/dθ = d · (−sin θ, cos θ · cos i, cos θ · sin i) s'obtient en décalant la phase de π/2.
        """
        v_parent = np.zeros(3) if self.parent is None else self.parent.vitesse(t)
        if self.periode <= 0 or self.distance == 0:
            return v_parent
        drdtheta = position_orbitale(self.distance, self.periode, self.phase + np.pi / 2, t, self.inclinaison)
        return v_parent + (2 * np.pi / self.periode) * drdtheta

    def orbite(self, t: float, n: int = 200) -> np.ndarray:
        """Points de l'orbite complète (pour l'affichage), forme (n + 1, 3).

        Pour une lune, l'orbite est dessinée autour de la position du parent au temps ``t``.
        """
        angles = np.linspace(0.0, 2 * np.pi, n + 1)
        return point_cercle(self.distance, angles, self.inclinaison) + self._centre(t)

    @classmethod
    def depuis_ligne(cls, ligne: Mapping[str, Any]) -> AstreFixe:
        """Construit un astre depuis une ligne du CSV (dictionnaire ou ``pandas.Series``).

        Le lien ``parent`` est résolu ensuite par le chargeur.
        """
        return cls(
            nom=str(ligne["nom"]).strip(),
            masse=_valeur(ligne, "masse"),
            distance=_valeur(ligne, "distance"),
            periode=_valeur(ligne, "periode"),
            phase=_valeur(ligne, "phase"),
            inclinaison=_valeur(ligne, "inclinaison"),
            couleur=str(ligne.get("couleur") or "#FFFFFF").strip(),
            taille=_valeur(ligne, "taille", 5.0),
            rayon=_valeur(ligne, "rayon"),
            actif=bool(int(_valeur(ligne, "actif", 1.0))),
        )


def anomalie_excentrique(M: float, e: float) -> float:
    """Résout l'équation de Kepler E − e · sin E = M par la méthode de Newton."""
    E = M if e < 0.8 else np.pi
    for _ in range(15):
        E -= (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    return E


def point_ellipse(a: float, e: float, perihelie: float, E, inclinaison: float = 0.0) -> np.ndarray:
    """Point(s) d'une ellipse de foyer l'origine, pour l'anomalie excentrique ``E``.

    Dans le plan de l'orbite : (a (cos E − e), a √(1 − e²) sin E), tourné de ω (périhélie),
    puis incliné de i autour de l'axe x comme :func:`point_cercle`.
    """
    x = a * (np.cos(E) - e)
    y = a * np.sqrt(1 - e**2) * np.sin(E)
    c, s = np.cos(perihelie), np.sin(perihelie)
    X, Y = x * c - y * s, x * s + y * c
    return np.stack([X, Y * np.cos(inclinaison), Y * np.sin(inclinaison)], axis=-1)


class AstreElliptique(AstreFixe):
    """Astre sur une orbite elliptique (lois de Kepler), le centre étant un foyer.

    ``distance`` est le demi-grand axe a et ``phase`` l'anomalie moyenne à t = 0.

    Attributes:
        excentricite: e, entre 0 (cercle) et 1 exclu.
        perihelie: argument du périhélie ω (radians), orientation du grand axe.
    """

    def __init__(self, *args, excentricite: float = 0.0, perihelie: float = 0.0, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if not 0 <= excentricite < 1:
            raise ValueError("excentricite doit être dans [0, 1[")
        self.excentricite = float(excentricite)
        self.perihelie = float(perihelie)

    def _anomalie(self, t: float) -> float:
        """Anomalie excentrique E au temps ``t`` (anomalie moyenne M = 2πt/T + φ)."""
        M = self.phase + (2 * np.pi * t / self.periode if self.periode > 0 else 0.0)
        return anomalie_excentrique(M, self.excentricite)

    def position(self, t: float) -> np.ndarray:
        return self._centre(t) + point_ellipse(self.distance, self.excentricite, self.perihelie,
                                               self._anomalie(t), self.inclinaison)

    def vitesse(self, t: float) -> np.ndarray:
        """Vitesse exacte : dr/dt = dr/dE · dE/dt avec dE/dt = (2π/T) / (1 − e cos E)."""
        v_parent = np.zeros(3) if self.parent is None else self.parent.vitesse(t)
        if self.periode <= 0 or self.distance == 0:
            return v_parent
        a, e, E = self.distance, self.excentricite, self._anomalie(t)
        x, y = -a * np.sin(E), a * np.sqrt(1 - e**2) * np.cos(E)
        c, s = np.cos(self.perihelie), np.sin(self.perihelie)
        X, Y = x * c - y * s, x * s + y * c
        drdE = np.array([X, Y * np.cos(self.inclinaison), Y * np.sin(self.inclinaison)])
        return v_parent + drdE * (2 * np.pi / self.periode) / (1 - e * np.cos(E))

    def orbite(self, t: float, n: int = 200) -> np.ndarray:
        E = np.linspace(0.0, 2 * np.pi, n + 1)
        return point_ellipse(self.distance, self.excentricite, self.perihelie, E, self.inclinaison) + self._centre(t)

    @classmethod
    def depuis_ligne(cls, ligne: Mapping[str, Any]) -> AstreElliptique:
        """Comme :meth:`AstreFixe.depuis_ligne`, avec les colonnes ``excentricite`` et ``perihelie``."""
        astre = super().depuis_ligne(ligne)
        astre.excentricite = _valeur(ligne, "excentricite")
        astre.perihelie = _valeur(ligne, "perihelie")
        return astre


# ============================================================================
# Projectile
# ============================================================================

ACTIF = "actif"
COLLISION = "collision"
EXPIRE = "expire"
EN_ATTENTE = "en attente"
"""États possibles d'un projectile (EN_ATTENTE : pas encore apparu)."""


class Projectile(Astre):
    """Projectile soumis à la gravité des astres actifs.

    L'historique stocke un état par pas de simulation depuis son apparition :
    la ligne ``k`` correspond au pas global ``pas_apparition + k`` et contient
    ``[x, y, z, vx, vy, vz]``. Reculer dans le temps
    ne recalcule donc rien : on relit simplement une ligne plus ancienne.

    Attributes:
        pos0, vit0: position (UA) et vitesse (UA/j) initiales, forme (3,).
        t_apparition: temps (jours) à partir duquel le projectile existe.
        duree_vie: durée de vie (jours) ; au-delà, le projectile expire.
        etat: ``"actif"``, ``"collision"`` ou ``"expire"`` (état au dernier pas calculé).
        cible: nom de l'astre percuté, ou None.
        pas_apparition: pas global de la première ligne de l'historique (None si pas apparu).
        pas_fin: pas global où la trajectoire s'est arrêtée (None si toujours en vol).
    """

    def __init__(
        self,
        nom: str,
        masse: float,
        pos0: np.ndarray,
        vit0: np.ndarray,
        duree_vie: float,
        t_apparition: float = 0.0,
        couleur: str = "#FFFFFF",
        taille: float = 3.0,
        rayon: float = 0.0,
        actif: bool = True,
    ) -> None:
        pos0 = np.asarray(pos0, dtype=float).reshape(-1)
        vit0 = np.asarray(vit0, dtype=float).reshape(-1)
        if pos0.shape not in ((2,), (3,)) or vit0.shape not in ((2,), (3,)):
            raise ValueError("pos0 et vit0 doivent avoir 2 (x, y) ou 3 (x, y, z) composantes")
        pos0, vit0 = np.append(pos0, 0.0)[:3], np.append(vit0, 0.0)[:3]   # en 2D, z = 0
        super().__init__(nom, masse, couleur, taille, rayon, actif)
        if duree_vie <= 0:
            raise ValueError("duree_vie doit être strictement positive")
        self.pos0 = pos0
        self.vit0 = vit0
        self.duree_vie = float(duree_vie)
        self.t_apparition = float(t_apparition)
        self.reinitialiser()

    # ------------------------------------------------------------------ état
    def reinitialiser(self) -> None:
        """Efface l'historique : le projectile redevient « pas encore apparu »."""
        self._donnees = np.empty((64, 6))
        self._temps = np.empty(64)
        self._n = 0
        self.etat = ACTIF
        self.cible: str | None = None
        self.pas_apparition: int | None = None
        self.pas_fin: int | None = None

    def demarrer(self, pas: int, t: float) -> None:
        """Fait apparaître le projectile au pas global ``pas`` (temps ``t``) à pos0 / vit0."""
        self.reinitialiser()
        self.pas_apparition = pas
        self.ajouter_etat(self.pos0, self.vit0, t)

    @property
    def est_apparu(self) -> bool:
        return self.pas_apparition is not None

    @property
    def en_vol(self) -> bool:
        """Vrai si le projectile est apparu et ne s'est pas arrêté."""
        return self.est_apparu and self.etat == ACTIF

    @property
    def historique(self) -> np.ndarray:
        """États calculés, forme (N, 6) : colonnes [x, y, z, vx, vy, vz]."""
        return self._donnees[: self._n]

    @property
    def temps_historique(self) -> np.ndarray:
        """Temps (jours) de chaque ligne de l'historique, forme (N,)."""
        return self._temps[: self._n]

    @property
    def dernier_pas(self) -> int | None:
        """Pas global de la dernière ligne de l'historique."""
        return None if self.pas_apparition is None else self.pas_apparition + self._n - 1

    def ajouter_etat(self, pos: np.ndarray, vit: np.ndarray, t: float) -> None:
        """Ajoute un état (position, vitesse) au temps ``t`` à la fin de l'historique."""
        if self._n == self._donnees.shape[0]:            # capacité doublée : ajout en O(1) amorti
            self._donnees = np.concatenate([self._donnees, np.empty_like(self._donnees)])
            self._temps = np.concatenate([self._temps, np.empty_like(self._temps)])
        self._donnees[self._n, :3] = pos
        self._donnees[self._n, 3:] = vit
        self._temps[self._n] = t
        self._n += 1

    def terminer(self, etat: str, cible: str | None = None) -> None:
        """Arrête la trajectoire au dernier pas calculé (collision ou expiration)."""
        self.etat = etat
        self.cible = cible
        self.pas_fin = self.dernier_pas

    def tronquer(self, pas: int) -> None:
        """Oublie les états postérieurs au pas global ``pas`` (avant un recalcul)."""
        if self.pas_apparition is None:
            return
        if pas < self.pas_apparition:
            self.reinitialiser()
            return
        self._n = min(self._n, pas - self.pas_apparition + 1)
        if self.pas_fin is not None and self.pas_fin > pas:
            self.etat, self.cible, self.pas_fin = ACTIF, None, None

    # ------------------------------------------------------------- lecture
    def _indice(self, pas: int) -> int | None:
        """Ligne de l'historique correspondant au pas global ``pas`` (bornée au dernier état)."""
        if self.pas_apparition is None or pas < self.pas_apparition:
            return None
        return min(pas - self.pas_apparition, self._n - 1)

    def etat_a(self, pas: int) -> np.ndarray | None:
        """État ``[x, y, z, vx, vy, vz]`` au pas global ``pas``, ou None s'il n'est pas encore apparu.

        Après une collision ou une expiration, renvoie le dernier état.
        """
        i = self._indice(pas)
        return None if i is None else self._donnees[i].copy()

    def trajectoire(self, pas: int) -> np.ndarray:
        """Positions de l'apparition jusqu'au pas ``pas`` inclus, forme (n, 3)."""
        i = self._indice(pas)
        if i is None:
            return np.empty((0, 3))
        return self._donnees[: i + 1, :3]

    def etat_au_pas(self, pas: int) -> str:
        """État lisible au pas global ``pas`` (utile après avoir reculé)."""
        if self.pas_apparition is None or pas < self.pas_apparition:
            return EN_ATTENTE
        if self.pas_fin is not None and pas >= self.pas_fin:
            return self.etat
        return ACTIF

    def position(self, t: float) -> np.ndarray:
        """Position au temps ``t`` lue dans l'historique (pos0 avant l'apparition)."""
        if self._n == 0 or t < self._temps[0]:
            return self.pos0.copy()
        i = int(np.searchsorted(self.temps_historique, t, side="right")) - 1
        return self._donnees[i, :3].copy()

    def distance_initiale(self) -> float:
        """Distance de pos0 au centre (affichée dans la colonne « Distance » du gestionnaire)."""
        return float(np.linalg.norm(self.pos0))

    @classmethod
    def depuis_ligne(cls, ligne: Mapping[str, Any]) -> Projectile:
        """Construit un projectile depuis une ligne du CSV."""
        return cls(
            nom=str(ligne["nom"]).strip(),
            masse=_valeur(ligne, "masse"),
            pos0=np.array([_valeur(ligne, "x"), _valeur(ligne, "y"), _valeur(ligne, "z")]),
            vit0=np.array([_valeur(ligne, "vx"), _valeur(ligne, "vy"), _valeur(ligne, "vz")]),
            duree_vie=_valeur(ligne, "duree_vie"),
            t_apparition=_valeur(ligne, "t_apparition"),
            couleur=str(ligne.get("couleur") or "#FFFFFF").strip(),
            taille=_valeur(ligne, "taille", 3.0),
            rayon=_valeur(ligne, "rayon"),
            actif=bool(int(_valeur(ligne, "actif", 1.0))),
        )


# ============================================================================
# Auto-test : python astre.py
# ============================================================================

if __name__ == "__main__":
    # Test de la semaine 1 : un projectile à 1 UA avec v = √(GM/d) revient à son départ après ~365 jours.
    soleil = AstreFixe("Soleil", 1.0)
    v = vitesse_circulaire(1.0, 1.0)
    pos, vit = np.array([1.0, 0.0, 0.0]), np.array([0.0, v, 0.0])
    T = periode_kepler(1.0, 1.0)
    dt = 0.5

    def acc(p, t):
        return acceleration(p, soleil.position(t)[None, :], np.array([soleil.masse]))

    p, w = pos, vit
    for k in range(int(round(T / dt))):
        p, w = pas_verlet(p, w, dt, k * dt, acc)
    ecart = float(np.linalg.norm(p - pos))
    print(f"v circulaire = {v:.4f} UA/j, T Kepler = {T:.2f} j, écart au retour = {ecart:.5f} UA")
    print("OK" if ecart < 0.01 else "ÉCHEC")
