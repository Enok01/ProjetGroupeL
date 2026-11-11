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
