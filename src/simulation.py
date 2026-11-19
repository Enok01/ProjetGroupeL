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


# ============================================================================
# Chargeur CSV
# ============================================================================

COLONNES: list[str] = [
    "type", "nom", "actif", "masse", "distance", "periode", "phase",
    "x", "y", "vx", "vy", "duree_vie", "rayon", "taille", "couleur",
]
"""Colonnes obligatoires (dans l'ordre du format de référence)."""

COLONNES_OPTIONNELLES: list[str] = ["parent", "t_apparition", "inclinaison", "z", "vz", "excentricite", "perihelie"]
"""Colonnes facultatives : lunes (P3), apparition différée, 3D et ellipses (vides = 0)."""

TAILLE_ASTRE, TAILLE_PROJECTILE = 6.0, 3.0
COULEUR_DEFAUT = "#FFFFFF"

_VRAI = {"1", "true", "vrai", "oui", "yes"}
_FAUX = {"0", "false", "faux", "non", "no"}


class ErreurCSV(ValueError):
    """Fichier CSV invalide ; ``erreurs`` contient un message par problème trouvé."""

    def __init__(self, erreurs: list[str]) -> None:
        super().__init__("\n".join(erreurs))
        self.erreurs = erreurs


# ---------------------------------------------------------------- utilitaires
def _vide(x: Any) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x)) or str(x).strip() == ""


def _nombre(x: Any) -> float:
    """Convertit en float fini ; ValueError sinon."""
    v = float(str(x).strip())
    if not math.isfinite(v):
        raise ValueError
    return v


def _lire(chemin: str | Path) -> pd.DataFrame:
    df = pd.read_csv(chemin, dtype=str, keep_default_na=False, skipinitialspace=True)
    df.columns = [str(c).strip().lower() for c in df.columns]
    return df.apply(lambda col: col.str.strip())


# ------------------------------------------------------------------ validation
def valider(df: pd.DataFrame) -> list[str]:
    """Vérifie un tableau lu depuis le CSV.

    Returns:
        La liste des erreurs (vide si le tableau est valide). Chaque message indique
        la ligne du fichier (en-tête = ligne 1) et la colonne fautive.
    """
    erreurs: list[str] = []
    manquantes = [c for c in COLONNES if c not in df.columns]
    if manquantes:
        return [f"Colonnes manquantes : {', '.join(manquantes)}"]
    if df.empty:
        return ["Le fichier ne contient aucun objet."]

    noms_vus: dict[str, int] = {}
    astres: dict[str, int] = {}
    for i, ligne in df.iterrows():
        n = int(i) + 2
        type_ = str(ligne["type"]).lower()
        nom = str(ligne["nom"])

        def err(col: str, msg: str) -> None:
            erreurs.append(f"Ligne {n} ({nom or '?'}), colonne « {col} » : {msg}")

        def nombre(col: str, obligatoire: bool, mini: float | None = None, strict: bool = False,
                   maxi: float | None = None) -> None:
            if col not in ligne.index or _vide(ligne[col]):
                if obligatoire:
                    err(col, "valeur obligatoire")
                return
            try:
                v = _nombre(ligne[col])
            except ValueError:
                err(col, f"« {ligne[col]} » n'est pas un nombre")
                return
            if mini is not None and (v <= mini if strict else v < mini):
                err(col, f"doit être {'>' if strict else '≥'} {mini:g}")
            if maxi is not None and v >= maxi:
                err(col, f"doit être < {maxi:g}")

        if type_ not in ("astre", "projectile"):
            err("type", f"« {ligne['type']} » : attendu « astre » ou « projectile »")
            continue
        if not nom:
            err("nom", "valeur obligatoire")
        elif nom in noms_vus:
            err("nom", f"déjà utilisé ligne {noms_vus[nom]}")
        else:
            noms_vus[nom] = n
        if not _vide(ligne["actif"]) and str(ligne["actif"]).lower() not in _VRAI | _FAUX:
            err("actif", "attendu 1 ou 0")
        nombre("masse", True, 0.0)
        nombre("rayon", False, 0.0)
        nombre("taille", False, 0.0, strict=True)
        if not _vide(ligne["couleur"]) and not is_color_like(ligne["couleur"]):
            err("couleur", f"« {ligne['couleur']} » n'est pas une couleur valide")

        if type_ == "astre":
            astres[nom] = n
            nombre("distance", True, 0.0)
            nombre("periode", False, 0.0)
            nombre("phase", False)
            nombre("inclinaison", False)
            nombre("perihelie", False)
            nombre("excentricite", False, 0.0, maxi=1.0)
        else:
            for col in ("x", "y", "vx", "vy"):
                nombre(col, True)
            for col in ("z", "vz"):
                nombre(col, False)
            nombre("duree_vie", True, 0.0, strict=True)
            nombre("t_apparition", False, 0.0)

    if "parent" in df.columns:                      # lunes (P3) : parent existant, sans cycle
        parents = {str(r["nom"]): str(r["parent"]) for _, r in df.iterrows()
                   if str(r["type"]).lower() == "astre" and not _vide(r["parent"])}
        for nom, parent in parents.items():
            if parent not in astres:
                erreurs.append(f"Ligne {astres[nom]} ({nom}), colonne « parent » : astre « {parent} » introuvable")
                continue
            vus, courant = {nom}, parent
            while courant in parents:
                if courant in vus:
                    erreurs.append(f"Ligne {astres[nom]} ({nom}), colonne « parent » : boucle de parents")
                    break
                vus.add(courant)
                courant = parents[courant]
    return erreurs


def valider_valeur(champ: str, texte: str) -> Any:
    """Valide une valeur saisie dans le gestionnaire (P3) et la convertit.

    Raises:
        ValueError: avec un message lisible si la valeur est refusée.
    """
    texte = str(texte).strip()
    if champ == "couleur":
        if not is_color_like(texte):
            raise ValueError(f"« {texte} » n'est pas une couleur valide")
        return texte
    try:
        v = _nombre(texte)
    except ValueError:
        raise ValueError(f"« {texte} » n'est pas un nombre") from None
    if champ in ("masse", "distance", "periode", "rayon") and v < 0:
        raise ValueError(f"{champ} doit être ≥ 0")
    if champ in ("taille", "duree_vie") and v <= 0:
        raise ValueError(f"{champ} doit être > 0")
    return v


# --------------------------------------------------------------------- lecture
def _normaliser(ligne: pd.Series) -> dict[str, Any]:
    """Ligne valide → dictionnaire de valeurs Python (nombres convertis, vides = None)."""
    d: dict[str, Any] = {}
    for col, x in ligne.items():
        if _vide(x):
            d[col] = None
        elif col in ("type", "nom", "couleur", "parent"):
            d[col] = str(x)
        elif col == "actif":
            d[col] = 1.0 if str(x).lower() in _VRAI else 0.0
        else:
            d[col] = _nombre(x)
    if d.get("actif") is None:
        d["actif"] = 1.0
    if d.get("couleur") is None:
        d["couleur"] = COULEUR_DEFAUT
    if d.get("taille") is None:
        d["taille"] = TAILLE_ASTRE if d["type"] == "astre" else TAILLE_PROJECTILE
    return d


def charger(chemin: str | Path, dt: float = DT_DEFAUT) -> Simulation:
    """Lit un CSV et construit la Simulation correspondante.

    Une période vide pour un astre en orbite est calculée par la troisième loi de
    Kepler autour de son parent, ou à défaut autour des astres placés au centre.

    Raises:
        ErreurCSV: si le fichier est invalide (toutes les erreurs sont listées).
        OSError: si le fichier ne peut pas être lu.
    """
    try:
        df = _lire(chemin)
    except pd.errors.EmptyDataError:
        raise ErreurCSV(["Le fichier est vide."]) from None
    except pd.errors.ParserError as e:
        raise ErreurCSV([f"Format CSV illisible : {e}"]) from None
    erreurs = valider(df)
    if erreurs:
        raise ErreurCSV(erreurs)

    lignes = [_normaliser(r) for _, r in df.iterrows()]
    lignes_astres = [l for l in lignes if l["type"].lower() == "astre"]
    astres = {l["nom"]: (AstreElliptique if l.get("excentricite") else AstreFixe).depuis_ligne(l)
              for l in lignes_astres}
    for l in lignes_astres:
        if l.get("parent"):
            astres[l["nom"]].parent = astres[l["parent"]]

    masse_centrale = sum(a.masse for a in astres.values() if a.distance == 0 and a.parent is None)
    erreurs = []
    for l in lignes_astres:
        a = astres[l["nom"]]
        if l.get("periode") is None and a.distance > 0:
            m = a.parent.masse if a.parent is not None else masse_centrale
            if m <= 0:
                erreurs.append(f"{a.nom} : période vide et aucune masse centrale pour la calculer (Kepler)")
            else:
                a.periode = periode_kepler(a.distance, m)
    if erreurs:
        raise ErreurCSV(erreurs)

    projectiles = [Projectile.depuis_ligne(l) for l in lignes if l["type"].lower() == "projectile"]
    return Simulation(list(astres.values()), projectiles, dt=dt)


# --------------------------------------------------------------------- écriture
def sauvegarder(sim: Simulation, chemin: str | Path) -> None:
    """Écrit la situation initiale de ``sim`` dans un CSV rechargeable (P3)."""
    lignes = []
    for a in sim.astres:
        lignes.append({
            "type": "astre", "nom": a.nom, "actif": int(a.actif), "masse": a.masse,
            "distance": a.distance, "periode": a.periode, "phase": a.phase, "inclinaison": a.inclinaison,
            "rayon": a.rayon, "taille": a.taille, "couleur": a.couleur,
            "parent": a.parent.nom if a.parent is not None else "",
            "excentricite": getattr(a, "excentricite", ""), "perihelie": getattr(a, "perihelie", ""),
        })
    for p in sim.projectiles:
        lignes.append({
            "type": "projectile", "nom": p.nom, "actif": int(p.actif), "masse": p.masse,
            "x": p.pos0[0], "y": p.pos0[1], "z": p.pos0[2],
            "vx": p.vit0[0], "vy": p.vit0[1], "vz": p.vit0[2],
            "duree_vie": p.duree_vie, "t_apparition": p.t_apparition,
            "rayon": p.rayon, "taille": p.taille, "couleur": p.couleur,
        })
    pd.DataFrame(lignes, columns=COLONNES + COLONNES_OPTIONNELLES).to_csv(chemin, index=False)


def exporter_trajectoire(sim: Simulation, nom: str, chemin: str | Path) -> int:
    """Exporte la trajectoire calculée d'un projectile, une ligne par pas (P3).

    Returns:
        Le nombre de lignes écrites.
    """
    p = sim.projectile(nom)
    h = p.historique
    df = pd.DataFrame(h, columns=["x", "y", "z", "vx", "vy", "vz"])
    df.insert(0, "t", p.temps_historique)
    df.insert(0, "pas", np.arange(len(df)) + (p.pas_apparition or 0))
    df["v"] = np.linalg.norm(h[:, 3:], axis=1)
    df.to_csv(chemin, index=False)
    return len(df)


# ============================================================================
# Auto-test : python simulation.py
# ============================================================================

if __name__ == "__main__":
    sim = charger(Path(__file__).resolve().parent.parent / "donnees" / "systeme_solaire.csv")
    print(f"{len(sim.astres)} astres, {len(sim.projectiles)} projectiles chargés")
    sim.avancer(1000)
    meteore = sim.projectiles[0]
    print(f"Après {sim.pas} pas (t = {sim.temps():.0f} j) : {meteore.nom} est « {meteore.etat} »",
          f"(cible : {meteore.cible})" if meteore.cible else "")
    etat = meteore.etat_a(sim.pas).copy()
    sim.reculer(300)
    sim.avancer(300)
    print("Reculer puis avancer redonne le même état :", "OK" if np.allclose(meteore.etat_a(sim.pas), etat) else "ÉCHEC")
