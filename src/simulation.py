"""Simulation (temps, collisions, historique) et lecture, validation et écriture des fichiers CSV."""

from __future__ import annotations

# math.isnan et math.isfinite pour les cases du CSV
import math
# Type des chemins de fichiers
from pathlib import Path
# Annotations de type
from typing import Any, Iterable

# Tableaux de positions et normes
import numpy as np
# Lecture et écriture des CSV
import pandas as pd
# Vérification des couleurs
from matplotlib.colors import is_color_like

# Classes et fonctions physiques
from astre import (ACTIF, COLLISION, EN_ATTENTE, EXPIRE, Astre, AstreElliptique, AstreFixe, Projectile,
                   acceleration, pas_verlet, periode_kepler)


# Simulation

# Pas de temps par défaut (jours)
DT_DEFAUT: float = 0.5

# Tolérance sur les temps (jours) : une erreur d'arrondi ne retarde pas une apparition d'un pas
_EPS_T = 1e-9


class Simulation:
    """
    Simulation pas à pas en 3D (la 2D est le cas z = 0).

    Les astres suivent leur orbite par formule ; seuls les projectiles actifs sont calculés.
    Chaque pas calculé est gardé : pas est le pas affiché, pas_max le dernier pas déjà calculé.
    Avancer quand pas < pas_max relit l'historique. Toute modification (activation, dt,
    nouveau projectile) efface d'abord les pas déjà calculés après le pas courant.

    Attributs :
        astres : astres (positions données par une formule).
        projectiles : projectiles (positions calculées pas à pas).
        dt : pas de temps (jours) des prochains pas calculés.
        pas : pas courant.
        pas_max : dernier pas déjà calculé.
    """

    def __init__(
        self,
        astres: Iterable[AstreFixe],
        projectiles: Iterable[Projectile] = (),
        dt: float = DT_DEFAUT,
    ) -> None:
        # dt nul ou négatif : le temps n'avancerait pas
        if dt <= 0:
            raise ValueError("dt doit être strictement positif")
        # Copiés en listes : on peut passer n'importe quel itérable
        self.astres: list[AstreFixe] = list(astres)
        self.projectiles: list[Projectile] = list(projectiles)
        # Pas de temps en jours
        self.dt = float(dt)
        # Tous les noms, astres et projectiles
        noms = [o.nom for o in self.objets()]
        # Noms présents plus d'une fois ; un nom sert d'identifiant partout
        doublons = {n for n in noms if noms.count(n) > 1}
        if doublons:
            raise ValueError(f"Noms en double : {', '.join(sorted(doublons))}")
        # Crée pas, pas_max et _temps, puis fait apparaître les projectiles du temps 0
        self.reinitialiser()

    # temps
    def temps(self, pas: int | None = None) -> float:
        """
        Temps simulé au pas demandé.

        :param pas: numéro du pas (le pas courant par défaut)
        :return: le temps (jours)
        """
        # _temps garde le temps de chaque pas calculé : on le lit, sans multiplier pas par dt (dt a pu changer)
        return self._temps[self.pas if pas is None else pas]

    def avancer(self, n: int = 1) -> None:
        """
        Avance de n pas : relit l'historique s'il existe, sinon calcule le pas suivant.

        :param n: nombre de pas
        """
        # n négatif traité comme 0
        for _ in range(max(0, int(n))):
            # Pas déjà calculé : on avance dans l'historique
            if self.pas < self.pas_max:
                self.pas += 1
            else:
                # Au bout de l'historique : calcul d'un nouveau pas
                self._calculer_pas()

    def reculer(self, n: int = 1) -> None:
        """
        Recule de n pas sans descendre sous 0 ; rien n'est recalculé.

        :param n: nombre de pas
        """
        # Ne descend pas sous 0 ; pas_max ne change pas, l'historique reste
        self.pas = max(0, self.pas - max(0, int(n)))

    def reinitialiser(self) -> None:
        """Revient au pas 0 et efface tout l'historique calculé."""
        # Retour au début
        self.pas = 0
        # Plus aucun pas calculé
        self.pas_max = 0
        # Seul le temps du pas 0 reste
        self._temps: list[float] = [0.0]
        # Vide l'historique de chaque projectile
        for p in self.projectiles:
            p.reinitialiser()
        # Fait apparaître les projectiles prévus au temps 0
        self._demarrer_projectiles()

    def definir_dt(self, dt: float) -> None:
        """
        Change le pas de temps ; les pas déjà calculés après le pas courant sont effacés.

        :param dt: nouveau pas de temps (jours), > 0
        """
        # Sécurité : App vérifie déjà
        if dt <= 0:
            raise ValueError("dt doit être strictement positif")
        # Les pas suivants avaient été calculés avec l'ancien dt
        self._tronquer()
        # Utilisé par les prochains _calculer_pas
        self.dt = float(dt)

    # objets
    def objets(self) -> list[Astre]:
        """
        Astres puis projectiles, dans l'ordre d'affichage.

        :return: la liste des objets
        """
        # Nouvelle liste : les deux listes sont mises bout à bout sans être modifiées
        return [*self.astres, *self.projectiles]

    def objet(self, nom: str) -> Astre:
        """
        Cherche un objet par son nom (KeyError s'il n'existe pas).

        :param nom: nom de l'objet
        :return: l'objet trouvé
        """
        # Recherche linéaire : quelques dizaines d'objets au plus
        for o in self.objets():
            if o.nom == nom:
                return o
        # Nom inconnu
        raise KeyError(nom)

    def projectile(self, nom: str) -> Projectile:
        """
        Cherche un projectile par son nom (KeyError sinon).

        :param nom: nom du projectile
        :return: le projectile trouvé
        """
        # Cherche parmi tous les objets
        o = self.objet(nom)
        # Un astre porte ce nom : erreur
        if not isinstance(o, Projectile):
            raise KeyError(f"{nom} n'est pas un projectile")
        return o

    def activer(self, nom: str, actif: bool) -> None:
        """
        Active ou désactive un objet ; les pas calculés après le pas courant sont effacés.

        :param nom: nom de l'objet
        :param actif: nouvel état de la case
        """
        # Objet coché ou décoché
        o = self.objet(nom)
        # Rien à faire si l'état ne change pas : l'historique est gardé
        if o.actif != bool(actif):
            # La suite calculée ne tient plus
            self._tronquer()
            o.actif = bool(actif)

    def modifier(self, nom: str, champ: str, valeur: Any) -> None:
        """
        Modifie une propriété (valeur déjà validée) ; les pas calculés après le pas courant sont effacés.

        :param nom: nom de l'objet
        :param champ: nom de l'attribut (masse, distance, periode, couleur ou taille)
        :param valeur: nouvelle valeur
        """
        # Objet à modifier
        o = self.objet(nom)
        # Attribut inexistant : refusé plutôt que créé
        if not hasattr(o, champ):
            raise AttributeError(f"{nom} n'a pas de propriété « {champ} »")
        # La suite calculée dépendait de l'ancienne valeur
        self._tronquer()
        # Équivaut à o.<champ> = valeur
        setattr(o, champ, valeur)

    def ajouter_projectile(self, projectile: Projectile) -> None:
        """
        Lance un projectile au temps courant (formulaire Lancer un projectile).

        :param projectile: le projectile à ajouter
        """
        # Le nom doit être unique
        if any(o.nom == projectile.nom for o in self.objets()):
            raise ValueError(f"Le nom « {projectile.nom} » est déjà utilisé")
        # On repart du pas courant
        self._tronquer()
        # Il part maintenant
        projectile.t_apparition = self.temps()
        # Ajouté à la fin de la liste
        self.projectiles.append(projectile)
        # Apparaît tout de suite, car pas_max vaut pas après _tronquer
        self._demarrer_projectiles()

    # ---------------------------------------------------------- physique
    def positions_astres(self, t: float, seulement_actifs: bool = False) -> np.ndarray:
        """
        Positions des astres au temps t.

        :param t: temps (jours)
        :param seulement_actifs: ne garder que les astres cochés
        :return: les positions, forme (k, 3)
        """
        # numpy.array (empile les positions en un tableau (k, 3)) : https://numpy.org/doc/stable/reference/generated/numpy.array.html
        # Tous les astres, ou seulement les cochés
        astres = [a for a in self.astres if a.actif or not seulement_actifs]
        # Aucun astre : tableau (0, 3) pour garder la bonne forme
        if not astres:
            return np.empty((0, 3))
        # Une ligne par astre
        return np.array([a.position(t) for a in astres])

    def _masses_actives(self) -> np.ndarray:
        """
        Masses des astres cochés.

        :return: les masses, forme (k,)
        """
        # Même ordre que positions_astres(t, True)
        return np.array([a.masse for a in self.astres if a.actif])

    def acceleration(self, p: np.ndarray, t: float) -> np.ndarray:
        """
        Accélération due aux astres actifs au point p et au temps t.

        :param p: position (UA), forme (3,)
        :param t: temps (jours)
        :return: l'accélération (UA/j²), forme (3,)
        """
        # Fonction acceleration de astre.py avec les astres actifs au temps t
        return acceleration(p, self.positions_astres(t, True), self._masses_actives())

    def _calculer_pas(self) -> None:
        """Calcule le pas pas_max + 1 pour tous les projectiles en vol."""
        # Temps du dernier pas calculé et pas de temps
        t, dt = self.temps(), self.dt
        # Temps du nouveau pas
        t1 = t + dt
        # Les masses ne changent pas pendant le pas : lues une seule fois
        M = self._masses_actives()

        # Accélération au point p et au temps tt ; Verlet l'appelle à t puis à t + dt
        def acc(p: np.ndarray, tt: float) -> np.ndarray:
            # Positions des astres au temps tt : ils bougent pendant le pas
            return acceleration(p, self.positions_astres(tt, True), M)

        # Chaque projectile est calculé indépendamment
        for p in self.projectiles:
            # Pas encore apparu, déjà arrêté, ou historique pas au bout : rien à calculer
            if not p.en_vol or p.dernier_pas != self.pas:
                continue
            # Dernier état [x, y, z, vx, vy, vz]
            etat = p.etat_a(self.pas)
            # Séparé en position et vitesse
            pos, vit = etat[:3], etat[3:]
            # Projectile coché : un pas de Verlet
            if p.actif:
                pos, vit = pas_verlet(pos, vit, dt, t, acc)
            # Inactif : l'état reste figé, mais on ajoute quand même une ligne pour garder l'historique aligné
            p.ajouter_etat(pos, vit, t1)
            # Un projectile décoché ne percute rien
            cible = self._collision(pos, t1, p) if p.actif else None
            # Impact : la trajectoire s'arrête sur cet astre
            if cible is not None:
                p.terminer(COLLISION, cible)
            # Âge atteint la durée de vie : expiration
            elif t1 - p.temps_historique[0] >= p.duree_vie - _EPS_T:
                p.terminer(EXPIRE)

        # Temps du nouveau pas
        self._temps.append(t1)
        # Le pas affiché est le nouveau pas
        self.pas += 1
        # C'est aussi le dernier calculé
        self.pas_max = self.pas
        # Projectiles dont l'heure d'apparition vient d'arriver
        self._demarrer_projectiles()

    def _collision(self, p: np.ndarray, t: float, projectile: Projectile | None = None) -> str | None:
        """
        Cherche l'astre actif le plus proche dont le rayon de collision contient le point p.

        :param p: position du projectile (UA), forme (3,)
        :param t: temps (jours)
        :param projectile: le projectile, pour ajouter son propre rayon
        :return: le nom de l'astre percuté, ou None
        """
        # numpy.linalg.norm (distance entre deux points) : https://numpy.org/doc/stable/reference/generated/numpy.linalg.norm.html
        # Le rayon du projectile s'ajoute à celui de l'astre
        rayon_proj = projectile.rayon if projectile is not None else 0.0
        # Astre touché le plus proche et sa distance
        meilleur, d_min = None, np.inf
        for a in self.astres:
            # Un astre décoché ou sans rayon ne peut pas être percuté
            if not a.actif or a.rayon <= 0:
                continue
            # Distance entre le centre de l'astre et le projectile
            d = float(np.linalg.norm(a.position(t) - p))
            # Contact, et plus proche que le précédent
            if d < a.rayon + rayon_proj and d < d_min:
                meilleur, d_min = a.nom, d
        # None s'il n'y a aucun contact
        return meilleur

    # historique
    def _tronquer(self) -> None:
        """Efface les pas calculés après le pas courant."""
        # Rien à effacer si on est déjà au bout
        if self.pas < self.pas_max:
            # Chaque projectile oublie ses états après le pas courant
            for p in self.projectiles:
                p.tronquer(self.pas)
            # Supprime les temps des pas effacés
            del self._temps[self.pas + 1:]
            # Le pas courant redevient le dernier calculé
            self.pas_max = self.pas

    def _demarrer_projectiles(self) -> None:
        """Fait apparaître les projectiles dont l'heure est venue (seulement au dernier pas calculé)."""
        # En relisant l'historique, les apparitions sont déjà enregistrées
        if self.pas != self.pas_max:
            return
        # Temps du dernier pas calculé
        t = self.temps()
        for p in self.projectiles:
            # Pas encore apparu et son heure est arrivée
            if not p.est_apparu and p.t_apparition <= t + _EPS_T:
                # Première ligne d'historique : pos0 et vit0
                p.demarrer(self.pas, t)

    # lecture
    def infos_projectile(self, nom: str, pas: int | None = None) -> dict[str, Any]:
        """
        Informations d'un projectile pour le panneau Projectile.

        Clés : nom, masse, etat, cible, t, age, position, vitesse, v, acceleration, a.
        Les grandeurs vectorielles valent None si le projectile n'est pas encore apparu.

        :param nom: nom du projectile
        :param pas: numéro du pas (le pas courant par défaut)
        :return: le dictionnaire d'informations
        """
        # numpy.linalg.norm (norme de la vitesse et de l'accélération) : https://numpy.org/doc/stable/reference/generated/numpy.linalg.norm.html
        # KeyError si ce n'est pas un projectile
        p = self.projectile(nom)
        # Pas courant par défaut
        pas = self.pas if pas is None else pas
        # État lisible à ce pas
        etat = p.etat_au_pas(pas)
        # Valeurs de base ; la cible n'a de sens qu'après une collision
        infos: dict[str, Any] = {
            "nom": p.nom, "masse": p.masse, "etat": etat,
            "cible": p.cible if etat == COLLISION else None,
            "t": self.temps(pas), "age": None, "position": None, "vitesse": None,
            "v": None, "acceleration": None, "a": None,
        }
        # [x, y, z, vx, vy, vz] à ce pas, ou None
        ligne = p.etat_a(pas)
        # Pas encore apparu : grandeurs laissées à None
        if ligne is None or etat == EN_ATTENTE:
            return infos
        # Ligne de l'historique, bornée à la dernière après un arrêt
        i = min(pas - p.pas_apparition, len(p.historique) - 1)
        # Temps réel de cette ligne (celui de l'arrêt si le projectile est arrêté)
        t_obj = float(p.temps_historique[i])
        # Position et vitesse
        pos, vit = ligne[:3], ligne[3:]
        # Accélération recalculée ; nulle si le projectile est arrêté ou décoché
        acc = self.acceleration(pos, t_obj) if etat == ACTIF and p.actif else np.zeros(3)
        # Âge depuis l'apparition, vecteurs et normes
        infos.update(
            age=t_obj - float(p.temps_historique[0]), position=pos, vitesse=vit,
            v=float(np.linalg.norm(vit)), acceleration=acc, a=float(np.linalg.norm(acc)),
        )
        return infos

    def serie_vitesse(self, nom: str) -> tuple[np.ndarray, np.ndarray]:
        """
        Temps et norme de la vitesse sur tout l'historique calculé, pour le graphique v(t).

        :param nom: nom du projectile
        :return: le couple (temps en jours, |v| en UA/j)
        """
        # numpy.linalg.norm avec axis=1 (une norme par ligne) : https://numpy.org/doc/stable/reference/generated/numpy.linalg.norm.html
        p = self.projectile(nom)
        # Toutes les lignes calculées
        h = p.historique
        # Copie des temps (le tableau interne peut grandir) et norme de (vx, vy, vz) pour chaque ligne
        return p.temps_historique.copy(), np.linalg.norm(h[:, 3:], axis=1)


# Fichiers CSV

# Colonnes obligatoires, dans l'ordre du format 
COLONNES: list[str] = [
    "type", "nom", "actif", "masse", "distance", "periode", "phase",
    "x", "y", "vx", "vy", "duree_vie", "rayon", "taille", "couleur",
]

# Colonnes facultatives : lunes, apparition différée, 3D et ellipses (vides = 0)
COLONNES_OPTIONNELLES: list[str] = ["parent", "t_apparition", "inclinaison", "z", "vz", "excentricite", "perihelie"]

# Tailles d'affichage par défaut (points)
TAILLE_ASTRE, TAILLE_PROJECTILE = 6.0, 3.0
# Blanc si la couleur est vide
COULEUR_DEFAUT = "#FFFFFF"

# Valeurs acceptées dans la colonne actif
_VRAI = {"1", "true", "vrai", "oui", "yes"}
_FAUX = {"0", "false", "faux", "non", "no"}


class ErreurCSV(ValueError):
    """Fichier CSV invalide ; erreurs contient un message par problème trouvé."""

    def __init__(self, erreurs: list[str]) -> None:
        # Message complet, une erreur par ligne
        super().__init__("\n".join(erreurs))
        # Liste gardée pour n'en afficher qu'une partie
        self.erreurs = erreurs


def _vide(x: Any) -> bool:
    """
    Vrai si une case du CSV est vide.

    :param x: valeur de la case
    :return: True si la case est vide
    """
    # None, NaN de pandas, ou texte vide une fois les espaces retirés
    return x is None or (isinstance(x, float) and math.isnan(x)) or str(x).strip() == ""


def _nombre(x: Any) -> float:
    """
    Convertit une case en nombre fini (ValueError sinon).

    :param x: valeur de la case
    :return: le nombre
    """
    # ValueError si ce n'est pas un nombre
    v = float(str(x).strip())
    # « inf » et « nan » refusés
    if not math.isfinite(v):
        raise ValueError
    return v


def _lire(chemin: str | Path) -> pd.DataFrame:
    """
    Lit le fichier CSV en texte, noms de colonnes en minuscules et espaces retirés.

    :param chemin: chemin du fichier
    :return: le tableau lu
    """
    # pandas.read_csv (lit le fichier dans un DataFrame) : https://pandas.pydata.org/docs/reference/api/pandas.read_csv.html
    # pandas.DataFrame.apply (applique une fonction à chaque colonne) : https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.apply.html
    # pandas.Series.str.strip (retire les espaces autour du texte) : https://pandas.pydata.org/docs/reference/api/pandas.Series.str.strip.html
    # Tout en texte (dtype=str) ; une case vide reste "" (keep_default_na=False)
    df = pd.read_csv(chemin, dtype=str, keep_default_na=False, skipinitialspace=True)
    # « Masse » et « masse » sont acceptés
    df.columns = [str(c).strip().lower() for c in df.columns]
    # Espaces retirés dans chaque case
    return df.apply(lambda col: col.str.strip())


def valider(df: pd.DataFrame) -> list[str]:
    """
    Vérifie un tableau lu depuis le CSV. Chaque message indique la ligne du fichier
    (en-tête = ligne 1) et la colonne fautive.

    :param df: le tableau lu
    :return: la liste des erreurs (vide si le tableau est valide)
    """
    # pandas.DataFrame.iterrows (parcourt les lignes) : https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.iterrows.html
    # matplotlib.colors.is_color_like (vrai si matplotlib reconnaît la couleur) : https://matplotlib.org/stable/api/_as_gen/matplotlib.colors.is_color_like.html
    # Toutes les erreurs du fichier
    erreurs: list[str] = []
    # Colonnes obligatoires absentes
    manquantes = [c for c in COLONNES if c not in df.columns]
    # Inutile de lire les lignes sans ces colonnes
    if manquantes:
        return [f"Colonnes manquantes : {', '.join(manquantes)}"]
    # En-tête seul
    if df.empty:
        return ["Le fichier ne contient aucun objet."]

    # Nom → ligne où il apparaît, pour signaler les doublons
    noms_vus: dict[str, int] = {}
    # Nom d'astre → ligne, pour vérifier les parents
    astres: dict[str, int] = {}
    # Parcourt les lignes ; i est l'indice pandas, à partir de 0
    for i, ligne in df.iterrows():
        # Numéro dans le fichier : +1 pour l'en-tête, +1 car on compte à partir de 1
        n = int(i) + 2
        # Type en minuscules
        type_ = str(ligne["type"]).lower()
        # Nom de l'objet, pour les messages
        nom = str(ligne["nom"])

        # Ajoute un message avec ligne, nom et colonne
        def err(col: str, msg: str) -> None:
            erreurs.append(f"Ligne {n} ({nom or '?'}), colonne « {col} » : {msg}")

        # Vérifie qu'une case est un nombre, avec bornes facultatives (strict : > au lieu de ≥)
        def nombre(col: str, obligatoire: bool, mini: float | None = None, strict: bool = False,
                   maxi: float | None = None) -> None:
            # Colonne absente ou case vide
            if col not in ligne.index or _vide(ligne[col]):
                if obligatoire:
                    err(col, "valeur obligatoire")
                return
            try:
                # Conversion en nombre fini
                v = _nombre(ligne[col])
            except ValueError:
                err(col, f"« {ligne[col]} » n'est pas un nombre")
                return
            # Borne basse
            if mini is not None and (v <= mini if strict else v < mini):
                err(col, f"doit être {'>' if strict else '≥'} {mini:g}")
            # Borne haute, toujours stricte
            if maxi is not None and v >= maxi:
                err(col, f"doit être < {maxi:g}")

        # Type inconnu : on ne peut pas vérifier le reste de la ligne
        if type_ not in ("astre", "projectile"):
            err("type", f"« {ligne['type']} » : attendu « astre » ou « projectile »")
            continue
        # Nom vide, déjà vu, ou nouveau
        if not nom:
            err("nom", "valeur obligatoire")
        elif nom in noms_vus:
            err("nom", f"déjà utilisé ligne {noms_vus[nom]}")
        else:
            noms_vus[nom] = n
        # actif vide vaut 1 ; sinon une valeur vrai ou faux reconnue
        if not _vide(ligne["actif"]) and str(ligne["actif"]).lower() not in _VRAI | _FAUX:
            err("actif", "attendu 1 ou 0")
        # Colonnes communes : masse ≥ 0 obligatoire, rayon ≥ 0, taille > 0
        nombre("masse", True, 0.0)
        nombre("rayon", False, 0.0)
        nombre("taille", False, 0.0, strict=True)
        # Couleur vide = blanc ; sinon reconnue par matplotlib
        if not _vide(ligne["couleur"]) and not is_color_like(ligne["couleur"]):
            err("couleur", f"« {ligne['couleur']} » n'est pas une couleur valide")

        # Colonnes propres aux astres
        if type_ == "astre":
            astres[nom] = n
            nombre("distance", True, 0.0)
            nombre("periode", False, 0.0)
            nombre("phase", False)
            nombre("inclinaison", False)
            nombre("perihelie", False)
            # 0 ≤ e < 1 : au-delà, ce n'est plus une ellipse
            nombre("excentricite", False, 0.0, maxi=1.0)
        else:
            # Projectile : position et vitesse dans le plan obligatoires, z et vz facultatifs
            for col in ("x", "y", "vx", "vy"):
                nombre(col, True)
            for col in ("z", "vz"):
                nombre(col, False)
            # Durée de vie > 0 obligatoire, apparition ≥ 0
            nombre("duree_vie", True, 0.0, strict=True)
            nombre("t_apparition", False, 0.0)

    # Lunes : le parent doit exister et il ne doit pas y avoir de boucle de parents
    if "parent" in df.columns:
        # Astre → nom de son parent, pour les astres qui en ont un
        parents = {str(r["nom"]): str(r["parent"]) for _, r in df.iterrows()
                   if str(r["type"]).lower() == "astre" and not _vide(r["parent"])}
        for nom, parent in parents.items():
            # Parent absent du fichier
            if parent not in astres:
                erreurs.append(f"Ligne {astres[nom]} ({nom}), colonne « parent » : astre « {parent} » introuvable")
                continue
            # Remonte la chaîne des parents ; repasser par un astre déjà vu signifie une boucle
            vus, courant = {nom}, parent
            while courant in parents:
                if courant in vus:
                    erreurs.append(f"Ligne {astres[nom]} ({nom}), colonne « parent » : boucle de parents")
                    break
                vus.add(courant)
                courant = parents[courant]
    # Liste vide : fichier valide
    return erreurs


def valider_valeur(champ: str, texte: str) -> Any:
    """
    Valide une valeur saisie par double-clic dans le gestionnaire et la convertit.

    :param champ: nom de l'attribut modifié
    :param texte: texte saisi
    :return: la valeur convertie (ValueError avec un message lisible si elle est refusée)
    """
    # matplotlib.colors.is_color_like (vrai si matplotlib reconnaît la couleur) : https://matplotlib.org/stable/api/_as_gen/matplotlib.colors.is_color_like.html
    # Espaces retirés
    texte = str(texte).strip()
    # La couleur reste du texte
    if champ == "couleur":
        if not is_color_like(texte):
            raise ValueError(f"« {texte} » n'est pas une couleur valide")
        return texte
    try:
        # Les autres champs sont des nombres
        v = _nombre(texte)
    except ValueError:
        # from None : seul notre message apparaît
        raise ValueError(f"« {texte} » n'est pas un nombre") from None
    # Grandeurs positives ou nulles
    if champ in ("masse", "distance", "periode", "rayon") and v < 0:
        raise ValueError(f"{champ} doit être ≥ 0")
    # Grandeurs strictement positives
    if champ in ("taille", "duree_vie") and v <= 0:
        raise ValueError(f"{champ} doit être > 0")
    return v


def _normaliser(ligne: pd.Series) -> dict[str, Any]:
    """
    Transforme une ligne valide en dictionnaire de valeurs Python (nombres convertis, vides = None).

    :param ligne: ligne du tableau (pandas Series)
    :return: le dictionnaire
    """
    # pandas.Series.items (parcourt les paires colonne, valeur) : https://pandas.pydata.org/docs/reference/api/pandas.Series.items.html
    # Ligne convertie
    d: dict[str, Any] = {}
    for col, x in ligne.items():
        # Case vide → None
        if _vide(x):
            d[col] = None
        # Colonnes de texte
        elif col in ("type", "nom", "couleur", "parent"):
            d[col] = str(x)
        # actif → 1.0 ou 0.0
        elif col == "actif":
            d[col] = 1.0 if str(x).lower() in _VRAI else 0.0
        else:
            # Les autres colonnes sont des nombres
            d[col] = _nombre(x)
    # Valeurs par défaut des cases vides
    if d.get("actif") is None:
        d["actif"] = 1.0
    if d.get("couleur") is None:
        d["couleur"] = COULEUR_DEFAUT
    if d.get("taille") is None:
        d["taille"] = TAILLE_ASTRE if d["type"] == "astre" else TAILLE_PROJECTILE
    return d


def charger(chemin: str | Path, dt: float = DT_DEFAUT) -> Simulation:
    """
    Lit un CSV et construit la Simulation correspondante.

    Une période vide pour un astre en orbite est calculée par la troisième loi de Kepler
    autour de son parent, ou à défaut autour des astres placés au centre.

    :param chemin: chemin du fichier
    :param dt: pas de temps (jours)
    :return: la simulation (ErreurCSV si le fichier est invalide, OSError s'il ne peut pas être lu)
    """
    # pandas.errors.EmptyDataError (fichier vide) : https://pandas.pydata.org/docs/reference/api/pandas.errors.EmptyDataError.html
    # pandas.errors.ParserError (fichier mal formé) : https://pandas.pydata.org/docs/reference/api/pandas.errors.ParserError.html
    try:
        # Lecture du fichier
        df = _lire(chemin)
    except pd.errors.EmptyDataError:
        raise ErreurCSV(["Le fichier est vide."]) from None
    except pd.errors.ParserError as e:
        raise ErreurCSV([f"Format CSV illisible : {e}"]) from None
    # Tout est vérifié avant de créer le moindre objet
    erreurs = valider(df)
    if erreurs:
        raise ErreurCSV(erreurs)

    # Lignes converties en dictionnaires
    lignes = [_normaliser(r) for _, r in df.iterrows()]
    # Lignes des astres seulement
    lignes_astres = [l for l in lignes if l["type"].lower() == "astre"]
    # Une excentricité remplie donne un AstreElliptique, sinon un AstreFixe
    astres = {l["nom"]: (AstreElliptique if l.get("excentricite") else AstreFixe).depuis_ligne(l)
              for l in lignes_astres}
    # Liens vers les parents, une fois tous les astres créés
    for l in lignes_astres:
        if l.get("parent"):
            astres[l["nom"]].parent = astres[l["parent"]]

    # Masse des astres immobiles au centre, pour Kepler
    masse_centrale = sum(a.masse for a in astres.values() if a.distance == 0 and a.parent is None)
    erreurs = []
    # Période vide d'un astre en orbite : elle est calculée
    for l in lignes_astres:
        a = astres[l["nom"]]
        if l.get("periode") is None and a.distance > 0:
            # Une lune tourne autour de son parent, une planète autour du centre
            m = a.parent.masse if a.parent is not None else masse_centrale
            # Sans masse centrale, Kepler ne s'applique pas
            if m <= 0:
                erreurs.append(f"{a.nom} : période vide et aucune masse centrale pour la calculer (Kepler)")
            else:
                a.periode = periode_kepler(a.distance, m)
    if erreurs:
        raise ErreurCSV(erreurs)

    # Projectiles construits depuis leurs lignes
    projectiles = [Projectile.depuis_ligne(l) for l in lignes if l["type"].lower() == "projectile"]
    # La Simulation vérifie encore les noms en double
    return Simulation(list(astres.values()), projectiles, dt=dt)


def sauvegarder(sim: Simulation, chemin: str | Path) -> None:
    """
    Écrit la situation initiale de la simulation dans un CSV que l'on peut recharger.

    :param sim: la simulation
    :param chemin: chemin du fichier
    """
    # pandas.DataFrame (tableau construit à partir d'une liste de dictionnaires) : https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html
    # pandas.DataFrame.to_csv (écrit le tableau dans un fichier CSV) : https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.to_csv.html
    # Une ligne par objet
    lignes = []
    # Astres : orbite et apparence ; parent par son nom ; excentricité vide pour un cercle
    for a in sim.astres:
        lignes.append({
            "type": "astre", "nom": a.nom, "actif": int(a.actif), "masse": a.masse,
            "distance": a.distance, "periode": a.periode, "phase": a.phase, "inclinaison": a.inclinaison,
            "rayon": a.rayon, "taille": a.taille, "couleur": a.couleur,
            "parent": a.parent.nom if a.parent is not None else "",
            "excentricite": getattr(a, "excentricite", ""), "perihelie": getattr(a, "perihelie", ""),
        })
    # Projectiles : état initial (pos0, vit0), pas la position actuelle
    for p in sim.projectiles:
        lignes.append({
            "type": "projectile", "nom": p.nom, "actif": int(p.actif), "masse": p.masse,
            "x": p.pos0[0], "y": p.pos0[1], "z": p.pos0[2],
            "vx": p.vit0[0], "vy": p.vit0[1], "vz": p.vit0[2],
            "duree_vie": p.duree_vie, "t_apparition": p.t_apparition,
            "rayon": p.rayon, "taille": p.taille, "couleur": p.couleur,
        })
    # columns impose l'ordre ; index=False n'écrit pas les numéros de ligne de pandas
    pd.DataFrame(lignes, columns=COLONNES + COLONNES_OPTIONNELLES).to_csv(chemin, index=False)


def exporter_trajectoire(sim: Simulation, nom: str, chemin: str | Path) -> int:
    """
    Exporte la trajectoire calculée d'un projectile, une ligne par pas.

    :param sim: la simulation
    :param nom: nom du projectile
    :param chemin: chemin du fichier
    :return: le nombre de lignes écrites
    """
    # pandas.DataFrame.insert (ajoute une colonne à une position donnée) : https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.insert.html
    # numpy.arange (numéros de pas consécutifs) : https://numpy.org/doc/stable/reference/generated/numpy.arange.html
    # numpy.linalg.norm avec axis=1 (|v| pour chaque ligne) : https://numpy.org/doc/stable/reference/generated/numpy.linalg.norm.html
    p = sim.projectile(nom)
    # Une ligne par pas calculé
    h = p.historique
    # Colonnes position et vitesse
    df = pd.DataFrame(h, columns=["x", "y", "z", "vx", "vy", "vz"])
    # Temps en tête
    df.insert(0, "t", p.temps_historique)
    # Pas global avant le temps
    df.insert(0, "pas", np.arange(len(df)) + (p.pas_apparition or 0))
    # Norme de la vitesse en dernière colonne
    df["v"] = np.linalg.norm(h[:, 3:], axis=1)
    # Écrit le fichier
    df.to_csv(chemin, index=False)
    # Nombre de lignes écrites
    return len(df)
