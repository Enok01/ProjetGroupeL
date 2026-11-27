# AstroLab : simulateur de projectiles spatiaux

Projet individuel de Levy Loïk Enok Koutoua (420-SF3-RE), suite du projet de groupe AstroLab
(dépôt https://github.com/Enok01/ProjetGroupe). Le premier commit de ce dépôt est la version de groupe ;
les commits suivants sont l'évolution individuelle, dans la branche `Levy_Fonctionnalites`.

Simulation 3D de projectiles soumis à la gravité d'astres en orbite circulaire ou elliptique (inclinée), avec
une vue 2D (de dessus) ou 3D (en perspective) au choix, et une
interface customtkinter + matplotlib. Les astres suivent leur orbite par formule ;
seuls les projectiles sont intégrés numériquement (Velocity Verlet, numpy).

## Installation et lancement

```bash
pip install -r requirements.txt
python src/main.py                     # donnees/systeme_solaire.csv
python src/main.py mon_fichier.csv     # autre situation initiale
python src/astre.py                    # auto-test : orbite à 1 UA, retour après ~365 jours
python src/simulation.py               # auto-test : chargement du CSV, avancer / reculer
```

## Systèmes fournis

Tous dans `donnees/`, à ouvrir avec « Ouvrir un CSV ».

| Fichier | Contenu | dt conseillé |
|---|---|---|
| `systeme_solaire.csv` | Soleil et les cinq premières planètes, un météore (chargé au démarrage) | 0,5 j |
| `systeme_solaire_complet.csv` | Les huit planètes, Pluton et la comète de Halley (orbites elliptiques réelles), une sonde | 0,5 j |
| `terre_lune.csv` | La Terre, la Lune, un satellite en orbite basse et une navette qui percute la Lune | 0,01 j |
| `jupiter_lunes.csv` | Jupiter et ses quatre lunes galiléennes, une sonde en orbite | 0,05 j |
| `etoile_binaire.csv` | Deux étoiles qui tournent l'une autour de l'autre, une planète et une comète | 0,5 j |

Données ouvertes : les distances, périodes, excentricités, inclinaisons et périhélies viennent de la NASA
(Jet Propulsion Laboratory, Solar System Dynamics : https://ssd.jpl.nasa.gov/planets/approx_pos.html
pour les planètes, https://ssd.jpl.nasa.gov/tools/sbdb_lookup.html pour Pluton et la comète de Halley).

Dans les petits systèmes (Terre-Lune, Jupiter), les orbites durent quelques jours :
avec dt = 0,5 j les projectiles sont mal calculés et partent au loin.

## Fonctionnalités

| Priorité | Fonctionnalité |
|---|---|
| P1 | Projectiles sous la gravité des astres actifs ; arrêt à la collision ou à la fin de vie |
| P1 | Astres en orbite circulaire ou elliptique (position calculée par formule, équation de Kepler) |
| P1 | Import CSV avec validation (messages par ligne et par colonne) |
| P1 | Gestionnaire d'objets : tableau + case Actif (verrouillée pendant la lecture) |
| P1 | Ligne du temps : Avancer de n, Jouer, Arrêter, Réinitialiser (avec confirmation) |
| P1 | Vue : astres, orbites, trajectoires en traînée, temps et pas courant |
| P2 | Reculer de n pas (relecture de l'historique, sans recalcul) |
| P2 | Formulaire « Lancer un projectile » au temps courant |
| P2 | Panneau projectile : état, cible, âge, position, vitesse, accélération, graphique v(t) |
| P2 | Pas de temps dt réglable |
| P3 | Modification des propriétés par double-clic dans le tableau |
| P3 | Lunes (colonne `parent`), période calculée par Kepler si la colonne est vide |
| P3 | Export CSV de la trajectoire, enregistrement de la situation |
| P3 | Clic sur une trajectoire pour la sélectionner, zoom et déplacement (barre matplotlib) |
| P3 | Bouton « Vue 3D » / « Vue 2D » : vue en perspective (rotation à la souris) ou vue de dessus |

## Physique

Unités : UA, jours, masses solaires ; G = 2,959 × 10⁻⁴ UA³/(M☉·j²) ; dt = 0,5 j par défaut.

- Accélération d'un projectile : a(r, t) = Σᵢ G·Mᵢ·(rᵢ(t) − r) / ‖rᵢ(t) − r‖³ (astres actifs seulement).
- Position d'un astre : r(t) = d·(cos θ, sin θ·cos i, sin θ·sin i) avec θ = 2πt/T + φ et i l'inclinaison
  de l'orbite (rotation autour de l'axe x) ; pas d'interaction entre astres.
- Positions et vitesses sont des tableaux numpy de forme (3,). Avec z = 0 et i = 0, on retrouve la 2D.

## Format CSV

Colonnes obligatoires :
`type,nom,actif,masse,distance,periode,phase,x,y,vx,vy,duree_vie,rayon,taille,couleur`

Colonnes facultatives : `parent` (lunes), `t_apparition` (jours, lancement différé),
`inclinaison` (radians, astres), `excentricite` et `perihelie` (radians) pour une orbite elliptique
(`distance` est alors le demi-grand axe), `z` (UA) et `vz` (UA/j) pour les projectiles. Vides = 0.
Les colonnes qui ne s'appliquent pas restent vides.

- `masse` en M☉ ; `distance`, `x`, `y`, `rayon` en UA ; `periode`, `duree_vie` en jours ;
  `phase` en radians ; `vx`, `vy` en UA/j ; `taille` en points d'affichage.
- Un astre de distance 0 et de période 0 est immobile au centre (le Soleil).
- `rayon` sert aux collisions (exagéré) ; `taille` sert seulement à l'affichage.

## Structure : un fichier par membre

| Fichier | Membre | Contenu |
|---|---|---|
| `astre.py` | A — Physique | `G`, `acceleration`, `pas_verlet`, `periode_kepler` ; classes `Astre`, `AstreFixe`, `AstreElliptique`, `Projectile` |
| `simulation.py` | B — Simulation et données | classe `Simulation` ; chargeur CSV : `COLONNES`, `charger`, `valider`, `sauvegarder`, `exporter_trajectoire` |
| `main.py` | C — Interface et intégration | `App` (point d'entrée), `LigneDuTemps`, `GestionnaireObjets` |
| `graphique.py` | D — Visualisation | `GraphiqueFrame`, `PanneauProjectile`, `FormulaireProjectile` |

Les quatre fichiers Python sont dans `src/`, les systèmes (fichiers `.csv`) dans `donnees/`.

Sens des imports (jamais dans l'autre sens) :

```
astre.py  ←  simulation.py  ←  graphique.py
                    ↑               ↑
                    └──── main.py ──┘
```

- `astre.py` et `simulation.py` n'importent pas customtkinter : le modèle se teste sans interface.
- Les panneaux ne s'appellent jamais entre eux : ils reçoivent des fonctions de rappel de `App`.
- `graphique.py` n'importe jamais `main.py` (sinon importation circulaire).

## Exécutable

`dist/AstroLab.exe` (Windows) se lance sans installer Python. Pour le regénérer :

```bash
pyinstaller --onefile --windowed --name AstroLab --collect-data customtkinter --add-data "donnees;donnees" --paths src src/main.py
```

## Méthode de travail Git

- `main` : version de groupe au départ (11 novembre 2026), puis version finale après la fusion.
- `Levy_Fonctionnalites` : branche du travail individuel, créée depuis `main`, fusionnée dans `main` à la fin.
