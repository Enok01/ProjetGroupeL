# Simulateur de projectiles dans l'espace

*Par Demba Cissé, Liam Feller, Marc-Antoine Gauthier et Levy Loïk Enok Koutoua dans le cadre du cours de Développement d'Applications dans un Environnement Graphique*

Une application graphique permettant de simuler des mouvements de projectile dans l’espace selon diverses conditions. L’application est destinée aux étudiants et professeurs du domaine de la physique de l’espace et de l’astronomie. Par la simulation, elle aide à comprendre et visualiser les mécanismes des mouvements de projectiles météoriques selon la gravité d’astres environnants, tout en offrant une flexibilité dans le positionnement d’astres.

## Installation et Lancement

Prérequis : Python 3.10 ou plus récent.

```bash
git clone https://github.com/Enok01/ProjetGroupe.git
cd ProjetGroupe
pip install -r requirements.txt
python -m src.main
```

> Le programme se lance depuis la racine du dépôt : tous les imports passent par `src.` (ex. `from src.astre import AstreFixe`).

## Organisation du code

Chaque fichier a un responsable ; pour modifier le fichier d'un autre membre, on le lui demande ou on passe par une pull request qu'il relit.

Unités utilisées dans tout le programme :

| Grandeur | Unité |
|---|---|
| Distance, position | UA (unité astronomique) |
| Temps | jour |
| Masse | masse terrestre (Terre = 1) |
| Vitesse | UA / jour |
| G | ≈ 8,888 × 10⁻¹⁰ UA³ / (masse terrestre · jour²) |

## Format du fichier CSV  

Un seul fichier décrit les astres et les projectiles ; la colonne `type` indique lequel, et les colonnes qui ne s'appliquent pas restent vides.


## Méthode de travail Git

- `main` : version stable, qui démarre fonctione.
- `dev` : intégration du travail terminé de tous.
- Une branche  par tâche, créée à partir de `dev`, puis fusionnée dans `dev` par pull request relue par un ou plusieurs membres.
