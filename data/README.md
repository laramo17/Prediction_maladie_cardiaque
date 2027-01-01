# Données

## `uci/` : données d'origine, utilisées par le modèle

Jeu *Heart Disease* de l'UCI ([doi.org/10.24432/C52P4X](https://doi.org/10.24432/C52P4X), licence CC BY 4.0), fichiers « processed » non modifiés. La description officielle des colonnes est dans `heart-disease.names`.

| Fichier | Hôpital | Patients | Malades | Responsable des données |
|---|---|---|---|---|
| `processed.cleveland.data` | Cleveland Clinic Foundation | 303 | 139 | Robert Detrano |
| `processed.hungarian.data` | Institut de cardiologie, Budapest | 294 | 106 | Andras Janosi |
| `processed.va.data` | V.A. Medical Center, Long Beach | 200 | 149 | Robert Detrano |
| `processed.switzerland.data` | Hôpitaux universitaires, Zurich et Bâle | 123 | 115 | William Steinbrunn, Matthias Pfisterer |

- `?` signifie « non mesuré ». Une tension ou un cholestérol à 0 aussi.
- `num` vaut 0 pour une personne saine, et 1 à 4 pour une personne malade.

## `heart.csv` : fichier Kaggle, étudié dans le notebook

Version remaniée des données de Cleveland. **À ne pas utiliser pour entraîner un modèle** : 723 de ses 1 025 lignes sont des doublons, et `target = 1` y désigne les personnes saines.
