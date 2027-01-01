# 💓 CardioPredict : prédiction de maladie cardiaque

Une application qui estime un risque de maladie cardiaque à partir de 13 examens, et qui **explique ce qui a pesé dans le résultat**.

![Page de prédiction](docs/prediction.png)

> Projet éducatif. Ce n'est pas un outil médical.

## Résultats

Mesurés sur 303 patients réels (Cleveland, UCI). Chaque patient est toujours jugé par un modèle qui ne l'a jamais vu.

| Modèle | AUC | Prédictions justes | Malades repérés | Sains reconnus |
|---|---|---|---|---|
| **Régression logistique** (retenue) | 0,91 ± 0,03 | 84 % | 78 % | 89 % |
| Random Forest | 0,90 ± 0,04 | 82 % | 78 % | 86 % |

Les deux modèles se valent. La régression logistique est retenue parce que son résultat s'explique variable par variable.

**Dans un autre hôpital, le modèle est moins bon :** sans réentraînement, il repère 62 % des malades à Budapest, 55 % en Suisse et 50 % à Long Beach. L'examen qui pèse le plus dans le modèle, la fluoroscopie, y manque chez au moins 96 % des patients.

## Pourquoi pas 98 % ?

Avec le fichier `heart.csv` de Kaggle, on obtient facilement 98 % de prédictions justes. Ce score est trompeur, pour deux raisons démontrées dans [le notebook](notebooks/heart_model.ipynb) :

1. **Des doublons.** Le fichier compte 1 025 lignes, mais seulement 302 patients différents. Le modèle est donc testé sur des patients déjà vus. Sans doublons, le même code passe de 98,5 % à 83,6 %.
2. **Des étiquettes inversées.** Comparé aux données d'origine, `target = 1` désigne les personnes **saines**.

Ce projet utilise donc directement les données de l'UCI.

## Lancer l'application

Python 3.11 ou plus récent.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Pour réentraîner le modèle et recalculer toutes les mesures :

```bash
python -m heart.train
```

Pour lancer les tests :

```bash
pip install -r requirements-dev.txt
python -m pytest
```

## Organisation

| Dossier | Contenu |
|---|---|
| `heart/` | chargement des données, modèle, entraînement |
| `ui/` et `app.py` | application Streamlit |
| `model/` | modèle entraîné et mesures affichées dans l'application |
| `notebooks/` | analyse complète, pas à pas |
| `data/` | données de l'UCI et fichier Kaggle étudié |
| `tests/` | tests du modèle et de l'application |

## Limites

- Peu de patients, et des données publiées en 1988.
- Uniquement des personnes déjà adressées à l'hôpital pour un examen du cœur.
- Le modèle manque environ un malade sur cinq.

## Données et licence

Janosi, A., Steinbrunn, W., Pfisterer, M. et Detrano, R. *Heart Disease*, UCI Machine Learning Repository, [doi.org/10.24432/C52P4X](https://doi.org/10.24432/C52P4X), licence CC BY 4.0. Détails dans [data/README.md](data/README.md).

Code sous licence MIT.
