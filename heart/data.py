"""Données UCI Heart Disease : chargement et signification des codes."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
UCI_DIR = ROOT / "data" / "uci"

SITES = {
    "cleveland": "Cleveland (États-Unis)",
    "hungarian": "Budapest (Hongrie)",
    "va": "Long Beach (États-Unis)",
    "switzerland": "Zurich et Bâle (Suisse)",
}

COLUMNS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
           "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"]
NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
BINARY = ["sex", "fbs", "exang"]
CATEGORICAL = ["cp", "restecg", "slope", "thal"]
FEATURES = NUMERIC + BINARY + CATEGORICAL

LABELS = {
    "age": "Âge",
    "sex": "Sexe",
    "cp": "Douleur thoracique",
    "trestbps": "Tension au repos",
    "chol": "Cholestérol",
    "fbs": "Glycémie à jeun > 120 mg/dl",
    "restecg": "ECG au repos",
    "thalach": "Fréquence cardiaque maximale",
    "exang": "Angine à l'effort",
    "oldpeak": "Dépression du segment ST",
    "slope": "Pente du segment ST",
    "ca": "Vaisseaux visibles en fluoroscopie",
    "thal": "Scintigraphie au thallium",
}

# Codes officiels, décrits dans data/uci/heart-disease.names.
CODES = {
    "sex": {1: "Homme", 0: "Femme"},
    "cp": {1: "Angine typique", 2: "Angine atypique", 3: "Douleur non angineuse", 4: "Aucune douleur"},
    "fbs": {0: "Non", 1: "Oui"},
    "restecg": {0: "Normal", 1: "Anomalie ST-T", 2: "Hypertrophie ventriculaire gauche"},
    "exang": {0: "Non", 1: "Oui"},
    "slope": {1: "Ascendante", 2: "Plate", 3: "Descendante"},
    "thal": {3: "Normale", 6: "Défaut fixe", 7: "Défaut réversible"},
}


def load(site="cleveland"):
    """Renvoie (X, y) pour un hôpital. y vaut 1 si le patient est malade."""
    df = pd.read_csv(UCI_DIR / f"processed.{site}.data", names=COLUMNS, na_values="?")
    # Une tension ou un cholestérol à 0 signifie « non mesuré ».
    measured = ["trestbps", "chol"]
    df[measured] = df[measured].mask(df[measured] == 0)
    # num : 0 = pas de rétrécissement des artères, 1 à 4 = maladie.
    return df[FEATURES], (df["num"] > 0).astype(int)
