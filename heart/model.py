"""Pipeline de prédiction, et explication d'un résultat patient par patient."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from heart.data import BINARY, CATEGORICAL, NUMERIC, ROOT

MODEL_PATH = ROOT / "model" / "heart_model.joblib"
METRICS_PATH = ROOT / "model" / "metrics.json"


def build_pipeline(classifier):
    """Préparation et modèle dans un seul objet.

    La mise à l'échelle est apprise à l'entraînement puis réutilisée telle quelle :
    la réapprendre sur un seul patient mettrait toutes ses valeurs à zéro.
    """
    preparation = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ("bin", SimpleImputer(strategy="most_frequent"), BINARY),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore", sparse_output=False)), CATEGORICAL),
    ])
    return Pipeline([("prep", preparation), ("clf", classifier)])


def contributions(pipeline, patients, reference):
    """Effet de chaque variable sur le score de chaque patient, par rapport au patient moyen.

    Avec une régression logistique, le score est une somme : ces effets s'additionnent
    exactement pour donner l'écart entre le patient et la moyenne.
    """
    prep, clf = pipeline["prep"], pipeline["clf"]
    delta = prep.transform(patients) - prep.transform(reference).mean(axis=0)
    effects = pd.DataFrame(delta * clf.coef_[0], columns=prep.get_feature_names_out(), index=patients.index)

    def variable(column):  # num__age -> age ; cat__cp_4.0 -> cp
        kind, name = column.split("__", 1)
        return name.rsplit("_", 1)[0] if kind == "cat" else name

    return effects.T.groupby(variable).sum().T
