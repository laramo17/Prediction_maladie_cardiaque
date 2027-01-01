import json

import joblib
import numpy as np
import pytest

from heart.data import CODES, FEATURES, SITES, load
from heart.model import METRICS_PATH, MODEL_PATH, contributions
from ui.prediction import EXAMPLES


@pytest.fixture(scope="module")
def model():
    return joblib.load(MODEL_PATH)


def patient(name):
    import pandas as pd
    return pd.DataFrame([EXAMPLES[name]])[FEATURES]


def test_cleveland_data():
    X, y = load()
    assert X.shape == (303, 13)
    assert y.sum() == 139
    assert not X.duplicated().any()


def test_codes_match_the_data():
    X, _ = load()
    for name, codes in CODES.items():
        assert set(X[name].dropna().astype(int)) <= set(codes), name


def test_sick_patients_look_sick():
    """Garde-fou contre des étiquettes inversées : les malades ont plus de vaisseaux atteints et un cœur moins rapide."""
    X, y = load()
    assert X["ca"][y == 1].mean() > X["ca"][y == 0].mean()
    assert X["thalach"][y == 1].mean() < X["thalach"][y == 0].mean()


def test_prediction_depends_on_the_patient(model):
    """Garde-fou contre une mise à l'échelle refaite sur un seul patient, qui donnerait le même score à tous."""
    low, middle, high = (model.predict_proba(patient(name))[0, 1] for name in EXAMPLES)
    assert low < 0.1 < 0.3 < middle < 0.7 < 0.9 < high


def test_missing_exams_are_accepted(model):
    incomplete = patient("Profil à risque").astype(float)
    incomplete[["ca", "thal", "slope"]] = np.nan
    assert 0 <= model.predict_proba(incomplete)[0, 1] <= 1


def test_contributions_add_up_to_the_score(model):
    X, _ = load()
    one = patient("Profil à risque")
    gap = model.decision_function(one)[0] - model.decision_function(X).mean()
    assert contributions(model, one, X).iloc[0].sum() == pytest.approx(gap)


def test_metrics_are_complete():
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    assert sum(map(sum, metrics["confusion"])) == metrics["patients"] == 303
    assert set(metrics["external"]) == set(SITES) - {"cleveland"}
