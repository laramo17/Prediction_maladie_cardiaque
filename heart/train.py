"""Compare les modèles, mesure les performances, puis entraîne et enregistre le modèle final.

Lancer depuis la racine du projet : python -m heart.train
"""
import json

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, recall_score, roc_auc_score, roc_curve
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict, cross_validate

from heart.data import SITES, load
from heart.model import METRICS_PATH, MODEL_PATH, build_pipeline

SEED = 42
MODELS = {
    "Régression logistique": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=300, random_state=SEED),
}
CHOSEN = "Régression logistique"


def specificity(model, X, y):
    return recall_score(1 - y, 1 - model.predict(X))


SCORES = {"auc": "roc_auc", "accuracy": "accuracy", "sensitivity": "recall", "specificity": specificity}


def compare(X, y):
    """Validation croisée 5 plis répétée 10 fois : chaque patient est jugé par un modèle qui ne l'a jamais vu."""
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=SEED)
    results = {}
    for name, classifier in MODELS.items():
        scores = cross_validate(build_pipeline(classifier), X, y, cv=cv, scoring=SCORES, n_jobs=-1)
        results[name] = {k: {"mean": round(scores[f"test_{k}"].mean(), 3), "std": round(scores[f"test_{k}"].std(), 3)}
                         for k in SCORES}
    return results


def curves(X, y):
    """Matrice de confusion et courbe ROC sur un passage de validation croisée (303 patients, chacun prédit une fois)."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    proba = cross_val_predict(build_pipeline(MODELS[CHOSEN]), X, y, cv=cv, method="predict_proba")[:, 1]
    fpr, tpr, _ = roc_curve(y, proba)
    return {
        "confusion": confusion_matrix(y, proba >= 0.5).tolist(),
        "roc": {"fpr": fpr.round(4).tolist(), "tpr": tpr.round(4).tolist(), "auc": round(roc_auc_score(y, proba), 3)},
    }


def external(model):
    """Le modèle entraîné à Cleveland, appliqué tel quel à trois autres hôpitaux."""
    results = {}
    for site in list(SITES)[1:]:
        X, y = load(site)
        proba = model.predict_proba(X)[:, 1]
        results[site] = {
            "patients": len(y),
            "sick": int(y.sum()),
            "auc": round(roc_auc_score(y, proba), 3),
            "sensitivity": round(recall_score(y, proba >= 0.5), 3),
            "specificity": round(recall_score(1 - y, proba < 0.5), 3),
            "missing_ca": round(float(X["ca"].isna().mean()), 2),
        }
    return results


def main():
    X, y = load()
    model = build_pipeline(MODELS[CHOSEN]).fit(X, y)
    metrics = {
        "patients": len(y),
        "sick": int(y.sum()),
        "chosen": CHOSEN,
        "comparison": compare(X, y),
        **curves(X, y),
        "external": external(model),
    }
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    for name, scores in metrics["comparison"].items():
        print(name, {k: f"{v['mean']:.3f} ± {v['std']:.3f}" for k, v in scores.items()})
    print("Matrice de confusion", metrics["confusion"], "| AUC", metrics["roc"]["auc"])
    for site, scores in metrics["external"].items():
        print(SITES[site], scores)


if __name__ == "__main__":
    main()
