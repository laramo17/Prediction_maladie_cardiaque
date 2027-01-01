import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from heart.data import LABELS, SITES
from heart.model import contributions
from ui.common import BLUE, MUTED, cards, dataset, decimal, header, metrics, model, percent, show


def confusion_chart(matrix):
    (healthy_ok, false_alarm), (missed, sick_ok) = matrix
    fig = go.Figure(go.Heatmap(
        z=matrix, x=["Prédit sain", "Prédit malade"], y=["Réellement sain", "Réellement malade"],
        text=[[f"{healthy_ok}", f"{false_alarm}"], [f"{missed}", f"{sick_ok}"]], texttemplate="%{text}",
        textfont=dict(size=22), colorscale=[[0, "#eef0fc"], [1, "#8c9aeb"]], showscale=False, xgap=3, ygap=3,
        hovertemplate="%{y}, %{x} : %{z} patients<extra></extra>"))
    show(fig, height=330, yaxis=dict(autorange="reversed"))
    st.caption(f"{missed} malades n'ont pas été repérés, et {false_alarm} personnes saines ont été signalées à tort.")


def roc_chart(roc):
    fig = go.Figure()
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Hasard", line=dict(color=MUTED, width=1.5, dash="6px,4px"),
                    hoverinfo="skip")
    fig.add_scatter(x=roc["fpr"], y=roc["tpr"], mode="lines", name=f"Modèle (AUC {decimal(roc['auc'])})",
                    line=dict(color=BLUE, width=2), fill="tozeroy", fillcolor="rgba(91,110,225,0.10)",
                    hovertemplate="%{y:.0%} des malades repérés pour %{x:.0%} de fausses alertes<extra></extra>")
    show(fig, height=330, xaxis=dict(title="Fausses alertes", tickformat=".0%"),
         yaxis=dict(title="Malades repérés", tickformat=".0%"), legend=dict(x=0.45, y=0.08))


def weight_chart():
    """Effet moyen de chaque variable, en valeur absolue, sur les 303 patients."""
    X, _ = dataset()
    weights = contributions(model(), X, X).abs().mean().sort_values()
    fig = go.Figure(go.Bar(x=weights, y=[LABELS[n] for n in weights.index], orientation="h", width=0.55,
                           marker=dict(color=BLUE, cornerradius=4), hovertemplate="%{y} : %{x:.2f}<extra></extra>"))
    show(fig, height=430, xaxis=dict(title="Effet moyen sur le score"))


def render():
    header("ℹ️ À propos du projet", "Données, méthode, résultats et limites")
    results = metrics()
    scores = results["comparison"][results["chosen"]]

    st.subheader("📊 Performances")
    cards([
        (decimal(scores["auc"]["mean"]), "AUC (0,5 = hasard)"),
        (percent(scores["accuracy"]["mean"]), "de prédictions justes"),
        (percent(scores["sensitivity"]["mean"]), "de sensibilité"),
        (percent(scores["specificity"]["mean"]), "de spécificité"),
    ])
    st.caption("Moyennes sur 50 découpages (validation croisée à 5 plis, répétée 10 fois). "
               "Chaque patient est toujours jugé par un modèle qui ne l'a jamais vu.")

    left, right = st.columns(2)
    with left:
        st.subheader("🎯 Matrice de confusion")
        confusion_chart(results["confusion"])
    with right:
        st.subheader("📈 Courbe ROC")
        roc_chart(results["roc"])

    st.subheader("🌍 Et dans un autre hôpital ?")
    st.write("Le modèle entraîné à Cleveland, appliqué sans modification à trois autres jeux de patients :")
    st.dataframe(pd.DataFrame([{
        "Hôpital": SITES[site], "Patients": r["patients"], "AUC": decimal(r["auc"]),
        "Malades repérés": percent(r["sensitivity"]), "Sains reconnus": percent(r["specificity"]),
        "Fluoroscopie non réalisée": percent(r["missing_ca"]),
    } for site, r in results["external"].items()]), hide_index=True, width="stretch")
    st.caption("Les résultats baissent : des examens importants y manquent presque toujours, et les patients sont différents. "
               "Un bon score sur un seul hôpital ne suffit donc pas.")

    left, right = st.columns(2)
    with left:
        st.subheader("🔍 Poids des variables")
        weight_chart()
    with right:
        st.subheader("🧪 Méthode")
        forest = results["comparison"]["Random Forest"]["auc"]["mean"]
        st.markdown(f"""
- **Modèle retenu : {results["chosen"].lower()}.** Le Random Forest testé fait jeu égal (AUC {decimal(forest)}),
  mais la régression logistique s'explique variable par variable.
- **Valeurs manquantes** : remplacées par la médiane ou la valeur la plus fréquente, calculées à l'entraînement.
- **Aucun réglage** sur les données de test.

**📦 Données** : [Heart Disease, UCI](https://archive.ics.uci.edu/dataset/45/heart+disease).
Cleveland : {results["patients"]} patients, dont {results["sick"]} malades.

**⚠️ Limites**
- Peu de patients, des données publiées en 1988.
- Uniquement des personnes déjà adressées à l'hôpital pour un examen du cœur.
- Le modèle manque environ un malade sur cinq.
""")
    st.error("**Application éducative.** Elle ne remplace ni un diagnostic, ni une consultation, ni un traitement.")
