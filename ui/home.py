import plotly.graph_objects as go
import streamlit as st

from heart.data import CODES
from ui.common import BLUE, cards, dataset, header, metrics, percent, show


def sick_rate_chart(variable, names):
    """Part de malades par catégorie, calculée sur les patients de Cleveland."""
    X, y = dataset()
    groups = y.groupby(X[variable]).agg(["mean", "size"])
    fig = go.Figure(go.Bar(
        x=groups["mean"] * 100, y=[names(code) for code in groups.index], orientation="h",
        width=0.5, marker=dict(color=BLUE, cornerradius=4), text=[percent(v) for v in groups["mean"]],
        textposition="outside", cliponaxis=False, customdata=groups["size"],
        hovertemplate="%{y} : %{x:.0f} % de malades (%{customdata} patients)<extra></extra>"))
    show(fig, height=280, xaxis=dict(range=[0, 100], ticksuffix=" %"), yaxis=dict(autorange="reversed"))


def render():
    header("💓 Prédiction des maladies cardiaques", "Estimer un risque à partir de 13 examens, et comprendre pourquoi")

    results = metrics()
    scores = results["comparison"][results["chosen"]]
    cards([
        (results["patients"], "patients réels étudiés"),
        (percent(scores["accuracy"]["mean"]), "de prédictions justes"),
        (percent(scores["sensitivity"]["mean"]), "des malades repérés"),
        (percent(scores["specificity"]["mean"]), "des sains reconnus"),
    ])

    left, right = st.columns(2)
    with left:
        st.subheader("Malades selon la douleur thoracique")
        sick_rate_chart("cp", lambda code: CODES["cp"][int(code)])
    with right:
        st.subheader("Malades selon les vaisseaux visibles")
        sick_rate_chart("ca", lambda code: f"{int(code)} vaisseau" + ("x" if code > 1 else ""))
    st.caption("Données de Cleveland. Tous ces patients avaient été adressés pour une coronarographie : "
               "ces taux ne valent pas pour la population générale.")

    st.subheader("🚀 Comment utiliser l'application")
    steps = [
        ("📝 Étape 1", "Ouvrez la page <b>Prédiction</b> dans le menu."),
        ("📊 Étape 2", "Partez d'un exemple ou saisissez les examens."),
        ("✨ Étape 3", "Lisez le risque estimé et ce qui l'explique."),
    ]
    for column, (title, text) in zip(st.columns(3), steps):
        column.markdown(f'<div class="step"><h4>{title}</h4>{text}</div>', unsafe_allow_html=True)
