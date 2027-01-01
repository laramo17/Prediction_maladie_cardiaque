import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from heart.data import CODES, FEATURES, LABELS
from heart.model import contributions
from ui.common import BLUE, INK, RED, dataset, header, metrics, model, percent, show

# Patients fictifs, pour essayer l'application sans connaître ses examens.
EXAMPLES = {
    "Profil peu à risque": dict(age=41, sex=0, cp=2, trestbps=120, chol=205, fbs=0, restecg=0,
                                thalach=172, exang=0, oldpeak=0.0, slope=1, ca=0, thal=3),
    "Profil intermédiaire": dict(age=56, sex=1, cp=3, trestbps=135, chol=240, fbs=0, restecg=0,
                                 thalach=145, exang=0, oldpeak=1.2, slope=2, ca=1, thal=3),
    "Profil à risque": dict(age=63, sex=1, cp=4, trestbps=150, chol=280, fbs=0, restecg=2,
                            thalach=112, exang=1, oldpeak=2.6, slope=2, ca=2, thal=7),
}


def patient_form(example):
    """Formulaire prérempli. Renvoie le patient saisi, ou None tant que le bouton n'est pas cliqué."""
    start = EXAMPLES[example]

    def number(name, low, high, step=1, **options):
        return st.number_input(options.pop("label", LABELS[name]), low, high, start[name], step,
                               key=f"{name}-{example}", **options)

    def choice(name, **options):
        codes = list(CODES[name])
        return st.selectbox(LABELS[name], codes, codes.index(start[name]), format_func=CODES[name].get,
                            key=f"{name}-{example}", **options)

    with st.form("patient"):
        general, heart, exams = st.columns(3)
        with general:
            st.subheader("👤 Patient")
            values = {"age": number("age", 20, 90), "sex": choice("sex"),
                      "trestbps": number("trestbps", 80, 220, label="Tension au repos (mmHg)"),
                      "chol": number("chol", 100, 600, label="Cholestérol (mg/dl)"), "fbs": choice("fbs")}
        with heart:
            st.subheader("💔 Cœur et effort")
            values |= {"cp": choice("cp"), "thalach": number("thalach", 60, 220), "exang": choice("exang"),
                       "oldpeak": number("oldpeak", 0.0, 7.0, 0.1, format="%.1f"), "slope": choice("slope")}
        with exams:
            st.subheader("🩺 Examens")
            values |= {"restecg": choice("restecg"),
                       "ca": number("ca", 0, 3, help="Nombre de gros vaisseaux visibles, de 0 à 3."),
                       "thal": choice("thal", help="Irrigation du cœur à l'effort et au repos.")}
        submitted = st.form_submit_button("🔮 Lancer la prédiction", type="primary", width="stretch")
    return pd.DataFrame([values])[FEATURES] if submitted else None


def show_risk(risk):
    if risk >= 0.7:
        level, title = "high", "⚠️ Risque élevé"
    elif risk >= 0.3:
        level, title = "middle", "❔ Résultat incertain"
    else:
        level, title = "low", "✅ Risque faible"
    # Un modèle n'est jamais certain : on n'affiche ni 0 % ni 100 %.
    shown = "plus de 99 %" if risk > 0.99 else "moins de 1 %" if risk < 0.01 else percent(risk)
    st.markdown(f'<div class="result {level}"><h2>{title}</h2><div class="value">{shown}</div>'
                "Probabilité de maladie estimée par le modèle</div>", unsafe_allow_html=True)


def show_explanation(patient):
    """Les variables qui éloignent le plus ce patient de la moyenne."""
    effects = contributions(model(), patient, dataset()[0]).iloc[0]
    effects = effects[effects.abs().sort_values().index].tail(8)
    names = [LABELS[name] for name in effects.index]

    fig = go.Figure()
    for color, legend, keep in ((RED, "Augmente le risque", effects > 0), (BLUE, "Diminue le risque", effects <= 0)):
        fig.add_bar(x=effects[keep], y=[n for n, k in zip(names, keep) if k], orientation="h", name=legend,
                    width=0.55, marker=dict(color=color, cornerradius=4),
                    hovertemplate="%{y} : %{x:+.2f}<extra></extra>")
    fig.add_vline(x=0, line=dict(color=INK, width=1))
    limit = effects.abs().max() * 1.1
    show(fig, height=380, xaxis=dict(range=[-limit, limit], title="Effet sur le score, par rapport au patient moyen"),
         yaxis=dict(categoryorder="array", categoryarray=names), legend=dict(orientation="h", y=1.12), showlegend=True)


def render():
    header("🔮 Prédiction", "Partez d'un exemple, modifiez les valeurs et observez le résultat")
    example = st.radio("Exemple de départ", list(EXAMPLES), horizontal=True)
    patient = patient_form(example)
    if patient is None:
        return

    show_risk(model().predict_proba(patient)[0, 1])
    st.subheader("🔍 Ce qui explique ce résultat")
    show_explanation(patient)

    sensitivity = metrics()["comparison"][metrics()["chosen"]]["sensitivity"]["mean"]
    st.info(f"Ce résultat n'est pas un diagnostic : le modèle ne repère que {percent(sensitivity)} des malades. "
            "En cas de symptômes, consultez un médecin. En urgence, appelez le 15 ou le 112.")
