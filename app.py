"""CardioPredict : démonstration éducative. Lancer avec : streamlit run app.py"""
import streamlit as st

from ui import about, home, prediction
from ui.common import SIDEBAR_CSS, decimal, metrics, percent

st.set_page_config(page_title="CardioPredict AI", page_icon="💓", layout="wide")
st.markdown(SIDEBAR_CSS, unsafe_allow_html=True)

PAGES = {"🏠 Accueil": home.render, "🔮 Prédiction": prediction.render, "ℹ️ À propos": about.render}

with st.sidebar:
    st.markdown("""
        <div style="text-align: center; padding: 10px;">
            <div style="font-size: 2.5rem;">💓</div>
            <h2 style="margin: 0;">CardioPredict AI</h2>
            <p>Machine learning et santé cardiaque</p>
        </div>
    """, unsafe_allow_html=True)
    page = st.radio("Navigation", list(PAGES))

    scores = metrics()["comparison"][metrics()["chosen"]]
    st.markdown(f"""
        <div class="side-box">
            <b>📊 Performances mesurées</b><br>
            AUC : {decimal(scores["auc"]["mean"])}<br>
            Malades repérés : {percent(scores["sensitivity"]["mean"])}<br>
            Sains reconnus : {percent(scores["specificity"]["mean"])}
        </div>
        <div class="side-box">
            <b>⚠️ Usage éducatif</b><br>
            Ce n'est pas un outil médical. En cas de doute sur votre santé, consultez un médecin.
        </div>
    """, unsafe_allow_html=True)

PAGES[page]()
