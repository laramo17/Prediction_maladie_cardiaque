"""Style, couleurs et chargements partagés par les pages."""
import json

import joblib
import streamlit as st

from heart.data import load
from heart.model import METRICS_PATH, MODEL_PATH

# Deux couleurs distinguables par les daltoniens, et des gris pour le reste.
BLUE, RED = "#5b6ee1", "#d64550"
INK, MUTED, GRID = "#1f2333", "#666666", "#e8e8ee"
GRADIENT = "linear-gradient(135deg, #667eea 0%, #764ba2 100%)"

SIDEBAR_CSS = f"""
<style>
[data-testid="stSidebar"] {{ background: linear-gradient(180deg, #5a6fd8 0%, #6a4196 100%); }}
[data-testid="stSidebar"] * {{ color: white; }}
[data-testid="stSidebar"] [data-testid="stRadio"] label {{ padding: 6px 10px; border-radius: 8px; width: 100%; }}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {{ background: rgba(255,255,255,0.25); font-weight: 600; }}
[data-testid="stSidebar"] [data-testid="stRadio"] label > div:first-child {{ display: none; }}
[data-testid="stMain"] h3 {{ font-size: 1.35rem; }}
.side-box {{ background: rgba(255,255,255,0.14); padding: 14px; border-radius: 10px; margin-top: 14px; font-size: 0.9rem; }}
.page-header {{ background: {GRADIENT}; padding: 1.8rem; border-radius: 15px; text-align: center; color: white; margin-bottom: 1.5rem; }}
.page-header h1 {{ color: white; margin: 0; padding: 0; }}
.page-header p {{ font-size: 1.1rem; margin: 0.6rem 0 0 0; }}
.card {{ background: white; padding: 1.2rem; border-radius: 10px; text-align: center; border-top: 4px solid {BLUE};
         box-shadow: 0 4px 14px rgba(0,0,0,0.08); margin-bottom: 0.8rem; }}
.card .value {{ font-size: 2rem; font-weight: 700; color: {INK}; }}
.card .label {{ color: {MUTED}; }}
.step {{ background: #f6f7fb; padding: 1.2rem; border-radius: 10px; border-left: 5px solid {BLUE}; margin-bottom: 0.8rem; color: {INK}; }}
.result {{ padding: 1.6rem; border-radius: 15px; text-align: center; border: 2px solid; color: {INK}; margin: 1rem 0; }}
.result .value {{ font-size: 3rem; font-weight: 700; }}
.result.high {{ background: #fdeced; border-color: {RED}; }}
.result.middle {{ background: #fff6e0; border-color: #e0a100; }}
.result.low {{ background: #e9f8ec; border-color: #2a9d45; }}
</style>
"""


@st.cache_resource
def model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def metrics():
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@st.cache_data
def dataset():
    return load()


def percent(value):
    return f"{value * 100:.0f} %"


def decimal(value):
    return f"{value:.2f}".replace(".", ",")


def header(title, subtitle):
    st.markdown(f'<div class="page-header"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def cards(items):
    for column, (value, label) in zip(st.columns(len(items)), items):
        column.markdown(f'<div class="card"><div class="value">{value}</div><div class="label">{label}</div></div>',
                        unsafe_allow_html=True)
    st.write("")


def show(fig, height=320, **layout):
    """Affiche une figure Plotly avec un fond neutre et une grille discrète."""
    fig.update_layout(height=height, margin=dict(l=10, r=20, t=30, b=10), font=dict(color=INK, size=14),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", **layout)
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    if any(trace.type == "bar" for trace in fig.data):  # barres horizontales : la grille ne sert que sur les valeurs
        fig.update_xaxes(showgrid=True)
        fig.update_yaxes(showgrid=False)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
