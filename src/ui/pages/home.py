from dash import Input, Output, callback, clientside_callback, dcc, html, register_page

from ui.components.collapse_card import register_collapsible_callbacks
from ui.ids.global_ids import (
    GLOBAL_ID_NAVIGATION_FULL_PAGE_OVERLAY,
    GLOBAL_ID_NAVIGATION_LOCK,
    GLOBAL_ID_NAVIGATION_LOCK_OVERLAY,
)

register_page(__name__, path="/", name="Accueil")

layout = html.Div(
    [
        html.H2("Accueil"),
        html.P(
            "Bienvenue dans l'application RamanAI. "
            "Cette application permet le traitement des spectres Raman ainsi que l'entraînement et l'utilisation "
            "d'algorithmes d'intelligence artificielle pour la reconnaissance des spectres, "
            "permettant l'identification qualitative et quantitative des matériaux.",
            style={"textAlign": "justify"},
        ),
        html.Hr(),
        html.P(
            "La plateforme est divisée en deux principaux modules, l'entraînement des algorithmes "
            "et l'analyse des spectres avec un modèle entraîné.",
            style={"textAlign": "justify"},
        ),
        # ---------- ENTRAINEMENT ----------
        dcc.Link(
            html.H4("Entraînement"),
            href="/entrainement",
            style={
                "color": "#1f77b4",
                "textDecoration": "underline",
                "cursor": "pointer",
            },
        ),
        html.P(
            "Le module d'entraînement permet de créer et d'entraîner des modèles "
            "d'intelligence artificielle à partir des jeux de données sélectionnés. "
            "Vous pouvez configurer le prétraitement, choisir le modèle, ajuster "
            "les hyperparamètres et lancer l'entraînement. "
            "Si vous souhaitez simplement tester de nouvelles données avec un modèle "
            "déjà entraîné, vous pouvez passer directement au module d'analyse.",
            style={"textAlign": "justify"},
        ),
        # ---------- ANALYSE ----------
        dcc.Link(
            html.H4("Analyse", className="mt-4"),
            href="/analyse",
            style={
                "color": "#1f77b4",
                "textDecoration": "underline",
                "cursor": "pointer",
            },
        ),
        html.P(
            "Le module d'analyse permet d'utiliser des modèles d'intelligence "
            "artificielle entraînés afin de générer des prédictions sur de "
            "nouvelles données.",
            style={"textAlign": "justify"},
            className="mb-3",
        ),
    ],
    style={
        "padding": "30px",
        "backgroundColor": "#fff",
        "minHeight": "100vh",
        "width": "100%",
        "margin": "0",
    },
)


@callback(
    Output(GLOBAL_ID_NAVIGATION_LOCK_OVERLAY, "style"),
    Input(GLOBAL_ID_NAVIGATION_LOCK, "data"),
)
def toggle_overlay(lock):

    if lock:
        return {
            "position": "absolute",
            "inset": 0,
            "zIndex": 9999,
            "backgroundColor": "rgba(0,0,0,0.05)",
            "cursor": "wait",
        }

    return {"display": "none"}


clientside_callback(
    """
    function(lock){
        document.body.style.cursor = lock ? "wait" : "default";
        return window.dash_clientside.no_update;
    }
    """,
    Output(GLOBAL_ID_NAVIGATION_FULL_PAGE_OVERLAY, "id"),
    Input(GLOBAL_ID_NAVIGATION_LOCK, "data"),
)

register_collapsible_callbacks()
