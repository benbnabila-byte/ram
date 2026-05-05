from __future__ import annotations

import dash_bootstrap_components as dbc
from dash import Input, Output, clientside_callback, html

from ui.ids.global_ids import GLOBAL_ID_NAVIGATION_LOCK

# Définition de ta navigation (label, href, indent)
NAV = [
    ("Accueil", "/", 0),
    ("Entraînement", "/entrainement", 0),
    ("Chargement", "/entrainement/selection-donnees", 1),
    ("Prétraitement", "/entrainement/pretraitement", 1),
    ("Modèle d'IA", "/entrainement/modele", 1),
    ("Analyse", "/analyse", 0),
    ("Initialisation", "/analyse/initialisation", 1),
    ("Chargement", "/analyse/selection-donnees", 1),
    ("Prétraitement", "/analyse/pretraitement", 1),
    ("Prédiction", "/analyse/prediction", 1),
]


def _nav_link(label: str, href: str, indent: int, active_path: str) -> dbc.NavLink:
    # active="exact" style bootstrap, mais ici on force aussi via active_path
    is_active = active_path == href

    # padding indenté pour sous-sections
    pad_left = 12 + 18 * indent

    return dbc.NavLink(
        label,
        href=href,
        active=is_active,  # highlight via CSS bootstrap (.active)
        style={"paddingLeft": f"{pad_left}px"},
        className="sidebar-link",
    )


def build_sidebar(active_path: str):
    logo = html.Div(
        [
            html.Img(
                src="/assets/optech_logo.png",
                className="optech-logo",
                alt="Optech",
            ),
        ],
        className="logo-wrap",
    )

    # On construit la nav en dbc (vertical + pills)
    nav = dbc.Nav(
        children=[_nav_link(lbl, href, indent, active_path) for (lbl, href, indent) in NAV],
        vertical=True,
        pills=True,
        className="sidebar-nav",
    )

    # Optionnel: tu peux mettre la nav dans une Card dbc
    sidebar_card = dbc.Card(
        dbc.CardBody(
            [
                logo,
                html.Hr(className="sidebar-sep"),
                nav,
            ]
        ),
        className="sidebar-card",
    )

    return sidebar_card


clientside_callback(
    """
    function(pathname) {
        const lockedPaths = [
            "/entrainement/pretraitement",
            "/entrainement/modele",
            "/analyse/pretraitement",
        ];
        return lockedPaths.includes(pathname);
    }
    """,
    Output(GLOBAL_ID_NAVIGATION_LOCK, "data", allow_duplicate=True),
    Input("url", "pathname"),
    prevent_initial_call=True,
)
