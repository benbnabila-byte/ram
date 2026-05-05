from __future__ import annotations

import dash_bootstrap_components as dbc
from dash import dcc, html


def running_tab(
    ID_RUNNING_STATE: str,
    ID_INTERVAL: str,
    ID_CONFIG_SUMMARY: str,
    ID_BUTTON_SAVE_CONFIG: str,
    ID_BUTTON_START: str,
    ID_LOADING_START: str,
    ID_LOADING_RUN: str,
    ID_BUTTON_BACK_TO_CONFIG: str,
    ID_NEXT_PAGE: str,
    ID_NEXT_LINK: str,
    ID_LOG_OUTPUT: str,
    ID_RETRAIN_FULL_SECTION: str,
    ID_BUTTON_RETRAIN_FULL: str,
    ID_INTERVAL_FULL: str,
    ID_RUNNING_STATE_FULL: str,
    ID_BUTTON_SAVE_FULL: str,
    ID_STORE_FULL_RESULT: str,
    link_next_page: str = "/analyse/initialisation",
) -> dbc.Container:

    return dbc.Container(
        [
            dcc.Store(id=ID_RUNNING_STATE),
            dcc.Store(id=ID_RUNNING_STATE_FULL, data="idle"),  # NEW
            dcc.Store(id=ID_STORE_FULL_RESULT, data=None),  # NEW
            dcc.Interval(id=ID_INTERVAL, interval=500, disabled=True),
            dcc.Interval(id=ID_INTERVAL_FULL, interval=500, disabled=True),  # NEW
            # ── Résumé de configuration ───────────────────────────────────────
            dbc.Card(
                [
                    dbc.CardHeader(html.H5("Configuration actuelle"), className="mb-0"),
                    dbc.CardBody(html.Div(id=ID_CONFIG_SUMMARY)),
                ],
                className="mt-2",
            ),
            # ── Boutons de contrôle ───────────────────────────────────────────
            dbc.Row(
                [
                    dbc.Col(
                        [
                            dbc.Button(
                                html.I(className="bi bi-floppy"),
                                id=ID_BUTTON_SAVE_CONFIG,
                                color="primary",
                                outline=True,
                            ),
                            dbc.Tooltip(
                                "Sauvegarder la configuration",
                                target=ID_BUTTON_SAVE_CONFIG,
                                placement="bottom",
                            ),
                        ],
                        width=1,
                    ),
                    dbc.Col(
                        [
                            dbc.Button(
                                html.I(className="bi bi-play-fill"),
                                id=ID_BUTTON_START,
                                color="success",
                                disabled=True,
                            ),
                            dbc.Tooltip(
                                "Démarrer l'entraînement",
                                target=ID_BUTTON_START,
                                placement="bottom",
                            ),
                        ],
                        width=1,
                    ),
                    dbc.Col(
                        [
                            dbc.Button(
                                html.I(className="bi bi-gear-fill"),
                                id=ID_BUTTON_BACK_TO_CONFIG,
                                color="secondary",
                                disabled=True,
                            ),
                            dbc.Tooltip(
                                "Retourner à la configuration",
                                target=ID_BUTTON_BACK_TO_CONFIG,
                                placement="bottom",
                            ),
                        ],
                        width=1,
                    ),
                    dbc.Col(
                        dcc.Loading(
                            type="circle",
                            children=html.Div(id=ID_LOADING_START),
                        ),
                        width=1,
                        className="ms-4 d-flex align-items-right",
                        align="bottom",
                    ),
                    dbc.Col(
                        html.Div(
                            html.Div(className="spinner-border spinner-border"),
                            id=ID_LOADING_RUN,
                            style={
                                "display": "none",
                                "color": "#6f42c1",
                            },
                        ),
                        width=1,
                        className="ms-4 d-flex align-items-center",
                    ),
                    dbc.Col(
                        html.Div(
                            dcc.Link(
                                dbc.Button(
                                    "Étape suivante",
                                    id=ID_NEXT_PAGE,
                                    color="success",
                                    disabled=True,
                                    className="w-100",
                                ),
                                href=link_next_page,
                                id=ID_NEXT_LINK,
                                style={"pointerEvents": "none"},
                            )
                        ),
                        width="auto",
                    ),
                ],
                className="mt-2",
            ),
            # ── Log ───────────────────────────────────────────────────────────
            html.Div(id=ID_LOG_OUTPUT, style={"display": "none"}),
            # ── Section réentraînement 100 % (masquée jusqu'à "done") ─────────
            html.Div(
                id=ID_RETRAIN_FULL_SECTION,
                style={"display": "none"},
                children=[
                    html.Hr(className="mt-3 mb-3"),
                    dbc.Alert(
                        [
                            html.I(className="bi bi-info-circle me-2"),
                            "Les métriques ci-contre ont été calculées sur 20 % des données (jeu de test). "
                            "Si vous êtes satisfait des performances, vous pouvez réentraîner le modèle "
                            "sur la totalité des données.",
                        ],
                        color="info",
                        className="small py-2 mb-3",
                    ),
                    dbc.Row(
                        [
                            dbc.Col(
                                [
                                    dbc.Button(
                                        [
                                            html.I(className="bi bi-arrow-repeat me-2"),
                                            "Entraîner sur 100 % des données",
                                        ],
                                        id=ID_BUTTON_RETRAIN_FULL,
                                        color="warning",
                                        outline=True,
                                        className="me-2",
                                    ),
                                    dbc.Tooltip(
                                        "Réentraîne le même modèle sans jeu de test. "
                                        "Aucune métrique ne sera disponible.",
                                        target=ID_BUTTON_RETRAIN_FULL,
                                        placement="bottom",
                                    ),
                                ],
                                width="auto",
                            ),
                            dbc.Col(
                                [
                                    dbc.Button(
                                        [
                                            html.I(className="bi bi-floppy-fill me-2"),
                                            "Enregistrer le modèle 100 %",
                                        ],
                                        id=ID_BUTTON_SAVE_FULL,
                                        color="success",
                                        disabled=True,
                                    ),
                                    dbc.Tooltip(
                                        "Enregistre le modèle entraîné sur 100 % des données dans le cache.",
                                        target=ID_BUTTON_SAVE_FULL,
                                        placement="bottom",
                                    ),
                                ],
                                width="auto",
                            ),
                            dbc.Col(
                                dcc.Loading(
                                    type="circle",
                                    children=html.Div(id="retrain-full-loading"),
                                ),
                                width=1,
                                className="d-flex align-items-center",
                            ),
                        ],
                        className="g-2 align-items-center",
                    ),
                    dbc.Alert(
                        [html.I(className="bi bi-check-circle me-2"), "Modèle 100 % enregistré."],
                        id="retrain-full-saved-alert",
                        color="success",
                        is_open=False,
                        className="mt-2 small py-2",
                    ),
                ],
            ),
        ],
        fluid=True,
        className="mt-2",
    )
