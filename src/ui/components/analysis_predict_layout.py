from __future__ import annotations

import dash_bootstrap_components as dbc
import plotly.graph_objects as go
from dash import dcc, html

from ui.ids.analysis_predict_ids import (
    ID_DETAIL_GRAPH_ANALYSIS_PREDICT,
    ID_DETAIL_META_ANALYSIS_PREDICT,
    ID_DETAIL_RESULT_CARD_ANALYSIS_PREDICT,
    ID_DOWNLOAD_ANALYSIS_PREDICT,
    ID_EXPORT_BTN_ANALYSIS_PREDICT,
    ID_GLOBAL_STATS_ANALYSIS_PREDICT,
    ID_HIDE_TOGGLE_ANALYSIS_PREDICT,
    ID_INTERVAL_ANALYSIS_PREDICT,
    ID_LOADING_RUN_ANALYSIS_PREDICT,
    ID_LOG_CONSOLE_ANALYSIS_PREDICT,
    ID_RUN_BTN_ANALYSIS_PREDICT,
    ID_STORE_PREDICTIONS_ANALYSIS_PREDICT,
    ID_STORE_RUNNING_STATE_ANALYSIS_PREDICT,
    ID_SUMMARY_BADGE_ANALYSIS_PREDICT,
    ID_SUMMARY_TABLE_ANALYSIS_PREDICT,
    ID_THRESHOLD_CARD_ANALYSIS_PREDICT,
    ID_THRESHOLD_LABEL_ANALYSIS_PREDICT,
    ID_THRESHOLD_SLIDER_ANALYSIS_PREDICT,
    ID_THRESHOLD_STORE_ANALYSIS_PREDICT,
)

_DEFAULT_CLF_THRESHOLD = 65
_DEFAULT_SIGMA_THRESHOLD = 25


# =============================================================================
# Shared helpers
# =============================================================================


def _section_title(text: str) -> html.Div:
    """Consistent section header."""
    return html.Div(
        html.H4(text, className="mb-0"),
    )


def empty_graph() -> go.Figure:
    return go.Figure(
        layout=go.Layout(
            title="Aucun spectre sélectionné",
            height=360,
            margin={"t": 40, "b": 40, "l": 50, "r": 20},
        )
    )


def render_result_placeholder() -> html.P:
    return html.P(
        "Cliquez sur un spectre dans le résumé pour afficher le résultat.",
        className="text-muted small mb-0",
    )


# =============================================================================
# Left-column cards
# =============================================================================


def run_card() -> dbc.Card:
    return dbc.Card(
        [
            dbc.CardHeader(_section_title("Prédiction")),
            dbc.CardBody(
                [
                    html.P(
                        "Appliquez le modèle chargé à l'initialisation sur l'ensemble "
                        "des spectres prétraités.",
                        className="text-muted small mb-3",
                        style={"textAlign": "justify"},
                    ),
                    dcc.Loading(
                        id=ID_LOADING_RUN_ANALYSIS_PREDICT,
                        type="circle",
                        children=dbc.Button(
                            [html.I(className="bi bi-play-fill me-2"), "Démarrer la prédiction"],
                            id=ID_RUN_BTN_ANALYSIS_PREDICT,
                            color="primary",
                            className="w-100",
                            disabled=True,
                        ),
                    ),
                    html.Div(id=ID_LOG_CONSOLE_ANALYSIS_PREDICT),
                ]
            ),
        ],
        className="mb-3 shadow-sm",
    )


def threshold_card() -> dbc.Card:
    return dbc.Card(
        [
            dbc.CardHeader(
                html.Div(
                    [
                        _section_title("Filtre de qualité"),
                        dbc.Switch(
                            id=ID_HIDE_TOGGLE_ANALYSIS_PREDICT,
                            label="Masquer les rejetés",
                            value=False,
                            className="ms-auto mb-0",
                        ),
                    ],
                    className="d-flex align-items-center",
                )
            ),
            dbc.CardBody(
                [
                    html.Div(
                        id=ID_THRESHOLD_LABEL_ANALYSIS_PREDICT,
                        className="text-muted small mb-2",
                    ),
                    dcc.Slider(
                        id=ID_THRESHOLD_SLIDER_ANALYSIS_PREDICT,
                        min=0,
                        max=100,
                        step=1,
                        value=_DEFAULT_CLF_THRESHOLD,
                        marks={0: "0", 25: "25", 50: "50", 75: "75", 100: "100"},
                        tooltip={"placement": "bottom", "always_visible": False},
                    ),
                ]
            ),
        ],
        id=ID_THRESHOLD_CARD_ANALYSIS_PREDICT,
        className="mb-3 shadow-sm",
        style={"display": "none"},
    )


def summary_card() -> dbc.Card:
    return dbc.Card(
        [
            dbc.CardHeader(
                html.Div(
                    [
                        _section_title("Résumé des prédictions"),
                        dbc.Badge(
                            "0 spectre(s)",
                            id=ID_SUMMARY_BADGE_ANALYSIS_PREDICT,
                            color="secondary",
                            pill=True,
                            className="ms-2",
                        ),
                    ],
                    className="d-flex align-items-center",
                )
            ),
            dbc.CardBody(
                [
                    html.Div(id=ID_GLOBAL_STATS_ANALYSIS_PREDICT, className="mb-3"),
                    html.Div(
                        id=ID_SUMMARY_TABLE_ANALYSIS_PREDICT,
                        children=html.P(
                            "Aucune prédiction disponible. Lancez la prédiction pour voir les résultats.",
                            className="text-muted small mb-0",
                        ),
                        style={"overflowY": "auto", "maxHeight": "400px"},
                    ),
                    html.Hr(className="mt-3 mb-2"),
                    dbc.Button(
                        [html.I(className="bi bi-download me-2"), "Exporter en CSV"],
                        id=ID_EXPORT_BTN_ANALYSIS_PREDICT,
                        color="secondary",
                        outline=True,
                        size="sm",
                        disabled=True,
                        className="w-100",
                    ),
                    dcc.Download(id=ID_DOWNLOAD_ANALYSIS_PREDICT),
                ]
            ),
        ],
        className="shadow-sm",
    )


# =============================================================================
# Right-column cards
# =============================================================================


def detail_graph_card() -> dbc.Card:
    return dbc.Card(
        [
            dbc.CardHeader(_section_title("Aperçu du spectre")),
            dbc.CardBody(
                dcc.Graph(
                    id=ID_DETAIL_GRAPH_ANALYSIS_PREDICT,
                    figure=empty_graph(),
                    config={
                        "displayModeBar": True,
                        "displaylogo": False,
                        "modeBarButtonsToRemove": ["select2d", "lasso2d"],
                        "toImageButtonOptions": {"scale": 2},
                    },
                )
            ),
        ],
        className="mb-3 shadow-sm",
    )


def detail_result_card() -> dbc.Card:
    return dbc.Card(
        [
            dbc.CardHeader(_section_title("Résultat de la prédiction")),
            dbc.CardBody(
                html.Div(
                    id=ID_DETAIL_RESULT_CARD_ANALYSIS_PREDICT,
                    children=render_result_placeholder(),
                )
            ),
        ],
        className="mb-3 shadow-sm",
    )


def detail_meta_card() -> dbc.Card:
    return dbc.Card(
        [
            dbc.CardHeader(_section_title("Conditions de mesure")),
            dbc.CardBody(
                html.Div(
                    id=ID_DETAIL_META_ANALYSIS_PREDICT,
                    children=html.P(
                        "Aucun spectre sélectionné.", className="text-muted small mb-0"
                    ),
                )
            ),
        ],
        className="shadow-sm",
    )


# =============================================================================
# Hidden stores & interval
# =============================================================================


def hidden_stores() -> list:
    return [
        dcc.Store(id=ID_STORE_PREDICTIONS_ANALYSIS_PREDICT, data=[]),
        dcc.Store(id=ID_STORE_RUNNING_STATE_ANALYSIS_PREDICT, data="idle"),
        dcc.Store(id=ID_THRESHOLD_STORE_ANALYSIS_PREDICT, data={}),
        dcc.Interval(
            id=ID_INTERVAL_ANALYSIS_PREDICT,
            interval=500,
            n_intervals=0,
            disabled=True,
        ),
    ]
