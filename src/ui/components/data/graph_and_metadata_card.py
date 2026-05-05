from typing import Any

import dash_bootstrap_components as dbc
import plotly.graph_objects as go
from dash import dcc, html

from ui.helpers.global_helper import get_unique_string


def graph_and_metadata_card(
    ID_GRAPH,
    ID_META,
    ID_VIEW_CHECKS_WRAP: str = get_unique_string(),
    ID_VIEW_CHECKS: str = get_unique_string(),
) -> dbc.Card:
    return dbc.Card(
        dbc.CardBody(
            [
                html.H4("Aperçu du spectre", className="mb-0"),
                dcc.Graph(
                    id=ID_GRAPH,
                    figure=go.Figure(
                        layout=go.Layout(title="Clique une ligne dans la liste à gauche")
                    ),
                    config={
                        "displayModeBar": True,
                        "displaylogo": False,
                        "modeBarButtonsToRemove": ["select2d", "lasso2d"],
                        "toImageButtonOptions": {"scale": 2},
                    },
                    style={"height": "420px"},
                ),
                html.Div(
                    id=ID_VIEW_CHECKS_WRAP,
                    style={"display": "none"},
                    children=[
                        dcc.Checklist(
                            id=ID_VIEW_CHECKS,
                            options=[],  # populated dynamically by the callback
                            value=["raw"],  # default selection
                            inline=True,
                            inputStyle={"marginRight": "4px"},
                            labelStyle={"marginRight": "16px"},
                        )
                    ],
                ),
                dbc.Card(
                    dbc.CardBody(
                        [
                            html.H5("Métadonnées", className="mb-3"),
                            html.Div(id=ID_META),
                        ]
                    ),
                    className="mt-3",
                ),
            ]
        ),
        className="h-100",
    )


def render_metadata_panel(meta: dict[str, Any]) -> html.Div:
    rows = []
    meta.pop("_x_unit", None)
    for k, v in meta.items():
        rows.append(
            dbc.Row(
                [
                    dbc.Col(html.Div(k, className="text-muted"), width=5),
                    dbc.Col(html.Div(str(v)), width=7),
                ],
                className="mb-2",
            )
        )
    return html.Div(rows)
