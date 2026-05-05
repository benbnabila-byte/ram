from __future__ import annotations

import dash_bootstrap_components as dbc
from dash import html


def quantification_1class_tab(
    ID_SUBSTANCE: str,
    ID_REG_SUPERVISED_MODEL: str,
    OPTIONS_REG_SUPERVISED_MODELS: list[dict],
    FULL_NAMES_REG_SUPERVISED_MODELS: dict,
) -> dbc.Container:

    subtitle_style = {
        "fontSize": "0.95rem",
        "fontWeight": "600",
        "color": "#6c757d",
        "marginTop": "0.25rem",
        "marginBottom": "0.5rem",
    }

    radio_label_style = {"display": "block", "marginBottom": "0.5rem"}
    radio_input_style = {"transform": "scale(1.4)"}

    info_text_style = {
        "color": "red",
        "fontSize": "0.85rem",
        "marginBottom": "0.5rem",
    }

    def make_tooltips(full_names: dict, placement: str = "left") -> list:
        return [
            dbc.Tooltip(
                full_name,
                target=model_id,
                placement=placement,
                delay={"show": 100, "hide": 100},
            )
            for model_id, full_name in full_names.items()
        ]

    return dbc.Container(
        [
            dbc.Row(
                [
                    # ── Colonne gauche : substance cible ──────────────────────
                    dbc.Col(
                        [
                            html.H5("Substance cible", className="mb-2"),
                            html.Div(
                                "Sélectionnez la substance à quantifier parmi celles présentes dans les spectres chargés.",
                                style=info_text_style,
                                className="mb-2",
                            ),
                            dbc.RadioItems(
                                id=ID_SUBSTANCE,
                                options=[],  # peuplé par callback
                                value=None,
                                labelStyle=radio_label_style,
                                inputStyle=radio_input_style,
                                className="mb-3",
                            ),
                        ],
                        width=6,
                    ),
                    # ── Colonne droite : modèle de régression ─────────────────
                    dbc.Col(
                        [
                            html.H5("Quantification", className="mb-2"),
                            html.Div("Apprentissage supervisé", style=subtitle_style),
                            dbc.RadioItems(
                                id=ID_REG_SUPERVISED_MODEL,
                                options=OPTIONS_REG_SUPERVISED_MODELS,
                                value=None,
                                labelStyle=radio_label_style,
                                inputStyle=radio_input_style,
                                className="mb-3",
                            ),
                        ],
                        width=6,
                    ),
                ],
                className="mt-2",
            ),
            *make_tooltips(FULL_NAMES_REG_SUPERVISED_MODELS),
        ],
        fluid=True,
    )
