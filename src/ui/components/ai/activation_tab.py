import dash_bootstrap_components as dbc
from dash import html


def activation_tab(
    ID_MODEL_TYPE: str,
    OPTIONS_MODEL_TYPES: list[dict[str, str]],
    ID_DATA_TYPE: str,
    OPTIONS_DATA_TYPES: list[dict[str, str]],
) -> dbc.Container:

    radio_label_style = {
        "display": "block",
        "marginBottom": "0.5rem",
    }

    radio_input_style = {
        "transform": "scale(1.4)",
    }

    return dbc.Container(
        [
            dbc.Row(
                [
                    # ===== Colonne 1 =====
                    dbc.Col(
                        [
                            html.H5("Type de modèle", className="mb-2"),
                            dbc.RadioItems(
                                id=ID_MODEL_TYPE,
                                options=OPTIONS_MODEL_TYPES,
                                value=None,
                                labelStyle=radio_label_style,
                                inputStyle=radio_input_style,
                                className="mb-3",
                            ),
                        ],
                        width=6,
                    ),
                    # ===== Colonne 2 =====
                    dbc.Col(
                        [
                            html.H5("Données d'entraînement", className="mb-2"),
                            dbc.RadioItems(
                                id=ID_DATA_TYPE,
                                options=OPTIONS_DATA_TYPES,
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
        ],
        fluid=True,
    )
