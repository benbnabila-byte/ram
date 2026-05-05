import dash_bootstrap_components as dbc
from dash import html


def classification_tab(
    ID_CLF_SUPERVISED_MODEL: str,
    OPTIONS_CLF_SUPERVISED_MODELS: list[dict[str, str]],
    FULL_NAMES_CLF_SUPERVISED_MODELS: dict[str, str],
    ID_CLF_DEEP_MODEL: str,
    OPTIONS_CLF_DEEP_MODELS: list[dict[str, str]],
    FULL_NAMES_CLF_DEEP_MODELS: dict[str, str],
) -> dbc.Container:

    subtitle_style = {
        "fontSize": "0.95rem",
        "fontWeight": "600",
        "color": "#6c757d",
        "marginTop": "0.25rem",
        "marginBottom": "0.5rem",
    }

    radio_label_style = {
        "display": "block",
        "marginBottom": "0.5rem",
    }

    radio_input_style = {
        "transform": "scale(1.4)",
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
            dbc.Row(html.H5("Classification", className="mt-2")),
            dbc.Row(
                [
                    # ===== Colonne 1 =====
                    dbc.Col(
                        [
                            html.Div("Apprentissage supervisé", style=subtitle_style),
                            dbc.RadioItems(
                                id=ID_CLF_SUPERVISED_MODEL,
                                options=OPTIONS_CLF_SUPERVISED_MODELS,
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
                            html.Div("Apprentissage profond", style=subtitle_style),
                            dbc.RadioItems(
                                id=ID_CLF_DEEP_MODEL,
                                options=OPTIONS_CLF_DEEP_MODELS,
                                value=None,
                                labelStyle=radio_label_style,
                                inputStyle=radio_input_style,
                                className="mb-3",
                            ),
                        ],
                        width=6,
                    ),
                ],
            ),
            *make_tooltips(FULL_NAMES_CLF_SUPERVISED_MODELS),
            *make_tooltips(FULL_NAMES_CLF_DEEP_MODELS),
        ],
        fluid=True,
    )
