import dash_bootstrap_components as dbc
from dash import html

from ui.components.layout_chunks import row_with_text_and_select, row_with_text_and_slider


def noise_tab(
    ID_NOISE_SPIKE_SIGMA: str,
    ID_NOISE_SPIKE_WINDOW: str,
    ID_NOISE_SG_WINDOW: str,
    ID_NOISE_SG_POLYORDER: str,
    ID_NOISE_WAVELET_ENABLE: str,
    ID_NOISE_WAVELET_COLLAPSE: str,
    ID_NOISE_WAVELET: str,
    OPTIONS_NOISE_WAVELET: list[dict[str, str]],
    ID_NOISE_WAVELET_LEVEL: str,
) -> dbc.Container:

    return dbc.Container(
        [
            dbc.Card(
                [
                    dbc.CardHeader(
                        [
                            html.H5("Suppression des pics cosmiques", className="mb-0"),
                            html.Small("Résidu Z-score", className="text-muted mb-0"),
                        ]
                    ),
                    dbc.CardBody(
                        [
                            row_with_text_and_slider(
                                text="Seuil (σ)",
                                slider_id=ID_NOISE_SPIKE_SIGMA,
                                slider_min=0.1,
                                slider_max=10,
                                slider_step=0.1,
                                slider_value=5,  # confirmé par Eudhes
                                slider_marks=[0.1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
                                className="g-1 mb-2",
                            ),
                            row_with_text_and_slider(
                                text="Taille de la fenêtre",
                                slider_id=ID_NOISE_SPIKE_WINDOW,
                                slider_min=1,
                                slider_max=10,
                                slider_step=1,
                                slider_value=3,  # confirmé par Eudhes
                                slider_marks=[i for i in range(1, 11, 1)],
                                className="g-1 mb-2",
                            ),
                        ]
                    ),
                ],
                className="mt-2 mb-2",
            ),
            dbc.Card(
                [
                    dbc.CardHeader(
                        [
                            html.H5("Lissage", className="mb-0"),
                            html.Small("Filtre de Savitzky–Golay", className="text-muted mb-0"),
                        ]
                    ),
                    dbc.CardBody(
                        [
                            row_with_text_and_slider(
                                text="Ordre du polynôme",
                                slider_id=ID_NOISE_SG_POLYORDER,
                                slider_min=1,
                                slider_max=8,
                                slider_step=1,
                                slider_value=3,  # recommandé par Eudhes
                                slider_marks=[i for i in range(1, 9, 1)],
                                className="g-1 mb-2",
                            ),
                            row_with_text_and_slider(
                                text="Taille de la fenêtre",
                                slider_id=ID_NOISE_SG_WINDOW,
                                slider_min=5,
                                slider_max=37,
                                slider_step=2,
                                slider_value=13,  # recommandé par Eudhes
                                slider_marks=[i for i in range(5, 38, 4)],
                                className="g-1 mb-2",
                            ),
                        ]
                    ),
                ],
                className="mb-2",
            ),
            dbc.Card(
                [
                    dbc.CardHeader(
                        dbc.Row(
                            [
                                dbc.Col(
                                    [
                                        html.H5(
                                            "Débruitage des hautes fréquences", className="mb-0"
                                        ),
                                        html.Small("Ondelettes", className="text-muted mb-0"),
                                    ],
                                    width="auto",
                                ),
                                dbc.Col(
                                    dbc.Switch(
                                        id=ID_NOISE_WAVELET_ENABLE,
                                        value=False,
                                        className="mb-0",
                                    ),
                                    width=2,
                                ),
                            ],
                            align="bottom",
                        )
                    ),
                    dbc.Collapse(
                        dbc.CardBody(
                            [
                                row_with_text_and_select(
                                    text="Type d'ondelette",
                                    select_id=ID_NOISE_WAVELET,
                                    options=OPTIONS_NOISE_WAVELET,
                                    default_value="db8",
                                    className="mb-2",
                                ),
                                row_with_text_and_slider(
                                    text="Niveau de décomposition",
                                    slider_id=ID_NOISE_WAVELET_LEVEL,
                                    slider_min=1,
                                    slider_max=6,
                                    slider_step=1,
                                    slider_value=2,
                                    slider_marks=[i for i in range(1, 7, 1)],
                                    className="",
                                ),
                            ]
                        ),
                        id=ID_NOISE_WAVELET_COLLAPSE,
                        is_open=False,
                    ),
                ],
            ),
        ],
    )
