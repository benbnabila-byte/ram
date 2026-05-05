import dash_bootstrap_components as dbc
from dash import html

from ui.components.layout_chunks import row_with_text_and_slider


def derivatives_tab(
    ID_FEATURES_DERIV_WINDOW: str,
    ID_FEATURES_DERIV_POLY: str,
) -> dbc.Container:
    return dbc.Container(
        [
            dbc.Card(
                [
                    dbc.CardHeader(
                        [
                            html.H5("Calcul des dérivées", className="mb-0"),
                            html.Small("Lissage Savitzky–Golay", className="text-muted mb-0"),
                        ],
                        className="mb-0",
                    ),
                    dbc.CardBody(
                        [
                            row_with_text_and_slider(
                                text="Taille de la fenêtre",
                                slider_id=ID_FEATURES_DERIV_WINDOW,
                                slider_min=5,
                                slider_max=37,
                                slider_step=2,
                                slider_value=21,
                                slider_marks=[5, 9, 13, 17, 21, 25, 29, 33, 37],
                                className="g-1 mb-2",
                            ),
                            row_with_text_and_slider(
                                text="Ordre du polynôme",
                                slider_id=ID_FEATURES_DERIV_POLY,
                                slider_min=1,
                                slider_max=8,
                                slider_step=1,
                                slider_value=3,
                                slider_marks=[1, 2, 3, 4, 5, 6, 7, 8],
                                className="g-1 mb-2",
                            ),
                        ]
                    ),
                ],
                className="mt-2 mb-2",
            ),
        ],
        fluid=True,
    )
