import dash_bootstrap_components as dbc
from dash import html

from ui.components.layout_chunks import row_with_text_and_slider


def roi_tab(
    ID_ROI_MIN: str,
    ID_ROI_MAX: str,
) -> dbc.Container:
    return dbc.Container(
        [
            dbc.Card(
                [
                    dbc.CardHeader(html.H5("Déplacement Raman (cm⁻¹)"), className="mb-0"),
                    dbc.CardBody(
                        [
                            row_with_text_and_slider(
                                text="Minimum",
                                slider_id=ID_ROI_MIN,
                                slider_min=0,
                                slider_max=4000,
                                slider_value=350,
                                slider_marks=[0, 1000, 2000, 3000, 4000],
                                className="g-1 mb-2",
                            ),
                            row_with_text_and_slider(
                                text="Maximum",
                                slider_id=ID_ROI_MAX,
                                slider_min=0,
                                slider_max=4000,
                                slider_value=1750,
                                slider_marks=[0, 1000, 2000, 3000, 4000],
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
