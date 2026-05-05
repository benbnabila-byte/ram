import dash_bootstrap_components as dbc
from dash import html

from ui.components.layout_chunks import (
    row_with_text_and_select,
    row_with_text_and_slider,
    row_with_text_and_switch_and_slider,
)


def features_tab(
    ID_FEATURES_DETECTION_PROMINENCE_AUTO: str,
    ID_FEATURES_DETECTION_PROMINENCE_VALUE: str,
    ID_FEATURES_DETECTION_DISTANCE: str,
    ID_FEATURES_DETECTION_RELATIVE_THRESHOLD: str,
    ID_FEATURES_DETECTION_NOISE_SENSITIVITY: str,
    ID_FEATURES_DETECTION_MAX_PEAKS: str,
    ID_FEATURES_ADJUSTMENT_WINDOW: str,
    ID_FEATURES_ADJUSTMENT_BASELINE: str,
    OPTIONS_FEATURES_ADJUSTMENT_BASELINE: list[dict[str, str]],
    ID_FEATURES_ADJUSTMENT_QUALITY: str,
    ID_FEATURES_ADJUSTMENT_MERGE_DISTANCE: str,
    ID_FEATURES_ADJUSTMENT_OVERLAP_FACTOR: str,
    ID_FEATURES_RETAINED_SORT_CRITERION: str,
    OPTIONS_FEATURES_RETAINED_SORT_CRITERION: list[dict[str, str]],
    ID_FEATURES_RETAINED_NB_PEAKS: str,
) -> dbc.Container:
    return dbc.Container(
        [
            dbc.Card(
                [
                    dbc.CardHeader(html.H5("Détection des pics"), className="mb-0"),
                    dbc.CardBody(
                        [
                            row_with_text_and_switch_and_slider(
                                text="Proéminence minimale (locale)",
                                switch_id=ID_FEATURES_DETECTION_PROMINENCE_AUTO,
                                switch_label="Auto",
                                switch_value=True,
                                slider_id=ID_FEATURES_DETECTION_PROMINENCE_VALUE,
                                slider_min=0.01,
                                slider_max=0.99,
                                slider_value=0.1,
                                slider_marks=[0.01, 0.25, 0.5, 0.75, 0.99],
                                className="g-1 mb-2",
                            ),
                            row_with_text_and_slider(
                                text="Distance minimale entre pics (cm⁻¹)",
                                slider_id=ID_FEATURES_DETECTION_DISTANCE,
                                slider_min=1,
                                slider_max=30,
                                slider_value=6,
                                slider_marks=[1, 10, 20, 30],
                                className="g-1 mb-2",
                            ),
                            row_with_text_and_slider(
                                text="Seuil relatif minimal",
                                slider_id=ID_FEATURES_DETECTION_RELATIVE_THRESHOLD,
                                slider_min=0,
                                slider_max=0.5,
                                slider_value=0.02,
                                slider_marks=[0, 0.1, 0.2, 0.3, 0.4, 0.5],
                                className="g-1 mb-2",
                            ),
                            row_with_text_and_slider(
                                text="Sensibilité au bruit",
                                slider_id=ID_FEATURES_DETECTION_NOISE_SENSITIVITY,
                                slider_min=0,
                                slider_max=5,
                                slider_value=2,
                                slider_marks=[0, 1, 2, 3, 4, 5],
                                className="g-1 mb-2",
                            ),
                            row_with_text_and_slider(
                                text="Nombre maximal de pics",
                                slider_id=ID_FEATURES_DETECTION_MAX_PEAKS,
                                slider_min=1,
                                slider_max=200,
                                slider_step=1,
                                slider_marks=[1, 50, 100, 150, 200],
                                slider_value=80,
                                className="g-1",
                            ),
                        ]
                    ),
                ],
                className="mt-2",
            ),
            dbc.Card(
                [
                    dbc.CardHeader(html.H5("Ajustement des pics"), className="mb-0"),
                    dbc.CardBody(
                        [
                            row_with_text_and_slider(
                                text="Fenêtre (cm⁻¹)",
                                slider_id=ID_FEATURES_ADJUSTMENT_WINDOW,
                                slider_min=0,
                                slider_max=50,
                                slider_marks=[0, 10, 20, 30, 40, 50],
                                slider_value=12,
                                className="g-1 mb-2",
                            ),
                            row_with_text_and_select(
                                text="Ligne de base",
                                select_id=ID_FEATURES_ADJUSTMENT_BASELINE,
                                options=OPTIONS_FEATURES_ADJUSTMENT_BASELINE,
                                default_value="linear",
                                className="mb-2",
                            ),
                            row_with_text_and_slider(
                                text="Qualité minimale (R²)",
                                slider_id=ID_FEATURES_ADJUSTMENT_QUALITY,
                                slider_min=0.01,
                                slider_max=0.99,
                                slider_marks=[0.01, 0.25, 0.5, 0.75, 0.99],
                                slider_value=0.85,
                                className="mb-2 g-1",
                            ),
                            row_with_text_and_slider(
                                text="Fusion des pics proches (cm⁻¹)",
                                slider_id=ID_FEATURES_ADJUSTMENT_MERGE_DISTANCE,
                                slider_min=1,
                                slider_max=20,
                                slider_value=4,
                                className="mb-2 g-1",
                            ),
                            row_with_text_and_slider(
                                text="Facteur de recouvrement",
                                slider_id=ID_FEATURES_ADJUSTMENT_OVERLAP_FACTOR,
                                slider_min=0.01,
                                slider_max=1.0,
                                slider_value=0.75,
                                className="g-1",
                            ),
                        ]
                    ),
                ],
                className="mt-2 mb-2",
            ),
            dbc.Card(
                [
                    dbc.CardHeader(html.H5("Pics retenus"), className="mb-0"),
                    dbc.CardBody(
                        [
                            row_with_text_and_select(
                                text="Critère de tri",
                                select_id=ID_FEATURES_RETAINED_SORT_CRITERION,
                                options=OPTIONS_FEATURES_RETAINED_SORT_CRITERION,
                                default_value="area",
                                className="mb-2",
                            ),
                            row_with_text_and_slider(
                                text="Nombre maximal de pics",
                                slider_id=ID_FEATURES_RETAINED_NB_PEAKS,
                                slider_min=1,
                                slider_max=30,
                                slider_step=1,
                                slider_marks=[1, 5, 10, 15, 20, 25, 30],
                                slider_value=10,
                                className="mb-2 g-1",
                            ),
                        ]
                    ),
                ],
                className="mt-2 mb-2",
            ),
        ],
        fluid=True,
    )
