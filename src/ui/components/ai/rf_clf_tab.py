import dash_bootstrap_components as dbc
from dash import html

from ui.components.layout_chunks import (
    row_with_text_and_slider,
    row_with_text_and_slider_and_switch,
    row_with_text_and_switch,
)


def rf_clf_tab(
    ID_RF_USE_PCA: str,  # bool
    ID_RF_N_COMPONENTS: str,  # int
    ID_RF_N_ESTIMATORS: str,  # int
    ID_RF_MAX_DEPTH_NONE: str,  # bool
    ID_RF_MAX_DEPTH_VALUE: str,  # int
):
    return dbc.Container(
        [
            html.H4("Forêt aléatoire (classification)", className="mb-3 mt-3"),
            row_with_text_and_switch(
                text="Activer la réduction PCA",
                switch_id=ID_RF_USE_PCA,
                switch_value=False,
                className="g-1 mb-2 mt-2",
            ),
            row_with_text_and_slider(
                text="Nombre de composantes PCA",
                slider_id=ID_RF_N_COMPONENTS,
                slider_min=2,
                slider_max=300,
                slider_step=1,
                slider_value=100,
                slider_marks=[2, 50, 100, 150, 200, 250, 300],
                className="g-1 mb-2",
            ),
            row_with_text_and_slider(
                text="Nombre d'arbres",
                slider_id=ID_RF_N_ESTIMATORS,
                slider_min=10,
                slider_max=1000,
                slider_step=10,
                slider_value=300,
                slider_marks=[10, 100, 300, 500, 700, 1000],
                className="g-1 mb-2",
            ),
            row_with_text_and_slider_and_switch(
                text="Profondeur maximale",
                switch_id=ID_RF_MAX_DEPTH_NONE,
                switch_label="Aucune",
                switch_value=True,
                slider_id=ID_RF_MAX_DEPTH_VALUE,
                slider_min=1,
                slider_max=50,
                slider_step=1,
                slider_value=10,
                slider_marks=[1, 5, 10, 20, 30, 40, 50],
                className="g-1 mb-2",
            ),
        ],
        fluid=True,
    )
