import dash_bootstrap_components as dbc
from dash import html

from ui.components.layout_chunks import (
    row_with_text_and_slider,
    row_with_text_and_slider_and_switch,
    row_with_text_and_switch,
)


def gbdt_reg_tab(
    ID_GB_REG_USE_PCA: str,  # bool
    ID_GB_REG_N_COMPONENTS: str,  # int
    ID_GB_REG_N_ESTIMATORS: str,  # int
    ID_GB_REG_LEARNING_RATE: str,  # float
    ID_GB_REG_MAX_DEPTH_NONE: str,  # bool
    ID_GB_REG_MAX_DEPTH_VALUE: str,  # int
    ID_GB_REG_SUBSAMPLE: str,  # float
):
    return dbc.Container(
        [
            html.H4(
                "Arbres de décision amplifiés par gradient (régression)",
                className="mb-3 mt-3",
            ),
            row_with_text_and_switch(
                text="Activer la réduction PCA",
                switch_id=ID_GB_REG_USE_PCA,
                switch_value=False,
                className="g-1 mb-2 mt-2",
            ),
            row_with_text_and_slider(
                text="Nombre de composantes PCA",
                slider_id=ID_GB_REG_N_COMPONENTS,
                slider_min=2,
                slider_max=300,
                slider_step=1,
                slider_value=50,
                slider_marks=[2, 25, 50, 100, 200, 300],
                className="g-1 mb-2 mt-2",
            ),
            row_with_text_and_slider(
                text="Nombre d'estimateurs",
                slider_id=ID_GB_REG_N_ESTIMATORS,
                slider_min=10,
                slider_max=500,
                slider_step=10,
                slider_value=100,
                slider_marks=[10, 50, 100, 200, 500],
                className="g-1 mb-2",
            ),
            row_with_text_and_slider(
                text="Taux d'apprentissage",
                slider_id=ID_GB_REG_LEARNING_RATE,
                slider_min=0.01,
                slider_max=0.5,
                slider_step=0.01,
                slider_value=0.1,
                slider_marks=[0.01, 0.1, 0.2, 0.3, 0.5],
                className="g-1 mb-2",
            ),
            row_with_text_and_slider_and_switch(
                text="Profondeur maximale",
                switch_id=ID_GB_REG_MAX_DEPTH_NONE,
                switch_label="Aucune",
                switch_value=False,
                slider_id=ID_GB_REG_MAX_DEPTH_VALUE,
                slider_min=1,
                slider_max=10,
                slider_step=1,
                slider_value=3,
                slider_marks=[1, 2, 3, 5, 7, 10],
                className="g-1 mb-2",
            ),
            row_with_text_and_slider(
                text="Sous-échantillonnage",
                slider_id=ID_GB_REG_SUBSAMPLE,
                slider_min=0.1,
                slider_max=1.0,
                slider_step=0.05,
                slider_value=1.0,
                slider_marks=[0.1, 0.25, 0.5, 0.75, 1.0],
                className="g-1 mb-2",
            ),
        ],
        fluid=True,
    )
