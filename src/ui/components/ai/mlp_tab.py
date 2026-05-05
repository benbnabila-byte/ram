import dash_bootstrap_components as dbc
from dash import html

from ui.components.layout_chunks import (
    row_with_text_and_select,
    row_with_text_and_slider,
    row_with_text_and_switch,
)


def mlp_tab(
    ID_MLP_HIDDEN_DIMS: str,  # tuple[int]
    OPTIONS_MLP_HIDDEN_DIMS: list[dict[str, str]],
    ID_MLP_ACTIVATION: str,  # str
    OPTIONS_MLP_ACTIVATION: list[dict[str, str]],
    ID_MLP_ALPHA: str,  # float
    ID_MLP_LEARNING_RATE: str,  # float
    ID_MLP_MAX_ITER: str,  # int
    ID_MLP_BATCH_SIZE: str,  # int | str
    ID_MLP_EARLY_STOPPING: str,  # bool
    ID_MLP_VALIDATION_FRACTION: str,  # float
):
    return dbc.Container(
        [
            html.H4("Réseau de neurones multicouche", className="mb-3 mt-3"),
            row_with_text_and_select(
                text="Dimensions des couches cachées",
                select_id=ID_MLP_HIDDEN_DIMS,
                options=OPTIONS_MLP_HIDDEN_DIMS,
                default_value="(512, 256, 128)",
                className="g-1 mb-2 mt-2",
            ),
            row_with_text_and_select(
                text="Fonction d'activation",
                select_id=ID_MLP_ACTIVATION,
                options=OPTIONS_MLP_ACTIVATION,
                default_value="relu",
                className="g-1 mb-2",
            ),
            row_with_text_and_slider(
                text="Régularisation L2 (α)",
                slider_id=ID_MLP_ALPHA,
                slider_min=1e-6,
                slider_step=1e-6,
                slider_marks=[1e-6, 1e-3, 1e-2],
                slider_max=1e-2,
                slider_value=1e-4,
                className="g-1 mb-2",
            ),
            row_with_text_and_slider(
                text="Taux d'apprentissage initial",
                slider_id=ID_MLP_LEARNING_RATE,
                slider_min=1e-5,
                slider_step=1e-5,
                slider_marks=[1e-5, 1e-3, 1e-2],
                slider_max=1e-2,
                slider_value=1e-3,
                className="g-1 mb-2",
            ),
            row_with_text_and_slider(
                text="Nombre maximal d'itérations",
                slider_id=ID_MLP_MAX_ITER,
                slider_min=50,
                slider_max=500,
                slider_step=1,
                slider_value=200,
                slider_marks=[50, 100, 200, 300, 400, 500],
                className="g-1 mb-2",
            ),
            row_with_text_and_slider(
                text="Taille des lots",
                slider_id=ID_MLP_BATCH_SIZE,
                slider_min=16,
                slider_max=256,
                slider_step=1,
                slider_value=64,
                slider_marks=[16, 32, 64, 128, 256],
                className="g-1 mb-2",
            ),
            row_with_text_and_switch(
                text="Arrêt anticipé",
                switch_id=ID_MLP_EARLY_STOPPING,
                switch_value=True,
                className="g-1 mb-2",
            ),
            row_with_text_and_slider(
                text="Fraction de validation",
                slider_id=ID_MLP_VALIDATION_FRACTION,
                slider_min=0.05,
                slider_max=0.4,
                slider_value=0.1,
                slider_marks=[0.05, 0.1, 0.2, 0.3, 0.4],
                className="g-1 mb-2",
            ),
        ],
        fluid=True,
    )
