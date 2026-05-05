import dash_bootstrap_components as dbc
from dash import html

from ui.components.layout_chunks import (
    row_with_text_and_select,
    row_with_text_and_slider,
)
from ui.helpers.training_helper import powers_of_two_in_range


def mlp_dropout_tab(
    ID_MLP_DROPOUT_HIDDEN_DIMS: str,  # tuple[int]
    OPTIONS_MLP_DROPOUT_HIDDEN_DIMS: list[dict[str, str]],
    ID_MLP_DROPOUT_DROPOUT: str,  # float
    ID_MLP_DROPOUT_EPOCHS: str,  # int
    ID_MLP_DROPOUT_BATCH_SIZE: str,  # int
    ID_MLP_DROPOUT_LEARNING_RATE: str,  # float
    ID_MLP_DROPOUT_DEVICE: str,  # str
    OPTIONS_DEVICE: list[dict[str, str]],
    MAX_BATCH_SIZE: int = 512,
):
    return dbc.Container(
        [
            html.H4("Réseau de neurones multicouche (avec élagage)", className="mb-3 mt-3"),
            row_with_text_and_select(
                text="Dimensions des couches cachées",
                select_id=ID_MLP_DROPOUT_HIDDEN_DIMS,
                options=OPTIONS_MLP_DROPOUT_HIDDEN_DIMS,
                default_value="(512, 256, 128)",
                className="g-1 mb-2 mt-2",
            ),
            row_with_text_and_slider(
                text="Taux d'abandon",
                slider_id=ID_MLP_DROPOUT_DROPOUT,
                slider_min=0.0,
                slider_max=0.7,
                slider_value=0.3,
                slider_marks=[0.0, 0.15, 0.35, 0.55, 0.7],
                className="g-1 mb-2",
            ),
            row_with_text_and_slider(
                text="Cycles d'entraînement",
                slider_id=ID_MLP_DROPOUT_EPOCHS,
                slider_min=1,
                slider_max=300,
                slider_step=1,
                slider_value=120,
                slider_marks=[1, 50, 100, 150, 200, 250, 300],
                className="g-1 mb-2",
            ),
            row_with_text_and_slider(
                text="Taille des lots",
                slider_id=ID_MLP_DROPOUT_BATCH_SIZE,
                slider_min=16,
                slider_max=MAX_BATCH_SIZE,
                slider_step=1,
                slider_value=128,
                slider_marks=powers_of_two_in_range(32, MAX_BATCH_SIZE),
                className="g-1 mb-2",
            ),
            row_with_text_and_slider(
                text="Taux d'apprentissage",
                slider_id=ID_MLP_DROPOUT_LEARNING_RATE,
                slider_min=1e-5,
                slider_step=1e-5,
                slider_marks=[1e-5, 1e-3, 1e-2],
                slider_max=1e-2,
                slider_value=1e-3,
                className="g-1 mb-2",
            ),
            row_with_text_and_select(
                text="Périphérique de calcul",
                select_id=ID_MLP_DROPOUT_DEVICE,
                options=OPTIONS_DEVICE,
                default_value="auto",
                className="g-1",
            ),
        ],
        fluid=True,
    )
