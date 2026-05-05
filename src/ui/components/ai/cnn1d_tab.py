import dash_bootstrap_components as dbc
from dash import html

from ui.components.layout_chunks import (
    row_with_text_and_select,
    row_with_text_and_slider,
)
from ui.helpers.training_helper import powers_of_two_in_range


def cnn1d_tab(
    ID_CNN1D_NUM_EPOCHS: str,  # int
    ID_CNN1D_BATCH_SIZE: str,  # int
    ID_CNN1D_LEARNING_RATE: str,  # float
    ID_CNN1D_DEVICE: str,  # str
    OPTIONS_DEVICE: list[dict[str, str]],
    MAX_BATCH_SIZE: int = 128,
):
    return dbc.Container(
        [
            html.H4("Réseau de neurones convolutifs 1D", className="mb-3 mt-3"),
            row_with_text_and_slider(
                text="Cycles d'apprentissage",
                slider_id=ID_CNN1D_NUM_EPOCHS,
                slider_min=1,
                slider_max=200,
                slider_step=1,
                slider_value=30,
                slider_marks=[1, 50, 100, 150, 200],
                className="g-1 mb-2 mt-2",
            ),
            row_with_text_and_slider(
                text="Taille des lots",
                slider_id=ID_CNN1D_BATCH_SIZE,
                slider_min=8,
                slider_max=MAX_BATCH_SIZE,
                slider_step=1,
                slider_value=64,
                slider_marks=powers_of_two_in_range(8, MAX_BATCH_SIZE),
                className="g-1 mb-2 mt-2",
            ),
            row_with_text_and_slider(
                text="Taux d'apprentissage",
                slider_id=ID_CNN1D_LEARNING_RATE,
                slider_min=1e-5,
                slider_step=1e-5,
                slider_marks=[1e-5, 1e-3, 1e-2],
                slider_max=1e-2,
                slider_value=1e-3,
                className="g-1 mb-2",
            ),
            row_with_text_and_select(
                text="Périphérique de calcul",
                select_id=ID_CNN1D_DEVICE,
                options=OPTIONS_DEVICE,
                default_value="auto",
                className="g-1",
            ),
        ],
        fluid=True,
    )
