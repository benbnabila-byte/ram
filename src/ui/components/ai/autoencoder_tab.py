import dash_bootstrap_components as dbc
from dash import html

from ui.components.layout_chunks import (
    row_with_text_and_select,
    row_with_text_and_slider,
    row_with_text_and_switch,
)
from ui.helpers.training_helper import powers_of_two_in_range


def autoencoder_tab(
    ID_AUTOENCODER_LATENT_DIM: str,  # int
    ID_AUTOENCODER_HIDDEN_DIMS: str,  # tuple[int]
    OPTIONS_AUTOENCODER_HIDDEN_DIMS: list[dict[str, str]],
    ID_AUTOENCODER_DROPOUT: str,  # float
    ID_AUTOENCODER_PRETRAIN_EPOCHS: str,  # int
    ID_AUTOENCODER_FINETUNE_EPOCHS: str,  # int
    ID_AUTOENCODER_BATCH_SIZE: str,  # int
    ID_AUTOENCODER_LEARNING_RATE_AE: str,  # float
    ID_AUTOENCODER_LEARNING_RATE_CLF: str,  # float
    ID_AUTOENCODER_FREEZE_ENCODER: str,  # bool
    ID_AUTOENCODER_DEVICE: str,  # str
    OPTIONS_DEVICE: list[dict[str, str]],
    MAX_LATENT_DIM: int = 256,
    MAX_BATCH_SIZE: int = 512,
):
    return dbc.Container(
        [
            html.H4("Auto-encodeur", className="mb-3 mt-3"),
            row_with_text_and_slider(
                text="Taille de l'espace latent",
                slider_id=ID_AUTOENCODER_LATENT_DIM,
                slider_min=8,
                slider_max=MAX_LATENT_DIM,
                slider_step=1,
                slider_value=64,
                slider_marks=powers_of_two_in_range(32, MAX_LATENT_DIM),
                className="g-1 mb-2 mt-2",
            ),
            row_with_text_and_select(
                text="Dimensions des couches cachées",
                select_id=ID_AUTOENCODER_HIDDEN_DIMS,
                options=OPTIONS_AUTOENCODER_HIDDEN_DIMS,
                default_value="(128, 64)",
                className="g-1 mb-2",
            ),
            row_with_text_and_slider(
                text="Taux d'abandon",
                slider_id=ID_AUTOENCODER_DROPOUT,
                slider_min=0.0,
                slider_max=0.99,
                slider_value=0.2,
                slider_marks=[0.0, 0.25, 0.5, 0.75, 0.99],
                className="g-1 mb-2",
            ),
            row_with_text_and_slider(
                text="Cycles de préentraînement",
                slider_id=ID_AUTOENCODER_PRETRAIN_EPOCHS,
                slider_min=0,
                slider_max=300,
                slider_step=1,
                slider_value=80,
                slider_marks=[0, 50, 100, 150, 200, 250, 300],
                className="g-1 mb-2",
            ),
            row_with_text_and_slider(
                text="Cycles d'ajustement fin",
                slider_id=ID_AUTOENCODER_FINETUNE_EPOCHS,
                slider_min=1,
                slider_max=200,
                slider_step=1,
                slider_value=80,
                slider_marks=[1, 50, 100, 150, 200],
                className="g-1 mb-2",
            ),
            row_with_text_and_slider(
                text="Taille des lots",
                slider_id=ID_AUTOENCODER_BATCH_SIZE,
                slider_min=32,
                slider_max=MAX_BATCH_SIZE,
                slider_step=1,
                slider_value=128,
                slider_marks=powers_of_two_in_range(32, MAX_BATCH_SIZE),
                className="g-1 mb-2",
            ),
            row_with_text_and_slider(
                text="Taux d'apprentissage (AE)",
                slider_id=ID_AUTOENCODER_LEARNING_RATE_AE,
                slider_min=1e-5,
                slider_max=1e-2,
                slider_step=1e-5,
                slider_value=1e-3,
                className="g-1 mb-2",
            ),
            row_with_text_and_slider(
                text="Taux d'apprentissage (CLF)",
                slider_id=ID_AUTOENCODER_LEARNING_RATE_CLF,
                slider_min=1e-5,
                slider_max=1e-2,
                slider_step=1e-5,
                slider_value=5e-4,
                className="g-1 mb-2",
            ),
            row_with_text_and_switch(
                text="Verrouiller l'encodeur pendant l'ajustement fin",
                switch_id=ID_AUTOENCODER_FREEZE_ENCODER,
                switch_value=False,
                className="g-1 mb-2",
            ),
            row_with_text_and_select(
                text="Périphérique de calcul",
                select_id=ID_AUTOENCODER_DEVICE,
                options=OPTIONS_DEVICE,
                default_value="auto",
                className="g-1",
            ),
        ],
        fluid=True,
    )
