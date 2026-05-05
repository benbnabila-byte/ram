import dash_bootstrap_components as dbc
from dash import html

from ui.components.layout_chunks import (
    row_with_text_and_select,
    row_with_text_and_slider,
    row_with_text_and_switch,
)
from ui.helpers.training_helper import powers_of_two_in_range


def vae_tab(
    ID_VAE_LATENT_DIM: str,  # int
    ID_VAE_HIDDEN_DIMS: str,  # tuple[int]
    OPTIONS_VAE_HIDDEN_DIMS: list[dict[str, str]],
    ID_VAE_DROPOUT: str,  # float
    ID_VAE_BETA: str,  # float
    ID_VAE_PRETRAIN_EPOCHS: str,  # int
    ID_VAE_FINETUNE_EPOCHS: str,  # int
    ID_VAE_BATCH_SIZE: str,  # int
    ID_VAE_LR_VAE: str,  # float
    ID_VAE_LR_CLF: str,  # float
    ID_VAE_FREEZE_ENCODER: str,  # bool
    ID_VAE_DEVICE: str,  # str
    OPTIONS_DEVICE: list[dict[str, str]],
    MAX_LATENT_DIM: int = 256,
    MAX_BATCH_SIZE: int = 512,
):

    return dbc.Container(
        [
            html.H4("Auto-encodeur variationnel", className="mb-3 mt-3"),
            # -----------------------------------
            # Latent dimension
            # -----------------------------------
            row_with_text_and_slider(
                text="Taille de l'espace latent",
                slider_id=ID_VAE_LATENT_DIM,
                slider_min=8,
                slider_max=MAX_LATENT_DIM,
                slider_step=1,
                slider_value=32,
                slider_marks=powers_of_two_in_range(32, MAX_LATENT_DIM),
                className="g-1 mb-2 mt-2",
            ),
            # -----------------------------------
            # Hidden layers
            # -----------------------------------
            row_with_text_and_select(
                text="Dimensions des couches cachées",
                select_id=ID_VAE_HIDDEN_DIMS,
                options=OPTIONS_VAE_HIDDEN_DIMS,
                default_value="(512, 256)",
                className="g-1 mb-2",
            ),
            # -----------------------------------
            # Dropout
            # -----------------------------------
            row_with_text_and_slider(
                text="Taux d'abandon",
                slider_id=ID_VAE_DROPOUT,
                slider_min=0.0,
                slider_max=0.5,
                slider_value=0.2,
                className="g-1 mb-2",
            ),
            # -----------------------------------
            # Beta (KL weight)
            # -----------------------------------
            row_with_text_and_slider(
                text="Poids du terme KL (β)",
                slider_id=ID_VAE_BETA,
                slider_min=0.0,
                slider_max=2.0,
                slider_step=0.05,
                slider_value=0.3,
                slider_marks=[0, 0.5, 1, 1.5, 2],
                className="g-1 mb-2",
            ),
            # -----------------------------------
            # Pretraining epochs
            # -----------------------------------
            row_with_text_and_slider(
                text="Cycles de préentraînement",
                slider_id=ID_VAE_PRETRAIN_EPOCHS,
                slider_min=0,
                slider_max=200,
                slider_step=1,
                slider_value=100,
                slider_marks=[0, 50, 100, 150, 200],
                className="g-1 mb-2",
            ),
            # -----------------------------------
            # Finetune epochs
            # -----------------------------------
            row_with_text_and_slider(
                text="Cycles d'ajustement fin",
                slider_id=ID_VAE_FINETUNE_EPOCHS,
                slider_min=1,
                slider_max=200,
                slider_step=1,
                slider_value=80,
                slider_marks=[1, 50, 100, 150, 200],
                className="g-1 mb-2",
            ),
            # -----------------------------------
            # Batch size
            # -----------------------------------
            row_with_text_and_slider(
                text="Taille des lots",
                slider_id=ID_VAE_BATCH_SIZE,
                slider_min=32,
                slider_max=MAX_BATCH_SIZE,
                slider_step=1,
                slider_value=128,
                slider_marks=powers_of_two_in_range(32, MAX_BATCH_SIZE),
                className="g-1 mb-2",
            ),
            # -----------------------------------
            # Learning rate VAE
            # -----------------------------------
            row_with_text_and_slider(
                text="Taux d'apprentissage (VAE)",
                slider_id=ID_VAE_LR_VAE,
                slider_min=1e-5,
                slider_max=1e-2,
                slider_step=1e-5,
                slider_value=1e-3,
                className="g-1 mb-2",
            ),
            # -----------------------------------
            # Learning rate classifier
            # -----------------------------------
            row_with_text_and_slider(
                text="Taux d'apprentissage (classifieur)",
                slider_id=ID_VAE_LR_CLF,
                slider_min=1e-5,
                slider_step=1e-5,
                slider_max=1e-2,
                slider_value=5e-4,
                className="g-1 mb-2",
            ),
            # -----------------------------------
            # Freeze encoder
            # -----------------------------------
            row_with_text_and_switch(
                text="Verrouiller l'encodeur pendant l'ajustement fin",
                switch_id=ID_VAE_FREEZE_ENCODER,
                switch_value=False,
                className="g-1 mb-2",
            ),
            # -----------------------------------
            # Device
            # -----------------------------------
            row_with_text_and_select(
                text="Périphérique de calcul",
                select_id=ID_VAE_DEVICE,
                options=OPTIONS_DEVICE,
                default_value="auto",
                className="g-1",
            ),
        ],
        fluid=True,
    )
