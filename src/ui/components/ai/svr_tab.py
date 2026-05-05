import dash_bootstrap_components as dbc
from dash import html

from ui.components.layout_chunks import (
    row_with_text_and_select,
    row_with_text_and_select_and_slider,
    row_with_text_and_slider,
    row_with_text_and_switch,
)


def svr_tab(
    ID_SVR_USE_PCA: str,  # bool
    ID_SVR_N_COMPONENTS: str,  # int
    ID_SVR_C: str,  # float
    ID_SVR_GAMMA_TYPE: str,  # str
    OPTIONS_SVR_GAMMA: list[dict[str, str]],
    ID_SVR_GAMMA_VALUE: str,  # float
    ID_SVR_EPSILON: str,  # float
    ID_SVR_KERNEL: str,  # str
    OPTIONS_SVR_KERNEL: list[dict[str, str]],
):
    return dbc.Container(
        [
            html.H4("Régression par vecteurs de support", className="mb-3 mt-3"),
            row_with_text_and_switch(
                text="Activer la réduction PCA",
                switch_id=ID_SVR_USE_PCA,
                switch_value=False,
                className="g-1 mb-2 mt-2",
            ),
            row_with_text_and_slider(
                text="Nombre de composantes PCA",
                slider_id=ID_SVR_N_COMPONENTS,
                slider_min=2,
                slider_max=200,
                slider_step=1,
                slider_value=30,
                slider_marks=[2, 10, 30, 50, 100, 200],
                className="g-1 mb-2 mt-2",
            ),
            row_with_text_and_slider(
                text="Force de régularisation (C)",
                slider_id=ID_SVR_C,
                slider_min=1e-3,
                slider_max=100,
                slider_value=10,
                slider_marks=[1e-1, 10, 100],
                className="g-1 mb-2 mt-2",
            ),
            row_with_text_and_select_and_slider(
                text="Noyau RBF (γ)",
                select_id=ID_SVR_GAMMA_TYPE,
                select_options=OPTIONS_SVR_GAMMA,
                select_value="scale",
                slider_id=ID_SVR_GAMMA_VALUE,
                slider_min=1e-4,
                slider_max=1,
                slider_step=1e-4,
                slider_marks=[1e-4, 0.25, 0.5, 0.75, 1.0],
                slider_value=0.1,
                className="g-1 mb-2 mt-2",
            ),
            row_with_text_and_slider(
                text="Tolérance d'erreur (ε)",
                slider_id=ID_SVR_EPSILON,
                slider_min=0.001,
                slider_step=0.001,
                slider_marks=[0.001, 0.25, 0.5, 0.75, 1.0],
                slider_max=1.0,
                slider_value=0.1,
                className="g-1 mb-2",
            ),
            row_with_text_and_select(
                text="Noyau",
                select_id=ID_SVR_KERNEL,
                options=OPTIONS_SVR_KERNEL,
                default_value="rbf",
                className="g-1 mb-2",
            ),
        ],
        fluid=True,
    )
