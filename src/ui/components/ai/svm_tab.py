import dash_bootstrap_components as dbc
from dash import html

from ui.components.layout_chunks import (
    row_with_text_and_select_and_slider,
    row_with_text_and_slider,
    row_with_text_and_switch,
)
from ui.helpers.training_helper import multiples_in_range


def svm_tab(
    ID_SVM_USE_PCA: str,  # bool
    ID_SVM_N_COMPONENTS: str,  # int
    ID_SVM_C: str,  # float
    ID_SVM_GAMMA_TYPE: str,  # str
    OPTIONS_SVM_GAMMA: list[dict[str, str]],
    ID_SVM_GAMMA_VALUE: str,  # float
    MAX_SVM_N_PCA_COMPONENTS: int = 200,
):
    return dbc.Container(
        [
            html.H4("Machine à vecteurs de support", className="mb-3 mt-3"),
            row_with_text_and_switch(
                text="Activer la réduction PCA",
                switch_id=ID_SVM_USE_PCA,
                switch_value=False,
                className="g-1 mb-2 mt-2",
            ),
            row_with_text_and_slider(
                text="Composantes PCA",
                slider_id=ID_SVM_N_COMPONENTS,
                slider_min=1,
                slider_max=MAX_SVM_N_PCA_COMPONENTS,
                slider_step=1,
                slider_value=100,
                slider_marks=[1] + multiples_in_range(50, MAX_SVM_N_PCA_COMPONENTS, 50),
                className="g-1 mb-2 mt-2",
            ),
            row_with_text_and_slider(
                text="Force de régularisation (C)",
                slider_id=ID_SVM_C,
                slider_min=1e-3,
                slider_max=100,
                slider_value=10,
                slider_marks=[1e-1, 10, 25, 50, 75, 100],
                className="g-1 mb-2 mt-2",
            ),
            row_with_text_and_select_and_slider(
                text="Noyau RBF (γ)",
                select_id=ID_SVM_GAMMA_TYPE,
                select_options=OPTIONS_SVM_GAMMA,
                select_value="scale",
                slider_id=ID_SVM_GAMMA_VALUE,
                slider_min=1e-4,
                slider_max=1,
                slider_value=0.1,
                className="g-1 mb-2 mt-2",
            ),
        ],
        fluid=True,
    )
