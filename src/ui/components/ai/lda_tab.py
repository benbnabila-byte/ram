import dash_bootstrap_components as dbc
from dash import html

from ui.components.layout_chunks import (
    row_with_text_and_select,
    row_with_text_and_select_and_slider,
    row_with_text_and_slider,
    row_with_text_and_switch,
)


def lda_tab(
    ID_LDA_USE_PCA: str,  # bool
    ID_LDA_N_COMPONENTS: str,  # int
    ID_LDA_SOLVER: str,  # str
    OPTIONS_LDA_SOLVER: list[dict[str, str]],
    ID_LDA_SHRINKAGE_MODE: str,  # str
    OPTIONS_LDA_SHRINKAGE_MODE: list[dict[str, str]],
    ID_LDA_SHRINKAGE_VALUE: str,  # float
    ID_LDA_PRIORS_MODE: str,  # str
    OPTIONS_LDA_PRIORS_MODE: list[dict[str, str]],
):
    return dbc.Container(
        [
            html.H4("Analyse discriminante linéaire", className="mb-3 mt-3"),
            row_with_text_and_switch(
                text="Activer la réduction PCA",
                switch_id=ID_LDA_USE_PCA,
                switch_value=False,
                className="g-1 mb-2 mt-2",
            ),
            row_with_text_and_slider(
                text="Nombre de composantes PCA",
                slider_id=ID_LDA_N_COMPONENTS,
                slider_min=2,
                slider_max=300,
                slider_step=1,
                slider_value=100,
                slider_marks=[2, 50, 100, 150, 200, 250, 300],
                className="g-1 mb-2",
            ),
            row_with_text_and_select(
                text="Solveur LDA",
                select_id=ID_LDA_SOLVER,
                options=OPTIONS_LDA_SOLVER,
                default_value="svd",
                className="g-1 mb-2",
            ),
            row_with_text_and_select_and_slider(
                text="Shrinkage",
                select_id=ID_LDA_SHRINKAGE_MODE,
                select_options=OPTIONS_LDA_SHRINKAGE_MODE,
                select_value="none",
                slider_id=ID_LDA_SHRINKAGE_VALUE,
                slider_min=0.0,
                slider_max=1.0,
                slider_value=0.1,
                className="g-1 mb-2",
            ),
            row_with_text_and_select(
                text="Mode des probabilités a priori",
                select_id=ID_LDA_PRIORS_MODE,
                options=OPTIONS_LDA_PRIORS_MODE,
                default_value="empirical",
                className="g-1 mb-2",
            ),
        ],
        fluid=True,
    )
