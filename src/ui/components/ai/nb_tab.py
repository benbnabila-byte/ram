import dash_bootstrap_components as dbc
from dash import html

from ui.components.layout_chunks import (
    row_with_text_and_select,
    row_with_text_and_slider,
    row_with_text_and_switch,
)


def nb_tab(
    ID_NB_USE_PCA: str,  # bool
    ID_NB_N_COMPONENTS: str,  # int
    ID_NB_VAR_SMOOTHING: str,  # float
    ID_NB_PRIORS_MODE: str,  # str
    OPTIONS_NB_PRIORS_MODE: list[dict[str, str]],
):
    return dbc.Container(
        [
            html.H4("Bayes naïf gaussien", className="mb-3 mt-3"),
            row_with_text_and_switch(
                text="Activer la réduction PCA",
                switch_id=ID_NB_USE_PCA,
                switch_value=False,
                className="g-1 mb-2 mt-2",
            ),
            row_with_text_and_slider(
                text="Nombre de composantes PCA",
                slider_id=ID_NB_N_COMPONENTS,
                slider_min=2,
                slider_max=300,
                slider_step=1,
                slider_value=100,
                slider_marks=[2, 50, 100, 150, 200, 250, 300],
                className="g-1 mb-2",
            ),
            # TODO Va nécessiter un slider logarithmiques (voir baseline_tab et callback associé)
            row_with_text_and_slider(
                text="Lissage des variances",
                slider_id=ID_NB_VAR_SMOOTHING,
                slider_min=1e-12,
                slider_max=1e-5,
                slider_step=1e-12,
                slider_value=1e-7,
                className="g-1 mb-2",
            ),
            row_with_text_and_select(
                text="Mode des probabilités a priori",
                select_id=ID_NB_PRIORS_MODE,
                options=OPTIONS_NB_PRIORS_MODE,
                default_value="empirical",
                className="g-1 mb-2",
            ),
        ],
        fluid=True,
    )
