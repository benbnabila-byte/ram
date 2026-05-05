import dash_bootstrap_components as dbc
from dash import html

from ui.components.layout_chunks import (
    row_with_text_and_slider,
    row_with_text_and_switch,
)


def elasticnet_tab(
    ID_ELASTIC_NET_USE_PCA: str,  # bool
    ID_ELASTIC_NET_N_COMPONENTS: str,  # int
    ID_ELASTIC_NET_ALPHA: str,  # float
    ID_ELASTIC_NET_L1_RATIO: str,  # float
):
    return dbc.Container(
        [
            html.H4("Réseau élastique", className="mb-3 mt-3"),
            row_with_text_and_switch(
                text="Activer la réduction PCA",
                switch_id=ID_ELASTIC_NET_USE_PCA,
                switch_value=False,
                className="g-1 mb-2 mt-2",
            ),
            row_with_text_and_slider(
                text="Nombre de composantes PCA",
                slider_id=ID_ELASTIC_NET_N_COMPONENTS,
                slider_min=2,
                slider_max=300,
                slider_step=1,
                slider_value=50,
                slider_marks=[2, 25, 50, 100, 200, 300],
                className="g-1 mb-2 mt-2",
            ),
            row_with_text_and_slider(
                text="Force de régularisation (α)",
                slider_id=ID_ELASTIC_NET_ALPHA,
                slider_min=0.001,
                slider_max=100.0,
                slider_value=1.0,
                slider_marks=[1e-1, 10, 100],
                className="g-1 mb-2",
            ),
            row_with_text_and_slider(
                text="Ratio L1",
                slider_id=ID_ELASTIC_NET_L1_RATIO,
                slider_min=0.0,
                slider_max=1.0,
                slider_value=0.5,
                className="g-1 mb-2",
            ),
        ],
        fluid=True,
    )
