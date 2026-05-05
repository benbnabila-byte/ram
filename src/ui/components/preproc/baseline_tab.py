import dash_bootstrap_components as dbc
import numpy as np
from dash import dcc, html

from ui.components.layout_chunks import row_with_text_and_select, row_with_text_and_slider

min_lam, max_lam = 1e4, 1e8


def baseline_linear_to_log(x, val_min=min_lam, val_max=max_lam):
    """Convertit x ∈ [0,1] → log-scale entre val_min et val_max, sans overflow"""
    return np.exp(np.log(val_min) + x * (np.log(val_max) - np.log(val_min)))


def baseline_log_to_linear(y, val_min=min_lam, val_max=max_lam):
    """
    Convertit une valeur y ∈ [val_min, val_max] en valeur normalisée x ∈ [0,1] sur une échelle logarithmique.
    Stable pour des très grands ou très petits écarts.
    """
    y = np.asarray(y)
    return float((np.log(y) - np.log(val_min)) / (np.log(val_max) - np.log(val_min)))


def baseline_tab(
    ID_BASELINE_METHOD: str,
    OPTIONS_BASELINE_METHOD: list[dict[str, str]],
    ID_BASELINE_LAM: str,
    ID_BASELINE_LAM_TOOLTIP: str,
    ID_BASELINE_P: str,
    ID_BASELINE_P_TOOLTIP: str,
    ID_BASELINE_NITER: str,
) -> dbc.Container:

    return dbc.Container(
        [
            row_with_text_and_select(
                text="Méthode",
                select_id=ID_BASELINE_METHOD,
                options=OPTIONS_BASELINE_METHOD,
                default_value="als",
                className="mt-3 mb-2",
            ),
            dbc.Row(
                [
                    dbc.Col(
                        dbc.InputGroup(
                            [
                                dbc.InputGroupText("Lissage"),
                            ]
                        ),
                        width="auto",
                        className="me-3",
                    ),
                    dbc.Col(
                        dcc.Slider(
                            id=ID_BASELINE_LAM,
                            min=0.0,
                            max=1.0,
                            step=0.001,
                            value=baseline_log_to_linear(1e6, min_lam, max_lam),
                            marks={
                                0: f"{min_lam:.0e}",
                                1: f"{max_lam:.0e}",
                                **{
                                    baseline_log_to_linear(val, min_lam, max_lam): f"{val:.0e}"
                                    for val in np.logspace(np.log10(min_lam), np.log10(max_lam), 5)
                                },
                            },
                            allow_direct_input=False,
                            updatemode="drag",
                        ),
                        width=None,
                        className="me-3",
                    ),
                    dbc.Col(
                        html.Div(id=ID_BASELINE_LAM_TOOLTIP),
                        width="auto",
                    ),
                ],
                className="mb-2 g-1",
            ),
            row_with_text_and_slider(
                text="Asymétrie (p)",
                slider_id=ID_BASELINE_P,
                slider_min=0,
                slider_max=0.05,
                slider_value=0.01,
                slider_step=0.001,
                slider_marks=[0, 0.01, 0.02, 0.03, 0.04, 0.05],
                className="g-1 mb-2",
            ),
            row_with_text_and_slider(
                text="Nombre d'itérations",
                slider_id=ID_BASELINE_NITER,
                slider_min=2,
                slider_max=100,
                slider_step=1,
                slider_value=10,
                slider_marks=[2, 25, 50, 75, 100],
                className="g-1 mb-2",
            ),
        ],
        fluid=True,
    )
