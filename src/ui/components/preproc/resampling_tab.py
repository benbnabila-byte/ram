import dash_bootstrap_components as dbc
from dash import html

from ui.components.layout_chunks import row_with_text_and_select


def resampling_tab(
    ID_RESAMPLING_MODE: str,
    OPTIONS_RESAMPLING_MODE: list[dict[str, str]],
    ID_RESAMPLING_PARAMETER_CONTAINER: str,
    ID_RESAMPLING_KIND: str,
    OPTIONS_RESAMPLING_METHOD: list[dict[str, str]],
) -> dbc.Container:
    return dbc.Container(
        [
            dbc.RadioItems(
                id=ID_RESAMPLING_MODE,
                options=OPTIONS_RESAMPLING_MODE,
                value="n_points",
                inline=False,
                className="mt-3 mb-3",
            ),
            html.Div(id=ID_RESAMPLING_PARAMETER_CONTAINER),
            row_with_text_and_select(
                text="Type d'interpolation",
                select_id=ID_RESAMPLING_KIND,
                options=OPTIONS_RESAMPLING_METHOD,
                default_value="linear",
                className="mt-3",
            ),
        ],
        className="mt-3",
    )
