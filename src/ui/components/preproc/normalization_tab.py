import dash_bootstrap_components as dbc

from ui.components.layout_chunks import row_with_text_and_select


def normalization_tab(
    ID_NORMALIZATION_METHOD: str,
    OPTIONS_NORMALIZATION_METHOD: list[dict[str, str]],
) -> dbc.Container:
    return dbc.Container(
        [
            row_with_text_and_select(
                text="Méthode",
                select_id=ID_NORMALIZATION_METHOD,
                options=OPTIONS_NORMALIZATION_METHOD,
                default_value="minmax",
                className="mt-2",
            ),
        ],
        fluid=True,
    )
