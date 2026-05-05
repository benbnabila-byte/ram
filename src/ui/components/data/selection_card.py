import dash_bootstrap_components as dbc
from dash import dcc, html
from dash.dash_table import DataTable

from ui.helpers.global_helper import get_unique_string


def selection_card(
    ID_TABLE: str,
    ID_COUNTER: str,
    buttons_on: bool,
    link_next_page: str = "/",
    ID_SELECT_ALL_BTN: str = get_unique_string(),
    ID_CHECK_HIGHLIGHTED_BTN: str = get_unique_string(),
    ID_INVERT_BTN: str = get_unique_string(),
    ID_REMOVE_BTN: str = get_unique_string(),
    ID_CLEAR_BTN: str = get_unique_string(),
    ID_CONFIRM_BTN: str = get_unique_string(),
    ID_NEXT_PAGE: str = get_unique_string(),
    ID_NEXT_LINK: str = get_unique_string(),
    ID_UNLOCK_BTN: str = get_unique_string(),
) -> dbc.Card:
    if buttons_on:
        required_ids = [
            ID_SELECT_ALL_BTN,
            ID_CHECK_HIGHLIGHTED_BTN,
            ID_INVERT_BTN,
            ID_REMOVE_BTN,
            ID_CLEAR_BTN,
            ID_CONFIRM_BTN,
            ID_NEXT_PAGE,
            ID_NEXT_LINK,
        ]
        if any(x is None for x in required_ids):
            raise ValueError("Tous les IDs de boutons doivent être fournis quand buttons_on=True")
        rows_selectable = "multi"
    else:
        rows_selectable = None
    table = DataTable(  # type: ignore[operator]
        id=ID_TABLE,
        columns=[
            {"name": "Nom", "id": "name"},
            {"name": "Dataset", "id": "dataset"},
            {"name": "Source", "id": "source"},
            {"name": "État", "id": "state"},
            {"name": "Espèce 1", "id": "species_1"},
            {"name": "Conc. 1 (g/L)", "id": "concentration_1"},
            {"name": "Espèce 2", "id": "species_2"},
            {"name": "Conc. 2 (g/L)", "id": "concentration_2"},
            {"name": "Laser (mW)", "id": "laser_power_mW"},
            {"name": "Intégration (ms)", "id": "integration_ms"},
            {"name": "Mode acq.", "id": "acquisition_mode"},
            {"name": "Répétitions", "id": "n_repetitions"},
            {"name": "Aggr.", "id": "aggregation_method"},
            {"name": "Taille des groupes", "id": "aggregation_requested_group_size"},
            {"name": "Taille réelle du groupe", "id": "aggregation_group_size"},
            {"name": "Index du groupe", "id": "aggregation_group_index"},
        ],
        data=[],
        row_selectable=rows_selectable,
        selected_rows=[],
        page_action="none",
        style_table={
            "height": "380px",
            "overflowY": "auto",
            "overflowX": "auto",
        },
        style_cell={
            "padding": "10px",
            "fontSize": "14px",
            "whiteSpace": "nowrap",
            "minWidth": "160px",
            "width": "160px",
            "maxWidth": "160px",
        },
        style_header={"fontWeight": "600"},
        style_cell_conditional=[
            {
                "if": {"column_id": "name"},
                "minWidth": "200px",
                "width": "200px",
                "maxWidth": "200px",
            },
            {
                "if": {"column_id": "dataset"},
                "minWidth": "180px",
                "width": "180px",
                "maxWidth": "180px",
            },
            {
                "if": {"column_id": "source"},
                "minWidth": "120px",
                "width": "120px",
                "maxWidth": "120px",
            },
            {
                "if": {"column_id": "state"},
                "minWidth": "60px",
                "width": "60px",
                "maxWidth": "60px",
                "textAlign": "center",
            },
            {
                "if": {"column_id": "species_1"},
                "minWidth": "100px",
                "width": "100px",
                "maxWidth": "100px",
            },
            {
                "if": {"column_id": "concentration_1"},
                "minWidth": "120px",
                "width": "120px",
                "maxWidth": "120px",
                "textAlign": "right",
            },
            {
                "if": {"column_id": "species_2"},
                "minWidth": "100px",
                "width": "100px",
                "maxWidth": "100px",
            },
            {
                "if": {"column_id": "concentration_2"},
                "minWidth": "120px",
                "width": "120px",
                "maxWidth": "120px",
                "textAlign": "right",
            },
            {
                "if": {"column_id": "laser_power_mW"},
                "minWidth": "120px",
                "width": "120px",
                "maxWidth": "120px",
                "textAlign": "right",
            },
            {
                "if": {"column_id": "integration_ms"},
                "minWidth": "110px",
                "width": "110px",
                "maxWidth": "110px",
                "textAlign": "right",
            },
            {
                "if": {"column_id": "acquisition_mode"},
                "minWidth": "100px",
                "width": "100px",
                "maxWidth": "100px",
            },
            {
                "if": {"column_id": "n_repetitions"},
                "minWidth": "120px",
                "width": "120px",
                "maxWidth": "120px",
                "textAlign": "center",
            },
            {
                "if": {"column_id": "aggregation_method"},
                "minWidth": "80px",
                "width": "80px",
                "maxWidth": "80px",
                "textAlign": "center",
            },
            {
                "if": {"column_id": "aggregation_group_size"},
                "minWidth": "200px",
                "width": "200px",
                "maxWidth": "200px",
                "textAlign": "center",
            },
            {
                "if": {"column_id": "aggregation_requested_group_size"},
                "minWidth": "160px",
                "width": "160px",
                "maxWidth": "160px",
                "textAlign": "center",
            },
            {
                "if": {"column_id": "aggregation_group_index"},
                "minWidth": "140px",
                "width": "140px",
                "maxWidth": "140px",
                "textAlign": "center",
            },
        ],
        sort_action="native",
        sort_mode="multi",
        # filter_action="native",
    )

    row_title = dbc.Row(
        [
            dbc.Col(html.H4("Spectres chargés", className="mb-0"), width=True),
            dbc.Col(dbc.Badge(id=ID_COUNTER, color="secondary"), width="auto"),
        ],
        align="center",
        className="mb-2",
    )

    row_buttons_selection = dbc.Row(
        [
            dbc.Col(
                dbc.Button(
                    "Cocher",
                    id=ID_CHECK_HIGHLIGHTED_BTN,
                    outline=True,
                    color="secondary",
                ),
                width="auto",
            ),
            dbc.Col(
                dbc.Button("Inverser", id=ID_INVERT_BTN, outline=True, color="secondary"),
                width="auto",
            ),
            dbc.Col(
                dbc.Button(
                    "Tout cocher",
                    id=ID_SELECT_ALL_BTN,
                    outline=True,
                    color="secondary",
                ),
                width="auto",
            ),
            dbc.Col(
                dbc.Button("Retirer", id=ID_REMOVE_BTN, outline=True, color="warning"),
                width="auto",
            ),
            dbc.Col(
                dbc.Button("Tout retirer", id=ID_CLEAR_BTN, outline=True, color="danger"),
                width="auto",
            ),
            dbc.Tooltip("Coche toutes les lignes", target=ID_SELECT_ALL_BTN, placement="top"),
            dbc.Tooltip(
                "Coche les lignes surlignées", target=ID_CHECK_HIGHLIGHTED_BTN, placement="top"
            ),
            dbc.Tooltip(
                "Coche les lignes décochées et vice-versa", target=ID_INVERT_BTN, placement="top"
            ),
            dbc.Tooltip("Retire les lignes cochées", target=ID_REMOVE_BTN, placement="top"),
            dbc.Tooltip("Vide la liste", target=ID_CLEAR_BTN, placement="top"),
        ],
        className="g-2 mb-3",
    )

    row_buttons_confirm = dbc.Row(
        [
            dbc.Col(
                dbc.Button(
                    "Verrouiller",
                    id=ID_CONFIRM_BTN,
                    color="success",
                    outline=True,
                ),
                width="auto",
            ),
            dbc.Col(
                html.Div(
                    dcc.Link(
                        dbc.Button(
                            "Étape suivante",
                            id=ID_NEXT_PAGE,
                            color="success",
                            disabled=True,
                            className="w-100",
                        ),
                        href=link_next_page,
                        id=ID_NEXT_LINK,
                        style={"pointerEvents": "none"},
                    )
                ),
                width="auto",
            ),
            dbc.Col(
                dbc.Button(
                    "Déverrouiller",
                    id=ID_UNLOCK_BTN,
                    color="warning",
                    outline=True,
                ),
                width="auto",
            ),
            dbc.Tooltip(
                "Fige la liste pour passer à l'étape suivante",
                target=ID_CONFIRM_BTN,
                placement="bottom",
            ),
            dbc.Tooltip("Continuer vers le prétraitement", target=ID_NEXT_PAGE, placement="bottom"),
            dbc.Tooltip(
                "Reprendre l'édition de la liste", target=ID_UNLOCK_BTN, placement="bottom"
            ),
        ],
        className="g-2 mt-2 mb-3",
    )

    rows = [row_title]
    if buttons_on:
        rows.append(row_buttons_selection)
    rows.append(table)
    rows.append(
        dbc.Alert(
            "Clique une ligne pour prévisualiser son spectre.",
            color="light",
            className="mt-3 mb-0",
        )
    )
    if buttons_on:
        rows.append(row_buttons_confirm)

    return dbc.Card(
        dbc.CardBody(rows),
        className="mb-0",
    )
