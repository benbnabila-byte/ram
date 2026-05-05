import dash_bootstrap_components as dbc
from dash import dcc, html

from ui.components.collapse_card import card_with_collapse
from ui.helpers.data_helper import DATASETS


def _aggregation_block(
    *,
    method_id: str,
    options_agg_methods: list[dict[str, str]],
    groupsize_id: str,
    drop_remainder_id: str,
    all_id: str,
) -> dbc.Card:
    return dbc.Card(
        dbc.CardBody(
            [
                dbc.Label("Agrégation des spectres", className="fw-semibold mt-0"),
                dbc.Row(
                    [
                        dbc.Col(
                            [
                                html.Div("Méthode", className="mb-1"),
                                dcc.Dropdown(
                                    id=method_id,
                                    options=options_agg_methods,
                                    value="none",
                                    clearable=False,
                                ),
                            ],
                            md=4,
                        ),
                        dbc.Col(
                            [
                                html.Div("Taille du groupe", className="mb-1"),
                                dbc.Input(
                                    id=groupsize_id,
                                    type="number",
                                    min=1,
                                    step=1,
                                    value=1,
                                    inputMode="numeric",
                                ),
                            ],
                            md=3,
                        ),
                        dbc.Col(
                            [
                                html.Div("Options", className="mb-0"),
                                dbc.Stack(
                                    [
                                        dbc.Switch(
                                            id=all_id,
                                            label="Tout regrouper",
                                            value=False,
                                            style={"marginBottom": "-10px"},
                                        ),
                                        dbc.Switch(
                                            id=drop_remainder_id,
                                            label="Ignorer restants",
                                            value=False,
                                            style={"marginBottom": "-10px"},
                                        ),
                                    ],
                                    gap=0,
                                ),
                            ],
                            md=5,
                        ),
                    ],
                    className="g-2",
                ),
                html.Small(
                    "Les spectres peuvent être regroupés avant leur ajout à la sélection.",
                    className="text-muted d-block mt-2",
                ),
            ]
        ),
        className="border mt-2",
    )


def import_card(
    ID_INTERNAL_DROPDOWN: str,
    ID_INTERNAL_SUMMARY: str,
    ID_INTERNAL_ADD_BTN: str,
    ID_INTERNAL_LOADING: str,
    ID_UPLOAD: str,
    ID_UPLOAD_STATUS: str,
    ID_UPLOAD_ADD_BTN: str,
    ID_UPLOAD_LOADING: str,
    OPTIONS_AGG_METHODS: list[dict[str, str]],
    ID_INTERNAL_AGG_METHOD: str,
    ID_INTERNAL_AGG_GROUPSIZE: str,
    ID_INTERNAL_AGG_ALL: str,
    ID_INTERNAL_AGG_DROP_REMAINDER: str,
    ID_UPLOAD_AGG_METHOD: str,
    ID_UPLOAD_AGG_GROUPSIZE: str,
    ID_UPLOAD_AGG_ALL: str,
    ID_UPLOAD_AGG_DROP_REMAINDER: str,
) -> dbc.Card:
    internal_options = [{"label": ds["label"], "value": key} for key, ds in DATASETS.items()]

    internal_aggregation_block = _aggregation_block(
        method_id=ID_INTERNAL_AGG_METHOD,
        options_agg_methods=OPTIONS_AGG_METHODS,
        groupsize_id=ID_INTERNAL_AGG_GROUPSIZE,
        drop_remainder_id=ID_INTERNAL_AGG_DROP_REMAINDER,
        all_id=ID_INTERNAL_AGG_ALL,
    )

    upload_aggregation_block = _aggregation_block(
        method_id=ID_UPLOAD_AGG_METHOD,
        options_agg_methods=OPTIONS_AGG_METHODS,
        groupsize_id=ID_UPLOAD_AGG_GROUPSIZE,
        drop_remainder_id=ID_UPLOAD_AGG_DROP_REMAINDER,
        all_id=ID_UPLOAD_AGG_ALL,
    )

    return card_with_collapse(
        dbc.Card(
            [
                dbc.CardHeader(html.H4("Sources de données", className="mb-0")),
                dbc.CardBody(
                    dbc.Tabs(
                        [
                            dbc.Tab(
                                label="Données internes",
                                children=[
                                    dcc.Dropdown(
                                        id=ID_INTERNAL_DROPDOWN,
                                        options=internal_options,
                                        value=next(iter(DATASETS.keys())) if DATASETS else None,
                                        clearable=False,
                                        className="mt-2",
                                    ),
                                    dbc.Alert(
                                        id=ID_INTERNAL_SUMMARY,
                                        color="secondary",
                                        className="mt-2 mb-2",
                                    ),
                                    internal_aggregation_block,
                                    dbc.Row(
                                        [
                                            dbc.Col(
                                                dbc.Button(
                                                    "Charger",
                                                    id=ID_INTERNAL_ADD_BTN,
                                                    color="primary",
                                                ),
                                                width="auto",
                                            ),
                                            dbc.Col(
                                                dcc.Loading(
                                                    type="circle",
                                                    children=html.Div(id=ID_INTERNAL_LOADING),
                                                ),
                                                width="auto",
                                                className="ms-4 d-flex align-items-center",
                                            ),
                                        ],
                                        className="g-2 align-items-center mt-1",
                                    ),
                                ],
                            ),
                            dbc.Tab(
                                label="Import utilisateur",
                                children=[
                                    dcc.Upload(
                                        id=ID_UPLOAD,
                                        children=html.Div(
                                            [
                                                "Glisser-déposer ou ",
                                                html.A("Parcourir"),
                                                html.Br(),
                                                html.Span(
                                                    "Fichiers .asc uniquement, selon la nomenclature recommandée",
                                                    style={"color": "orange"},
                                                ),
                                            ]
                                        ),
                                        multiple=True,
                                        className="upload-box mt-2",
                                    ),
                                    dbc.Alert(
                                        id=ID_UPLOAD_STATUS,
                                        color="secondary",
                                        className="mt-2",
                                    ),
                                    upload_aggregation_block,
                                    dbc.Row(
                                        [
                                            dbc.Col(
                                                dbc.Button(
                                                    "Charger",
                                                    id=ID_UPLOAD_ADD_BTN,
                                                    color="primary",
                                                ),
                                                width="auto",
                                            ),
                                            dbc.Col(
                                                dcc.Loading(
                                                    type="circle",
                                                    children=html.Div(id=ID_UPLOAD_LOADING),
                                                ),
                                                width="auto",
                                                className="ms-4 d-flex align-items-center",
                                            ),
                                        ],
                                        className="g-2 align-items-center mt-1",
                                    ),
                                ],
                            ),
                        ],
                        style={"marginTop": "-10px"},
                    )
                ),
            ],
            className="mb-3",
        ),
        collapse_id="import-card-collapse",
        is_open=True,
    )
