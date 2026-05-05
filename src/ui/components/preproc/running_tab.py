import dash_bootstrap_components as dbc
from dash import dcc, html


def running_tab(
    ID_RUNNING_STATE: str,
    ID_INTERVAL: str,
    ID_CONFIG_SUMMARY: str,
    ID_BUTTON_SAVE_CONFIG: str,
    ID_BUTTON_START: str,
    ID_LOADING_START: str,
    ID_BUTTON_STOP: str,
    ID_BUTTON_BACK_TO_CONFIG: str,
    ID_PROGRESS: str,
    ID_PROGRESS_TEXT: str,
    ID_NEXT_PAGE: str,
    ID_NEXT_LINK: str,
    link_next_page: str = "/",
) -> dbc.Container:

    return dbc.Container(
        [
            dcc.Store(id=ID_RUNNING_STATE),
            dcc.Interval(id=ID_INTERVAL, interval=500, disabled=True),
            dbc.Card(
                [
                    dbc.CardHeader(html.H5("Configuration actuelle"), className="mb-0"),
                    dbc.CardBody(html.Div(id=ID_CONFIG_SUMMARY)),
                ],
                className="mt-2",
            ),
            # -----------------------------
            # CONTROL BUTTONS
            # -----------------------------
            dbc.Row(
                [
                    dbc.Col(
                        [
                            dbc.Button(
                                html.I(className="bi bi-floppy"),
                                id=ID_BUTTON_SAVE_CONFIG,
                                color="primary",
                                outline=True,
                            ),
                            dbc.Tooltip(
                                "Sauvegarder la configuration",
                                target=ID_BUTTON_SAVE_CONFIG,
                                placement="bottom",
                            ),
                        ],
                        width=1,
                    ),
                    dbc.Col(
                        [
                            dbc.Button(
                                html.I(className="bi bi-play-fill"),
                                id=ID_BUTTON_START,
                                color="success",
                                className="",
                                disabled=True,
                            ),
                            dbc.Tooltip(
                                "Démarrer le prétraitement",
                                target=ID_BUTTON_START,
                                placement="bottom",
                            ),
                        ],
                        width=1,
                    ),
                    dbc.Col(
                        [
                            dbc.Button(
                                html.I(className="bi bi-stop-fill"),
                                id=ID_BUTTON_STOP,
                                color="danger",
                                disabled=True,
                            ),
                            dbc.Tooltip(
                                "Interrompre le prétraitement",
                                target=ID_BUTTON_STOP,
                                placement="bottom",
                            ),
                        ],
                        width=1,
                    ),
                    dbc.Col(
                        [
                            dbc.Button(
                                html.I(className="bi bi-gear-fill"),
                                id=ID_BUTTON_BACK_TO_CONFIG,
                                color="secondary",
                                disabled=True,
                            ),
                            dbc.Tooltip(
                                "Retourner à la configuration",
                                target=ID_BUTTON_BACK_TO_CONFIG,
                                placement="bottom",
                            ),
                        ],
                        width=1,
                    ),
                    dbc.Col(
                        dcc.Loading(
                            type="circle",
                            children=html.Div(id=ID_LOADING_START),
                        ),
                        width=1,
                        className="ms-4 d-flex align-items-right",
                        align="bottom",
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
                ],
                className="mt-2",
            ),
            # -----------------------------
            # PROGRESS BAR
            # -----------------------------
            dbc.Progress(id=ID_PROGRESS, value=0, striped=True, animated=True, className="mt-2"),
            html.Div(id=ID_PROGRESS_TEXT, className="mt-2"),
        ],
        fluid=True,
        className="mt-2",
    )
