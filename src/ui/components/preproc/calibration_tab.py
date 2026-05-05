from __future__ import annotations

import dash_bootstrap_components as dbc
from dash import dcc, html

from ui.helpers.preproc_calib_helper import (
    PARA_REF_CM1,
    PARA_REF_PIXELS,
)


def _stepper_step(
    num: int,
    label: str,
    id_calibration_stepper_circle_1: str,
    id_calibration_stepper_circle_2: str,
) -> html.Div:
    id_num = id_calibration_stepper_circle_1 if num == 1 else id_calibration_stepper_circle_2
    return html.Div(
        [
            html.Div(
                str(num),
                id=id_num,
                style={
                    "width": "28px",
                    "height": "28px",
                    "borderRadius": "50%",
                    "background": "#0d6efd" if num == 1 else "#dee2e6",
                    "color": "white" if num == 1 else "#6c757d",
                    "display": "flex",
                    "alignItems": "center",
                    "justifyContent": "center",
                    "fontSize": "0.8rem",
                    "fontWeight": "700",
                    "margin": "0 auto 4px auto",
                },
            ),
            html.Div(
                label,
                style={
                    "fontSize": "0.7rem",
                    "color": "#6c757d",
                    "textAlign": "center",
                    "whiteSpace": "nowrap",
                },
            ),
        ],
        style={"display": "flex", "flexDirection": "column", "alignItems": "center"},
    )


def _stepper_connector() -> html.Div:
    return html.Div(
        style={
            "flex": "1",
            "height": "2px",
            "background": "#dee2e6",
            "margin": "0 8px",
            "marginBottom": "18px",
            "maxWidth": "60px",
        }
    )


def _modal_step1_verification(
    id_transfer_graph: str,
    id_peaks_table_container: str,
    id_calib_auto_px_prefix: str,
    id_calib_manual_px_prefix: str,
    id_master_invert_switch: str,
    id_master_graph: str,
) -> html.Div:

    table_rows = [
        html.Tr(
            [
                html.Td(
                    html.Span(
                        f"#{i + 1}",
                        style={"fontWeight": "600", "fontSize": "0.78rem", "color": "#6c757d"},
                    )
                ),
                html.Td(html.Span(f"{cm1} cm⁻¹", style={"fontSize": "0.82rem"})),
                html.Td(html.Span(f"{int(PARA_REF_PIXELS[i])} px", style={"fontSize": "0.82rem"})),
                html.Td(
                    html.Span(
                        "— en attente",
                        id=f"{id_calib_auto_px_prefix}-{i + 1}",
                        style={"fontSize": "0.82rem", "color": "#868e969d", "fontStyle": "italic"},
                    )
                ),
                html.Td(
                    dbc.Input(
                        id=f"{id_calib_manual_px_prefix}-{i + 1}",
                        type="number",
                        placeholder="px auto",
                        debounce=True,
                        size="sm",
                        style={"fontSize": "0.82rem", "width": "100px"},
                    )
                ),
            ],
            style={"borderBottom": "1px solid #f1f3f5"},
        )
        for i, cm1 in enumerate(PARA_REF_CM1)
    ]

    return html.Div(
        [
            dbc.Row(
                [
                    dbc.Col(
                        dbc.Card(
                            [
                                dbc.CardHeader(html.H5("Votre spectre", className="mb-1")),
                                dbc.CardBody(
                                    dcc.Graph(
                                        id=id_transfer_graph,
                                        config={
                                            "displayModeBar": True,
                                            "displaylogo": False,
                                            "modeBarButtonsToRemove": ["select2d", "lasso2d"],
                                            "toImageButtonOptions": {"scale": 2},
                                        },
                                        style={"height": "300px"},
                                        figure={
                                            "data": [],
                                            "layout": {
                                                "height": 300,
                                                "margin": {"l": 0, "r": 0, "t": 40, "b": 0},
                                                "plot_bgcolor": "white",
                                                "paper_bgcolor": "white",
                                                "xaxis": {
                                                    "title": "Pixels (votre spectre)",
                                                    "gridcolor": "rgba(0,0,0,0.06)",
                                                },
                                                "yaxis": {
                                                    "title": "Intensité (u.a.)",
                                                    "gridcolor": "rgba(0,0,0,0.06)",
                                                },
                                                "annotations": [
                                                    {
                                                        "text": "En attente du spectre para...",
                                                        "x": 0.5,
                                                        "y": 0.5,
                                                        "xref": "paper",
                                                        "yref": "paper",
                                                        "showarrow": False,
                                                        "font": {"color": "#868e969d", "size": 13},
                                                    }
                                                ],
                                            },
                                        },
                                    ),
                                ),
                            ],
                            className="mt-2 h-100",
                        ),
                        width=6,
                    ),
                    dbc.Col(
                        dbc.Card(
                            [
                                dbc.CardHeader(
                                    html.Div(
                                        [
                                            html.H5("Référence Optech", className="mb-0 me-3"),
                                            dbc.Switch(
                                                id=id_master_invert_switch,
                                                label="Inverser axe x",
                                                value=False,
                                                style={"fontSize": "0.8rem"},
                                            ),
                                        ],
                                        className="d-flex align-items-center",
                                    ),
                                ),
                                dbc.CardBody(
                                    dcc.Graph(
                                        id=id_master_graph,
                                        config={
                                            "displayModeBar": True,
                                            "displaylogo": False,
                                            "modeBarButtonsToRemove": ["select2d", "lasso2d"],
                                            "toImageButtonOptions": {"scale": 2},
                                        },
                                        style={"height": "300px"},
                                        figure={
                                            "data": [],
                                            "layout": {
                                                "height": 300,
                                                "margin": {"l": 0, "r": 0, "t": 40, "b": 0},
                                                "plot_bgcolor": "white",
                                                "paper_bgcolor": "white",
                                                "xaxis": {
                                                    "title": "Pixels (master)",
                                                    "gridcolor": "rgba(0,0,0,0.06)",
                                                },
                                                "yaxis": {
                                                    "title": "Intensité (u.a.)",
                                                    "gridcolor": "rgba(0,0,0,0.06)",
                                                },
                                                "annotations": [
                                                    {
                                                        "text": "En attente du spectre para...",
                                                        "x": 0.5,
                                                        "y": 0.5,
                                                        "xref": "paper",
                                                        "yref": "paper",
                                                        "showarrow": False,
                                                        "font": {"color": "#868e969d", "size": 13},
                                                    }
                                                ],
                                            },
                                        },
                                    ),
                                ),
                            ],
                            className="mt-2",
                        ),
                        width=6,
                    ),
                ],
                className="g-2 mb-3",
            ),
            dbc.Card(
                [
                    dbc.CardHeader(html.H5("Vérification des pics", className="mt-0 mb-0")),
                    dbc.CardBody(
                        [
                            html.P(
                                "Pixels détectés automatiquement pré-remplis. "
                                "Laissez 'Correction' vide pour accepter, "
                                "ou saisissez manuellement si un pic est mal identifié.",
                                style={
                                    "fontSize": "0.82rem",
                                    "color": "#6c757d",
                                    "marginBottom": "10px",
                                },
                            ),
                            html.Table(
                                [
                                    html.Thead(
                                        html.Tr(
                                            [
                                                html.Th(
                                                    "#",
                                                    style={
                                                        "width": "36px",
                                                        "fontWeight": "600",
                                                        "fontSize": "0.78rem",
                                                    },
                                                ),
                                                html.Th(
                                                    "Référence (master)",
                                                    style={
                                                        "fontWeight": "600",
                                                        "fontSize": "0.78rem",
                                                    },
                                                ),
                                                html.Th(
                                                    "Référence (master)",
                                                    style={
                                                        "fontWeight": "600",
                                                        "fontSize": "0.78rem",
                                                    },
                                                ),
                                                html.Th(
                                                    "Détection auto (votre spectre)",
                                                    style={
                                                        "fontWeight": "600",
                                                        "fontSize": "0.78rem",
                                                    },
                                                ),
                                                html.Th(
                                                    "Correction manuelle (votre spectre)",
                                                    style={
                                                        "fontWeight": "600",
                                                        "fontSize": "0.78rem",
                                                        "color": "#0d6efd",
                                                    },
                                                ),
                                            ]
                                        ),
                                        style={"background": "#f8f9fa"},
                                    ),
                                    html.Tbody(table_rows, id=id_peaks_table_container),
                                ],
                                style={"width": "100%", "borderCollapse": "collapse"},
                            ),
                        ]
                    ),
                ],
                className="mt-2 mb-2",
            ),
        ]
    )


def _modal_step2_results(id_result_container: str) -> html.Div:
    return html.Div(
        id=id_result_container,
        children=dbc.Card(
            dbc.CardBody(
                html.Div(
                    [
                        html.I(
                            className="bi bi-hourglass-split me-2",
                            style={"fontSize": "1.4rem", "color": "#868e969d"},
                        ),
                        html.Span(
                            "Confirmez les pics à l'étape précédente.",
                            style={"color": "#6c757d", "fontSize": "0.88rem"},
                        ),
                    ],
                    style={"textAlign": "center", "padding": "24px"},
                )
            ),
            className="mt-2",
        ),
    )


def _calib_modal(
    id_modal: str,
    id_modal_step_store: str,
    id_transfer_graph: str,
    id_peaks_table_store: str,
    id_peaks_table_container: str,
    id_step1_run_btn: str,
    id_collapse_step1: str,
    id_result_container: str,
    id_save_btn: str,
    id_step2_back_btn: str,
    id_collapse_step2: str,
    id_calib_auto_px_prefix: str,
    id_calib_manual_px_prefix: str,
    id_calibration_stepper_circle_1: str,
    id_calibration_stepper_circle_2: str,
    id_master_invert_switch: str,
    id_master_graph: str,
):
    return dbc.Modal(
        [
            dbc.ModalHeader(
                dbc.ModalTitle(
                    [
                        html.I(className="bi bi-sliders me-2"),
                        "Calibration instrument tiers - Paracétamol",
                    ],
                    style={"fontSize": "1rem"},
                ),
                close_button=True,
            ),
            dbc.ModalBody(
                [
                    dcc.Store(id=id_modal_step_store, data=1),
                    dcc.Store(id=id_peaks_table_store, data={}),
                    html.Div(
                        [
                            _stepper_step(
                                1,
                                "Vérification",
                                id_calibration_stepper_circle_1,
                                id_calibration_stepper_circle_2,
                            ),
                            _stepper_connector(),
                            _stepper_step(
                                2,
                                "Résultats",
                                id_calibration_stepper_circle_1,
                                id_calibration_stepper_circle_2,
                            ),
                        ],
                        style={
                            "display": "flex",
                            "alignItems": "center",
                            "justifyContent": "center",
                            "marginBottom": "8px",
                        },
                    ),
                    dbc.Collapse(
                        _modal_step1_verification(
                            id_transfer_graph,
                            id_peaks_table_container,
                            id_calib_auto_px_prefix,
                            id_calib_manual_px_prefix,
                            id_master_invert_switch,
                            id_master_graph,
                        ),
                        id=id_collapse_step1,
                        is_open=True,
                    ),
                    dbc.Collapse(
                        _modal_step2_results(id_result_container),
                        id=id_collapse_step2,
                        is_open=False,
                    ),
                ]
            ),
            dbc.ModalFooter(
                html.Div(
                    [
                        dbc.Button(
                            [html.I(className="bi bi-arrow-left me-1"), "Retour"],
                            id=id_step2_back_btn,
                            color="secondary",
                            outline=True,
                            size="sm",
                            style={"display": "none"},
                        ),
                        dbc.Button(
                            [html.I(className="bi bi-play-fill me-1"), "Confirmez les pics"],
                            id=id_step1_run_btn,
                            color="primary",
                            size="sm",
                        ),
                        dbc.Button(
                            [html.I(className="bi bi-download me-1"), "Sauvegarder"],
                            id=id_save_btn,
                            color="primary",
                            size="sm",
                            disabled=True,
                            style={"display": "none"},
                        ),
                    ],
                    style={"display": "flex", "gap": "8px", "alignItems": "center"},
                )
            ),
        ],
        id=id_modal,
        size="xl",
        is_open=False,
        backdrop="static",
    )


def calibration_tab(
    id_assignment_table: str,
    id_accordion_foreign: str,
    id_instrument_name_input: str,
    id_upload: str,
    id_upload_status: str,
    id_response_upload: str,
    id_response_upload_status: str,
    id_verify_btn: str,
    id_modal: str,
    id_modal_step_store: str,
    id_transfer_graph: str,
    id_peaks_table_store: str,
    id_peaks_table_container: str,
    id_step1_run_btn: str,
    id_collapse_step1: str,
    id_result_container: str,
    id_save_btn: str,
    id_step2_back_btn: str,
    id_collapse_step2: str,
    id_calib_auto_px_prefix: str,
    id_calib_manual_px_prefix: str,
    id_calibration_stepper_circle_1: str,
    id_calibration_stepper_circle_2: str,
    id_master_invert_switch: str,
    id_master_graph: str,
):

    assignment_card = dbc.Card(
        [
            dbc.CardHeader(html.H5("Assignation des données", className="mb-0")),
            dbc.CardBody(
                html.Table(
                    [
                        html.Thead(
                            html.Tr(
                                [
                                    html.Th(
                                        "Source / Dataset",
                                        style={
                                            "fontSize": "0.75rem",
                                            "fontWeight": "600",
                                            "color": "#6c757d",
                                            "paddingBottom": "6px",
                                        },
                                    ),
                                    html.Th(
                                        "Instrument",
                                        style={
                                            "fontSize": "0.75rem",
                                            "fontWeight": "600",
                                            "color": "#6c757d",
                                            "paddingBottom": "6px",
                                        },
                                    ),
                                ]
                            )
                        ),
                        html.Tbody(
                            id=id_assignment_table,
                            children=[
                                html.Tr(
                                    html.Td(
                                        html.Small(
                                            "Aucun spectre chargé.", style={"color": "#868e969d"}
                                        ),
                                        colSpan=2,
                                    )
                                )
                            ],
                        ),
                    ],
                    style={"width": "100%", "borderCollapse": "collapse"},
                ),
            ),
        ],
        className="mt-2",
    )

    def _upload_zone(upload_id, status_id, label, hint, accept):
        return html.Div(
            [
                html.Div(
                    label, style={"fontSize": "0.8rem", "fontWeight": "600", "marginBottom": "4px"}
                ),
                dcc.Upload(
                    id=upload_id,
                    children=html.Div(
                        [
                            html.I(className="bi bi-upload me-2"),
                            "Glisser-déposer ou ",
                            html.A("parcourir", style={"color": "#0d6efd", "cursor": "pointer"}),
                            html.Div(
                                hint,
                                style={
                                    "fontSize": "0.75rem",
                                    "color": "#6c757d",
                                    "marginTop": "4px",
                                },
                            ),
                        ],
                        style={"textAlign": "center"},
                    ),
                    style={
                        "border": "2px dashed #ced4da",
                        "borderRadius": "6px",
                        "padding": "20px 16px",
                        "background": "#f8f9fa",
                        "cursor": "pointer",
                        "marginBottom": "6px",
                    },
                    accept=accept,
                    multiple=False,
                ),
                html.Div(
                    id=status_id,
                    style={
                        "fontSize": "0.82rem",
                        "color": "#6c757d",
                        "minHeight": "18px",
                        "marginBottom": "10px",
                    },
                ),
            ]
        )

    foreign_section = dbc.Accordion(
        dbc.AccordionItem(
            [
                html.P(
                    "Créez une calibration pour un instrument tiers à partir "
                    "d'un spectre de paracétamol (acétaminophène). "
                    "La calibration initiale de la sonde Optech à partir du paracétamol, de"
                    " l'urée et du sulfate d'ammonium sert de référence maître.",
                    style={"fontSize": "0.82rem", "color": "#6c757d", "marginBottom": "14px"},
                ),
                dbc.Card(
                    [
                        dbc.CardHeader(html.H5("Identification", className="mb-0")),
                        dbc.CardBody(
                            [
                                html.Div(
                                    "Nom (clé)",
                                    style={
                                        "fontSize": "0.8rem",
                                        "fontWeight": "600",
                                        "marginBottom": "4px",
                                    },
                                ),
                                dbc.Input(
                                    id=id_instrument_name_input,
                                    type="text",
                                    placeholder="ex: optech2, monlabo, labA, foreign",
                                    debounce=True,
                                    size="sm",
                                    style={"marginBottom": "4px", "maxWidth": "280px"},
                                ),
                                html.Div(
                                    id=id_instrument_name_input + "-overwrite-warning",
                                    style={"marginBottom": "4px"},
                                ),
                                html.Small(
                                    "Sera utilisé comme préfixe pour le stockage interne : monlabo_calib.json",
                                    id=id_instrument_name_input + "-name-hint",
                                    style={
                                        "color": "#868e969d",
                                        "fontSize": "0.75rem",
                                        "display": "block",
                                        "marginBottom": "0",
                                    },
                                ),
                            ]
                        ),
                    ],
                    className="mt-2 mb-2",
                ),
                dbc.Card(
                    [
                        dbc.CardHeader(html.H5("Fichiers", className="mb-0")),
                        dbc.CardBody(
                            [
                                _upload_zone(
                                    id_upload,
                                    id_upload_status,
                                    "Spectre de paracétamol",
                                    "1 fichier .asc uniquement",
                                    ".asc",
                                ),
                                _upload_zone(
                                    id_response_upload,
                                    id_response_upload_status,
                                    "Correction de la réponse instrumentale (optionnel)",
                                    "Fichier .txt ou .csv — colonnes Wavenumber, CalibFactor",
                                    ".txt,.csv",
                                ),
                            ]
                        ),
                    ],
                    className="mb-2",
                ),
                dbc.Button(
                    [html.I(className="bi bi-search me-2"), "Vérifier les pics"],
                    id=id_verify_btn,
                    color="primary",
                    size="sm",
                    disabled=True,
                ),
            ],
            title=html.H5("Créer une nouvelle calibration", className="mb-0"),
        ),
        id=id_accordion_foreign,
        start_collapsed=True,
        className="mt-3",
        style={"borderTop": "none"},
    )

    return dbc.Container(
        [
            _calib_modal(
                id_modal,
                id_modal_step_store,
                id_transfer_graph,
                id_peaks_table_store,
                id_peaks_table_container,
                id_step1_run_btn,
                id_collapse_step1,
                id_result_container,
                id_save_btn,
                id_step2_back_btn,
                id_collapse_step2,
                id_calib_auto_px_prefix,
                id_calib_manual_px_prefix,
                id_calibration_stepper_circle_1,
                id_calibration_stepper_circle_2,
                id_master_invert_switch,
                id_master_graph,
            ),
            assignment_card,
            foreign_section,
        ],
        fluid=True,
    )
