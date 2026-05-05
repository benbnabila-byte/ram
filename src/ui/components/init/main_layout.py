from __future__ import annotations

import dash_bootstrap_components as dbc
from dash import dcc, html

from ui.helpers.global_helper import nav_off
from ui.ids.analysis_init_ids import (
    ID_CONFIRM_BTN_ANALYSIS_INIT,
    ID_DELETE_CONFIRM_BTN_ANALYSIS_INIT,
    ID_DELETE_CONFIRM_MODAL_ANALYSIS_INIT,
    ID_DELETE_KEY_STORE_ANALYSIS_INIT,
    ID_DETAIL_PANEL_ANALYSIS_INIT,
    ID_LOADING_ANALYSIS_INIT,
    ID_LOCKED_STORE_ANALYSIS_INIT,
    ID_METRICS_STORE_ANALYSIS_INIT,
    ID_MODEL_LIST_ANALYSIS_INIT,
    ID_NEXT_LINK_ANALYSIS_INIT,
    ID_NEXT_PAGE_ANALYSIS_INIT,
    ID_REFRESH_BTN_ANALYSIS_INIT,
    ID_SELECTED_KEY_STORE_ANALYSIS_INIT,
    ID_UNLOCK_BTN_ANALYSIS_INIT,
)

# =============================================================================
# Stores
# =============================================================================


def hidden_stores() -> list:
    return [
        dcc.Store(id=ID_SELECTED_KEY_STORE_ANALYSIS_INIT, storage_type="session", data=None),
        dcc.Store(id=ID_LOCKED_STORE_ANALYSIS_INIT, storage_type="session", data=False),
        dcc.Store(id=ID_METRICS_STORE_ANALYSIS_INIT, storage_type="session", data=None),
        dcc.Store(id=ID_DELETE_KEY_STORE_ANALYSIS_INIT, data=None),
    ]


# =============================================================================
# Delete confirmation modal
# =============================================================================


def delete_confirm_modal() -> dbc.Modal:
    return dbc.Modal(
        [
            dbc.ModalHeader(dbc.ModalTitle("Confirmer la suppression")),
            dbc.ModalBody(
                "Voulez-vous vraiment supprimer ce modèle ? Cette action est irréversible."
            ),
            dbc.ModalFooter(
                [
                    dbc.Button(
                        "Annuler",
                        id="analysis-init-delete-cancel-btn",
                        color="secondary",
                        outline=True,
                    ),
                    dbc.Button(
                        "Supprimer",
                        id=ID_DELETE_CONFIRM_BTN_ANALYSIS_INIT,
                        color="danger",
                    ),
                ]
            ),
        ],
        id=ID_DELETE_CONFIRM_MODAL_ANALYSIS_INIT,
        is_open=False,
        centered=True,
    )


# =============================================================================
# Left column — model list panel
# =============================================================================


def model_list_panel() -> dbc.Col:
    return dbc.Col(
        [
            html.Div(
                [
                    html.H4(
                        "Modèles entraînés",
                        className="mb-0",
                    ),
                    dbc.Button(
                        html.I(className="bi bi-arrow-clockwise"),
                        id=ID_REFRESH_BTN_ANALYSIS_INIT,
                        color="light",
                        size="sm",
                        className="ms-auto",
                        title="Rafraîchir",
                    ),
                ],
                className="d-flex align-items-center mb-3",
            ),
            html.Div(id=ID_MODEL_LIST_ANALYSIS_INIT, children=[]),
        ],
        width=12,
        md=4,
        className="pe-md-3",
        style={"borderRight": "1px solid #dee2e6"},
    )


# =============================================================================
# Right column — detail panel shell + action buttons
# =============================================================================


def detail_panel_shell() -> dbc.Col:
    return dbc.Col(
        [
            html.Div(id=ID_DETAIL_PANEL_ANALYSIS_INIT, children=[]),
            html.Hr(className="mt-3 mb-2"),
            _action_buttons(),
        ],
        width=12,
        md=8,
        className="ps-md-3",
    )


def _action_buttons() -> dbc.Row:
    return dbc.Row(
        [
            dbc.Col(
                dbc.Button(
                    "Verrouiller",
                    id=ID_CONFIRM_BTN_ANALYSIS_INIT,
                    color="success",
                    outline=True,
                    disabled=True,
                ),
                width="auto",
            ),
            dbc.Col(
                html.Div(
                    dcc.Link(
                        dbc.Button(
                            "Étape suivante",
                            id=ID_NEXT_PAGE_ANALYSIS_INIT,
                            color="success",
                            disabled=True,
                            className="w-100",
                        ),
                        href="/analyse/selection-donnees",
                        id=ID_NEXT_LINK_ANALYSIS_INIT,
                        style=nav_off,
                    )
                ),
                width="auto",
            ),
            dbc.Col(
                dbc.Button(
                    "Déverrouiller",
                    id=ID_UNLOCK_BTN_ANALYSIS_INIT,
                    color="warning",
                    outline=True,
                    disabled=True,
                ),
                width="auto",
            ),
            dbc.Col(
                dcc.Loading(
                    type="circle",
                    children=html.Div(id=ID_LOADING_ANALYSIS_INIT),
                ),
                width="auto",
                className="ms-4 d-flex align-items-center",
            ),
            dbc.Tooltip(
                "Charger le modèle sélectionné",
                target=ID_CONFIRM_BTN_ANALYSIS_INIT,
                placement="bottom",
            ),
            dbc.Tooltip(
                "Continuer vers le chargement des spectres à analyser",
                target=ID_NEXT_PAGE_ANALYSIS_INIT,
                placement="bottom",
            ),
            dbc.Tooltip(
                "Déverrouiller le modèle sélectionné",
                target=ID_UNLOCK_BTN_ANALYSIS_INIT,
                placement="bottom",
            ),
        ],
        className="g-2 mt-2 mb-3",
    )


# =============================================================================
# Detail panel placeholders
# =============================================================================


def empty_detail() -> html.Div:
    return html.Div(
        html.P("Sélectionnez un modèle dans la liste.", className="text-muted small mt-4"),
        className="text-center",
    )
