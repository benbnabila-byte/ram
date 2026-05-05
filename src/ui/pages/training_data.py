from __future__ import annotations

import dash_bootstrap_components as dbc
from dash import callback, ctx, dcc, no_update, register_page
from dash.dependencies import Input, Output, State
from dash.exceptions import PreventUpdate

from ui.callbacks.data_callbacks import register_data_callbacks
from ui.components.data.graph_and_metadata_card import (
    graph_and_metadata_card,
)
from ui.components.data.import_card import import_card
from ui.components.data.selection_card import selection_card
from ui.ids.global_ids import GLOBAL_ID_TRAINING_SPECTRA
from ui.ids.preproc_options import OPTIONS_AGG_METHODS
from ui.ids.training_data_ids import (
    ID_CHECK_HIGHLIGHTED_BTN_TRAINING_DATA,
    ID_CLEAR_BTN_TRAINING_DATA,
    ID_CONFIRM_BTN_TRAINING_DATA,
    ID_COUNTER_TRAINING_DATA,
    ID_GRAPH_TRAIN_DATA,
    ID_INTERNAL_ADD_BTN_TRAINING_DATA,
    ID_INTERNAL_AGG_ALL_TRAINING_DATA,
    ID_INTERNAL_AGG_DROP_REMAINDER_TRAINING_DATA,
    ID_INTERNAL_AGG_GROUPSIZE_TRAINING_DATA,
    ID_INTERNAL_AGG_METHOD_TRAINING_DATA,
    ID_INTERNAL_DROPDOWN_TRAINING_DATA,
    ID_INTERNAL_LOADING_TRAINING_DATA,
    ID_INTERNAL_SUMMARY_TRAINING_DATA,
    ID_INVERT_BTN_TRAINING_DATA,
    ID_LOAD_INTERVAL_TRAINING_DATA,
    ID_LOAD_STORE_TRAINING_DATA,
    ID_META_TRAIN_DATA,
    ID_NEXT_LINK_TRAINING_DATA,
    ID_NEXT_PAGE_TRAINING_DATA,
    ID_REMOVE_BTN_TRAINING_DATA,
    ID_SELECT_ALL_BTN_TRAINING_DATA,
    ID_STORE_CONFIRMED_TRAINING_DATA,
    ID_STORE_SELECTION_TRAINING_DATA,
    ID_STORE_UPLOADS_TRAINING_DATA,
    ID_TABLE_TRAINING_DATA,
    ID_UNLOCK_BTN_TRAINING_DATA,
    ID_UPLOAD_ADD_BTN_TRAINING_DATA,
    ID_UPLOAD_AGG_ALL_TRAINING_DATA,
    ID_UPLOAD_AGG_DROP_REMAINDER_TRAINING_DATA,
    ID_UPLOAD_AGG_GROUPSIZE_TRAINING_DATA,
    ID_UPLOAD_AGG_METHOD_TRAINING_DATA,
    ID_UPLOAD_LOADING_TRAINING_DATA,
    ID_UPLOAD_REMOVE_BTN_TRAINING_DATA,
    ID_UPLOAD_STATUS_TRAINING_DATA,
    ID_UPLOAD_TRAINING_DATA,
)

register_page(__name__, path="/entrainement/selection-donnees", name="Sélection des données")

import_args = (
    ID_INTERNAL_DROPDOWN_TRAINING_DATA,
    ID_INTERNAL_SUMMARY_TRAINING_DATA,
    ID_INTERNAL_ADD_BTN_TRAINING_DATA,
    ID_INTERNAL_LOADING_TRAINING_DATA,
    ID_UPLOAD_TRAINING_DATA,
    ID_UPLOAD_STATUS_TRAINING_DATA,
    ID_UPLOAD_ADD_BTN_TRAINING_DATA,
    ID_UPLOAD_LOADING_TRAINING_DATA,
    OPTIONS_AGG_METHODS,
    ID_INTERNAL_AGG_METHOD_TRAINING_DATA,
    ID_INTERNAL_AGG_GROUPSIZE_TRAINING_DATA,
    ID_INTERNAL_AGG_ALL_TRAINING_DATA,
    ID_INTERNAL_AGG_DROP_REMAINDER_TRAINING_DATA,
    ID_UPLOAD_AGG_METHOD_TRAINING_DATA,
    ID_UPLOAD_AGG_GROUPSIZE_TRAINING_DATA,
    ID_UPLOAD_AGG_ALL_TRAINING_DATA,
    ID_UPLOAD_AGG_DROP_REMAINDER_TRAINING_DATA,
)

selection_args = (
    ID_TABLE_TRAINING_DATA,
    ID_COUNTER_TRAINING_DATA,
    True,
    "/entrainement/pretraitement",
    ID_SELECT_ALL_BTN_TRAINING_DATA,
    ID_CHECK_HIGHLIGHTED_BTN_TRAINING_DATA,
    ID_INVERT_BTN_TRAINING_DATA,
    ID_REMOVE_BTN_TRAINING_DATA,
    ID_CLEAR_BTN_TRAINING_DATA,
    ID_CONFIRM_BTN_TRAINING_DATA,
    ID_NEXT_PAGE_TRAINING_DATA,
    ID_NEXT_LINK_TRAINING_DATA,
    ID_UNLOCK_BTN_TRAINING_DATA,
)


def layout():
    return dbc.Container(
        [
            dcc.Store(
                id=ID_LOAD_STORE_TRAINING_DATA,
                data={"running": False, "progress": 0},
            ),
            dcc.Interval(
                id=ID_LOAD_INTERVAL_TRAINING_DATA,
                interval=400,
                n_intervals=0,
                disabled=True,
            ),
            dcc.Store(id=ID_STORE_UPLOADS_TRAINING_DATA, data=[]),
            dbc.Row(
                [
                    dbc.Col([import_card(*import_args), selection_card(*selection_args)], width=7),
                    dbc.Col(
                        graph_and_metadata_card(ID_GRAPH_TRAIN_DATA, ID_META_TRAIN_DATA),
                        width=5,
                    ),
                ],
                className="g-3",
            ),
        ],
        fluid=True,
    )


# =============================================================================
# Callbacks
# =============================================================================

register_data_callbacks(
    ID_INTERNAL_DROPDOWN=ID_INTERNAL_DROPDOWN_TRAINING_DATA,
    ID_INTERNAL_SUMMARY=ID_INTERNAL_SUMMARY_TRAINING_DATA,
    ID_INTERNAL_ADD_BTN=ID_INTERNAL_ADD_BTN_TRAINING_DATA,
    ID_INTERNAL_LOADING=ID_INTERNAL_LOADING_TRAINING_DATA,
    ID_UPLOAD=ID_UPLOAD_TRAINING_DATA,
    ID_UPLOAD_STATUS=ID_UPLOAD_STATUS_TRAINING_DATA,
    ID_UPLOAD_ADD_BTN=ID_UPLOAD_ADD_BTN_TRAINING_DATA,
    ID_UPLOAD_LOADING=ID_UPLOAD_LOADING_TRAINING_DATA,
    ID_UPLOAD_REMOVE_BTN=ID_UPLOAD_REMOVE_BTN_TRAINING_DATA,
    ID_INTERNAL_AGG_METHOD=ID_INTERNAL_AGG_METHOD_TRAINING_DATA,
    ID_INTERNAL_AGG_GROUPSIZE=ID_INTERNAL_AGG_GROUPSIZE_TRAINING_DATA,
    ID_INTERNAL_AGG_ALL=ID_INTERNAL_AGG_ALL_TRAINING_DATA,
    ID_INTERNAL_AGG_DROP_REMAINDER=ID_INTERNAL_AGG_DROP_REMAINDER_TRAINING_DATA,
    ID_UPLOAD_AGG_METHOD=ID_UPLOAD_AGG_METHOD_TRAINING_DATA,
    ID_UPLOAD_AGG_GROUPSIZE=ID_UPLOAD_AGG_GROUPSIZE_TRAINING_DATA,
    ID_UPLOAD_AGG_ALL=ID_UPLOAD_AGG_ALL_TRAINING_DATA,
    ID_UPLOAD_AGG_DROP_REMAINDER=ID_UPLOAD_AGG_DROP_REMAINDER_TRAINING_DATA,
    ID_STORE_UPLOADS=ID_STORE_UPLOADS_TRAINING_DATA,
    ID_STORE_CONFIRMED=ID_STORE_CONFIRMED_TRAINING_DATA,
    ID_STORE_SELECTION=ID_STORE_SELECTION_TRAINING_DATA,
    ID_TABLE=ID_TABLE_TRAINING_DATA,
    ID_COUNTER=ID_COUNTER_TRAINING_DATA,
    ID_SELECT_ALL_BTN=ID_SELECT_ALL_BTN_TRAINING_DATA,
    ID_CHECK_HIGHLIGHTED_BTN=ID_CHECK_HIGHLIGHTED_BTN_TRAINING_DATA,
    ID_INVERT_BTN=ID_INVERT_BTN_TRAINING_DATA,
    ID_REMOVE_BTN=ID_REMOVE_BTN_TRAINING_DATA,
    ID_CLEAR_BTN=ID_CLEAR_BTN_TRAINING_DATA,
    ID_CONFIRM_BTN=ID_CONFIRM_BTN_TRAINING_DATA,
    ID_NEXT_PAGE=ID_NEXT_PAGE_TRAINING_DATA,
    ID_NEXT_LINK=ID_NEXT_LINK_TRAINING_DATA,
    ID_UNLOCK_BTN=ID_UNLOCK_BTN_TRAINING_DATA,
    ID_GRAPH=ID_GRAPH_TRAIN_DATA,
    ID_META=ID_META_TRAIN_DATA,
)


@callback(
    Output(ID_CONFIRM_BTN_TRAINING_DATA, "disabled"),
    Input(ID_STORE_CONFIRMED_TRAINING_DATA, "data"),
    Input("url", "pathname"),
)
def lock_ui_after_confirm(confirmed: bool, _pathname):
    if confirmed:
        return True
    return False


@callback(
    Output(ID_STORE_CONFIRMED_TRAINING_DATA, "data", allow_duplicate=True),
    Output(GLOBAL_ID_TRAINING_SPECTRA, "data"),
    Output(ID_LOAD_STORE_TRAINING_DATA, "data"),
    Output(ID_CONFIRM_BTN_TRAINING_DATA, "disabled", allow_duplicate=True),
    Output(ID_CONFIRM_BTN_TRAINING_DATA, "outline"),
    Input(ID_CONFIRM_BTN_TRAINING_DATA, "n_clicks"),
    Input(ID_LOAD_INTERVAL_TRAINING_DATA, "n_intervals"),
    State(ID_STORE_CONFIRMED_TRAINING_DATA, "data"),
    State(ID_STORE_SELECTION_TRAINING_DATA, "data"),
    prevent_initial_call=True,
)
def confirm_and_load(n_confirm, _n_intervals, confirmed, selection):
    trig = ctx.triggered_id

    if trig == ID_CONFIRM_BTN_TRAINING_DATA:
        if confirmed:
            raise PreventUpdate

        return (
            True,
            selection,
            {"running": True, "progress": 0},
            True,
            False,
        )

    return (no_update,) * 5
