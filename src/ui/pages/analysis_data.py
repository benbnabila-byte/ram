from __future__ import annotations

import dash_bootstrap_components as dbc
from dash import callback, ctx, dcc, html, no_update, register_page
from dash.dependencies import Input, Output, State
from dash.exceptions import PreventUpdate

from ui.callbacks.data_callbacks import register_data_callbacks
from ui.components.data.graph_and_metadata_card import (
    graph_and_metadata_card,
)
from ui.components.data.import_card import import_card
from ui.components.data.selection_card import selection_card
from ui.components.layout_chunks import model_banner, quant_1class_info_banner
from ui.ids.analysis_data_ids import (
    ID_CHECK_HIGHLIGHTED_BTN_ANALYSIS_DATA,
    ID_CLEAR_BTN_ANALYSIS_DATA,
    ID_CONFIRM_BTN_ANALYSIS_DATA,
    ID_CONFIRM_ERROR_ANALYSIS_DATA,
    ID_COUNTER_ANALYSIS_DATA,
    ID_GRAPH_ANALYSIS_DATA,
    ID_IMPORT_MODEL_BANNER_ANALYSIS_DATA,
    ID_INFO_BANNER_ANALYSIS_DATA,
    ID_INTERNAL_ADD_BTN_ANALYSIS_DATA,
    ID_INTERNAL_AGG_ALL_ANALYSIS_DATA,
    ID_INTERNAL_AGG_DROP_REMAINDER_ANALYSIS_DATA,
    ID_INTERNAL_AGG_GROUPSIZE_ANALYSIS_DATA,
    ID_INTERNAL_AGG_METHOD_ANALYSIS_DATA,
    ID_INTERNAL_DROPDOWN_ANALYSIS_DATA,
    ID_INTERNAL_LOADING_ANALYSIS_DATA,
    ID_INTERNAL_SUMMARY_ANALYSIS_DATA,
    ID_INVERT_BTN_ANALYSIS_DATA,
    ID_LOAD_INTERVAL_ANALYSIS_DATA,
    ID_LOAD_STORE_ANALYSIS_DATA,
    ID_META_ANALYSIS_DATA,
    ID_NEXT_LINK_ANALYSIS_DATA,
    ID_NEXT_PAGE_ANALYSIS_DATA,
    ID_REMOVE_BTN_ANALYSIS_DATA,
    ID_SELECT_ALL_BTN_ANALYSIS_DATA,
    ID_STORE_CONFIRMED_ANALYSIS_DATA,
    ID_STORE_SELECTION_ANALYSIS_DATA,
    ID_STORE_UPLOADS_ANALYSIS_DATA,
    ID_TABLE_ANALYSIS_DATA,
    ID_UNLOCK_BTN_ANALYSIS_DATA,
    ID_UPLOAD_ADD_BTN_ANALYSIS_DATA,
    ID_UPLOAD_AGG_ALL_ANALYSIS_DATA,
    ID_UPLOAD_AGG_DROP_REMAINDER_ANALYSIS_DATA,
    ID_UPLOAD_AGG_GROUPSIZE_ANALYSIS_DATA,
    ID_UPLOAD_AGG_METHOD_ANALYSIS_DATA,
    ID_UPLOAD_ANALYSIS_DATA,
    ID_UPLOAD_LOADING_ANALYSIS_DATA,
    ID_UPLOAD_REMOVE_BTN_ANALYSIS_DATA,
    ID_UPLOAD_STATUS_ANALYSIS_DATA,
)
from ui.ids.global_ids import GLOBAL_ID_ANALYSIS_SPECTRA, GLOBAL_ID_KEY_LOADED_MODEL_ANALYSIS
from ui.ids.preproc_options import OPTIONS_AGG_METHODS
from ui.state import training_cache

register_page(__name__, path="/analyse/selection-donnees", name="Sélection des données")


import_args = (
    ID_INTERNAL_DROPDOWN_ANALYSIS_DATA,
    ID_INTERNAL_SUMMARY_ANALYSIS_DATA,
    ID_INTERNAL_ADD_BTN_ANALYSIS_DATA,
    ID_INTERNAL_LOADING_ANALYSIS_DATA,
    ID_UPLOAD_ANALYSIS_DATA,
    ID_UPLOAD_STATUS_ANALYSIS_DATA,
    ID_UPLOAD_ADD_BTN_ANALYSIS_DATA,
    ID_UPLOAD_LOADING_ANALYSIS_DATA,
    OPTIONS_AGG_METHODS,
    ID_INTERNAL_AGG_METHOD_ANALYSIS_DATA,
    ID_INTERNAL_AGG_GROUPSIZE_ANALYSIS_DATA,
    ID_INTERNAL_AGG_ALL_ANALYSIS_DATA,
    ID_INTERNAL_AGG_DROP_REMAINDER_ANALYSIS_DATA,
    ID_UPLOAD_AGG_METHOD_ANALYSIS_DATA,
    ID_UPLOAD_AGG_GROUPSIZE_ANALYSIS_DATA,
    ID_UPLOAD_AGG_ALL_ANALYSIS_DATA,
    ID_UPLOAD_AGG_DROP_REMAINDER_ANALYSIS_DATA,
)

selection_args = (
    ID_TABLE_ANALYSIS_DATA,
    ID_COUNTER_ANALYSIS_DATA,
    True,
    "/analyse/pretraitement",
    ID_SELECT_ALL_BTN_ANALYSIS_DATA,
    ID_CHECK_HIGHLIGHTED_BTN_ANALYSIS_DATA,
    ID_INVERT_BTN_ANALYSIS_DATA,
    ID_REMOVE_BTN_ANALYSIS_DATA,
    ID_CLEAR_BTN_ANALYSIS_DATA,
    ID_CONFIRM_BTN_ANALYSIS_DATA,
    ID_NEXT_PAGE_ANALYSIS_DATA,
    ID_NEXT_LINK_ANALYSIS_DATA,
    ID_UNLOCK_BTN_ANALYSIS_DATA,
)


def layout():
    return dbc.Container(
        [
            dcc.Store(
                id=ID_LOAD_STORE_ANALYSIS_DATA,
                data={"running": False, "progress": 0},
            ),
            dcc.Interval(
                id=ID_LOAD_INTERVAL_ANALYSIS_DATA,
                interval=400,
                n_intervals=0,
                disabled=True,
            ),
            dcc.Store(id=ID_STORE_UPLOADS_ANALYSIS_DATA, data=[]),
            dbc.Row(
                [
                    dbc.Col(
                        [
                            html.Div(id=ID_IMPORT_MODEL_BANNER_ANALYSIS_DATA),
                            html.Div(id=ID_INFO_BANNER_ANALYSIS_DATA),
                            import_card(*import_args),
                            selection_card(*selection_args),
                            dbc.Alert(
                                id=ID_CONFIRM_ERROR_ANALYSIS_DATA,
                                is_open=False,
                                color="danger",
                                dismissable=True,
                                className="mb-2 py-2",
                            ),
                        ],
                        width=7,
                    ),
                    dbc.Col(
                        graph_and_metadata_card(ID_GRAPH_ANALYSIS_DATA, ID_META_ANALYSIS_DATA),
                        width=5,
                    ),
                ],
                className="g-3",
            ),
        ],
        fluid=True,
    )


register_data_callbacks(
    ID_INTERNAL_DROPDOWN=ID_INTERNAL_DROPDOWN_ANALYSIS_DATA,
    ID_INTERNAL_SUMMARY=ID_INTERNAL_SUMMARY_ANALYSIS_DATA,
    ID_INTERNAL_ADD_BTN=ID_INTERNAL_ADD_BTN_ANALYSIS_DATA,
    ID_INTERNAL_LOADING=ID_INTERNAL_LOADING_ANALYSIS_DATA,
    ID_UPLOAD=ID_UPLOAD_ANALYSIS_DATA,
    ID_UPLOAD_STATUS=ID_UPLOAD_STATUS_ANALYSIS_DATA,
    ID_UPLOAD_ADD_BTN=ID_UPLOAD_ADD_BTN_ANALYSIS_DATA,
    ID_UPLOAD_LOADING=ID_UPLOAD_LOADING_ANALYSIS_DATA,
    ID_UPLOAD_REMOVE_BTN=ID_UPLOAD_REMOVE_BTN_ANALYSIS_DATA,
    ID_INTERNAL_AGG_METHOD=ID_INTERNAL_AGG_METHOD_ANALYSIS_DATA,
    ID_INTERNAL_AGG_GROUPSIZE=ID_INTERNAL_AGG_GROUPSIZE_ANALYSIS_DATA,
    ID_INTERNAL_AGG_ALL=ID_INTERNAL_AGG_ALL_ANALYSIS_DATA,
    ID_INTERNAL_AGG_DROP_REMAINDER=ID_INTERNAL_AGG_DROP_REMAINDER_ANALYSIS_DATA,
    ID_UPLOAD_AGG_METHOD=ID_UPLOAD_AGG_METHOD_ANALYSIS_DATA,
    ID_UPLOAD_AGG_GROUPSIZE=ID_UPLOAD_AGG_GROUPSIZE_ANALYSIS_DATA,
    ID_UPLOAD_AGG_ALL=ID_UPLOAD_AGG_ALL_ANALYSIS_DATA,
    ID_UPLOAD_AGG_DROP_REMAINDER=ID_UPLOAD_AGG_DROP_REMAINDER_ANALYSIS_DATA,
    ID_STORE_UPLOADS=ID_STORE_UPLOADS_ANALYSIS_DATA,
    ID_STORE_CONFIRMED=ID_STORE_CONFIRMED_ANALYSIS_DATA,
    ID_STORE_SELECTION=ID_STORE_SELECTION_ANALYSIS_DATA,
    ID_TABLE=ID_TABLE_ANALYSIS_DATA,
    ID_COUNTER=ID_COUNTER_ANALYSIS_DATA,
    ID_SELECT_ALL_BTN=ID_SELECT_ALL_BTN_ANALYSIS_DATA,
    ID_CHECK_HIGHLIGHTED_BTN=ID_CHECK_HIGHLIGHTED_BTN_ANALYSIS_DATA,
    ID_INVERT_BTN=ID_INVERT_BTN_ANALYSIS_DATA,
    ID_REMOVE_BTN=ID_REMOVE_BTN_ANALYSIS_DATA,
    ID_CLEAR_BTN=ID_CLEAR_BTN_ANALYSIS_DATA,
    ID_CONFIRM_BTN=ID_CONFIRM_BTN_ANALYSIS_DATA,
    ID_NEXT_PAGE=ID_NEXT_PAGE_ANALYSIS_DATA,
    ID_NEXT_LINK=ID_NEXT_LINK_ANALYSIS_DATA,
    ID_UNLOCK_BTN=ID_UNLOCK_BTN_ANALYSIS_DATA,
    ID_GRAPH=ID_GRAPH_ANALYSIS_DATA,
    ID_META=ID_META_ANALYSIS_DATA,
)


@callback(
    Output(ID_IMPORT_MODEL_BANNER_ANALYSIS_DATA, "children"),
    Output(ID_INFO_BANNER_ANALYSIS_DATA, "children"),
    Output(ID_CONFIRM_BTN_ANALYSIS_DATA, "disabled"),
    Input(GLOBAL_ID_KEY_LOADED_MODEL_ANALYSIS, "data"),
    Input(ID_STORE_CONFIRMED_ANALYSIS_DATA, "data"),
    Input("url", "pathname"),
    Input({"type": "collapsible-body", "id": "import-card-collapse"}, "is_open"),  # nouveau
)
def update_banner(model_key, confirmed, _pathname, import_card_open):
    disable_confirm_btn = (not bool(model_key)) or bool(confirmed)
    info = quant_1class_info_banner(model_key) if import_card_open else dbc.Alert(is_open=False)
    return model_banner(model_key), info, disable_confirm_btn


@callback(
    Output(ID_STORE_CONFIRMED_ANALYSIS_DATA, "data", allow_duplicate=True),
    Output(GLOBAL_ID_ANALYSIS_SPECTRA, "data"),
    Output(ID_LOAD_STORE_ANALYSIS_DATA, "data"),
    Output(ID_CONFIRM_BTN_ANALYSIS_DATA, "disabled", allow_duplicate=True),
    Output(ID_CONFIRM_BTN_ANALYSIS_DATA, "outline"),
    Output(ID_CONFIRM_ERROR_ANALYSIS_DATA, "children"),
    Output(ID_CONFIRM_ERROR_ANALYSIS_DATA, "is_open"),
    Input(ID_CONFIRM_BTN_ANALYSIS_DATA, "n_clicks"),
    Input(ID_LOAD_INTERVAL_ANALYSIS_DATA, "n_intervals"),
    State(ID_STORE_CONFIRMED_ANALYSIS_DATA, "data"),
    State(ID_STORE_SELECTION_ANALYSIS_DATA, "data"),
    State(GLOBAL_ID_KEY_LOADED_MODEL_ANALYSIS, "data"),
    prevent_initial_call=True,
)
def confirm_and_load(n_confirm, _n_intervals, confirmed, selection, model_key):
    trig = ctx.triggered_id

    if trig == ID_CONFIRM_BTN_ANALYSIS_DATA:
        if confirmed:
            raise PreventUpdate

        meta = training_cache.load_meta_by_key(model_key) if model_key else None
        metrics = meta.get("metrics", {}) if meta else {}
        mode = metrics.get("mode")
        model_type = meta.get("ai_config", {}).get("model_type") if meta else None

        if mode == "quantification":
            if model_type == "quantification_1classe":
                invalid = [
                    item.get("name", item.get("uid", "?"))
                    for item in (selection or [])
                    if item.get("state") != "A"
                ]
                if invalid:
                    msg = (
                        "Modèle de quantification 1 classe : les spectres solides (S), "
                        "liquides (L), vide (V) ou en mélange aqueux (A2) ne sont pas "
                        "acceptés. Seuls les spectres en solution aqueuse (A) sont acceptés."
                    )
                    return no_update, no_update, no_update, False, True, msg, True
            else:
                invalid = [
                    item.get("name", item.get("uid", "?"))
                    for item in (selection or [])
                    if item.get("state") in ("S", "L", "V")
                ]
                if invalid:
                    msg = (
                        "Modèle de quantification multi-classes : les spectres solides (S), "
                        "liquides (L) ou vide (V) ne sont pas acceptés. Seuls les spectres "
                        "en solution aqueuse (A, A2) sont compatibles. "
                    )
                    return no_update, no_update, no_update, False, True, msg, True

        return (
            True,
            selection,
            {"running": True, "progress": 0},
            True,
            False,
            "",
            False,
        )

    return (no_update,) * len(ctx.outputs_list)
