from __future__ import annotations

import dash_bootstrap_components as dbc
from dash import ALL, Input, Output, State, callback, ctx, dcc, html, no_update, register_page
from dash.exceptions import PreventUpdate

from ui.components.ai.metrics_card import render_clf_view, render_quant_view

# Layout
from ui.components.init.main_layout import (
    delete_confirm_modal,
    detail_panel_shell,
    empty_detail,
    hidden_stores,
    model_list_panel,
)
from ui.helpers.global_helper import nav_off, nav_on
from ui.helpers.model_init_detail_helper import build_detail_panel

# Helpers
from ui.helpers.model_init_list_helper import render_model_list
from ui.ids.analysis_init_ids import (
    ID_CLF_VIEW_CONTENT_ANALYSIS_INIT,
    ID_CLF_VIEW_SELECT_ANALYSIS_INIT,
    ID_CONFIRM_BTN_ANALYSIS_INIT,
    ID_DELETE_CONFIRM_BTN_ANALYSIS_INIT,
    ID_DELETE_CONFIRM_MODAL_ANALYSIS_INIT,
    ID_DELETE_KEY_STORE_ANALYSIS_INIT,
    ID_DETAIL_PANEL_ANALYSIS_INIT,
    ID_LOADING_ANALYSIS_INIT,
    ID_LOCKED_STORE_ANALYSIS_INIT,
    ID_META_STORE_ANALYSIS_INIT,
    ID_METRICS_STORE_ANALYSIS_INIT,
    ID_MODEL_LIST_ANALYSIS_INIT,
    ID_NEXT_LINK_ANALYSIS_INIT,
    ID_NEXT_PAGE_ANALYSIS_INIT,
    ID_QUANT_VIEW_CONTENT_ANALYSIS_INIT,
    ID_QUANT_VIEW_SELECT_ANALYSIS_INIT,
    ID_REFRESH_BTN_ANALYSIS_INIT,
    ID_SELECTED_KEY_STORE_ANALYSIS_INIT,
    ID_UNLOCK_BTN_ANALYSIS_INIT,
)
from ui.ids.global_ids import GLOBAL_ID_KEY_LOADED_MODEL_ANALYSIS
from ui.state import training_cache

register_page(__name__, path="/analyse/initialisation", name="Initialisation")


_METRICS_IDS = {
    "clf_select": ID_CLF_VIEW_SELECT_ANALYSIS_INIT,
    "clf_content": ID_CLF_VIEW_CONTENT_ANALYSIS_INIT,
    "quant_select": ID_QUANT_VIEW_SELECT_ANALYSIS_INIT,
    "quant_content": ID_QUANT_VIEW_CONTENT_ANALYSIS_INIT,
}


# =============================================================================
# Layout
# =============================================================================


def layout() -> html.Div:
    return dbc.Container(
        [
            *hidden_stores(),
            dcc.Store(id=ID_META_STORE_ANALYSIS_INIT, storage_type="session", data=None),
            delete_confirm_modal(),
            dbc.Row(
                [
                    model_list_panel(),
                    detail_panel_shell(),
                ],
                className="g-0",
            ),
        ],
        fluid=True,
    )


# =============================================================================
# Callback 1 — Rafraîchir la liste
# =============================================================================


@callback(
    Output(ID_MODEL_LIST_ANALYSIS_INIT, "children"),
    Input(ID_REFRESH_BTN_ANALYSIS_INIT, "n_clicks"),
    State(ID_SELECTED_KEY_STORE_ANALYSIS_INIT, "data"),
    State(GLOBAL_ID_KEY_LOADED_MODEL_ANALYSIS, "data"),
    prevent_initial_call=True,
)
def refresh_model_list(_, selected_key, locked_key):
    return render_model_list(selected_key=selected_key, locked_key=locked_key)


# =============================================================================
# Callback 2 — Sélectionner un modèle
# =============================================================================


@callback(
    Output(ID_SELECTED_KEY_STORE_ANALYSIS_INIT, "data"),
    Output(ID_DETAIL_PANEL_ANALYSIS_INIT, "children"),
    Output(ID_MODEL_LIST_ANALYSIS_INIT, "children", allow_duplicate=True),
    Output(ID_CONFIRM_BTN_ANALYSIS_INIT, "disabled"),
    Output(ID_METRICS_STORE_ANALYSIS_INIT, "data"),
    Output(ID_META_STORE_ANALYSIS_INIT, "data"),
    Output(ID_LOADING_ANALYSIS_INIT, "children", allow_duplicate=True),
    Input({"type": "model-list-item", "key": ALL}, "n_clicks"),
    State(ID_SELECTED_KEY_STORE_ANALYSIS_INIT, "data"),
    State(ID_LOCKED_STORE_ANALYSIS_INIT, "data"),
    State(GLOBAL_ID_KEY_LOADED_MODEL_ANALYSIS, "data"),
    prevent_initial_call=True,
)
def select_model(n_clicks_list, current_key, is_locked, locked_key):
    n_outputs = len(ctx.outputs_list)

    if not any(n for n in n_clicks_list if n):
        return (no_update,) * n_outputs

    if ctx.triggered_id and isinstance(ctx.triggered_id, dict):
        if ctx.triggered_id.get("type") == "model-delete-btn":
            return (no_update,) * n_outputs

    if not ctx.triggered or is_locked:
        return (no_update,) * n_outputs

    triggered_id = ctx.triggered_id
    if not triggered_id or not isinstance(triggered_id, dict):
        return (no_update,) * n_outputs

    key = triggered_id.get("key")
    if not key:
        return (no_update,) * n_outputs

    meta = training_cache.load_meta_by_key(key)
    if meta is None:
        return (no_update,) * n_outputs

    detail = build_detail_panel(meta, locked=locked_key == key, ids=_METRICS_IDS)
    list_children = render_model_list(selected_key=key, locked_key=locked_key)

    return key, detail, list_children, False, meta.get("metrics"), meta, ""


# =============================================================================
# Callback 3 — Verrouiller le modèle
# =============================================================================


@callback(
    Output(ID_CONFIRM_BTN_ANALYSIS_INIT, "disabled", allow_duplicate=True),
    Output(ID_UNLOCK_BTN_ANALYSIS_INIT, "disabled"),
    Output(ID_NEXT_PAGE_ANALYSIS_INIT, "disabled"),
    Output(ID_NEXT_LINK_ANALYSIS_INIT, "style"),
    Output(ID_LOCKED_STORE_ANALYSIS_INIT, "data"),
    Output(GLOBAL_ID_KEY_LOADED_MODEL_ANALYSIS, "data"),
    Output(ID_LOADING_ANALYSIS_INIT, "children", allow_duplicate=True),
    Output(ID_MODEL_LIST_ANALYSIS_INIT, "children", allow_duplicate=True),
    Output(ID_DETAIL_PANEL_ANALYSIS_INIT, "children", allow_duplicate=True),
    Output(ID_META_STORE_ANALYSIS_INIT, "data", allow_duplicate=True),
    Input(ID_CONFIRM_BTN_ANALYSIS_INIT, "n_clicks"),
    State(ID_SELECTED_KEY_STORE_ANALYSIS_INIT, "data"),
    prevent_initial_call=True,
)
def lock_model(n_clicks, selected_key):
    n_outputs = len(ctx.outputs_list)

    if not n_clicks or not selected_key:
        return (no_update,) * n_outputs

    if training_cache.load_model_by_key(selected_key) is None:
        return (no_update,) * n_outputs

    meta = training_cache.load_meta_by_key(selected_key)
    detail = build_detail_panel(meta, locked=True, ids=_METRICS_IDS) if meta else no_update

    return (
        True,
        False,
        False,
        nav_on,
        True,
        selected_key,
        "",
        render_model_list(selected_key=selected_key, locked_key=selected_key),
        detail,
        meta,
    )


# =============================================================================
# Callback 4 — Déverrouiller le modèle
# =============================================================================


@callback(
    Output(ID_CONFIRM_BTN_ANALYSIS_INIT, "disabled", allow_duplicate=True),
    Output(ID_UNLOCK_BTN_ANALYSIS_INIT, "disabled", allow_duplicate=True),
    Output(ID_NEXT_PAGE_ANALYSIS_INIT, "disabled", allow_duplicate=True),
    Output(ID_NEXT_LINK_ANALYSIS_INIT, "style", allow_duplicate=True),
    Output(ID_LOCKED_STORE_ANALYSIS_INIT, "data", allow_duplicate=True),
    Output(GLOBAL_ID_KEY_LOADED_MODEL_ANALYSIS, "data", allow_duplicate=True),
    Output(ID_LOADING_ANALYSIS_INIT, "children", allow_duplicate=True),
    Output(ID_MODEL_LIST_ANALYSIS_INIT, "children", allow_duplicate=True),
    Output(ID_DETAIL_PANEL_ANALYSIS_INIT, "children", allow_duplicate=True),
    Input(ID_UNLOCK_BTN_ANALYSIS_INIT, "n_clicks"),
    State(ID_SELECTED_KEY_STORE_ANALYSIS_INIT, "data"),
    prevent_initial_call=True,
)
def unlock_model(n_clicks, selected_key):
    if not n_clicks:
        return (no_update,) * len(ctx.outputs_list)

    meta = training_cache.load_meta_by_key(selected_key)
    detail = build_detail_panel(meta, locked=False, ids=_METRICS_IDS) if meta else no_update

    return (
        selected_key is None,  # confirm: disabled if nothing selected
        True,  # unlock: always disabled after unlock
        True,  # next: disabled
        nav_off,
        False,
        None,
        "",
        render_model_list(selected_key=selected_key),
        detail,
    )


# =============================================================================
# Callback 5 — Mettre à jour la vue classification
# =============================================================================


@callback(
    Output(ID_CLF_VIEW_CONTENT_ANALYSIS_INIT, "children"),
    Output(ID_LOADING_ANALYSIS_INIT, "children", allow_duplicate=True),
    Input(ID_CLF_VIEW_SELECT_ANALYSIS_INIT, "value"),
    State(ID_METRICS_STORE_ANALYSIS_INIT, "data"),
    prevent_initial_call=True,
)
def update_clf_view(view, metrics):
    if not metrics or metrics.get("mode") != "classification":
        return (no_update,) * len(ctx.outputs_list)
    return render_clf_view(view, metrics["metrics"], metrics["model_name"]), ""


# =============================================================================
# Callback 6 — Mettre à jour la vue quantification
# =============================================================================


@callback(
    Output({"type": ID_QUANT_VIEW_CONTENT_ANALYSIS_INIT, "substance": ALL}, "children"),
    Output(ID_LOADING_ANALYSIS_INIT, "children", allow_duplicate=True),
    Input({"type": ID_QUANT_VIEW_SELECT_ANALYSIS_INIT, "substance": ALL}, "value"),
    State(ID_METRICS_STORE_ANALYSIS_INIT, "data"),
    prevent_initial_call=True,
)
def update_quant_view(views, metrics):
    if not metrics or metrics.get("mode") != "quantification" or not views:
        return [no_update] * len(views), no_update
    models = metrics["models"]
    clf_name = metrics.get("id_model_name", "svm")
    reg_name = metrics["model_name"]
    substances = metrics["meta"]["substances"]
    return [
        render_quant_view(view, substance, models.get(substance, {}), clf_name, reg_name)
        for view, substance in zip(views, substances)
    ], ""


# =============================================================================
# Callback 7 — Restaurer l'état de la page (navigation retour)
# =============================================================================


@callback(
    Output(ID_DETAIL_PANEL_ANALYSIS_INIT, "children", allow_duplicate=True),
    Output(ID_MODEL_LIST_ANALYSIS_INIT, "children", allow_duplicate=True),
    Output(ID_CONFIRM_BTN_ANALYSIS_INIT, "disabled", allow_duplicate=True),
    Output(ID_UNLOCK_BTN_ANALYSIS_INIT, "disabled", allow_duplicate=True),
    Output(ID_NEXT_PAGE_ANALYSIS_INIT, "disabled", allow_duplicate=True),
    Output(ID_NEXT_LINK_ANALYSIS_INIT, "style", allow_duplicate=True),
    Output(ID_LOADING_ANALYSIS_INIT, "children", allow_duplicate=True),
    Input("_pages_location", "pathname"),
    State(GLOBAL_ID_KEY_LOADED_MODEL_ANALYSIS, "data"),
    State(ID_META_STORE_ANALYSIS_INIT, "data"),
    prevent_initial_call="initial_duplicate",
)
def restore_page_state(pathname, locked_key, meta):
    if pathname != "/analyse/initialisation":
        raise PreventUpdate
    is_locked = locked_key is not None
    detail = (
        build_detail_panel(meta, locked=True, ids=_METRICS_IDS)
        if (is_locked and meta)
        else empty_detail()
    )
    return (
        detail,
        render_model_list(selected_key=locked_key, locked_key=locked_key if is_locked else None),
        is_locked,  # confirm: disabled if locked
        not is_locked,  # unlock: disabled if not locked
        not is_locked,  # next: disabled if not locked
        nav_on if is_locked else nav_off,
        "",
    )


# =============================================================================
# Callback 8a — Ouvrir le modal de suppression
# =============================================================================


@callback(
    Output(ID_DELETE_CONFIRM_MODAL_ANALYSIS_INIT, "is_open"),
    Output(ID_DELETE_KEY_STORE_ANALYSIS_INIT, "data"),
    Input({"type": "model-delete-btn", "key": ALL}, "n_clicks"),
    prevent_initial_call=True,
)
def open_delete_modal(n_clicks_list):
    if not any(n for n in n_clicks_list if n):
        return no_update, no_update
    triggered_id = ctx.triggered_id
    if not triggered_id or not isinstance(triggered_id, dict):
        return no_update, no_update
    key = triggered_id.get("key")
    if not key:
        return no_update, no_update
    return True, key


# =============================================================================
# Callback 8b — Confirmer ou annuler la suppression
# =============================================================================


@callback(
    Output(ID_DELETE_CONFIRM_MODAL_ANALYSIS_INIT, "is_open", allow_duplicate=True),
    Output(ID_MODEL_LIST_ANALYSIS_INIT, "children", allow_duplicate=True),
    Output(ID_DETAIL_PANEL_ANALYSIS_INIT, "children", allow_duplicate=True),
    Output(ID_SELECTED_KEY_STORE_ANALYSIS_INIT, "data", allow_duplicate=True),
    Output(ID_METRICS_STORE_ANALYSIS_INIT, "data", allow_duplicate=True),
    Output(ID_META_STORE_ANALYSIS_INIT, "data", allow_duplicate=True),
    Output(ID_CONFIRM_BTN_ANALYSIS_INIT, "disabled", allow_duplicate=True),
    Output(ID_LOADING_ANALYSIS_INIT, "children", allow_duplicate=True),
    Input(ID_DELETE_CONFIRM_BTN_ANALYSIS_INIT, "n_clicks"),
    Input("analysis-init-delete-cancel-btn", "n_clicks"),
    State(ID_DELETE_KEY_STORE_ANALYSIS_INIT, "data"),
    State(ID_SELECTED_KEY_STORE_ANALYSIS_INIT, "data"),
    State(GLOBAL_ID_KEY_LOADED_MODEL_ANALYSIS, "data"),
    prevent_initial_call=True,
)
def handle_delete(confirm_clicks, cancel_clicks, key_to_delete, current_selected_key, locked_key):
    n_rest = len(ctx.outputs_list) - 1

    if ctx.triggered_id == "analysis-init-delete-cancel-btn":
        return False, *(no_update,) * n_rest

    if not key_to_delete:
        return False, *(no_update,) * n_rest

    training_cache.delete_by_key(key_to_delete)

    if key_to_delete == current_selected_key:
        return (
            False,
            render_model_list(selected_key=None),
            empty_detail(),
            None,  # selected key store
            None,  # metrics store
            None,  # meta store
            True,
            "",
        )

    return (
        False,
        render_model_list(selected_key=current_selected_key, locked_key=locked_key),
        *(no_update,) * (n_rest - 2),
        "",
    )
