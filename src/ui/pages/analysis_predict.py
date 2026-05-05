from __future__ import annotations

import sys
import traceback
import warnings

import dash_bootstrap_components as dbc
import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, State, callback, html, no_update, register_page
from dash.exceptions import PreventUpdate

# Layout components
from ui.components.analysis_predict_layout import (
    detail_graph_card,
    detail_meta_card,
    detail_result_card,
    empty_graph,
    hidden_stores,
    run_card,
    summary_card,
    threshold_card,
)

# Helper functions
from ui.components.layout_chunks import model_banner
from ui.helpers.model_predict_helper import (
    _DEFAULT_CLF_THRESHOLD,
    _DEFAULT_SIGMA_THRESHOLD,
    _LogCapture,
    apply_threshold,
    build_clf_summary,
    build_detail_table,
    build_quant_summary,
    get_spectrum_xy,
    render_clf_result,
    render_log_console,
    render_meta_panel,
    render_quant_result,
    run_prediction_core,
)
from ui.ids.analysis_predict_ids import (
    ID_DETAIL_GRAPH_ANALYSIS_PREDICT,
    ID_DETAIL_META_ANALYSIS_PREDICT,
    ID_DETAIL_RESULT_CARD_ANALYSIS_PREDICT,
    ID_DETAIL_TABLE_ANALYSIS_PREDICT,
    ID_DOWNLOAD_ANALYSIS_PREDICT,
    ID_EXPORT_BTN_ANALYSIS_PREDICT,
    ID_GLOBAL_STATS_ANALYSIS_PREDICT,
    ID_HIDE_TOGGLE_ANALYSIS_PREDICT,
    ID_IMPORT_MODEL_BANNER_ANALYSIS_PREDICT,
    ID_LOG_CONSOLE_ANALYSIS_PREDICT,
    ID_RUN_BTN_ANALYSIS_PREDICT,
    ID_STORE_PREDICTIONS_ANALYSIS_PREDICT,
    ID_SUMMARY_BADGE_ANALYSIS_PREDICT,
    ID_SUMMARY_TABLE_ANALYSIS_PREDICT,
    ID_THRESHOLD_CARD_ANALYSIS_PREDICT,
    ID_THRESHOLD_LABEL_ANALYSIS_PREDICT,
    ID_THRESHOLD_SLIDER_ANALYSIS_PREDICT,
)
from ui.ids.global_ids import GLOBAL_ID_KEY_LOADED_MODEL_ANALYSIS
from ui.state import analysis_preproc_cache, analysis_preproc_manager

register_page(__name__, path="/analyse/prediction", name="Prédiction")


# =============================================================================
# Layout
# =============================================================================


def layout():
    return dbc.Container(
        [
            *hidden_stores(),
            dbc.Row(
                [
                    dbc.Col(
                        [
                            html.Div(id=ID_IMPORT_MODEL_BANNER_ANALYSIS_PREDICT),
                            run_card(),
                            threshold_card(),
                            summary_card(),
                        ],
                        width=5,
                    ),
                    dbc.Col(
                        [detail_graph_card(), detail_result_card(), detail_meta_card()],
                        width=7,
                    ),
                ],
                className="g-3",
            ),
        ],
        fluid=True,
    )


# =============================================================================
# Callback 0 — Activation du bouton selon modèle chargé
# =============================================================================


@callback(
    Output(ID_RUN_BTN_ANALYSIS_PREDICT, "disabled"),
    Output(ID_IMPORT_MODEL_BANNER_ANALYSIS_PREDICT, "children"),
    Input(GLOBAL_ID_KEY_LOADED_MODEL_ANALYSIS, "data"),
)
def toggle_run_button(model_key: str | None) -> tuple[bool, dbc.Alert]:
    return not bool(model_key), model_banner(model_key)


# =============================================================================
# Callback 1 — Lancer la prédiction
# =============================================================================


@callback(
    Output(ID_STORE_PREDICTIONS_ANALYSIS_PREDICT, "data"),
    Output(ID_SUMMARY_BADGE_ANALYSIS_PREDICT, "children"),
    Output(ID_EXPORT_BTN_ANALYSIS_PREDICT, "disabled"),
    Output(ID_THRESHOLD_SLIDER_ANALYSIS_PREDICT, "value"),
    Output(ID_THRESHOLD_CARD_ANALYSIS_PREDICT, "style"),
    Output(ID_RUN_BTN_ANALYSIS_PREDICT, "disabled", allow_duplicate=True),
    Output(ID_LOG_CONSOLE_ANALYSIS_PREDICT, "children"),
    Input(ID_RUN_BTN_ANALYSIS_PREDICT, "n_clicks"),
    State(GLOBAL_ID_KEY_LOADED_MODEL_ANALYSIS, "data"),
    prevent_initial_call=True,
)
def run_prediction(n_clicks, model_key):
    log_lines: list[str] = []

    def _log(msg: str):
        log_lines.append(msg)

    def _fail(*extra_lines: str):
        for line in extra_lines:
            _log(line)
        return (
            [],
            "0 spectre(s)",
            True,
            no_update,
            {"display": "none"},
            False,
            render_log_console(log_lines),
        )

    if not n_clicks:
        raise PreventUpdate

    if not model_key:
        return _fail("[ERREUR] Aucun modèle sélectionné.")

    if not analysis_preproc_manager._completed:
        return _fail(
            "[ERREUR] Aucun spectre prétraité disponible pour l'analyse.",
            "         Veuillez d'abord lancer le prétraitement dans l'onglet Analyse.",
        )

    old_out, old_err = sys.stdout, sys.stderr
    cap = _LogCapture(_log)
    sys.stdout = sys.stderr = cap

    result = None
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = run_prediction_core(model_key, log_lines)
        for w in caught:
            _log(f"[WARNING] {w.category.__name__}: {w.message}")
    except Exception:
        exc_lines = traceback.format_exc().strip().splitlines()
        for line in exc_lines:
            _log(f"[ERREUR] {line}")
    finally:
        sys.stdout, sys.stderr = old_out, old_err

    if result is None:
        return _fail()

    predictions, mode = result
    default_threshold = (
        _DEFAULT_CLF_THRESHOLD if mode == "classification" else _DEFAULT_SIGMA_THRESHOLD
    )

    console = render_log_console(log_lines) if log_lines else html.Div()

    return (
        predictions,
        f"{len(predictions)} spectre(s)",
        False,
        default_threshold,
        {"display": "block"},
        False,
        console,
    )


# =============================================================================
# Callback 2 — Mise à jour résumé selon seuil + toggle
# =============================================================================


@callback(
    Output(ID_SUMMARY_TABLE_ANALYSIS_PREDICT, "children"),
    Output(ID_GLOBAL_STATS_ANALYSIS_PREDICT, "children"),
    Output(ID_THRESHOLD_LABEL_ANALYSIS_PREDICT, "children"),
    Input(ID_THRESHOLD_SLIDER_ANALYSIS_PREDICT, "value"),
    Input(ID_HIDE_TOGGLE_ANALYSIS_PREDICT, "value"),
    State(ID_STORE_PREDICTIONS_ANALYSIS_PREDICT, "data"),
    prevent_initial_call=True,
)
def update_summary(threshold, hide_rejected, predictions):
    if not predictions:
        raise PreventUpdate

    task = predictions[0]["task"]
    tagged = apply_threshold(predictions, threshold, task)

    label = (
        f"Seuil de confiance minimum : {threshold} %"
        if task == "classification"
        else f"Seuil de σ relatif maximum : {threshold} %  (std / |concentration|)"
    )

    detail_table = build_detail_table(tagged, hide_rejected=bool(hide_rejected))
    global_stats = (
        build_clf_summary(tagged) if task == "classification" else build_quant_summary(tagged)
    )

    return detail_table, global_stats, label


# =============================================================================
# Callback 3 — Clic sur une ligne → affichage détail
# =============================================================================


@callback(
    Output(ID_DETAIL_GRAPH_ANALYSIS_PREDICT, "figure"),
    Output(ID_DETAIL_RESULT_CARD_ANALYSIS_PREDICT, "children"),
    Output(ID_DETAIL_META_ANALYSIS_PREDICT, "children"),
    Input(ID_DETAIL_TABLE_ANALYSIS_PREDICT, "active_cell"),
    State(ID_DETAIL_TABLE_ANALYSIS_PREDICT, "derived_virtual_data"),
    State(ID_DETAIL_TABLE_ANALYSIS_PREDICT, "page_current"),
    State(ID_DETAIL_TABLE_ANALYSIS_PREDICT, "page_size"),
    State(ID_STORE_PREDICTIONS_ANALYSIS_PREDICT, "data"),
    State(ID_THRESHOLD_SLIDER_ANALYSIS_PREDICT, "value"),
    prevent_initial_call=True,
)
def update_spectrum_view(
    active_cell, virtual_data, page_current, page_size, predictions, threshold
):
    if not active_cell or not predictions or not virtual_data:
        raise PreventUpdate

    row_idx = active_cell.get("row")
    if row_idx is None:
        raise PreventUpdate

    # Calculer l'index réel dans virtual_data
    page_current = page_current or 0
    page_size = page_size or 12
    real_idx = page_current * page_size + row_idx

    if real_idx >= len(virtual_data):
        raise PreventUpdate

    uid = virtual_data[real_idx].get("uid")
    pred = next((p for p in predictions if p["uid"] == uid), None)
    if pred is None:
        raise PreventUpdate

    task = pred["task"]
    tagged = apply_threshold([pred], threshold or 0, task)[0]

    # Recharger x et y depuis le cache à la volée
    x, y = [], []
    items = analysis_preproc_manager.table_data or []
    item = next((i for i in items if i["uid"] == uid), None)
    if item:
        df = analysis_preproc_cache.load_batch(
            items=[item],
            config_by_dataset=analysis_preproc_manager.config_by_dataset,
        )
        if df is not None and not df.empty:
            row_data = df.to_dict("records")[0]
            x, y = get_spectrum_xy(row_data)

    if x and y:
        line_color = "#adb5bd" if tagged.get("rejected") else "#2c7be5"
        fig = go.Figure(
            go.Scatter(
                x=x,
                y=y,
                mode="lines",
                line={"color": line_color, "width": 1.5},
                name=tagged["name"],
            )
        )
        fig.update_layout(
            template="plotly_white",
            height=360,
            margin={"t": 20, "b": 40, "l": 50, "r": 20},
            xaxis_title="Nombre d'onde (cm⁻¹)",
            yaxis_title="Intensité",
            showlegend=False,
        )
    else:
        fig = empty_graph()

    result_content = (
        render_clf_result(tagged) if task == "classification" else render_quant_result(tagged)
    )

    return fig, result_content, render_meta_panel(tagged.get("meta", {}))


# =============================================================================
# Callback 4 — Export CSV
# =============================================================================


@callback(
    Output(ID_DOWNLOAD_ANALYSIS_PREDICT, "data"),
    Input(ID_EXPORT_BTN_ANALYSIS_PREDICT, "n_clicks"),
    State(ID_STORE_PREDICTIONS_ANALYSIS_PREDICT, "data"),
    State(ID_THRESHOLD_SLIDER_ANALYSIS_PREDICT, "value"),
    prevent_initial_call=True,
)
def export_csv(n_clicks, predictions, threshold):
    if not n_clicks or not predictions:
        raise PreventUpdate

    task = predictions[0].get("task", "classification")
    tagged = apply_threshold(predictions, threshold or 0, task)
    accepted = [p for p in tagged if not p.get("rejected", False)]

    if not accepted:
        raise PreventUpdate

    if task == "classification":
        df_out = pd.DataFrame(
            [
                {
                    "spectra_id": p["uid"],
                    "classe_predite": p.get("classe_predite", ""),
                    "confiance": p.get("confiance", ""),
                }
                for p in accepted
            ],
            columns=["spectra_id", "classe_predite", "confiance"],
        )
    else:
        max_substances = max((len(p.get("substances", [])) for p in accepted), default=0)
        records = []
        for p in accepted:
            row = {"spectra_id": p["uid"]}
            subs = p.get("substances", [])
            for i in range(max_substances):
                row[f"espece_{i + 1}"] = subs[i] if i < len(subs) else ""
                row[f"concentration_{i + 1}"] = p.get(f"concentration_{i + 1}", float("nan"))
                row[f"confiance_{i + 1}"] = p.get(f"confiance_{i + 1}", float("nan"))
            records.append(row)

        cols = ["spectra_id"]
        for i in range(max_substances):
            cols += [f"espece_{i + 1}", f"concentration_{i + 1}", f"confiance_{i + 1}"]
        df_out = pd.DataFrame(records, columns=cols)

    return {
        "content": df_out.to_csv(index=False, encoding="utf-8-sig"),
        "filename": "predictions_raman.csv",
        "type": "text/csv",
        "base64": False,
    }
