from __future__ import annotations

import json
import tempfile
from pathlib import Path

import dash_bootstrap_components as dbc
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, State, callback, ctx, html, no_update
from dash.dependencies import ALL
from dash.exceptions import PreventUpdate
from scipy.signal import find_peaks

from preprocessing.asc_to_preprocess import load_asc_spectrum
from preprocessing.calibrate import adapt_to_foreign_instrument
from ui.helpers.preproc_calib_helper import (
    N_PEAKS,
    OPTECH_PATH,
    PARA_REF_CM1,
    PARA_REF_PIXELS,
    RESOURCES_DIR,
    _decode_upload,
    _normalize,
    _stepper_style,
    build_assignment_table_body,
    instrument_dropdown_options,
    load_instrument_registry,
)


def register_calibration_callbacks(
    global_id_selected_spectra,
    ID_CALIBRATION_ASSIGNMENT_STORE,
    ID_CALIBRATION_ASSIGNMENT_TABLE,
    ID_CALIBRATION_COLLAPSE_STEP1,
    ID_CALIBRATION_COLLAPSE_STEP2,
    ID_CALIBRATION_DROPDOWN_TYPE,
    ID_CALIBRATION_INSTRUMENT_NAME_INPUT,
    ID_CALIBRATION_MODAL_STEP_STORE,
    ID_CALIBRATION_MODAL,
    ID_CALIBRATION_PEAKS_TABLE_STORE,
    ID_CALIBRATION_RESPONSE_UPLOAD_STATUS,
    ID_CALIBRATION_RESPONSE_UPLOAD,
    ID_CALIBRATION_RESULT_CONTAINER,
    ID_CALIBRATION_SAVE_BTN,
    ID_CALIBRATION_STEP1_RUN_BTN,
    ID_CALIBRATION_STEP2_BACK_BTN,
    ID_CALIBRATION_TRANSFER_GRAPH,
    ID_CALIBRATION_UPLOAD_PARA,
    ID_CALIBRATION_UPLOAD_STATUS,
    ID_CALIBRATION_VERIFY_BTN,
    ID_CALIBRATION_NAME_HINT,
    ID_CALIBRATION_STEPPER_CIRCLE_1,
    ID_CALIBRATION_STEPPER_CIRCLE_2,
    ID_CALIBRATION_AUTO_PX_PREFIX,
    ID_CALIBRATION_MANUAL_PX_PREFIX,
    ID_CALIBRATION_TRANSFER_RESULT_STORE,
    ID_CALIBRATION_MASTER_INVERT_SWITCH,
    ID_CALIBRATION_MASTER_GRAPH,
):

    # =========================================================================
    # CB 1 — Sync assignment table from global_id_selected_spectra
    # =========================================================================
    @callback(
        Output(ID_CALIBRATION_ASSIGNMENT_TABLE, "children"),
        Input(global_id_selected_spectra, "data"),
        Input(ID_CALIBRATION_ASSIGNMENT_STORE, "data"),
    )
    def sync_assignment_table(selected_spectra, assignments):
        selected_spectra = selected_spectra or []
        assignments = assignments or {}

        # Extract unique (dataset_label, x_unit) groups preserving order
        seen = set()
        groups: list[tuple[str, str]] = []
        for item in selected_spectra:
            dataset = item.get("dataset", "Import")
            x_unit = item.get("_x_unit", "px")
            key = (dataset, x_unit)
            if key not in seen:
                seen.add(key)
                groups.append(key)

        try:
            registry = load_instrument_registry()
        except Exception:
            registry = {}

        return build_assignment_table_body(
            groups=groups,
            assignments=assignments,
            registry=registry,
            id_dropdown_type=ID_CALIBRATION_DROPDOWN_TYPE,
        )

    # =========================================================================
    # CB 2 — Persist dropdown changes to assignment store
    # =========================================================================
    @callback(
        Output(ID_CALIBRATION_ASSIGNMENT_STORE, "data"),
        Input(
            {"type": ID_CALIBRATION_DROPDOWN_TYPE, "index": ALL},
            "value",
        ),
        State(global_id_selected_spectra, "data"),
        State(ID_CALIBRATION_ASSIGNMENT_STORE, "data"),
        prevent_initial_call=True,
    )
    def persist_assignment(dropdown_values, selected_spectra, assignments):
        if not dropdown_values or not selected_spectra:
            raise PreventUpdate

        assignments = assignments or {}

        # Rebuild groups in same order as CB1 to match dropdown indices
        seen = set()
        groups: list[tuple[str, str]] = []
        for item in selected_spectra:
            dataset = item.get("dataset", "Import")
            x_unit = item.get("_x_unit", "px")
            key = (dataset, x_unit)
            if key not in seen:
                seen.add(key)
                groups.append(key)

        # Only px groups get dropdowns — skip cm1 groups
        px_groups = [(d, u) for d, u in groups if u not in ("cm^-1", "cm-1")]

        updated = dict(assignments)
        for i, (dataset, x_unit) in enumerate(px_groups):
            if i < len(dropdown_values) and dropdown_values[i] is not None:
                store_key = f"{dataset}||{x_unit}"
                updated[store_key] = dropdown_values[i]

        return updated

    # =========================================================================
    # CB 3 — Update name hint text
    # =========================================================================
    @callback(
        Output(ID_CALIBRATION_INSTRUMENT_NAME_INPUT + "-name-hint", "children"),
        Output(ID_CALIBRATION_INSTRUMENT_NAME_INPUT + "-overwrite-warning", "children"),
        Input(ID_CALIBRATION_INSTRUMENT_NAME_INPUT, "value"),
    )
    def update_name_hint(name):
        if not name or not name.strip():
            return "Sera utilise comme prefixe : monlabo_calib.json", None
        clean = name.strip().lower().replace(" ", "_")
        calib_exists = (RESOURCES_DIR / f"{clean}_calib.json").exists()
        response_exists = any(
            (RESOURCES_DIR / f"{clean}_response{ext}").exists() for ext in (".txt", ".csv")
        )
        if calib_exists:
            files = f"{clean}_calib.json"
            if response_exists:
                files += f" et {clean}_response"
            warning = dbc.Alert(
                [
                    html.I(className="bi bi-exclamation-triangle-fill me-2"),
                    f"Une calibration \u00ab {clean} \u00bb existe d\u00e9j\u00e0 ({files}). "
                    "Elle sera \u00e9cras\u00e9e si vous continuez avec ce nom.",
                ],
                color="warning",
                className="py-1 px-2 mb-0",
                style={"fontSize": "0.78rem"},
            )
        else:
            warning = None
        return f"Sera sauvegarde : {clean}_calib.json", warning

    # =========================================================================
    # CB 4 — Update Para upload status + enable verify button
    # =========================================================================
    @callback(
        Output(ID_CALIBRATION_UPLOAD_STATUS, "children"),
        Output(ID_CALIBRATION_VERIFY_BTN, "disabled"),
        Input(ID_CALIBRATION_UPLOAD_PARA, "contents"),
        Input(ID_CALIBRATION_UPLOAD_PARA, "filename"),
        Input(ID_CALIBRATION_INSTRUMENT_NAME_INPUT, "value"),
    )
    def update_para_upload_status(contents, filename, name):
        has_file = bool(contents and filename)
        has_name = bool(name and name.strip())

        if has_file:
            status = f"Fichier chargé : {filename}"
        else:
            status = ""

        disabled = not (has_file and has_name)
        return status, disabled

    # =========================================================================
    # CB 5 — Update response upload status
    # =========================================================================
    @callback(
        Output(ID_CALIBRATION_RESPONSE_UPLOAD_STATUS, "children"),
        Input(ID_CALIBRATION_RESPONSE_UPLOAD, "contents"),
        Input(ID_CALIBRATION_RESPONSE_UPLOAD, "filename"),
    )
    def update_response_upload_status(contents, filename):
        if contents and filename:
            return f"Fichier chargé : {filename}"
        return ""

    # =========================================================================
    # CB 6 — Open modal + populate graph + auto-detect peaks
    # =========================================================================
    @callback(
        Output(ID_CALIBRATION_MODAL, "is_open"),
        Output(ID_CALIBRATION_TRANSFER_GRAPH, "figure"),
        Output(ID_CALIBRATION_PEAKS_TABLE_STORE, "data"),
        *[Output(f"{ID_CALIBRATION_AUTO_PX_PREFIX}-{i + 1}", "children") for i in range(N_PEAKS)],
        Output(ID_CALIBRATION_MODAL_STEP_STORE, "data", allow_duplicate=True),
        Output(ID_CALIBRATION_COLLAPSE_STEP1, "is_open", allow_duplicate=True),
        Output(ID_CALIBRATION_COLLAPSE_STEP2, "is_open", allow_duplicate=True),
        Output(ID_CALIBRATION_STEP1_RUN_BTN, "style", allow_duplicate=True),
        Output(ID_CALIBRATION_SAVE_BTN, "style", allow_duplicate=True),
        Output(ID_CALIBRATION_STEP2_BACK_BTN, "style", allow_duplicate=True),
        Output(ID_CALIBRATION_STEPPER_CIRCLE_1, "style", allow_duplicate=True),
        Output(ID_CALIBRATION_STEPPER_CIRCLE_2, "style", allow_duplicate=True),
        Input(ID_CALIBRATION_VERIFY_BTN, "n_clicks"),
        State(ID_CALIBRATION_UPLOAD_PARA, "contents"),
        State(ID_CALIBRATION_UPLOAD_PARA, "filename"),
        prevent_initial_call=True,
    )
    def open_modal_and_detect_peaks(n_clicks, contents, filename):
        if not n_clicks or not contents:
            raise PreventUpdate

        # --- Parse ASC ---
        try:
            file_bytes = _decode_upload(contents, filename)
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_path = Path(tmpdir) / filename
                tmp_path.write_bytes(file_bytes)
                df = load_asc_spectrum(tmp_path, mode="single_multicol")
        except Exception as e:
            empty_fig = go.Figure(
                layout=go.Layout(
                    height=260,
                    annotations=[
                        {
                            "text": f"Erreur : {e}",
                            "x": 0.5,
                            "y": 0.5,
                            "xref": "paper",
                            "yref": "paper",
                            "showarrow": False,
                            "font": {"color": "#dc3545", "size": 12},
                        }
                    ],
                    plot_bgcolor="white",
                    paper_bgcolor="white",
                    margin={"l": 0, "r": 0, "t": 40, "b": 0},
                )
            )
            return (
                True,
                empty_fig,
                {},
                *["Erreur" for _ in range(N_PEAKS)],
                1,  # step store → 1
                True,  # collapse step 1 open
                False,  # collapse step 2 closed
                {"display": "inline-flex"},  # run btn visible
                {"display": "none"},  # save btn hidden
                {"display": "none"},  # back btn hidden
                _stepper_style(True),  # stepper 1 active
                _stepper_style(False),  # stepper 2 inactive
            )

        # Average all repetitions
        x = df.iloc[0]["x"].astype(float)
        y_all = np.stack([row["y"].astype(float) for _, row in df.iterrows()])
        y = _normalize(y_all.mean(axis=0))

        # Auto-detect peaks — find up to 2x expected, sorted by prominence
        dynamic_range = float(y.max() - y.min())
        peak_indices, props = find_peaks(
            y,
            prominence=dynamic_range * 0.03,
            distance=15,
        )

        # Trier par prominence décroissante, garder top 7
        prominences = props["prominences"]
        sorted_by_prom = sorted(
            zip(x[peak_indices].tolist(), prominences.tolist()),
            key=lambda t: t[1],
            reverse=True,
        )
        top7 = sorted_by_prom[:N_PEAKS]

        if len(top7) < N_PEAKS:
            empty_fig = go.Figure(
                layout=go.Layout(
                    height=300,
                    margin={"l": 0, "r": 0, "t": 40, "b": 0},
                    plot_bgcolor="white",
                    paper_bgcolor="white",
                    annotations=[
                        {
                            "text": f"Seulement {len(top7)} pic(s) détecté(s) sur {N_PEAKS} attendus.<br>Veuillez charger un spectre avec un meilleur rapport signal/bruit.",
                            "x": 0.5,
                            "y": 0.5,
                            "xref": "paper",
                            "yref": "paper",
                            "showarrow": False,
                            "font": {"color": "#dc3545", "size": 12},
                            "align": "center",
                        }
                    ],
                )
            )
            return (
                True,
                empty_fig,
                {},
                *["—" for _ in range(N_PEAKS)],
                1,  # step store → 1
                True,  # collapse step 1 open
                False,  # collapse step 2 closed
                {"display": "inline-flex"},  # run btn visible
                {"display": "none"},  # save btn hidden
                {"display": "none"},  # back btn hidden
                _stepper_style(True),  # stepper 1 active
                _stepper_style(False),  # stepper 2 inactive
            )

        top7_sorted = sorted(top7, key=lambda t: t[0])
        auto_pixels = [px for px, _ in top7_sorted]

        peaks_store = {str(cm1): px for cm1, px in zip(PARA_REF_CM1, auto_pixels)}

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                mode="lines",
                line={"color": "#4c9be8", "width": 1.5},
                name="Para (moyenne)",
                showlegend=True,
            )
        )

        # All detected peaks (light markers)
        if len(peak_indices) > 0:
            fig.add_trace(
                go.Scatter(
                    x=x[peak_indices],
                    y=y[peak_indices],
                    mode="markers",
                    marker={"symbol": "triangle-down", "size": 7, "color": "rgba(76,155,232,0.5)"},
                    name="Pics detectes",
                    showlegend=True,
                )
            )

        # Reference vertical lines + numbered annotations
        for i, (cm1, px) in enumerate(zip(PARA_REF_CM1, auto_pixels)):
            if px is not None:
                y_at = float(np.interp(px, x, y))
                fig.add_vline(
                    x=px,
                    line={"color": "#cc3333", "width": 1, "dash": "dash"},
                )
                fig.add_annotation(
                    x=px,
                    y=1.05,
                    xref="x",
                    yref="paper",
                    text=f"#{i + 1}",
                    showarrow=False,
                    font={"size": 9, "color": "#cc3333"},
                )
                fig.add_trace(
                    go.Scatter(
                        x=[px],
                        y=[y_at],
                        mode="markers",
                        marker={"symbol": "triangle-down", "size": 9, "color": "#cc3333"},
                        showlegend=False,
                        hovertemplate=f"#{i + 1} — {cm1} cm⁻¹<br>px = {px:.0f}<extra></extra>",
                    )
                )

        fig.update_layout(
            height=300,
            margin={"l": 0, "r": 0, "t": 40, "b": 0},
            plot_bgcolor="white",
            paper_bgcolor="white",
            xaxis={"title": "Pixels (votre spectre)", "gridcolor": "rgba(0,0,0,0.06)"},
            yaxis={"title": "Intensité (u.a.)", "gridcolor": "rgba(0,0,0,0.06)"},
            legend={"x": 0.01, "y": 0.99, "bgcolor": "rgba(255,255,255,0.8)", "font": {"size": 10}},
        )

        # Auto-px span texts
        auto_px_texts = [
            f"{int(round(px))} px" if px is not None else "-- non detecte" for px in auto_pixels
        ]

        return (
            True,
            fig,
            peaks_store,
            *auto_px_texts,
            1,  # step store → 1
            True,  # collapse step 1 open
            False,  # collapse step 2 closed
            {"display": "inline-flex"},  # run btn visible
            {"display": "none"},  # save btn hidden
            {"display": "none"},  # back btn hidden
            _stepper_style(True),  # stepper 1 active
            _stepper_style(False),  # stepper 2 inactive
        )

    # =========================================================================
    # CB 7 — Modal step navigation (run + back)
    # =========================================================================
    @callback(
        Output(ID_CALIBRATION_MODAL_STEP_STORE, "data"),
        Output(ID_CALIBRATION_COLLAPSE_STEP1, "is_open"),
        Output(ID_CALIBRATION_COLLAPSE_STEP2, "is_open"),
        Output(ID_CALIBRATION_STEP1_RUN_BTN, "style"),
        Output(ID_CALIBRATION_SAVE_BTN, "style"),
        Output(ID_CALIBRATION_STEP2_BACK_BTN, "style"),
        Output(ID_CALIBRATION_STEPPER_CIRCLE_1, "style"),
        Output(ID_CALIBRATION_STEPPER_CIRCLE_2, "style"),
        Input(ID_CALIBRATION_STEP1_RUN_BTN, "n_clicks"),
        Input(ID_CALIBRATION_STEP2_BACK_BTN, "n_clicks"),
        State(ID_CALIBRATION_MODAL_STEP_STORE, "data"),
        State(ID_CALIBRATION_RESULT_CONTAINER, "children"),
        prevent_initial_call=True,
    )
    def navigate_modal_steps(n_run, n_back, current_step, result_children):
        triggered = ctx.triggered_id

        if triggered == ID_CALIBRATION_STEP1_RUN_BTN:
            # Only advance if transfer has been run (handled in CB8)
            # This button triggers CB8 first; CB7 advances after
            new_step = 2
        elif triggered == ID_CALIBRATION_STEP2_BACK_BTN:
            new_step = 1
        else:
            raise PreventUpdate

        step1_open = new_step == 1
        step2_open = new_step == 2

        # Footer button visibility
        run_style = {"display": "inline-flex"} if new_step == 1 else {"display": "none"}
        save_style = {"display": "inline-flex"} if new_step == 2 else {"display": "none"}
        back_style = {"display": "inline-flex"} if new_step == 2 else {"display": "none"}

        return (
            new_step,
            step1_open,
            step2_open,
            run_style,
            save_style,
            back_style,
            _stepper_style(new_step == 1),
            _stepper_style(new_step == 2),
        )

    # =========================================================================
    # CB 8 — Execute transfer + populate results
    # =========================================================================

    @callback(
        Output(ID_CALIBRATION_RESULT_CONTAINER, "children"),
        Output(ID_CALIBRATION_SAVE_BTN, "disabled"),
        Output(ID_CALIBRATION_TRANSFER_RESULT_STORE, "data"),
        Input(ID_CALIBRATION_STEP1_RUN_BTN, "n_clicks"),
        State(ID_CALIBRATION_PEAKS_TABLE_STORE, "data"),
        State(f"{ID_CALIBRATION_MANUAL_PX_PREFIX}-1", "value"),
        State(f"{ID_CALIBRATION_MANUAL_PX_PREFIX}-2", "value"),
        State(f"{ID_CALIBRATION_MANUAL_PX_PREFIX}-3", "value"),
        State(f"{ID_CALIBRATION_MANUAL_PX_PREFIX}-4", "value"),
        State(f"{ID_CALIBRATION_MANUAL_PX_PREFIX}-5", "value"),
        State(f"{ID_CALIBRATION_MANUAL_PX_PREFIX}-6", "value"),
        State(f"{ID_CALIBRATION_MANUAL_PX_PREFIX}-7", "value"),
        State(ID_CALIBRATION_INSTRUMENT_NAME_INPUT, "value"),
        prevent_initial_call=True,
    )
    def run_transfer(
        n_clicks,
        peaks_store,
        manual_px_1,
        manual_px_2,
        manual_px_3,
        manual_px_4,
        manual_px_5,
        manual_px_6,
        manual_px_7,
        instrument_name,
    ):
        if not n_clicks or not peaks_store:
            raise PreventUpdate

        manual_values = [
            manual_px_1,
            manual_px_2,
            manual_px_3,
            manual_px_4,
            manual_px_5,
            manual_px_6,
            manual_px_7,
        ]

        def _error(msg):
            return (dbc.Alert(msg, color="danger", className="mt-2"), True, None)

        # Build final pixel list: manual overrides auto
        foreign_pixels = []
        for i, cm1 in enumerate(PARA_REF_CM1):
            manual = manual_values[i]
            auto = peaks_store.get(str(cm1))
            if manual is not None:
                foreign_pixels.append(float(manual))
            elif auto is not None:
                foreign_pixels.append(float(auto))
            else:
                return _error(
                    f"Pic #{i + 1} ({cm1} cm⁻¹) : aucun pixel disponible. "
                    "Saisissez une valeur manuellement."
                )

        # Build foreign_peak_pairs in Mode A format
        # We need master pixels from Optech_calib.json
        if not OPTECH_PATH.exists():
            return _error("Optech_calib.json introuvable dans RESOURCES_DIR.")

        try:
            optech_artifact = json.loads(OPTECH_PATH.read_text(encoding="utf-8"))
        except Exception as e:
            return _error(f"Impossible de lire Optech_calib.json : {e}")

        try:
            master_para_pixels = optech_artifact["peak_pairs"]["Para"]["pixels"]
        except KeyError:
            return _error("Optech_calib.json ne contient pas de pics Para.")

        if len(master_para_pixels) != N_PEAKS:
            return _error(
                f"Optech_calib.json contient {len(master_para_pixels)} pics Para, "
                f"{N_PEAKS} attendus."
            )

        foreign_peak_pairs = {
            "Para": {
                "pixels_foreign": foreign_pixels,
                "pixels_master": [float(p) for p in master_para_pixels],
            }
        }

        # Run transfer
        try:
            calibrator = adapt_to_foreign_instrument(
                artifact=OPTECH_PATH,
                foreign_peak_pairs=foreign_peak_pairs,
                transfer_order=1,
            )
        except Exception as e:
            return _error(f"Erreur lors du transfert : {e}")

        artifact = calibrator._artifact
        metrics = artifact.get("metrics", {})
        rmse = metrics.get("rmse", float("nan"))
        order = artifact.get("order", "?")

        # Quality indicator
        if rmse < 1.0:
            rmse_color = "success"
            rmse_label = "Excellent"
        elif rmse < 2.0:
            rmse_color = "warning"
            rmse_label = "Acceptable"
        else:
            rmse_color = "danger"
            rmse_label = "Élevé — vérifiez les pics choisis"

        result_content = dbc.Card(
            dbc.CardBody(
                [
                    html.H5("Résultats de la nouvelle calibration", className="mb-3"),
                    html.Div(
                        [
                            html.Span(
                                "RMSE",
                                style={
                                    "fontSize": "0.8rem",
                                    "color": "#6c757d",
                                    "marginRight": "8px",
                                },
                            ),
                            dbc.Badge(
                                f"{rmse:.3f} cm⁻¹ — {rmse_label}",
                                color=rmse_color,
                                style={"fontSize": "0.82rem"},
                            ),
                        ],
                        style={"marginBottom": "6px"},
                    ),
                    html.Div(
                        [
                            html.Span(
                                "Degre polynome",
                                style={
                                    "fontSize": "0.8rem",
                                    "color": "#6c757d",
                                    "marginRight": "8px",
                                },
                            ),
                            html.Span(
                                str(order), style={"fontSize": "0.82rem", "fontWeight": "600"}
                            ),
                        ],
                        style={"marginBottom": "14px"},
                    ),
                    html.Hr(style={"borderColor": "#dee2e6", "margin": "8px 0 12px 0"}),
                    html.P(
                        [
                            "Prêt à sauvegarder sous ",
                            html.Code(
                                f"{instrument_name.strip().lower().replace(' ', '_')}_calib.json"
                                if instrument_name
                                else "?_calib.json"
                            ),
                        ],
                        style={"fontSize": "0.82rem", "color": "#6c757d", "marginBottom": "0"},
                    ),
                ]
            ),
            className="mt-2",
        )

        return result_content, False, artifact

    # =========================================================================
    # CB 9 — Save calib + response files, refresh registry, update dropdowns
    # =========================================================================
    @callback(
        Output(ID_CALIBRATION_ASSIGNMENT_STORE, "data", allow_duplicate=True),
        Output(
            {"type": ID_CALIBRATION_DROPDOWN_TYPE, "index": ALL},
            "options",
        ),
        Output(ID_CALIBRATION_MODAL, "is_open", allow_duplicate=True),
        Output(ID_CALIBRATION_UPLOAD_PARA, "contents"),
        Output(ID_CALIBRATION_UPLOAD_PARA, "filename"),
        Output(ID_CALIBRATION_RESPONSE_UPLOAD, "contents"),
        Output(ID_CALIBRATION_INSTRUMENT_NAME_INPUT, "value"),
        Output(ID_CALIBRATION_MODAL_STEP_STORE, "data", allow_duplicate=True),
        Output(ID_CALIBRATION_TRANSFER_RESULT_STORE, "data", allow_duplicate=True),
        Output(ID_CALIBRATION_PEAKS_TABLE_STORE, "data", allow_duplicate=True),
        Output(ID_CALIBRATION_RESULT_CONTAINER, "children", allow_duplicate=True),
        Input(ID_CALIBRATION_SAVE_BTN, "n_clicks"),
        State(ID_CALIBRATION_TRANSFER_RESULT_STORE, "data"),
        State(ID_CALIBRATION_INSTRUMENT_NAME_INPUT, "value"),
        State(ID_CALIBRATION_RESPONSE_UPLOAD, "contents"),
        State(ID_CALIBRATION_RESPONSE_UPLOAD, "filename"),
        State(ID_CALIBRATION_ASSIGNMENT_STORE, "data"),
        State(
            {"type": ID_CALIBRATION_DROPDOWN_TYPE, "index": ALL},
            "options",
        ),
        prevent_initial_call=True,
    )
    def save_calib(
        n_clicks,
        artifact,
        instrument_name,
        response_contents,
        response_filename,
        assignments,
        current_options_list,
    ):
        if not n_clicks or not artifact or not instrument_name:
            raise PreventUpdate

        key = instrument_name.strip().lower().replace(" ", "_")
        assignments = assignments or {}

        calib_path = RESOURCES_DIR / f"{key}_calib.json"
        try:
            calib_path.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
        except Exception:
            return (no_update,) * len(ctx.outputs_list)

        if response_contents and response_filename:
            try:
                response_bytes = _decode_upload(response_contents, response_filename)
                response_path = RESOURCES_DIR / f"{key}_response.txt"
                response_path.write_bytes(response_bytes)
            except Exception:
                pass
        else:
            for ext in (".txt", ".csv"):
                stale = RESOURCES_DIR / f"{key}_response{ext}"
                if stale.exists():
                    stale.unlink()

        try:
            registry = load_instrument_registry()
        except Exception:
            registry = {}

        new_options = instrument_dropdown_options(registry)
        updated_options_list = [new_options for _ in current_options_list]

        updated_assignments = dict(assignments)

        return (
            updated_assignments,
            updated_options_list,
            False,  # close modal
            None,  # clear para upload contents
            None,  # clear para upload filename
            None,  # clear response upload contents
            "",  # reset instrument name input
            1,  # reset modal back to step 1
            None,  # clear transfer result store
            None,  # clear peaks table store
            None,  # clear result container
        )

    @callback(
        Output(ID_CALIBRATION_MASTER_GRAPH, "figure"),
        Input(ID_CALIBRATION_MASTER_INVERT_SWITCH, "value"),
    )
    def update_master_graph(invert_value):
        inverted = bool(invert_value)

        master_path = RESOURCES_DIR / "Optech_para_master.csv"

        master_df = pd.read_csv(master_path)
        x_master = master_df.iloc[:, 0].to_numpy(dtype=float)
        y_master = _normalize(master_df.iloc[:, 1].to_numpy(dtype=float))

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=x_master,
                y=y_master,
                mode="lines",
                line={"color": "#e07b39", "width": 1.5},
                showlegend=False,
            )
        )

        for i, px_master in enumerate(PARA_REF_PIXELS):
            fig.add_vline(x=px_master, line={"color": "#cc3333", "width": 1, "dash": "dash"})
            fig.add_annotation(
                x=px_master,
                y=1.05,
                xref="x",
                yref="paper",
                text=f"#{i+1}",
                showarrow=False,
                font={"size": 9, "color": "#cc3333"},
            )

        fig.update_layout(
            height=300,
            margin={"l": 0, "r": 0, "t": 40, "b": 0},
            plot_bgcolor="white",
            paper_bgcolor="white",
            xaxis={
                "title": "Pixels (master)",
                "gridcolor": "rgba(0,0,0,0.06)",
                "autorange": "reversed" if inverted else True,
            },
            yaxis={"title": "Intensité (u.a.)", "gridcolor": "rgba(0,0,0,0.06)"},
        )
        return fig
