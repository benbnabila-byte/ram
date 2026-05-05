from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from dash import callback, ctx, no_update
from dash.dependencies import Input, Output, State
from dash.exceptions import PreventUpdate

from ui.components.data.graph_and_metadata_card import render_metadata_panel
from ui.components.layout_chunks import row_with_text_and_slider
from ui.components.preproc.baseline_tab import baseline_linear_to_log
from ui.helpers.data_helper import build_raw_spectrum_figure, item_metadata
from ui.helpers.global_helper import nav_off, nav_on
from ui.helpers.preproc_helper import (
    build_checklist_options,
    build_config_summary,
    build_preproc_config,
    build_preproc_figure,
)
from ui.ids.global_ids import GLOBAL_ID_NAVIGATION_LOCK


def register_preproc_callbacks(
    # ── Activation tab ────────────────────────────────────────────────────────
    ID_ROI_ENABLE,
    ID_NOISE_ENABLE,
    ID_BASELINE_ENABLE,
    ID_CALIBRATION_ENABLE,
    ID_NORMALIZATION_ENABLE,
    ID_RESAMPLING_ENABLE,
    ID_PREPROCESSED_ENABLE,
    ID_DERIVATIVES_ENABLE,
    ID_FEATURES_ENABLE,
    ID_FEATURES_DERIV_CHOICE,
    ID_FEATURES_DERIV_CHOICE_COLLAPSE,
    # ── Tabs ──────────────────────────────────────────────────────────────────
    ID_ROI_TAB,
    ID_NOISE_TAB,
    ID_BASELINE_TAB,
    ID_CALIBRATION_TAB,
    ID_NORMALIZATION_TAB,
    ID_RESAMPLING_TAB,
    ID_DERIVATIVES_TAB,
    ID_FEATURES_TAB,
    # ── ROI ───────────────────────────────────────────────────────────────────
    ID_ROI_MIN,
    ID_ROI_MAX,
    # ── Noise ─────────────────────────────────────────────────────────────────
    ID_NOISE_SPIKE_SIGMA,
    ID_NOISE_SPIKE_WINDOW,
    ID_NOISE_SG_WINDOW,
    ID_NOISE_SG_POLYORDER,
    ID_NOISE_WAVELET_ENABLE,
    ID_NOISE_WAVELET_COLLAPSE,
    ID_NOISE_WAVELET,
    ID_NOISE_WAVELET_LEVEL,
    # ── Baseline ──────────────────────────────────────────────────────────────
    ID_BASELINE_METHOD,
    ID_BASELINE_LAM,
    ID_BASELINE_LAM_TOOLTIP,
    ID_BASELINE_P,
    ID_BASELINE_NITER,
    # ── Normalization ─────────────────────────────────────────────────────────
    ID_NORMALIZATION_METHOD,
    # ── Resampling ────────────────────────────────────────────────────────────
    ID_RESAMPLING_MODE,
    ID_RESAMPLING_PARAMETER_CONTAINER,
    ID_RESAMPLING_KIND,
    ID_RESAMPLING_NPOINTS,
    ID_RESAMPLING_NPOINTS_STORE,
    ID_RESAMPLING_STEP,
    ID_RESAMPLING_STEP_STORE,
    # ── Derivatives ───────────────────────────────────────────────────────────
    ID_FEATURES_DERIV_WINDOW,
    ID_FEATURES_DERIV_POLY,
    # ── Features ──────────────────────────────────────────────────────────────
    ID_FEATURES_DETECTION_PROMINENCE_AUTO,
    ID_FEATURES_DETECTION_PROMINENCE_VALUE,
    ID_FEATURES_DETECTION_DISTANCE,
    ID_FEATURES_DETECTION_RELATIVE_THRESHOLD,
    ID_FEATURES_DETECTION_NOISE_SENSITIVITY,
    ID_FEATURES_DETECTION_MAX_PEAKS,
    ID_FEATURES_ADJUSTMENT_WINDOW,
    ID_FEATURES_ADJUSTMENT_BASELINE,
    ID_FEATURES_ADJUSTMENT_QUALITY,
    ID_FEATURES_ADJUSTMENT_MERGE_DISTANCE,
    ID_FEATURES_ADJUSTMENT_OVERLAP_FACTOR,
    ID_FEATURES_RETAINED_SORT_CRITERION,
    ID_FEATURES_RETAINED_NB_PEAKS,
    # ── Running tab ───────────────────────────────────────────────────────────
    ID_BUTTON_SAVE_CONFIG,
    ID_BUTTON_START,
    ID_BUTTON_STOP,
    ID_BUTTON_BACK_TO_CONFIG,
    ID_LOADING_START,
    ID_INTERVAL,
    ID_PROGRESS,
    ID_PROGRESS_TEXT,
    ID_STATE_STORE,
    ID_CONFIG_STORE,
    ID_CONFIG_SUMMARY,
    ID_NEXT_PAGE,
    ID_NEXT_LINK,
    # ── Calibration store ─────────────────────────────────────────────────────
    ID_CALIBRATION_ASSIGNMENT_STORE,
    # ── Selection / graph ─────────────────────────────────────────────────────
    ID_TABLE,
    ID_COUNTER,
    ID_GRAPH,
    ID_META,
    ID_VIEW_CHECKS,
    ID_VIEW_CHECKS_WRAP,
    # ── Non-ID parameters ─────────────────────────────────────────────────────
    global_spectra_id,  # e.g. GLOBAL_ID_TRAINING_SPECTRA or GLOBAL_ID_ANALYSIS_SPECTRA
    step,  # entrainement or analyse
    manager,  # PreprocessingManager instance
    cache,  # PreprocessedCache instance
):

    # ── toggle_tabs ───────────────────────────────────────────────────────────

    @callback(
        Output(ID_ROI_TAB, "disabled", allow_duplicate=True),
        Output(ID_NOISE_TAB, "disabled", allow_duplicate=True),
        Output(ID_BASELINE_TAB, "disabled", allow_duplicate=True),
        Output(ID_CALIBRATION_TAB, "disabled", allow_duplicate=True),
        Output(ID_NORMALIZATION_TAB, "disabled", allow_duplicate=True),
        Output(ID_RESAMPLING_TAB, "disabled", allow_duplicate=True),
        Output(ID_DERIVATIVES_TAB, "disabled", allow_duplicate=True),
        Output(ID_FEATURES_TAB, "disabled", allow_duplicate=True),
        Input(ID_ROI_ENABLE, "value"),
        Input(ID_NOISE_ENABLE, "value"),
        Input(ID_BASELINE_ENABLE, "value"),
        Input(ID_CALIBRATION_ENABLE, "value"),
        Input(ID_NORMALIZATION_ENABLE, "value"),
        Input(ID_RESAMPLING_ENABLE, "value"),
        Input(ID_DERIVATIVES_ENABLE, "value"),
        Input(ID_FEATURES_ENABLE, "value"),
        prevent_initial_call="initial_duplicate",
    )
    def toggle_tabs(
        roi_on,
        noise_on,
        baseline_on,
        calibration_on,
        normalization_on,
        resampling_on,
        derivatives_on,
        features_on,
    ):
        return (
            not roi_on,
            not noise_on,
            not baseline_on,
            not calibration_on,
            not normalization_on,
            not resampling_on,
            not derivatives_on,
            not features_on,
        )

    # ── sync_output_switches ──────────────────────────────────────────────────

    @callback(
        Output(ID_ROI_ENABLE, "value", allow_duplicate=True),
        Output(ID_NOISE_ENABLE, "value", allow_duplicate=True),
        Output(ID_BASELINE_ENABLE, "value", allow_duplicate=True),
        Output(ID_CALIBRATION_ENABLE, "value", allow_duplicate=True),
        Output(ID_NORMALIZATION_ENABLE, "value", allow_duplicate=True),
        Output(ID_RESAMPLING_ENABLE, "value", allow_duplicate=True),
        Output(ID_PREPROCESSED_ENABLE, "value", allow_duplicate=True),
        Output(ID_DERIVATIVES_ENABLE, "value", allow_duplicate=True),
        Output(ID_FEATURES_ENABLE, "value", allow_duplicate=True),
        Output(ID_FEATURES_DERIV_CHOICE, "value", allow_duplicate=True),
        Input(ID_ROI_ENABLE, "value"),
        Input(ID_NOISE_ENABLE, "value"),
        Input(ID_BASELINE_ENABLE, "value"),
        Input(ID_CALIBRATION_ENABLE, "value"),
        Input(ID_NORMALIZATION_ENABLE, "value"),
        Input(ID_RESAMPLING_ENABLE, "value"),
        Input(ID_PREPROCESSED_ENABLE, "value"),
        Input(ID_DERIVATIVES_ENABLE, "value"),
        Input(ID_FEATURES_ENABLE, "value"),
        Input(ID_FEATURES_DERIV_CHOICE, "value"),
        prevent_initial_call=True,
    )
    def sync_output_switches(
        roi_on,
        noise_on,
        baseline_on,
        calibration_on,
        normalization_on,
        resampling_on,
        preprocessed_on,
        derivatives_on,
        features_on,
        deriv_choice,
    ):
        triggered = ctx.triggered_id

        roi = no_update
        noise = no_update
        baseline = no_update
        calibration = no_update
        normalization = no_update
        resampling = no_update
        preprocessed = no_update
        derivatives = no_update
        features = no_update
        choice = no_update

        if triggered == ID_ROI_ENABLE:
            if not roi_on and features_on:
                features = False
            if not preprocessed_on:
                preprocessed = True

        elif triggered == ID_NOISE_ENABLE:
            if not preprocessed_on:
                preprocessed = True

        elif triggered == ID_BASELINE_ENABLE:
            if not preprocessed_on:
                preprocessed = True

        elif triggered == ID_CALIBRATION_ENABLE:
            if not preprocessed_on:
                preprocessed = True

        elif triggered == ID_NORMALIZATION_ENABLE:
            if not preprocessed_on:
                preprocessed = True

        elif triggered == ID_RESAMPLING_ENABLE:
            if not resampling_on and features_on:
                features = False
            if not preprocessed_on:
                preprocessed = True

        elif triggered == ID_PREPROCESSED_ENABLE:
            if not preprocessed_on:
                roi = False
                noise = False
                baseline = False
                calibration = False
                normalization = False
                resampling = False
                derivatives = False
                features = False
            else:
                calibration = True

        elif triggered == ID_DERIVATIVES_ENABLE:
            if derivatives_on:
                preprocessed = True
            else:
                if deriv_choice in ("d0_smooth", "d2"):
                    choice = "d0"

        elif triggered == ID_FEATURES_ENABLE:
            if features_on:
                roi = True
                resampling = True
                preprocessed = True

        elif triggered == ID_FEATURES_DERIV_CHOICE:
            if deriv_choice in ("d0_smooth", "d2"):
                derivatives = True

        if (not features) or (not features_on):
            choice = "d0"

        calibration = preprocessed if preprocessed is True else calibration

        return (
            roi,
            noise,
            baseline,
            calibration,
            normalization,
            resampling,
            preprocessed,
            derivatives,
            features,
            choice,
        )

    # ── toggle_peak_source ────────────────────────────────────────────────────

    @callback(
        Output(ID_FEATURES_DERIV_CHOICE_COLLAPSE, "is_open"),
        Input(ID_FEATURES_ENABLE, "value"),
    )
    def toggle_peak_source(features_on):
        return bool(features_on)

    # ── sync_sliders ──────────────────────────────────────────────────────────

    @callback(
        Output(ID_ROI_MIN, "value"),
        Output(ID_ROI_MAX, "value"),
        Input(ID_ROI_MIN, "value"),
        Input(ID_ROI_MAX, "value"),
    )
    def sync_sliders(min_val, max_val):
        if not ctx.triggered:
            return min_val, max_val
        triggered_id = ctx.triggered[0]["prop_id"].split(".")[0]
        if triggered_id == ID_ROI_MIN:
            if min_val >= max_val:
                max_val = min_val + 50
        elif triggered_id == ID_ROI_MAX:
            if max_val <= min_val:
                min_val = max_val - 50
        return min_val, max_val

    # ── toggle_wavelet_params ─────────────────────────────────────────────────

    @callback(
        Output(ID_NOISE_WAVELET, "disabled"),
        Output(ID_NOISE_WAVELET_LEVEL, "disabled"),
        Output(ID_NOISE_WAVELET_COLLAPSE, "is_open"),
        Input(ID_NOISE_WAVELET_ENABLE, "value"),
    )
    def toggle_wavelet_params(enabled):
        return not enabled, not enabled, enabled

    # ── toggle_baseline_parameters ────────────────────────────────────────────

    @callback(
        Output(ID_BASELINE_P, "disabled"),
        Output(ID_BASELINE_LAM, "disabled"),
        Input(ID_BASELINE_METHOD, "value"),
    )
    def toggle_baseline_parameters(method):
        if method == "als":
            return False, False
        elif method == "airpls":
            return True, False
        elif method == "snip":
            return True, True
        return True, True

    # ── update_tooltip ────────────────────────────────────────────────────────

    @callback(
        Output(ID_BASELINE_LAM_TOOLTIP, "children"),
        Input(ID_BASELINE_LAM, "value"),
    )
    def update_tooltip(value):
        return f"λ = {baseline_linear_to_log(value):.3e}"

    # ── save_step ─────────────────────────────────────────────────────────────

    @callback(
        Output(ID_RESAMPLING_STEP_STORE, "data"),
        Input(ID_RESAMPLING_STEP, "value"),
        prevent_initial_call=True,
    )
    def save_step(value):
        return value

    # ── save_npoints ──────────────────────────────────────────────────────────

    @callback(
        Output(ID_RESAMPLING_NPOINTS_STORE, "data"),
        Input(ID_RESAMPLING_NPOINTS, "value"),
        prevent_initial_call=True,
    )
    def save_npoints(value):
        return value

    # ── update_resample_param ─────────────────────────────────────────────────

    @callback(
        Output(ID_RESAMPLING_PARAMETER_CONTAINER, "children"),
        Input(ID_RESAMPLING_MODE, "value"),
        State(ID_RESAMPLING_NPOINTS_STORE, "data"),
        State(ID_RESAMPLING_STEP_STORE, "data"),
    )
    def update_resample_param(mode, n_points_init, step_init):
        if mode == "n_points":
            return row_with_text_and_slider(
                text="Nombre de points",
                slider_id=ID_RESAMPLING_NPOINTS,
                slider_min=2,
                slider_max=4096,
                slider_step=1,
                slider_value=n_points_init or 2048,
                slider_marks=[2, 512, 1024, 2048, 4096],
                className="",
            )
        else:
            return row_with_text_and_slider(
                text="Pas Δν (cm⁻¹)",
                slider_id=ID_RESAMPLING_STEP,
                slider_min=0.01,
                slider_max=5,
                slider_step=0.01,
                slider_value=step_init or 1.0,
                slider_marks=[0.01, 0.5, 1, 2, 5],
                className="",
            )

    # ── toggle_prominence_input ───────────────────────────────────────────────

    @callback(
        Output(ID_FEATURES_DETECTION_PROMINENCE_VALUE, "disabled"),
        Input(ID_FEATURES_DETECTION_PROMINENCE_AUTO, "value"),
    )
    def toggle_prominence_input(auto_enabled):
        return auto_enabled

    # ── sync_peak_sliders ─────────────────────────────────────────────────────

    @callback(
        Output(ID_FEATURES_RETAINED_NB_PEAKS, "value"),
        Output(ID_FEATURES_DETECTION_MAX_PEAKS, "value"),
        Input(ID_FEATURES_RETAINED_NB_PEAKS, "value"),
        Input(ID_FEATURES_DETECTION_MAX_PEAKS, "value"),
    )
    def sync_peak_sliders(retained_val, detection_val):
        if not ctx.triggered:
            return retained_val, detection_val
        triggered_id = ctx.triggered_id
        if triggered_id == ID_FEATURES_RETAINED_NB_PEAKS:
            if retained_val > detection_val:
                detection_val = retained_val + 10
        elif triggered_id == ID_FEATURES_DETECTION_MAX_PEAKS:
            if detection_val < retained_val:
                retained_val = detection_val - 10 if detection_val >= 10 else 1
        return retained_val, detection_val

    # ── build_config_dict_and_update_summary ──────────────────────────────────

    @callback(
        Output(ID_CONFIG_SUMMARY, "children"),
        Output(ID_CONFIG_STORE, "data"),
        Input(ID_PREPROCESSED_ENABLE, "value"),
        Input(ID_CALIBRATION_ENABLE, "value"),
        Input(ID_CALIBRATION_ASSIGNMENT_STORE, "data"),
        Input(ID_ROI_ENABLE, "value"),
        Input(ID_ROI_MIN, "value"),
        Input(ID_ROI_MAX, "value"),
        Input(ID_NOISE_ENABLE, "value"),
        Input(ID_NOISE_SPIKE_SIGMA, "value"),
        Input(ID_NOISE_SPIKE_WINDOW, "value"),
        Input(ID_NOISE_SG_WINDOW, "value"),
        Input(ID_NOISE_SG_POLYORDER, "value"),
        Input(ID_NOISE_WAVELET_ENABLE, "value"),
        Input(ID_NOISE_WAVELET, "value"),
        Input(ID_NOISE_WAVELET_LEVEL, "value"),
        Input(ID_BASELINE_ENABLE, "value"),
        Input(ID_BASELINE_METHOD, "value"),
        Input(ID_BASELINE_LAM, "value"),
        Input(ID_BASELINE_P, "value"),
        Input(ID_BASELINE_NITER, "value"),
        Input(ID_NORMALIZATION_ENABLE, "value"),
        Input(ID_NORMALIZATION_METHOD, "value"),
        Input(ID_RESAMPLING_ENABLE, "value"),
        Input(ID_RESAMPLING_MODE, "value"),
        Input(ID_RESAMPLING_NPOINTS_STORE, "data"),
        Input(ID_RESAMPLING_STEP_STORE, "data"),
        Input(ID_RESAMPLING_KIND, "value"),
        Input(ID_DERIVATIVES_ENABLE, "value"),
        Input(ID_FEATURES_DERIV_WINDOW, "value"),
        Input(ID_FEATURES_DERIV_POLY, "value"),
        Input(ID_FEATURES_ENABLE, "value"),
        Input(ID_FEATURES_DERIV_CHOICE, "value"),
        Input(ID_FEATURES_DETECTION_PROMINENCE_AUTO, "value"),
        Input(ID_FEATURES_DETECTION_PROMINENCE_VALUE, "value"),
        Input(ID_FEATURES_DETECTION_DISTANCE, "value"),
        Input(ID_FEATURES_DETECTION_RELATIVE_THRESHOLD, "value"),
        Input(ID_FEATURES_DETECTION_NOISE_SENSITIVITY, "value"),
        Input(ID_FEATURES_DETECTION_MAX_PEAKS, "value"),
        Input(ID_FEATURES_ADJUSTMENT_WINDOW, "value"),
        Input(ID_FEATURES_ADJUSTMENT_BASELINE, "value"),
        Input(ID_FEATURES_ADJUSTMENT_QUALITY, "value"),
        Input(ID_FEATURES_ADJUSTMENT_MERGE_DISTANCE, "value"),
        Input(ID_FEATURES_ADJUSTMENT_OVERLAP_FACTOR, "value"),
        Input(ID_FEATURES_RETAINED_SORT_CRITERION, "value"),
        Input(ID_FEATURES_RETAINED_NB_PEAKS, "value"),
        prevent_initial_call=True,
    )
    def build_config_dict_and_update_summary(
        enabled,
        calib_enabled,
        calib_assignments,
        roi_enabled,
        roi_min,
        roi_max,
        noise_enabled,
        noise_spike_sigma,
        noise_spike_window,
        noise_sg_window,
        noise_sg_polyorder,
        noise_wavelet_enabled,
        noise_wavelet,
        noise_wavelet_level,
        baseline_enabled,
        baseline_method,
        baseline_lam,
        baseline_p,
        baseline_niter,
        normalize_enabled,
        normalize_method,
        resample_enabled,
        resample_mode,
        resample_npoints,
        resample_step,
        resample_kind,
        deriv_enabled,
        deriv_window,
        deriv_polyorder,
        feat_enabled,
        feat_peak_method,
        feat_prominence_auto,
        feat_prominence_value,
        feat_distance,
        feat_y_min_frac,
        feat_curvature_sigma,
        feat_max_peaks,
        feat_fit_window,
        feat_fit_baseline,
        feat_fit_min_r2,
        feat_merge_distance,
        feat_overlap_factor,
        feat_sort_criterion,
        feat_nb_peaks,
    ):
        config = build_preproc_config(
            enabled=enabled,
            roi_enabled=bool(roi_enabled),
            roi_min=roi_min,
            roi_max=roi_max,
            noise_enabled=bool(noise_enabled),
            noise_spike_sigma=noise_spike_sigma,
            noise_spike_window=noise_spike_window,
            noise_sg_window=noise_sg_window,
            noise_sg_polyorder=noise_sg_polyorder,
            noise_wavelet=noise_wavelet if bool(noise_wavelet_enabled) else None,
            noise_wavelet_level=noise_wavelet_level,
            baseline_enabled=bool(baseline_enabled),
            baseline_method=baseline_method,
            baseline_lam=baseline_linear_to_log(baseline_lam),
            baseline_p=baseline_p,
            baseline_niter=baseline_niter,
            calib_enabled=bool(calib_enabled),
            normalize_enabled=bool(normalize_enabled),
            normalize_method=normalize_method,
            resample_enabled=bool(resample_enabled),
            resample_n_points=resample_npoints if resample_mode == "n_points" else None,
            resample_step=resample_step if resample_mode == "step" else None,
            resample_kind=resample_kind,
            deriv_enabled=bool(deriv_enabled),
            deriv_window=deriv_window,
            deriv_polyorder=deriv_polyorder,
            feat_enabled=bool(feat_enabled),
            feat_peak_method=feat_peak_method,
            feat_peak_prominence=None if bool(feat_prominence_auto) else feat_prominence_value,
            feat_peak_distance_cm1=feat_distance,
            feat_peak_y_min_frac=feat_y_min_frac,
            feat_peak_curvature_sigma=feat_curvature_sigma,
            feat_peak_max_peaks=feat_max_peaks,
            feat_fit_window_cm1=feat_fit_window,
            feat_fit_baseline=feat_fit_baseline,
            feat_fit_min_r2=feat_fit_min_r2,
            feat_fit_merge_distance_cm1=feat_merge_distance,
            feat_fit_overlap_factor=feat_overlap_factor,
            features_rank_by=feat_sort_criterion,
            features_top_k=feat_nb_peaks,
            calib_assignments=calib_assignments,
        )
        return build_config_summary(config), config

    # ── click_save_config_button ──────────────────────────────────────────────

    @callback(
        Output(ID_ROI_TAB, "disabled", allow_duplicate=True),
        Output(ID_NOISE_TAB, "disabled", allow_duplicate=True),
        Output(ID_BASELINE_TAB, "disabled", allow_duplicate=True),
        Output(ID_CALIBRATION_TAB, "disabled", allow_duplicate=True),
        Output(ID_NORMALIZATION_TAB, "disabled", allow_duplicate=True),
        Output(ID_RESAMPLING_TAB, "disabled", allow_duplicate=True),
        Output(ID_DERIVATIVES_TAB, "disabled", allow_duplicate=True),
        Output(ID_FEATURES_TAB, "disabled", allow_duplicate=True),
        Output(ID_ROI_ENABLE, "disabled", allow_duplicate=True),
        Output(ID_NOISE_ENABLE, "disabled", allow_duplicate=True),
        Output(ID_BASELINE_ENABLE, "disabled", allow_duplicate=True),
        Output(ID_CALIBRATION_ENABLE, "disabled", allow_duplicate=True),
        Output(ID_NORMALIZATION_ENABLE, "disabled", allow_duplicate=True),
        Output(ID_RESAMPLING_ENABLE, "disabled", allow_duplicate=True),
        Output(ID_PREPROCESSED_ENABLE, "disabled", allow_duplicate=True),
        Output(ID_DERIVATIVES_ENABLE, "disabled", allow_duplicate=True),
        Output(ID_FEATURES_ENABLE, "disabled", allow_duplicate=True),
        Output(ID_FEATURES_DERIV_CHOICE, "options", allow_duplicate=True),
        Output(ID_BUTTON_SAVE_CONFIG, "disabled", allow_duplicate=True),
        Input(ID_BUTTON_SAVE_CONFIG, "n_clicks"),
        State(ID_FEATURES_DERIV_CHOICE, "options"),
        State(ID_FEATURES_ENABLE, "value"),
        prevent_initial_call=True,
    )
    def click_save_config_button(_, current_options, features_on):
        if features_on and current_options:
            locked_options = [{**opt, "disabled": True} for opt in current_options]
        else:
            locked_options = no_update
        return (
            True,
            True,
            True,
            True,
            True,
            True,
            True,
            True,  # 8 tabs
            True,
            True,
            True,
            True,
            True,
            True,  # 6 enables
            True,
            True,
            True,  # preprocessed, deriv, features
            locked_options,  # deriv choice options
            True,  # save button disabled
        )

    # ── save_config ───────────────────────────────────────────────────────────

    @callback(
        Output(ID_BUTTON_START, "disabled", allow_duplicate=True),
        Output(ID_BUTTON_BACK_TO_CONFIG, "disabled", allow_duplicate=True),
        Output(ID_LOADING_START, "children", allow_duplicate=True),
        Output(ID_STATE_STORE, "data", allow_duplicate=True),
        Input(ID_BUTTON_SAVE_CONFIG, "n_clicks"),
        Input(ID_CONFIG_STORE, "data"),
        State(ID_TABLE, "data"),
        prevent_initial_call=True,
    )
    def save_config(n, config, table_data):
        if ctx.triggered_id == ID_CONFIG_STORE:
            return no_update, no_update, no_update, no_update
        manager.prepare(table_data, config)
        return False, False, "", "initializing"

    # ── start_run ─────────────────────────────────────────────────────────────

    @callback(
        Output(ID_BUTTON_START, "disabled", allow_duplicate=True),
        Output(ID_LOADING_START, "children", allow_duplicate=True),
        Output(ID_STATE_STORE, "data", allow_duplicate=True),
        Output(ID_INTERVAL, "disabled"),
        Output(ID_BUTTON_BACK_TO_CONFIG, "disabled", allow_duplicate=True),
        Output(GLOBAL_ID_NAVIGATION_LOCK, "data", allow_duplicate=True),
        Input(ID_BUTTON_START, "n_clicks"),
        prevent_initial_call=True,
    )
    def start_run(n):
        if not n:
            return (no_update,) * len(ctx.outputs_list)

        if not manager.table_data:
            manager._completed = True
            return True, "", "running", False, True, True

        cached_rows, missing_items = cache.split_cached(
            items=manager.table_data,
            config_by_dataset=manager.config_by_dataset,
        )

        if not missing_items:
            result_df = pd.DataFrame(cached_rows)
            manager._cached_result = result_df
            manager._completed = True
            manager._n_cached = len(manager.table_data)
            manager._from_cache = True
            return True, "", "done", False, False, False

        manager.prepare_missing(manager.table_data, missing_items, manager.config)
        manager._cached_rows = cached_rows
        manager.begin()
        return True, "", "running", False, True, True

    # ── update_progress ───────────────────────────────────────────────────────

    @callback(
        Output(ID_PROGRESS, "value", allow_duplicate=True),
        Output(ID_PROGRESS_TEXT, "children", allow_duplicate=True),
        Output(ID_INTERVAL, "disabled", allow_duplicate=True),
        Output(ID_BUTTON_START, "disabled", allow_duplicate=True),
        Output(ID_BUTTON_STOP, "disabled", allow_duplicate=True),
        Output(ID_PROGRESS, "animated"),
        Output(ID_STATE_STORE, "data", allow_duplicate=True),
        Output(ID_BUTTON_BACK_TO_CONFIG, "disabled", allow_duplicate=True),
        Output(GLOBAL_ID_NAVIGATION_LOCK, "data", allow_duplicate=True),
        Input(ID_INTERVAL, "n_intervals"),
        State(ID_TABLE, "data"),
        State(ID_STATE_STORE, "data"),
        prevent_initial_call=True,
    )
    def update_progress(_, table_data, preproc_state):
        if not _:
            return (no_update,) * 9

        total = len(table_data) if table_data else 0
        percent_if_complete = 100

        if manager._completed and manager.future is None and getattr(manager, "_from_cache", False):
            n_cached = getattr(manager, "_n_cached", total)
            msg = f"📦 {n_cached}/{total} spectres récupérés du cache ({percent_if_complete}%)"
            return (percent_if_complete, msg, True, True, True, False, "done", False, False)

        if manager._completed or preproc_state == "done":
            msg = f"✅ Prétraitement terminé: {total}/{total} spectres traités ({percent_if_complete}%)"
            return (percent_if_complete, msg, True, True, True, False, "done", False, False)

        n_cached = getattr(manager, "_n_cached", 0)
        current_live = manager.progress_counter.value if manager.progress_counter else 0
        current = current_live + n_cached
        percent = int(current / total * 100) if total > 0 else 100

        if manager.stop_event is not None and manager.stop_event.is_set():
            return (
                percent,
                f"🛑 Prétraitement interrompu: {current}/{total} spectres traités ({percent}%)",
                True,
                False,
                True,
                False,
                "stopped",
                False,
                False,
            )

        if manager.is_done():
            result = manager.get_result_once()
            manager._from_cache = False
            if result is None:
                return (0, "❌ Erreur...", True, False, True, False, "idle", False, False)

            cached_rows = getattr(manager, "_cached_rows", [])
            if cached_rows:
                result = pd.concat([pd.DataFrame(cached_rows), result], ignore_index=True)

            has_preproc = manager.config["enabled"]
            has_derivatives = manager.config["deriv"]["enabled"]
            has_features = manager.config["feature_extraction"]["enabled"]

            cache.save_batch(
                result_df=result,
                config_by_dataset=manager.config_by_dataset,
                items=manager.table_data,
                columns_to_keep=[
                    "uid",
                    "x_raw",
                    "y_raw",
                    "x_preprocessed" if has_preproc else None,
                    "y_preprocessed" if has_preproc else None,
                    "y_smooth" if has_preproc and has_derivatives else None,
                    "y_derivative" if has_preproc and has_derivatives else None,
                    "y_second_derivative" if has_preproc and has_derivatives else None,
                    "peak_main_points" if has_preproc and has_features else None,
                    "peak_features_wide" if has_preproc and has_features else None,
                    "peak_features_agg" if has_preproc and has_features else None,
                ],
            )
            manager._completed = True
            msg = f"✅ Prétraitement terminé: {total}/{total} spectres traités ({percent_if_complete}%)"
            return (percent_if_complete, msg, True, True, True, False, "done", False, False)

        if n_cached > 0:
            if current_live == 0:
                msg = f"📦 {n_cached}/{total} chargés du cache — ⏳ démarrage du prétraitement..."
            else:
                msg = (
                    f"📦 {n_cached} du cache + "
                    f"⏳ {current_live}/{total - n_cached} prétraités "
                    f"({current}/{total} — {percent}%)"
                )
        else:
            msg = f"⏳ {current_live}/{total} prétraités ({percent}%)"

        return (
            percent,
            msg,
            False,
            True,
            False if 0 < current_live < (total - n_cached) - 1 else True,
            True,
            "running",
            True,
            True,
        )

    # ── stop_run ──────────────────────────────────────────────────────────────

    @callback(
        Output(ID_INTERVAL, "disabled", allow_duplicate=True),
        Input(ID_BUTTON_STOP, "n_clicks"),
        prevent_initial_call=True,
    )
    def stop_run(n):
        manager.stop()
        return True

    # ── click_back_to_config_button ───────────────────────────────────────────

    @callback(
        Output(ID_ROI_TAB, "disabled", allow_duplicate=True),
        Output(ID_NOISE_TAB, "disabled", allow_duplicate=True),
        Output(ID_BASELINE_TAB, "disabled", allow_duplicate=True),
        Output(ID_CALIBRATION_TAB, "disabled", allow_duplicate=True),
        Output(ID_NORMALIZATION_TAB, "disabled", allow_duplicate=True),
        Output(ID_RESAMPLING_TAB, "disabled", allow_duplicate=True),
        Output(ID_DERIVATIVES_TAB, "disabled", allow_duplicate=True),
        Output(ID_FEATURES_TAB, "disabled", allow_duplicate=True),
        Output(ID_ROI_ENABLE, "disabled", allow_duplicate=True),
        Output(ID_NOISE_ENABLE, "disabled", allow_duplicate=True),
        Output(ID_BASELINE_ENABLE, "disabled", allow_duplicate=True),
        Output(ID_NORMALIZATION_ENABLE, "disabled", allow_duplicate=True),
        Output(ID_RESAMPLING_ENABLE, "disabled", allow_duplicate=True),
        Output(ID_PREPROCESSED_ENABLE, "disabled", allow_duplicate=True),
        Output(ID_DERIVATIVES_ENABLE, "disabled", allow_duplicate=True),
        Output(ID_FEATURES_ENABLE, "disabled", allow_duplicate=True),
        Output(ID_FEATURES_DERIV_CHOICE, "options", allow_duplicate=True),
        Output(ID_BUTTON_SAVE_CONFIG, "disabled", allow_duplicate=True),
        Output(ID_BUTTON_BACK_TO_CONFIG, "disabled", allow_duplicate=True),
        Output(ID_BUTTON_START, "disabled", allow_duplicate=True),
        Output(ID_BUTTON_STOP, "disabled", allow_duplicate=True),
        Output(ID_PROGRESS, "value", allow_duplicate=True),
        Output(ID_PROGRESS_TEXT, "children", allow_duplicate=True),
        Output(ID_STATE_STORE, "data", allow_duplicate=True),
        Input(ID_BUTTON_BACK_TO_CONFIG, "n_clicks"),
        State(ID_FEATURES_DERIV_CHOICE, "options"),
        State(ID_ROI_ENABLE, "value"),
        State(ID_NOISE_ENABLE, "value"),
        State(ID_BASELINE_ENABLE, "value"),
        State(ID_CALIBRATION_ENABLE, "value"),
        State(ID_NORMALIZATION_ENABLE, "value"),
        State(ID_RESAMPLING_ENABLE, "value"),
        State(ID_DERIVATIVES_ENABLE, "value"),
        State(ID_FEATURES_ENABLE, "value"),
        prevent_initial_call=True,
    )
    def click_back_to_config_button(
        _,
        current_options,
        roi_on,
        noise_on,
        baseline_on,
        calibration_on,
        normalization_on,
        resampling_on,
        derivatives_on,
        features_on,
    ):
        if features_on and current_options:
            locked_options = [{**opt, "disabled": False} for opt in current_options]
        else:
            locked_options = no_update
        return (
            not roi_on,
            not noise_on,
            not baseline_on,
            not calibration_on,
            not normalization_on,
            not resampling_on,
            not derivatives_on,
            not features_on,  # 8 tabs
            False,
            False,
            False,
            False,
            False,
            False,
            False,
            False,  # 8 enables
            locked_options,
            False,
            True,
            True,
            True,  # save, back, start, stop
            0,
            "",  # progress reset
            "idle",
        )

    # ── load_confirmed_selection ──────────────────────────────────────────────

    @callback(
        Output(ID_TABLE, "data"),
        Output(ID_COUNTER, "children"),
        Input(global_spectra_id, "data"),
    )
    def load_confirmed_selection(selection):
        selection = selection or []
        return selection, f"{len(selection)} spectre(s)"

    # ── _update_graph_and_meta ────────────────────────────────────────────────

    @callback(
        Output(ID_GRAPH, "figure"),
        Output(ID_META, "children"),
        Output(ID_VIEW_CHECKS, "options"),
        Output(ID_VIEW_CHECKS, "value"),
        Output(ID_VIEW_CHECKS_WRAP, "style"),
        Output(ID_NEXT_PAGE, "disabled"),
        Output(ID_NEXT_LINK, "style"),
        Input(ID_TABLE, "active_cell"),
        Input(ID_TABLE, "data"),
        Input(ID_TABLE, "derived_virtual_indices"),
        Input(ID_VIEW_CHECKS, "value"),
        Input(ID_STATE_STORE, "data"),
    )
    def _update_graph_and_meta(
        active_cell, table_data, derived_virtual_indices, selected_views, preproc_state
    ):
        empty_fig = go.Figure(layout=go.Layout(title="Aucun spectre sélectionné", height=420))
        hide_checks = {"display": "none"}
        show_checks = {"display": "block", "marginTop": "8px"}

        if not table_data:
            return (
                empty_fig,
                render_metadata_panel({"Info": "Aucun spectre sélectionné."}),
                [],
                [],
                hide_checks,
                True,
                nav_off,
            )

        view_idx = active_cell.get("row") if active_cell else 0
        if derived_virtual_indices:
            view_idx = min(view_idx, len(derived_virtual_indices) - 1)
            row_idx = derived_virtual_indices[view_idx]
        else:
            row_idx = min(view_idx, len(table_data) - 1)

        item = table_data[row_idx]
        meta = item_metadata(item)
        x_unit = meta["_x_unit"]
        agg_method = meta["aggregation_method"]

        if preproc_state == "done" and manager._completed:
            uid = meta["uid"]
            dataset = item.get("dataset", "")

            config_by_dataset = getattr(manager, "config_by_dataset", None)
            if not config_by_dataset:
                fig = build_raw_spectrum_figure(item, agg_method, x_unit)
                return (
                    fig,
                    render_metadata_panel(meta),
                    [],
                    [],
                    hide_checks,
                    True,
                    nav_off,
                )

            cfg = config_by_dataset.get(dataset, next(iter(config_by_dataset.values())))
            row = cache.load_one(uid, cfg)

            if row is None:
                fig = build_raw_spectrum_figure(item, agg_method, x_unit)
                return (
                    fig,
                    render_metadata_panel(meta),
                    [],
                    [],
                    hide_checks,
                    True,
                    nav_off,
                )

            options, default_value = build_checklist_options(row)
            views_to_show = selected_views if selected_views else default_value
            valid_keys = {o["value"] for o in options}
            views_to_show = [v for v in views_to_show if v in valid_keys] or default_value

            fig = build_preproc_figure(row, views_to_show, x_unit)
            return (
                fig,
                render_metadata_panel(meta),
                options,
                views_to_show,
                show_checks,
                False,
                nav_on,
            )

        fig = build_raw_spectrum_figure(item, agg_method, x_unit)
        return (
            fig,
            render_metadata_panel(meta),
            [],
            [],
            hide_checks,
            True,
            nav_off,
        )

    # ── reset_graph_on_navigate ───────────────────────────────────────────────

    @callback(
        Output(ID_GRAPH, "figure", allow_duplicate=True),
        Output(ID_VIEW_CHECKS, "options", allow_duplicate=True),
        Output(ID_VIEW_CHECKS, "value", allow_duplicate=True),
        Output(ID_VIEW_CHECKS_WRAP, "style", allow_duplicate=True),
        Input("url", "pathname"),
        State(ID_STATE_STORE, "data"),
        State(global_spectra_id, "data"),
        prevent_initial_call="initial_duplicate",
    )
    def reset_graph_on_navigate(current_pathname, current_state, selected_spectra):
        if current_pathname != f"/{step}/pretraitement":
            raise PreventUpdate

        current_uids = frozenset(item["uid"] for item in (selected_spectra or []))
        manager_uids = frozenset(item["uid"] for item in (manager.table_data or []))

        if current_uids == manager_uids and manager._completed:
            raise PreventUpdate

        manager._completed = False
        manager._from_cache = False

        if selected_spectra:
            item = selected_spectra[0]
            meta = item_metadata(item)
            fig = build_raw_spectrum_figure(item, meta["aggregation_method"], meta["_x_unit"])
        else:
            fig = go.Figure(layout=go.Layout(title="Aucun spectre sélectionné", height=420))

        return fig, [], [], {"display": "none"}
