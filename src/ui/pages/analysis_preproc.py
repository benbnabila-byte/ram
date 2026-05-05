from __future__ import annotations

import dash_bootstrap_components as dbc
from dash import (
    callback,
    ctx,
    dcc,
    html,
    no_update,
    register_page,
)
from dash.dependencies import Input, Output, State

from ui.callbacks.calibration_callbacks import register_calibration_callbacks
from ui.callbacks.preproc_callbacks import register_preproc_callbacks
from ui.components.collapse_card import card_with_collapse
from ui.components.data.graph_and_metadata_card import (
    graph_and_metadata_card,
)
from ui.components.data.selection_card import selection_card
from ui.components.layout_chunks import model_banner
from ui.components.preproc.activation_tab import activation_tab
from ui.components.preproc.baseline_tab import (
    baseline_log_to_linear,
    baseline_tab,
)
from ui.components.preproc.calibration_tab import calibration_tab
from ui.components.preproc.derivatives_tab import derivatives_tab
from ui.components.preproc.features_tab import features_tab
from ui.components.preproc.noise_tab import noise_tab
from ui.components.preproc.normalization_tab import normalization_tab
from ui.components.preproc.resampling_tab import resampling_tab
from ui.components.preproc.roi_tab import roi_tab
from ui.components.preproc.running_tab import running_tab
from ui.helpers.global_helper import label_style_hidden
from ui.ids.analysis_preproc_ids import (
    ID_BASELINE_ENABLE_ANALYSIS_PREPROC,
    ID_BASELINE_LAM_ANALYSIS_PREPROC,
    ID_BASELINE_LAM_TOOLTIP_ANALYSIS_PREPROC,
    ID_BASELINE_METHOD_ANALYSIS_PREPROC,
    ID_BASELINE_NITER_ANALYSIS_PREPROC,
    ID_BASELINE_P_ANALYSIS_PREPROC,
    ID_BASELINE_P_TOOLTIP_ANALYSIS_PREPROC,
    ID_BASELINE_TAB_ANALYSIS_PREPROC,
    ID_BUTTON_BACK_TO_CONFIG_ANALYSIS_PREPROC,
    ID_BUTTON_SAVE_CONFIG_ANALYSIS_PREPROC,
    ID_BUTTON_START_ANALYSIS_PREPROC,
    ID_BUTTON_STOP_ANALYSIS_PREPROC,
    ID_CALIBRATION_ACCORDION_FOREIGN_ANALYSIS_PREPROC,
    ID_CALIBRATION_ASSIGNMENT_STORE_ANALYSIS_PREPROC,
    ID_CALIBRATION_ASSIGNMENT_TABLE_ANALYSIS_PREPROC,
    ID_CALIBRATION_AUTO_PX_PREFIX_ANALYSIS_PREPROC,
    ID_CALIBRATION_COLLAPSE_STEP1_ANALYSIS_PREPROC,
    ID_CALIBRATION_COLLAPSE_STEP2_ANALYSIS_PREPROC,
    ID_CALIBRATION_DROPDOWN_TYPE_ANALYSIS_PREPROC,
    ID_CALIBRATION_ENABLE_ANALYSIS_PREPROC,
    ID_CALIBRATION_INSTRUMENT_NAME_INPUT_ANALYSIS_PREPROC,
    ID_CALIBRATION_MANUAL_PX_PREFIX_ANALYSIS_PREPROC,
    ID_CALIBRATION_MASTER_GRAPH_ANALYSIS_PREPROC,
    ID_CALIBRATION_MASTER_INVERT_SWITCH_ANALYSIS_PREPROC,
    ID_CALIBRATION_MODAL_ANALYSIS_PREPROC,
    ID_CALIBRATION_MODAL_STEP_STORE_ANALYSIS_PREPROC,
    ID_CALIBRATION_NAME_HINT_ANALYSIS_PREPROC,
    ID_CALIBRATION_PEAKS_TABLE_CONTAINER_ANALYSIS_PREPROC,
    ID_CALIBRATION_PEAKS_TABLE_STORE_ANALYSIS_PREPROC,
    ID_CALIBRATION_RESPONSE_UPLOAD_ANALYSIS_PREPROC,
    ID_CALIBRATION_RESPONSE_UPLOAD_STATUS_ANALYSIS_PREPROC,
    ID_CALIBRATION_RESULT_CONTAINER_ANALYSIS_PREPROC,
    ID_CALIBRATION_SAVE_BTN_ANALYSIS_PREPROC,
    ID_CALIBRATION_STEP1_RUN_BTN_ANALYSIS_PREPROC,
    ID_CALIBRATION_STEP2_BACK_BTN_ANALYSIS_PREPROC,
    ID_CALIBRATION_STEPPER_CIRCLE_1_ANALYSIS_PREPROC,
    ID_CALIBRATION_STEPPER_CIRCLE_2_ANALYSIS_PREPROC,
    ID_CALIBRATION_TAB_ANALYSIS_PREPROC,
    ID_CALIBRATION_TRANSFER_GRAPH_ANALYSIS_PREPROC,
    ID_CALIBRATION_TRANSFER_RESULT_STORE_ANALYSIS_PREPROC,
    ID_CALIBRATION_UPLOAD_PARA_ANALYSIS_PREPROC,
    ID_CALIBRATION_UPLOAD_STATUS_ANALYSIS_PREPROC,
    ID_CALIBRATION_VERIFY_BTN_ANALYSIS_PREPROC,
    ID_CONFIG_STORE_ANALYSIS_PREPROC,
    ID_CONFIG_SUMMARY_ANALYSIS_PREPROC,
    ID_COUNTER_ANALYSIS_PREPROC,
    ID_DERIVATIVES_ENABLE_ANALYSIS_PREPROC,
    ID_DERIVATIVES_TAB_ANALYSIS_PREPROC,
    ID_FEATURES_ADJUSTMENT_BASELINE_ANALYSIS_PREPROC,
    ID_FEATURES_ADJUSTMENT_MERGE_DISTANCE_ANALYSIS_PREPROC,
    ID_FEATURES_ADJUSTMENT_OVERLAP_FACTOR_ANALYSIS_PREPROC,
    ID_FEATURES_ADJUSTMENT_QUALITY_ANALYSIS_PREPROC,
    ID_FEATURES_ADJUSTMENT_WINDOW_ANALYSIS_PREPROC,
    ID_FEATURES_DERIV_CHOICE_ANALYSIS_PREPROC,
    ID_FEATURES_DERIV_CHOICE_COLLAPSE_ANALYSIS_PREPROC,
    ID_FEATURES_DERIV_POLY_ANALYSIS_PREPROC,
    ID_FEATURES_DERIV_WINDOW_ANALYSIS_PREPROC,
    ID_FEATURES_DETECTION_DISTANCE_ANALYSIS_PREPROC,
    ID_FEATURES_DETECTION_MAX_PEAKS_ANALYSIS_PREPROC,
    ID_FEATURES_DETECTION_NOISE_SENSITIVITY_ANALYSIS_PREPROC,
    ID_FEATURES_DETECTION_PROMINENCE_AUTO_ANALYSIS_PREPROC,
    ID_FEATURES_DETECTION_PROMINENCE_VALUE_ANALYSIS_PREPROC,
    ID_FEATURES_DETECTION_RELATIVE_THRESHOLD_ANALYSIS_PREPROC,
    ID_FEATURES_ENABLE_ANALYSIS_PREPROC,
    ID_FEATURES_RETAINED_NB_PEAKS_ANALYSIS_PREPROC,
    ID_FEATURES_RETAINED_SORT_CRITERION_ANALYSIS_PREPROC,
    ID_FEATURES_TAB_ANALYSIS_PREPROC,
    ID_GRAPH_ANALYSIS_PREPROC,
    ID_IMPORT_MODEL_BANNER_ANALYSIS_PREPROC,
    ID_INTERVAL_ANALYSIS_PREPROC,
    ID_LOADING_START_PREPROC_ANALYSIS_PREPROC,
    ID_META_ANALYSIS_PREPROC,
    ID_NEXT_LINK_ANALYSIS_PREPROC,
    ID_NEXT_PAGE_ANALYSIS_PREPROC,
    ID_NOISE_ENABLE_ANALYSIS_PREPROC,
    ID_NOISE_SG_POLYORDER_ANALYSIS_PREPROC,
    ID_NOISE_SG_WINDOW_ANALYSIS_PREPROC,
    ID_NOISE_SPIKE_SIGMA_ANALYSIS_PREPROC,
    ID_NOISE_SPIKE_WINDOW_ANALYSIS_PREPROC,
    ID_NOISE_TAB_ANALYSIS_PREPROC,
    ID_NOISE_WAVELET_ANALYSIS_PREPROC,
    ID_NOISE_WAVELET_COLLAPSE_ANALYSIS_PREPROC,
    ID_NOISE_WAVELET_ENABLE_ANALYSIS_PREPROC,
    ID_NOISE_WAVELET_LEVEL_ANALYSIS_PREPROC,
    ID_NORMALIZATION_ENABLE_ANALYSIS_PREPROC,
    ID_NORMALIZATION_METHOD_ANALYSIS_PREPROC,
    ID_NORMALIZATION_TAB_ANALYSIS_PREPROC,
    ID_PREPROCESSED_ENABLE_ANALYSIS_PREPROC,
    ID_PROGRESS_ANALYSIS_PREPROC,
    ID_PROGRESS_TEXT_ANALYSIS_PREPROC,
    ID_RESAMPLING_ENABLE_ANALYSIS_PREPROC,
    ID_RESAMPLING_KIND_ANALYSIS_PREPROC,
    ID_RESAMPLING_MODE_ANALYSIS_PREPROC,
    ID_RESAMPLING_NPOINTS_ANALYSIS_PREPROC,
    ID_RESAMPLING_NPOINTS_STORE_ANALYSIS_PREPROC,
    ID_RESAMPLING_PARAMETER_CONTAINER_ANALYSIS_PREPROC,
    ID_RESAMPLING_STEP_ANALYSIS_PREPROC,
    ID_RESAMPLING_STEP_STORE_ANALYSIS_PREPROC,
    ID_RESAMPLING_TAB_ANALYSIS_PREPROC,
    ID_RESTORE_INTERVAL_ANALYSIS_PREPROC,
    ID_ROI_ENABLE_ANALYSIS_PREPROC,
    ID_ROI_MAX_ANALYSIS_PREPROC,
    ID_ROI_MIN_ANALYSIS_PREPROC,
    ID_ROI_TAB_ANALYSIS_PREPROC,
    ID_RUNNING_STATE_ANALYSIS_PREPROC,
    ID_RUNNING_TAB_ANALYSIS_PREPROC,
    ID_STATE_STORE_ANALYSIS_PREPROC,
    ID_TABLE_ANALYSIS_PREPROC,
    ID_TABS_ANALYSIS_PREPROC,
    ID_VIEW_CHECKS_ANALYSIS_PREPROC,
    ID_VIEW_CHECKS_WRAP_ANALYSIS_PREPROC,
)
from ui.ids.global_ids import (
    GLOBAL_ID_ANALYSIS_SPECTRA,
    GLOBAL_ID_KEY_LOADED_MODEL_ANALYSIS,
    GLOBAL_ID_NAVIGATION_LOCK,
)
from ui.ids.preproc_options import (
    OPTIONS_BASELINE_METHOD,
    OPTIONS_FEATURES_ADJUSTMENT_BASELINE,
    OPTIONS_FEATURES_RETAINED_SORT_CRITERION,
    OPTIONS_NOISE_WAVELET,
    OPTIONS_NORMALIZATION_METHOD,
    OPTIONS_RESAMPLING_METHOD,
    OPTIONS_RESAMPLING_MODE,
)
from ui.state import analysis_preproc_cache, analysis_preproc_manager, training_cache

register_page(__name__, path="/analyse/pretraitement", name="Prétraitement")

activation_args = (
    ID_ROI_ENABLE_ANALYSIS_PREPROC,
    ID_NOISE_ENABLE_ANALYSIS_PREPROC,
    ID_BASELINE_ENABLE_ANALYSIS_PREPROC,
    ID_CALIBRATION_ENABLE_ANALYSIS_PREPROC,
    ID_NORMALIZATION_ENABLE_ANALYSIS_PREPROC,
    ID_RESAMPLING_ENABLE_ANALYSIS_PREPROC,
    ID_PREPROCESSED_ENABLE_ANALYSIS_PREPROC,
    ID_DERIVATIVES_ENABLE_ANALYSIS_PREPROC,
    ID_FEATURES_ENABLE_ANALYSIS_PREPROC,
    ID_FEATURES_DERIV_CHOICE_ANALYSIS_PREPROC,
    ID_FEATURES_DERIV_CHOICE_COLLAPSE_ANALYSIS_PREPROC,
)

calibration_args = (
    ID_CALIBRATION_ASSIGNMENT_TABLE_ANALYSIS_PREPROC,
    ID_CALIBRATION_ACCORDION_FOREIGN_ANALYSIS_PREPROC,
    ID_CALIBRATION_INSTRUMENT_NAME_INPUT_ANALYSIS_PREPROC,
    ID_CALIBRATION_UPLOAD_PARA_ANALYSIS_PREPROC,
    ID_CALIBRATION_UPLOAD_STATUS_ANALYSIS_PREPROC,
    ID_CALIBRATION_RESPONSE_UPLOAD_ANALYSIS_PREPROC,
    ID_CALIBRATION_RESPONSE_UPLOAD_STATUS_ANALYSIS_PREPROC,
    ID_CALIBRATION_VERIFY_BTN_ANALYSIS_PREPROC,
    ID_CALIBRATION_MODAL_ANALYSIS_PREPROC,
    ID_CALIBRATION_MODAL_STEP_STORE_ANALYSIS_PREPROC,
    ID_CALIBRATION_TRANSFER_GRAPH_ANALYSIS_PREPROC,
    ID_CALIBRATION_PEAKS_TABLE_STORE_ANALYSIS_PREPROC,
    ID_CALIBRATION_PEAKS_TABLE_CONTAINER_ANALYSIS_PREPROC,
    ID_CALIBRATION_STEP1_RUN_BTN_ANALYSIS_PREPROC,
    ID_CALIBRATION_COLLAPSE_STEP1_ANALYSIS_PREPROC,
    ID_CALIBRATION_RESULT_CONTAINER_ANALYSIS_PREPROC,
    ID_CALIBRATION_SAVE_BTN_ANALYSIS_PREPROC,
    ID_CALIBRATION_STEP2_BACK_BTN_ANALYSIS_PREPROC,
    ID_CALIBRATION_COLLAPSE_STEP2_ANALYSIS_PREPROC,
    ID_CALIBRATION_AUTO_PX_PREFIX_ANALYSIS_PREPROC,
    ID_CALIBRATION_MANUAL_PX_PREFIX_ANALYSIS_PREPROC,
    ID_CALIBRATION_STEPPER_CIRCLE_1_ANALYSIS_PREPROC,
    ID_CALIBRATION_STEPPER_CIRCLE_2_ANALYSIS_PREPROC,
    ID_CALIBRATION_MASTER_INVERT_SWITCH_ANALYSIS_PREPROC,
    ID_CALIBRATION_MASTER_GRAPH_ANALYSIS_PREPROC,
)

roi_args = (
    ID_ROI_MIN_ANALYSIS_PREPROC,
    ID_ROI_MAX_ANALYSIS_PREPROC,
)

noise_args = (
    ID_NOISE_SPIKE_SIGMA_ANALYSIS_PREPROC,
    ID_NOISE_SPIKE_WINDOW_ANALYSIS_PREPROC,
    ID_NOISE_SG_WINDOW_ANALYSIS_PREPROC,
    ID_NOISE_SG_POLYORDER_ANALYSIS_PREPROC,
    ID_NOISE_WAVELET_ENABLE_ANALYSIS_PREPROC,
    ID_NOISE_WAVELET_COLLAPSE_ANALYSIS_PREPROC,
    ID_NOISE_WAVELET_ANALYSIS_PREPROC,
    OPTIONS_NOISE_WAVELET,
    ID_NOISE_WAVELET_LEVEL_ANALYSIS_PREPROC,
)

baseline_args = (
    ID_BASELINE_METHOD_ANALYSIS_PREPROC,
    OPTIONS_BASELINE_METHOD,
    ID_BASELINE_LAM_ANALYSIS_PREPROC,
    ID_BASELINE_LAM_TOOLTIP_ANALYSIS_PREPROC,
    ID_BASELINE_P_ANALYSIS_PREPROC,
    ID_BASELINE_P_TOOLTIP_ANALYSIS_PREPROC,
    ID_BASELINE_NITER_ANALYSIS_PREPROC,
)

normalization_args = (
    ID_NORMALIZATION_METHOD_ANALYSIS_PREPROC,
    OPTIONS_NORMALIZATION_METHOD,
)

resampling_args = (
    ID_RESAMPLING_MODE_ANALYSIS_PREPROC,
    OPTIONS_RESAMPLING_MODE,
    ID_RESAMPLING_PARAMETER_CONTAINER_ANALYSIS_PREPROC,
    ID_RESAMPLING_KIND_ANALYSIS_PREPROC,
    OPTIONS_RESAMPLING_METHOD,
)

derivatives_args = (
    ID_FEATURES_DERIV_WINDOW_ANALYSIS_PREPROC,
    ID_FEATURES_DERIV_POLY_ANALYSIS_PREPROC,
)

features_args = (
    ID_FEATURES_DETECTION_PROMINENCE_AUTO_ANALYSIS_PREPROC,
    ID_FEATURES_DETECTION_PROMINENCE_VALUE_ANALYSIS_PREPROC,
    ID_FEATURES_DETECTION_DISTANCE_ANALYSIS_PREPROC,
    ID_FEATURES_DETECTION_RELATIVE_THRESHOLD_ANALYSIS_PREPROC,
    ID_FEATURES_DETECTION_NOISE_SENSITIVITY_ANALYSIS_PREPROC,
    ID_FEATURES_DETECTION_MAX_PEAKS_ANALYSIS_PREPROC,
    ID_FEATURES_ADJUSTMENT_WINDOW_ANALYSIS_PREPROC,
    ID_FEATURES_ADJUSTMENT_BASELINE_ANALYSIS_PREPROC,
    OPTIONS_FEATURES_ADJUSTMENT_BASELINE,
    ID_FEATURES_ADJUSTMENT_QUALITY_ANALYSIS_PREPROC,
    ID_FEATURES_ADJUSTMENT_MERGE_DISTANCE_ANALYSIS_PREPROC,
    ID_FEATURES_ADJUSTMENT_OVERLAP_FACTOR_ANALYSIS_PREPROC,
    ID_FEATURES_RETAINED_SORT_CRITERION_ANALYSIS_PREPROC,
    OPTIONS_FEATURES_RETAINED_SORT_CRITERION,
    ID_FEATURES_RETAINED_NB_PEAKS_ANALYSIS_PREPROC,
)

running_args = (
    ID_RUNNING_STATE_ANALYSIS_PREPROC,
    ID_INTERVAL_ANALYSIS_PREPROC,
    ID_CONFIG_SUMMARY_ANALYSIS_PREPROC,
    ID_BUTTON_SAVE_CONFIG_ANALYSIS_PREPROC,
    ID_BUTTON_START_ANALYSIS_PREPROC,
    ID_LOADING_START_PREPROC_ANALYSIS_PREPROC,
    ID_BUTTON_STOP_ANALYSIS_PREPROC,
    ID_BUTTON_BACK_TO_CONFIG_ANALYSIS_PREPROC,
    ID_PROGRESS_ANALYSIS_PREPROC,
    ID_PROGRESS_TEXT_ANALYSIS_PREPROC,
    ID_NEXT_PAGE_ANALYSIS_PREPROC,
    ID_NEXT_LINK_ANALYSIS_PREPROC,
    "/analyse/prediction",
)

selection_args = (
    ID_TABLE_ANALYSIS_PREPROC,
    ID_COUNTER_ANALYSIS_PREPROC,
    False,
)

graph_and_metadata_args = (
    ID_GRAPH_ANALYSIS_PREPROC,
    ID_META_ANALYSIS_PREPROC,
    ID_VIEW_CHECKS_WRAP_ANALYSIS_PREPROC,
    ID_VIEW_CHECKS_ANALYSIS_PREPROC,
)


def layout():
    param_panel = card_with_collapse(
        dbc.Card(
            [
                dbc.CardHeader(html.H4("Configuration du prétraitement", className="mb-0")),
                dbc.CardBody(
                    dbc.Tabs(
                        id=ID_TABS_ANALYSIS_PREPROC,
                        active_tab="activation",
                        children=[
                            dbc.Tab(
                                activation_tab(*activation_args),
                                label="ACCUEIL",
                                tab_id="activation",
                            ),
                            dbc.Tab(
                                calibration_tab(*calibration_args),
                                label="1. Calibration",
                                id=ID_CALIBRATION_TAB_ANALYSIS_PREPROC,
                            ),
                            dbc.Tab(
                                roi_tab(*roi_args),
                                label="2. Région d'intérêt",
                                id=ID_ROI_TAB_ANALYSIS_PREPROC,
                                label_style=label_style_hidden,
                            ),
                            dbc.Tab(
                                noise_tab(*noise_args),
                                label="3. Bruit",
                                id=ID_NOISE_TAB_ANALYSIS_PREPROC,
                                label_style=label_style_hidden,
                            ),
                            dbc.Tab(
                                baseline_tab(*baseline_args),
                                label="4. Ligne de base",
                                id=ID_BASELINE_TAB_ANALYSIS_PREPROC,
                                label_style=label_style_hidden,
                            ),
                            dbc.Tab(
                                normalization_tab(*normalization_args),
                                label="5. Normalisation",
                                id=ID_NORMALIZATION_TAB_ANALYSIS_PREPROC,
                                label_style=label_style_hidden,
                            ),
                            dbc.Tab(
                                resampling_tab(*resampling_args),
                                label="6. Rééchantillonnage",
                                id=ID_RESAMPLING_TAB_ANALYSIS_PREPROC,
                                label_style=label_style_hidden,
                            ),
                            dbc.Tab(
                                derivatives_tab(*derivatives_args),
                                label="7a. Dérivées",
                                id=ID_DERIVATIVES_TAB_ANALYSIS_PREPROC,
                                label_style=label_style_hidden,
                            ),
                            dbc.Tab(
                                features_tab(*features_args),
                                label="7b. Caractéristiques",
                                id=ID_FEATURES_TAB_ANALYSIS_PREPROC,
                                label_style=label_style_hidden,
                            ),
                            dbc.Tab(
                                running_tab(*running_args),
                                label="8. Exécution",
                                id=ID_RUNNING_TAB_ANALYSIS_PREPROC,
                            ),
                        ],
                        className="tabs-nowrap",
                        style={
                            "marginTop": "-10px",
                            "flexWrap": "nowrap",
                            "overflowX": "auto",
                            "overflowY": "hidden",
                            "whiteSpace": "nowrap",
                        },
                    ),
                ),
            ],
            className="mb-3",
        ),
        collapse_id="analysis-preproc-config-card-collapse",
        is_open=True,
    )

    return dbc.Container(
        [
            dcc.Interval(id=ID_INTERVAL_ANALYSIS_PREPROC, interval=500, disabled=True),
            dcc.Interval(
                id=ID_RESTORE_INTERVAL_ANALYSIS_PREPROC,
                interval=50,
                n_intervals=0,
                max_intervals=1,
                disabled=False,
            ),
            dcc.Store(
                id=ID_STATE_STORE_ANALYSIS_PREPROC, data="idle"
            ),  # "idle" | "initializing" | "running" | "done"
            dbc.Row(
                [
                    dbc.Col(
                        [
                            html.Div(id=ID_IMPORT_MODEL_BANNER_ANALYSIS_PREPROC),
                            param_panel,
                            selection_card(*selection_args),
                        ],
                        width=7,
                    ),
                    dbc.Col(graph_and_metadata_card(*graph_and_metadata_args), width=5),
                ]
            ),
        ],
        fluid=True,
    )


# ----------------------- CALLBACKS -----------------------

register_calibration_callbacks(
    global_id_selected_spectra=GLOBAL_ID_ANALYSIS_SPECTRA,
    ID_CALIBRATION_ASSIGNMENT_STORE=ID_CALIBRATION_ASSIGNMENT_STORE_ANALYSIS_PREPROC,
    ID_CALIBRATION_ASSIGNMENT_TABLE=ID_CALIBRATION_ASSIGNMENT_TABLE_ANALYSIS_PREPROC,
    ID_CALIBRATION_COLLAPSE_STEP1=ID_CALIBRATION_COLLAPSE_STEP1_ANALYSIS_PREPROC,
    ID_CALIBRATION_COLLAPSE_STEP2=ID_CALIBRATION_COLLAPSE_STEP2_ANALYSIS_PREPROC,
    ID_CALIBRATION_DROPDOWN_TYPE=ID_CALIBRATION_DROPDOWN_TYPE_ANALYSIS_PREPROC,
    ID_CALIBRATION_INSTRUMENT_NAME_INPUT=ID_CALIBRATION_INSTRUMENT_NAME_INPUT_ANALYSIS_PREPROC,
    ID_CALIBRATION_MODAL_STEP_STORE=ID_CALIBRATION_MODAL_STEP_STORE_ANALYSIS_PREPROC,
    ID_CALIBRATION_MODAL=ID_CALIBRATION_MODAL_ANALYSIS_PREPROC,
    ID_CALIBRATION_PEAKS_TABLE_STORE=ID_CALIBRATION_PEAKS_TABLE_STORE_ANALYSIS_PREPROC,
    ID_CALIBRATION_RESPONSE_UPLOAD_STATUS=ID_CALIBRATION_RESPONSE_UPLOAD_STATUS_ANALYSIS_PREPROC,
    ID_CALIBRATION_RESPONSE_UPLOAD=ID_CALIBRATION_RESPONSE_UPLOAD_ANALYSIS_PREPROC,
    ID_CALIBRATION_RESULT_CONTAINER=ID_CALIBRATION_RESULT_CONTAINER_ANALYSIS_PREPROC,
    ID_CALIBRATION_SAVE_BTN=ID_CALIBRATION_SAVE_BTN_ANALYSIS_PREPROC,
    ID_CALIBRATION_STEP1_RUN_BTN=ID_CALIBRATION_STEP1_RUN_BTN_ANALYSIS_PREPROC,
    ID_CALIBRATION_STEP2_BACK_BTN=ID_CALIBRATION_STEP2_BACK_BTN_ANALYSIS_PREPROC,
    ID_CALIBRATION_TRANSFER_GRAPH=ID_CALIBRATION_TRANSFER_GRAPH_ANALYSIS_PREPROC,
    ID_CALIBRATION_UPLOAD_PARA=ID_CALIBRATION_UPLOAD_PARA_ANALYSIS_PREPROC,
    ID_CALIBRATION_UPLOAD_STATUS=ID_CALIBRATION_UPLOAD_STATUS_ANALYSIS_PREPROC,
    ID_CALIBRATION_VERIFY_BTN=ID_CALIBRATION_VERIFY_BTN_ANALYSIS_PREPROC,
    ID_CALIBRATION_NAME_HINT=ID_CALIBRATION_NAME_HINT_ANALYSIS_PREPROC,
    ID_CALIBRATION_STEPPER_CIRCLE_1=ID_CALIBRATION_STEPPER_CIRCLE_1_ANALYSIS_PREPROC,
    ID_CALIBRATION_STEPPER_CIRCLE_2=ID_CALIBRATION_STEPPER_CIRCLE_2_ANALYSIS_PREPROC,
    ID_CALIBRATION_AUTO_PX_PREFIX=ID_CALIBRATION_AUTO_PX_PREFIX_ANALYSIS_PREPROC,
    ID_CALIBRATION_MANUAL_PX_PREFIX=ID_CALIBRATION_MANUAL_PX_PREFIX_ANALYSIS_PREPROC,
    ID_CALIBRATION_TRANSFER_RESULT_STORE=ID_CALIBRATION_TRANSFER_RESULT_STORE_ANALYSIS_PREPROC,
    ID_CALIBRATION_MASTER_INVERT_SWITCH=ID_CALIBRATION_MASTER_INVERT_SWITCH_ANALYSIS_PREPROC,
    ID_CALIBRATION_MASTER_GRAPH=ID_CALIBRATION_MASTER_GRAPH_ANALYSIS_PREPROC,
)

register_preproc_callbacks(
    ID_ROI_ENABLE=ID_ROI_ENABLE_ANALYSIS_PREPROC,
    ID_NOISE_ENABLE=ID_NOISE_ENABLE_ANALYSIS_PREPROC,
    ID_BASELINE_ENABLE=ID_BASELINE_ENABLE_ANALYSIS_PREPROC,
    ID_CALIBRATION_ENABLE=ID_CALIBRATION_ENABLE_ANALYSIS_PREPROC,
    ID_NORMALIZATION_ENABLE=ID_NORMALIZATION_ENABLE_ANALYSIS_PREPROC,
    ID_RESAMPLING_ENABLE=ID_RESAMPLING_ENABLE_ANALYSIS_PREPROC,
    ID_PREPROCESSED_ENABLE=ID_PREPROCESSED_ENABLE_ANALYSIS_PREPROC,
    ID_DERIVATIVES_ENABLE=ID_DERIVATIVES_ENABLE_ANALYSIS_PREPROC,
    ID_FEATURES_ENABLE=ID_FEATURES_ENABLE_ANALYSIS_PREPROC,
    ID_FEATURES_DERIV_CHOICE=ID_FEATURES_DERIV_CHOICE_ANALYSIS_PREPROC,
    ID_FEATURES_DERIV_CHOICE_COLLAPSE=ID_FEATURES_DERIV_CHOICE_COLLAPSE_ANALYSIS_PREPROC,
    ID_ROI_TAB=ID_ROI_TAB_ANALYSIS_PREPROC,
    ID_NOISE_TAB=ID_NOISE_TAB_ANALYSIS_PREPROC,
    ID_BASELINE_TAB=ID_BASELINE_TAB_ANALYSIS_PREPROC,
    ID_CALIBRATION_TAB=ID_CALIBRATION_TAB_ANALYSIS_PREPROC,
    ID_NORMALIZATION_TAB=ID_NORMALIZATION_TAB_ANALYSIS_PREPROC,
    ID_RESAMPLING_TAB=ID_RESAMPLING_TAB_ANALYSIS_PREPROC,
    ID_DERIVATIVES_TAB=ID_DERIVATIVES_TAB_ANALYSIS_PREPROC,
    ID_FEATURES_TAB=ID_FEATURES_TAB_ANALYSIS_PREPROC,
    ID_ROI_MIN=ID_ROI_MIN_ANALYSIS_PREPROC,
    ID_ROI_MAX=ID_ROI_MAX_ANALYSIS_PREPROC,
    ID_NOISE_SPIKE_SIGMA=ID_NOISE_SPIKE_SIGMA_ANALYSIS_PREPROC,
    ID_NOISE_SPIKE_WINDOW=ID_NOISE_SPIKE_WINDOW_ANALYSIS_PREPROC,
    ID_NOISE_SG_WINDOW=ID_NOISE_SG_WINDOW_ANALYSIS_PREPROC,
    ID_NOISE_SG_POLYORDER=ID_NOISE_SG_POLYORDER_ANALYSIS_PREPROC,
    ID_NOISE_WAVELET_ENABLE=ID_NOISE_WAVELET_ENABLE_ANALYSIS_PREPROC,
    ID_NOISE_WAVELET_COLLAPSE=ID_NOISE_WAVELET_COLLAPSE_ANALYSIS_PREPROC,
    ID_NOISE_WAVELET=ID_NOISE_WAVELET_ANALYSIS_PREPROC,
    ID_NOISE_WAVELET_LEVEL=ID_NOISE_WAVELET_LEVEL_ANALYSIS_PREPROC,
    ID_BASELINE_METHOD=ID_BASELINE_METHOD_ANALYSIS_PREPROC,
    ID_BASELINE_LAM=ID_BASELINE_LAM_ANALYSIS_PREPROC,
    ID_BASELINE_LAM_TOOLTIP=ID_BASELINE_LAM_TOOLTIP_ANALYSIS_PREPROC,
    ID_BASELINE_P=ID_BASELINE_P_ANALYSIS_PREPROC,
    ID_BASELINE_NITER=ID_BASELINE_NITER_ANALYSIS_PREPROC,
    ID_NORMALIZATION_METHOD=ID_NORMALIZATION_METHOD_ANALYSIS_PREPROC,
    ID_RESAMPLING_MODE=ID_RESAMPLING_MODE_ANALYSIS_PREPROC,
    ID_RESAMPLING_PARAMETER_CONTAINER=ID_RESAMPLING_PARAMETER_CONTAINER_ANALYSIS_PREPROC,
    ID_RESAMPLING_KIND=ID_RESAMPLING_KIND_ANALYSIS_PREPROC,
    ID_RESAMPLING_NPOINTS=ID_RESAMPLING_NPOINTS_ANALYSIS_PREPROC,
    ID_RESAMPLING_NPOINTS_STORE=ID_RESAMPLING_NPOINTS_STORE_ANALYSIS_PREPROC,
    ID_RESAMPLING_STEP=ID_RESAMPLING_STEP_ANALYSIS_PREPROC,
    ID_RESAMPLING_STEP_STORE=ID_RESAMPLING_STEP_STORE_ANALYSIS_PREPROC,
    ID_FEATURES_DERIV_WINDOW=ID_FEATURES_DERIV_WINDOW_ANALYSIS_PREPROC,
    ID_FEATURES_DERIV_POLY=ID_FEATURES_DERIV_POLY_ANALYSIS_PREPROC,
    ID_FEATURES_DETECTION_PROMINENCE_AUTO=ID_FEATURES_DETECTION_PROMINENCE_AUTO_ANALYSIS_PREPROC,
    ID_FEATURES_DETECTION_PROMINENCE_VALUE=ID_FEATURES_DETECTION_PROMINENCE_VALUE_ANALYSIS_PREPROC,
    ID_FEATURES_DETECTION_DISTANCE=ID_FEATURES_DETECTION_DISTANCE_ANALYSIS_PREPROC,
    ID_FEATURES_DETECTION_RELATIVE_THRESHOLD=ID_FEATURES_DETECTION_RELATIVE_THRESHOLD_ANALYSIS_PREPROC,
    ID_FEATURES_DETECTION_NOISE_SENSITIVITY=ID_FEATURES_DETECTION_NOISE_SENSITIVITY_ANALYSIS_PREPROC,
    ID_FEATURES_DETECTION_MAX_PEAKS=ID_FEATURES_DETECTION_MAX_PEAKS_ANALYSIS_PREPROC,
    ID_FEATURES_ADJUSTMENT_WINDOW=ID_FEATURES_ADJUSTMENT_WINDOW_ANALYSIS_PREPROC,
    ID_FEATURES_ADJUSTMENT_BASELINE=ID_FEATURES_ADJUSTMENT_BASELINE_ANALYSIS_PREPROC,
    ID_FEATURES_ADJUSTMENT_QUALITY=ID_FEATURES_ADJUSTMENT_QUALITY_ANALYSIS_PREPROC,
    ID_FEATURES_ADJUSTMENT_MERGE_DISTANCE=ID_FEATURES_ADJUSTMENT_MERGE_DISTANCE_ANALYSIS_PREPROC,
    ID_FEATURES_ADJUSTMENT_OVERLAP_FACTOR=ID_FEATURES_ADJUSTMENT_OVERLAP_FACTOR_ANALYSIS_PREPROC,
    ID_FEATURES_RETAINED_SORT_CRITERION=ID_FEATURES_RETAINED_SORT_CRITERION_ANALYSIS_PREPROC,
    ID_FEATURES_RETAINED_NB_PEAKS=ID_FEATURES_RETAINED_NB_PEAKS_ANALYSIS_PREPROC,
    ID_BUTTON_SAVE_CONFIG=ID_BUTTON_SAVE_CONFIG_ANALYSIS_PREPROC,
    ID_BUTTON_START=ID_BUTTON_START_ANALYSIS_PREPROC,
    ID_BUTTON_STOP=ID_BUTTON_STOP_ANALYSIS_PREPROC,
    ID_BUTTON_BACK_TO_CONFIG=ID_BUTTON_BACK_TO_CONFIG_ANALYSIS_PREPROC,
    ID_LOADING_START=ID_LOADING_START_PREPROC_ANALYSIS_PREPROC,
    ID_INTERVAL=ID_INTERVAL_ANALYSIS_PREPROC,
    ID_PROGRESS=ID_PROGRESS_ANALYSIS_PREPROC,
    ID_PROGRESS_TEXT=ID_PROGRESS_TEXT_ANALYSIS_PREPROC,
    ID_STATE_STORE=ID_STATE_STORE_ANALYSIS_PREPROC,
    ID_CONFIG_STORE=ID_CONFIG_STORE_ANALYSIS_PREPROC,
    ID_CONFIG_SUMMARY=ID_CONFIG_SUMMARY_ANALYSIS_PREPROC,
    ID_NEXT_PAGE=ID_NEXT_PAGE_ANALYSIS_PREPROC,
    ID_NEXT_LINK=ID_NEXT_LINK_ANALYSIS_PREPROC,
    ID_CALIBRATION_ASSIGNMENT_STORE=ID_CALIBRATION_ASSIGNMENT_STORE_ANALYSIS_PREPROC,
    ID_TABLE=ID_TABLE_ANALYSIS_PREPROC,
    ID_COUNTER=ID_COUNTER_ANALYSIS_PREPROC,
    ID_GRAPH=ID_GRAPH_ANALYSIS_PREPROC,
    ID_META=ID_META_ANALYSIS_PREPROC,
    ID_VIEW_CHECKS=ID_VIEW_CHECKS_ANALYSIS_PREPROC,
    ID_VIEW_CHECKS_WRAP=ID_VIEW_CHECKS_WRAP_ANALYSIS_PREPROC,
    global_spectra_id=GLOBAL_ID_ANALYSIS_SPECTRA,
    step="analyse",
    manager=analysis_preproc_manager,
    cache=analysis_preproc_cache,
)


@callback(
    Output(ID_IMPORT_MODEL_BANNER_ANALYSIS_PREPROC, "children"),
    Input(GLOBAL_ID_KEY_LOADED_MODEL_ANALYSIS, "data"),
)
def update_banner(model_key):
    return model_banner(model_key)


@callback(
    # Activation switch values
    Output(ID_PREPROCESSED_ENABLE_ANALYSIS_PREPROC, "value", allow_duplicate=True),
    Output(ID_PREPROCESSED_ENABLE_ANALYSIS_PREPROC, "disabled", allow_duplicate=True),
    # ROI
    Output(ID_ROI_ENABLE_ANALYSIS_PREPROC, "value", allow_duplicate=True),
    Output(ID_ROI_ENABLE_ANALYSIS_PREPROC, "disabled", allow_duplicate=True),
    Output(ID_ROI_MIN_ANALYSIS_PREPROC, "value", allow_duplicate=True),
    Output(ID_ROI_MAX_ANALYSIS_PREPROC, "value", allow_duplicate=True),
    # Noise
    Output(ID_NOISE_ENABLE_ANALYSIS_PREPROC, "value", allow_duplicate=True),
    Output(ID_NOISE_ENABLE_ANALYSIS_PREPROC, "disabled", allow_duplicate=True),
    Output(ID_NOISE_SPIKE_SIGMA_ANALYSIS_PREPROC, "value", allow_duplicate=True),
    Output(ID_NOISE_SPIKE_WINDOW_ANALYSIS_PREPROC, "value", allow_duplicate=True),
    Output(ID_NOISE_SG_WINDOW_ANALYSIS_PREPROC, "value", allow_duplicate=True),
    Output(ID_NOISE_SG_POLYORDER_ANALYSIS_PREPROC, "value", allow_duplicate=True),
    Output(ID_NOISE_WAVELET_ENABLE_ANALYSIS_PREPROC, "value", allow_duplicate=True),
    Output(ID_NOISE_WAVELET_ANALYSIS_PREPROC, "value", allow_duplicate=True),
    Output(ID_NOISE_WAVELET_LEVEL_ANALYSIS_PREPROC, "value", allow_duplicate=True),
    # Baseline
    Output(ID_BASELINE_ENABLE_ANALYSIS_PREPROC, "value", allow_duplicate=True),
    Output(ID_BASELINE_ENABLE_ANALYSIS_PREPROC, "disabled", allow_duplicate=True),
    Output(ID_BASELINE_METHOD_ANALYSIS_PREPROC, "value", allow_duplicate=True),
    Output(ID_BASELINE_LAM_ANALYSIS_PREPROC, "value", allow_duplicate=True),
    Output(ID_BASELINE_P_ANALYSIS_PREPROC, "value", allow_duplicate=True),
    Output(ID_BASELINE_NITER_ANALYSIS_PREPROC, "value", allow_duplicate=True),
    # Calibration (enable switch only — assignment table handled separately)
    Output(ID_CALIBRATION_ENABLE_ANALYSIS_PREPROC, "value", allow_duplicate=True),
    Output(ID_CALIBRATION_ENABLE_ANALYSIS_PREPROC, "disabled", allow_duplicate=True),
    # Normalize
    Output(ID_NORMALIZATION_ENABLE_ANALYSIS_PREPROC, "value", allow_duplicate=True),
    Output(ID_NORMALIZATION_ENABLE_ANALYSIS_PREPROC, "disabled", allow_duplicate=True),
    Output(ID_NORMALIZATION_METHOD_ANALYSIS_PREPROC, "value", allow_duplicate=True),
    # Resample
    Output(ID_RESAMPLING_ENABLE_ANALYSIS_PREPROC, "value", allow_duplicate=True),
    Output(ID_RESAMPLING_ENABLE_ANALYSIS_PREPROC, "disabled", allow_duplicate=True),
    Output(ID_RESAMPLING_MODE_ANALYSIS_PREPROC, "value", allow_duplicate=True),
    Output(ID_RESAMPLING_NPOINTS_STORE_ANALYSIS_PREPROC, "data", allow_duplicate=True),
    Output(ID_RESAMPLING_STEP_STORE_ANALYSIS_PREPROC, "data", allow_duplicate=True),
    Output(ID_RESAMPLING_KIND_ANALYSIS_PREPROC, "value", allow_duplicate=True),
    # Deriv
    Output(ID_DERIVATIVES_ENABLE_ANALYSIS_PREPROC, "value", allow_duplicate=True),
    Output(ID_DERIVATIVES_ENABLE_ANALYSIS_PREPROC, "disabled", allow_duplicate=True),
    Output(ID_FEATURES_DERIV_WINDOW_ANALYSIS_PREPROC, "value", allow_duplicate=True),
    Output(ID_FEATURES_DERIV_POLY_ANALYSIS_PREPROC, "value", allow_duplicate=True),
    # Features
    Output(ID_FEATURES_ENABLE_ANALYSIS_PREPROC, "value", allow_duplicate=True),
    Output(ID_FEATURES_ENABLE_ANALYSIS_PREPROC, "disabled", allow_duplicate=True),
    Output(ID_FEATURES_DERIV_CHOICE_ANALYSIS_PREPROC, "value", allow_duplicate=True),
    Output(ID_FEATURES_DERIV_CHOICE_ANALYSIS_PREPROC, "options", allow_duplicate=True),
    Output(ID_FEATURES_DETECTION_PROMINENCE_AUTO_ANALYSIS_PREPROC, "value", allow_duplicate=True),
    Output(ID_FEATURES_DETECTION_PROMINENCE_VALUE_ANALYSIS_PREPROC, "value", allow_duplicate=True),
    Output(ID_FEATURES_DETECTION_DISTANCE_ANALYSIS_PREPROC, "value", allow_duplicate=True),
    Output(
        ID_FEATURES_DETECTION_RELATIVE_THRESHOLD_ANALYSIS_PREPROC, "value", allow_duplicate=True
    ),
    Output(ID_FEATURES_DETECTION_NOISE_SENSITIVITY_ANALYSIS_PREPROC, "value", allow_duplicate=True),
    Output(ID_FEATURES_DETECTION_MAX_PEAKS_ANALYSIS_PREPROC, "value", allow_duplicate=True),
    Output(ID_FEATURES_ADJUSTMENT_WINDOW_ANALYSIS_PREPROC, "value", allow_duplicate=True),
    Output(ID_FEATURES_ADJUSTMENT_BASELINE_ANALYSIS_PREPROC, "value", allow_duplicate=True),
    Output(ID_FEATURES_ADJUSTMENT_QUALITY_ANALYSIS_PREPROC, "value", allow_duplicate=True),
    Output(ID_FEATURES_ADJUSTMENT_MERGE_DISTANCE_ANALYSIS_PREPROC, "value", allow_duplicate=True),
    Output(ID_FEATURES_ADJUSTMENT_OVERLAP_FACTOR_ANALYSIS_PREPROC, "value", allow_duplicate=True),
    Output(ID_FEATURES_RETAINED_SORT_CRITERION_ANALYSIS_PREPROC, "value", allow_duplicate=True),
    Output(ID_FEATURES_RETAINED_NB_PEAKS_ANALYSIS_PREPROC, "value", allow_duplicate=True),
    # State
    Output(ID_STATE_STORE_ANALYSIS_PREPROC, "data", allow_duplicate=True),
    Output(GLOBAL_ID_NAVIGATION_LOCK, "data", allow_duplicate=True),
    Output(ID_BUTTON_SAVE_CONFIG_ANALYSIS_PREPROC, "disabled", allow_duplicate=True),
    Input(ID_RESTORE_INTERVAL_ANALYSIS_PREPROC, "n_intervals"),
    State(GLOBAL_ID_KEY_LOADED_MODEL_ANALYSIS, "data"),
    State(ID_FEATURES_DERIV_CHOICE_ANALYSIS_PREPROC, "options"),
    prevent_initial_call=True,
)
def restore_config_from_model(_n_intervals, model_key, current_options):
    n_outputs_no_update = len(ctx.outputs_list) - 2
    if not model_key:
        return *([no_update] * n_outputs_no_update), False, True

    meta = training_cache.load_meta_by_key(model_key)
    if not meta:
        return *([no_update] * n_outputs_no_update), False, True

    config = meta.get("preproc_config")
    if not config:
        return *([no_update] * n_outputs_no_update), False, True

    roi = config["roi"]
    noise = config["noise"]
    baseline = config["baseline"]
    calib = config["calibration"]
    norm = config["normalize"]
    resample = config["resample"]
    deriv = config["deriv"]
    feat = config["feature_extraction"]

    wavelet_on = noise["wavelet"] is not None
    resample_mode = "n_points" if resample["n_points"] is not None else "step"

    is_done = (
        analysis_preproc_manager._completed
        and analysis_preproc_manager.table_data is not None
        and len(analysis_preproc_manager.table_data) > 0
    )
    if not is_done and analysis_preproc_manager.batch_uid is not None:
        if (
            analysis_preproc_cache.load_batch(
                items=analysis_preproc_manager.table_data,
                config_by_dataset=analysis_preproc_manager.config_by_dataset,
            )
            is not None
        ):
            is_done = True
    state = "done" if is_done else "idle"

    return (
        # preprocessed enable
        True,
        True,
        # ROI
        roi["enabled"],
        True,
        roi["min"],
        roi["max"],
        # Noise
        noise["enabled"],
        True,
        noise["spike_sigma"],
        noise["spike_window"],
        noise["sg_window"],
        noise["sg_polyorder"],
        wavelet_on,
        noise["wavelet"] or OPTIONS_NOISE_WAVELET[0]["value"],
        noise["wavelet_level"],
        # Baseline
        baseline["enabled"],
        True,
        baseline["method"],
        baseline_log_to_linear(baseline["lam"]),
        baseline["p"],
        baseline["niter"],
        # Calibration enable (always on, always disabled — assignment table handles the rest)
        calib["enabled"],
        True,
        # Normalize
        norm["enabled"],
        True,
        norm["method"],
        # Resample
        resample["enabled"],
        True,
        resample_mode,
        resample["n_points"],
        resample["step"],
        resample["kind"],
        # Deriv
        deriv["enabled"],
        True,
        deriv["window"],
        deriv["polyorder"],
        # Features
        feat["enabled"],
        True,
        feat["peak_method"],
        [{**opt, "disabled": True} for opt in current_options],
        feat["prominence"] is None,
        feat["prominence"],
        feat["distance_cm1"],
        feat["y_min_frac_of_max"],
        feat["curvature_sigma_mult"],
        feat["max_peaks"],
        feat["fit_window_cm1"],
        feat["fit_baseline"],
        feat["fit_min_r2"],
        feat["fit_merge_distance_cm1"],
        feat["fit_overlap_factor"],
        feat["rank_by"],
        feat["top_k"],
        # State
        state,
        False,
        False,
    )
