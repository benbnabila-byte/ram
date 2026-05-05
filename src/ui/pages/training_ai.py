from __future__ import annotations

import ast
import base64
import pickle
from ast import literal_eval

import dash_bootstrap_components as dbc
from dash import ALL, Input, Output, State, callback, ctx, dcc, html, no_update, register_page
from dash.exceptions import PreventUpdate

from ui.components.ai.activation_tab import activation_tab
from ui.components.ai.autoencoder_tab import autoencoder_tab
from ui.components.ai.classification_tab import classification_tab
from ui.components.ai.cnn1d_tab import cnn1d_tab
from ui.components.ai.elasticnet_tab import elasticnet_tab
from ui.components.ai.gbdt_clf_tab import gbdt_clf_tab
from ui.components.ai.gbdt_reg_tab import gbdt_reg_tab
from ui.components.ai.lda_tab import lda_tab
from ui.components.ai.metrics_card import render_clf_view, render_metrics_card, render_quant_view
from ui.components.ai.mlp_dropout_tab import mlp_dropout_tab
from ui.components.ai.mlp_tab import mlp_tab
from ui.components.ai.nb_tab import nb_tab
from ui.components.ai.quantification_1class_tab import quantification_1class_tab
from ui.components.ai.quantification_tab import quantification_tab
from ui.components.ai.rf_clf_tab import rf_clf_tab
from ui.components.ai.rf_reg_tab import rf_reg_tab
from ui.components.ai.ridge_tab import ridge_tab
from ui.components.ai.running_tab import running_tab
from ui.components.ai.svm_tab import svm_tab
from ui.components.ai.svr_tab import svr_tab
from ui.components.ai.vae_tab import vae_tab
from ui.helpers.global_helper import label_style_hidden, label_style_visible, nav_off, nav_on
from ui.helpers.training_helper import (
    build_config_summary,
    pool_training_metrics_only,
)
from ui.ids.global_ids import GLOBAL_ID_NAVIGATION_LOCK
from ui.ids.training_ai_ids import (
    FULL_NAMES_CLF_DEEP_MODELS_TRAINING_AI,
    FULL_NAMES_CLF_SUPERVISED_MODELS_TRAINING_AI,
    FULL_NAMES_REG_SUPERVISED_MODELS_TRAINING_AI,
    ID_ACTIVATION_TAB_TRAINING_AI,
    ID_AUTOENCODER_BATCH_SIZE_TRAINING_AI,
    ID_AUTOENCODER_DEVICE_TRAINING_AI,
    ID_AUTOENCODER_DROPOUT_TRAINING_AI,
    ID_AUTOENCODER_FINETUNE_EPOCHS_TRAINING_AI,
    ID_AUTOENCODER_FREEZE_ENCODER_TRAINING_AI,
    ID_AUTOENCODER_HIDDEN_DIMS_TRAINING_AI,
    ID_AUTOENCODER_LATENT_DIM_TRAINING_AI,
    ID_AUTOENCODER_LEARNING_RATE_AE_TRAINING_AI,
    ID_AUTOENCODER_LEARNING_RATE_CLF_TRAINING_AI,
    ID_AUTOENCODER_PRETRAIN_EPOCHS_TRAINING_AI,
    ID_AUTOENCODER_TAB_TRAINING_AI,
    ID_BUTTON_BACK_TO_CONFIG_TRAINING_AI,
    ID_BUTTON_RETRAIN_FULL_TRAINING_AI,
    ID_BUTTON_SAVE_CONFIG_TRAINING_AI,
    ID_BUTTON_SAVE_FULL_TRAINING_AI,
    ID_BUTTON_START_TRAINING_AI,
    ID_CLASSIFICATION_TAB_TRAINING_AI,
    ID_CLF_DEEP_MODEL_BINARY_TRAINING_AI,
    ID_CLF_DEEP_MODEL_TRAINING_AI,
    ID_CLF_SUPERVISED_MODEL_BINARY_TRAINING_AI,
    ID_CLF_SUPERVISED_MODEL_TRAINING_AI,
    ID_CNN1D_BATCH_SIZE_TRAINING_AI,
    ID_CNN1D_DEVICE_TRAINING_AI,
    ID_CNN1D_LEARNING_RATE_TRAINING_AI,
    ID_CNN1D_NUM_EPOCHS_TRAINING_AI,
    ID_CNN1D_TAB_TRAINING_AI,
    ID_CONFIG_STORE_TRAINING_AI,
    ID_CONFIG_SUMMARY_TRAINING_AI,
    ID_DATA_TYPE_TRAINING_AI,
    ID_ELASTIC_NET_ALPHA_TRAINING_AI,
    ID_ELASTIC_NET_L1_RATIO_TRAINING_AI,
    ID_ELASTIC_NET_N_COMPONENTS_TRAINING_AI,
    ID_ELASTIC_NET_REG_TAB_TRAINING_AI,
    ID_ELASTIC_NET_USE_PCA_TRAINING_AI,
    ID_GBDT_CLF_LEARNING_RATE_TRAINING_AI,
    ID_GBDT_CLF_MAX_DEPTH_NONE_TRAINING_AI,
    ID_GBDT_CLF_MAX_DEPTH_VALUE_TRAINING_AI,
    ID_GBDT_CLF_N_COMPONENTS_TRAINING_AI,
    ID_GBDT_CLF_N_ESTIMATORS_TRAINING_AI,
    ID_GBDT_CLF_TAB_TRAINING_AI,
    ID_GBDT_CLF_USE_PCA_TRAINING_AI,
    ID_GBDT_REG_LEARNING_RATE_TRAINING_AI,
    ID_GBDT_REG_MAX_DEPTH_NONE_TRAINING_AI,
    ID_GBDT_REG_MAX_DEPTH_VALUE_TRAINING_AI,
    ID_GBDT_REG_N_COMPONENTS_TRAINING_AI,
    ID_GBDT_REG_N_ESTIMATORS_TRAINING_AI,
    ID_GBDT_REG_SUBSAMPLE_TRAINING_AI,
    ID_GBDT_REG_TAB_TRAINING_AI,
    ID_GBDT_REG_USE_PCA_TRAINING_AI,
    ID_INTERVAL_FULL_TRAINING_AI,
    ID_INTERVAL_TRAINING_AI,
    ID_LDA_N_COMPONENTS_TRAINING_AI,
    ID_LDA_PRIORS_MODE_TRAINING_AI,
    ID_LDA_SHRINKAGE_MODE_TRAINING_AI,
    ID_LDA_SHRINKAGE_VALUE_TRAINING_AI,
    ID_LDA_SOLVER_TRAINING_AI,
    ID_LDA_TAB_TRAINING_AI,
    ID_LDA_USE_PCA_TRAINING_AI,
    ID_LOADING_RUN_TRAINING_AI,
    ID_LOADING_START_TRAINING_AI,
    ID_LOG_OUTPUT_TRAINING_AI,
    ID_METRICS_CLF_VIEW_CONTENT_TRAINING_AI,
    ID_METRICS_CLF_VIEW_SELECT_TRAINING_AI,
    ID_METRICS_PANEL_TRAINING_AI,
    ID_METRICS_QUANT_CONTENT_TRAINING_AI,
    ID_METRICS_QUANT_SELECT_TRAINING_AI,
    ID_METRICS_STORE_TRAINING_AI,
    ID_MLP_ACTIVATION_TRAINING_AI,
    ID_MLP_ALPHA_TRAINING_AI,
    ID_MLP_BATCH_SIZE_TRAINING_AI,
    ID_MLP_DROPOUT_BATCH_SIZE_TRAINING_AI,
    ID_MLP_DROPOUT_DEVICE_TRAINING_AI,
    ID_MLP_DROPOUT_DROPOUT_TRAINING_AI,
    ID_MLP_DROPOUT_EPOCHS_TRAINING_AI,
    ID_MLP_DROPOUT_HIDDEN_DIMS_TRAINING_AI,
    ID_MLP_DROPOUT_LEARNING_RATE_TRAINING_AI,
    ID_MLP_DROPOUT_TAB_TRAINING_AI,
    ID_MLP_EARLY_STOPPING_TRAINING_AI,
    ID_MLP_HIDDEN_DIMS_TRAINING_AI,
    ID_MLP_LEARNING_RATE_TRAINING_AI,
    ID_MLP_MAX_ITER_TRAINING_AI,
    ID_MLP_TAB_TRAINING_AI,
    ID_MLP_VALIDATION_FRACTION_TRAINING_AI,
    ID_MODEL_DESCRIPTION_TRAINING_AI,
    ID_MODEL_TYPE_TRAINING_AI,
    ID_NB_N_COMPONENTS_TRAINING_AI,
    ID_NB_PRIORS_MODE_TRAINING_AI,
    ID_NB_TAB_TRAINING_AI,
    ID_NB_USE_PCA_TRAINING_AI,
    ID_NB_VAR_SMOOTHING_TRAINING_AI,
    ID_NEXT_LINK_TRAINING_AI,
    ID_NEXT_PAGE_TRAINING_AI,
    ID_QUANTIFICATION_1CLASSE_TAB_TRAINING_AI,
    ID_QUANTIFICATION_TAB_TRAINING_AI,
    ID_REG_SUBSTANCE_1CLASSE_TRAINING_AI,
    ID_REG_SUPERVISED_MODEL_1CLASSE_TRAINING_AI,
    ID_REG_SUPERVISED_MODEL_TRAINING_AI,
    ID_RESTORE_INTERVAL_TRAINING_AI,
    ID_RETRAIN_FULL_SECTION_TRAINING_AI,
    ID_RF_CLF_MAX_DEPTH_NONE_TRAINING_AI,
    ID_RF_CLF_MAX_DEPTH_VALUE_TRAINING_AI,
    ID_RF_CLF_N_COMPONENTS_TRAINING_AI,
    ID_RF_CLF_N_ESTIMATORS_TRAINING_AI,
    ID_RF_CLF_TAB_TRAINING_AI,
    ID_RF_CLF_USE_PCA_TRAINING_AI,
    ID_RF_REG_MAX_DEPTH_NONE_TRAINING_AI,
    ID_RF_REG_MAX_DEPTH_VALUE_TRAINING_AI,
    ID_RF_REG_MIN_SAMPLES_LEAF_TRAINING_AI,
    ID_RF_REG_MIN_SAMPLES_SPLIT_TRAINING_AI,
    ID_RF_REG_N_COMPONENTS_TRAINING_AI,
    ID_RF_REG_N_ESTIMATORS_TRAINING_AI,
    ID_RF_REG_TAB_TRAINING_AI,
    ID_RF_REG_USE_PCA_TRAINING_AI,
    ID_RIDGE_ALPHA_TRAINING_AI,
    ID_RIDGE_N_COMPONENTS_TRAINING_AI,
    ID_RIDGE_REG_TAB_TRAINING_AI,
    ID_RIDGE_USE_PCA_TRAINING_AI,
    ID_RUNNING_STATE_FULL_TRAINING_AI,
    ID_RUNNING_STATE_TRAINING_AI,
    ID_STORE_FULL_RESULT_TRAINING_AI,
    ID_SVM_C_TRAINING_AI,
    ID_SVM_GAMMA_TYPE_TRAINING_AI,
    ID_SVM_GAMMA_VALUE_TRAINING_AI,
    ID_SVM_N_COMPONENTS_TRAINING_AI,
    ID_SVM_TAB_TRAINING_AI,
    ID_SVM_USE_PCA_TRAINING_AI,
    ID_SVR_C_TRAINING_AI,
    ID_SVR_EPSILON_TRAINING_AI,
    ID_SVR_GAMMA_TYPE_TRAINING_AI,
    ID_SVR_GAMMA_VALUE_TRAINING_AI,
    ID_SVR_KERNEL_TRAINING_AI,
    ID_SVR_N_COMPONENTS_TRAINING_AI,
    ID_SVR_REG_TAB_TRAINING_AI,
    ID_SVR_USE_PCA_TRAINING_AI,
    ID_TABS_TRAINING_AI,
    ID_VAE_BATCH_SIZE_TRAINING_AI,
    ID_VAE_BETA_TRAINING_AI,
    ID_VAE_DEVICE_TRAINING_AI,
    ID_VAE_DROPOUT_TRAINING_AI,
    ID_VAE_FINETUNE_EPOCHS_TRAINING_AI,
    ID_VAE_FREEZE_ENCODER_TRAINING_AI,
    ID_VAE_HIDDEN_DIMS_TRAINING_AI,
    ID_VAE_LATENT_DIM_TRAINING_AI,
    ID_VAE_LEARNING_RATE_CLF_TRAINING_AI,
    ID_VAE_LEARNING_RATE_VAE_TRAINING_AI,
    ID_VAE_PRETRAIN_EPOCHS_TRAINING_AI,
    ID_VAE_TAB_TRAINING_AI,
    MODEL_DESCRIPTIONS,
    OPTIONS_AUTOENCODER_HIDDEN_DIMS_TRAINING_AI,
    OPTIONS_CLF_DEEP_MODELS_TRAINING_AI,
    OPTIONS_CLF_SUPERVISED_MODELS_TRAINING_AI,
    OPTIONS_DATA_TYPES_TRAINING_AI,
    OPTIONS_DEVICE_TRAINING_AI,
    OPTIONS_LDA_PRIORS_MODE_TRAINING_AI,
    OPTIONS_LDA_SHRINKAGE_MODE_TRAINING_AI,
    OPTIONS_LDA_SOLVER_TRAINING_AI,
    OPTIONS_MLP_ACTIVATION_TRAINING_AI,
    OPTIONS_MLP_DROPOUT_HIDDEN_DIMS_TRAINING_AI,
    OPTIONS_MLP_HIDDEN_DIMS_TRAINING_AI,
    OPTIONS_MODEL_TYPES_TRAINING_AI,
    OPTIONS_NB_PRIORS_MODE_TRAINING_AI,
    OPTIONS_REG_SUPERVISED_MODELS_TRAINING_AI,
    OPTIONS_SVM_GAMMA_TRAINING_AI,
    OPTIONS_SVR_GAMMA_TRAINING_AI,
    OPTIONS_SVR_KERNEL_TRAINING_AI,
    OPTIONS_VAE_HIDDEN_DIMS_TRAINING_AI,
)
from ui.state import (
    training_cache,
    training_manager,
    training_preproc_cache,
    training_preproc_manager,
)

register_page(__name__, path="/entrainement/modele", name="Modèle d'IA")

activation_args = [
    ID_MODEL_TYPE_TRAINING_AI,
    OPTIONS_MODEL_TYPES_TRAINING_AI,
    ID_DATA_TYPE_TRAINING_AI,
    OPTIONS_DATA_TYPES_TRAINING_AI,
]

classification_args = [
    ID_CLF_SUPERVISED_MODEL_TRAINING_AI,
    OPTIONS_CLF_SUPERVISED_MODELS_TRAINING_AI,
    FULL_NAMES_CLF_SUPERVISED_MODELS_TRAINING_AI,
    ID_CLF_DEEP_MODEL_TRAINING_AI,
    OPTIONS_CLF_DEEP_MODELS_TRAINING_AI,
    FULL_NAMES_CLF_DEEP_MODELS_TRAINING_AI,
]

quantification_args = [
    ID_CLF_SUPERVISED_MODEL_BINARY_TRAINING_AI,
    OPTIONS_CLF_SUPERVISED_MODELS_TRAINING_AI,
    FULL_NAMES_CLF_SUPERVISED_MODELS_TRAINING_AI,
    ID_CLF_DEEP_MODEL_BINARY_TRAINING_AI,
    OPTIONS_CLF_DEEP_MODELS_TRAINING_AI,
    FULL_NAMES_CLF_DEEP_MODELS_TRAINING_AI,
    ID_REG_SUPERVISED_MODEL_TRAINING_AI,
    OPTIONS_REG_SUPERVISED_MODELS_TRAINING_AI,
    FULL_NAMES_REG_SUPERVISED_MODELS_TRAINING_AI,
]

quantification_1class_args = [
    ID_REG_SUBSTANCE_1CLASSE_TRAINING_AI,
    ID_REG_SUPERVISED_MODEL_1CLASSE_TRAINING_AI,
    OPTIONS_REG_SUPERVISED_MODELS_TRAINING_AI,
    FULL_NAMES_REG_SUPERVISED_MODELS_TRAINING_AI,
]

render_metrics_ids_args = [
    ID_METRICS_CLF_VIEW_SELECT_TRAINING_AI,
    ID_METRICS_CLF_VIEW_CONTENT_TRAINING_AI,
    ID_METRICS_QUANT_SELECT_TRAINING_AI,
    ID_METRICS_QUANT_CONTENT_TRAINING_AI,
]

autoencoder_args = [
    ID_AUTOENCODER_LATENT_DIM_TRAINING_AI,
    ID_AUTOENCODER_HIDDEN_DIMS_TRAINING_AI,
    OPTIONS_AUTOENCODER_HIDDEN_DIMS_TRAINING_AI,
    ID_AUTOENCODER_DROPOUT_TRAINING_AI,
    ID_AUTOENCODER_PRETRAIN_EPOCHS_TRAINING_AI,
    ID_AUTOENCODER_FINETUNE_EPOCHS_TRAINING_AI,
    ID_AUTOENCODER_BATCH_SIZE_TRAINING_AI,
    ID_AUTOENCODER_LEARNING_RATE_AE_TRAINING_AI,
    ID_AUTOENCODER_LEARNING_RATE_CLF_TRAINING_AI,
    ID_AUTOENCODER_FREEZE_ENCODER_TRAINING_AI,
    ID_AUTOENCODER_DEVICE_TRAINING_AI,
    OPTIONS_DEVICE_TRAINING_AI,
]

vae_args = [
    ID_VAE_LATENT_DIM_TRAINING_AI,
    ID_VAE_HIDDEN_DIMS_TRAINING_AI,
    OPTIONS_VAE_HIDDEN_DIMS_TRAINING_AI,
    ID_VAE_DROPOUT_TRAINING_AI,
    ID_VAE_BETA_TRAINING_AI,
    ID_VAE_PRETRAIN_EPOCHS_TRAINING_AI,
    ID_VAE_FINETUNE_EPOCHS_TRAINING_AI,
    ID_VAE_BATCH_SIZE_TRAINING_AI,
    ID_VAE_LEARNING_RATE_VAE_TRAINING_AI,
    ID_VAE_LEARNING_RATE_CLF_TRAINING_AI,
    ID_VAE_FREEZE_ENCODER_TRAINING_AI,
    ID_VAE_DEVICE_TRAINING_AI,
    OPTIONS_DEVICE_TRAINING_AI,
]

cnn1d_args = [
    ID_CNN1D_NUM_EPOCHS_TRAINING_AI,
    ID_CNN1D_BATCH_SIZE_TRAINING_AI,
    ID_CNN1D_LEARNING_RATE_TRAINING_AI,
    ID_CNN1D_DEVICE_TRAINING_AI,
    OPTIONS_DEVICE_TRAINING_AI,
]

svm_args = [
    ID_SVM_USE_PCA_TRAINING_AI,
    ID_SVM_N_COMPONENTS_TRAINING_AI,
    ID_SVM_C_TRAINING_AI,
    ID_SVM_GAMMA_TYPE_TRAINING_AI,
    OPTIONS_SVM_GAMMA_TRAINING_AI,
    ID_SVM_GAMMA_VALUE_TRAINING_AI,
]

mlp_args = [
    ID_MLP_HIDDEN_DIMS_TRAINING_AI,
    OPTIONS_MLP_HIDDEN_DIMS_TRAINING_AI,
    ID_MLP_ACTIVATION_TRAINING_AI,
    OPTIONS_MLP_ACTIVATION_TRAINING_AI,
    ID_MLP_ALPHA_TRAINING_AI,
    ID_MLP_LEARNING_RATE_TRAINING_AI,
    ID_MLP_MAX_ITER_TRAINING_AI,
    ID_MLP_BATCH_SIZE_TRAINING_AI,
    ID_MLP_EARLY_STOPPING_TRAINING_AI,
    ID_MLP_VALIDATION_FRACTION_TRAINING_AI,
]

mlp_dropout_args = [
    ID_MLP_DROPOUT_HIDDEN_DIMS_TRAINING_AI,
    OPTIONS_MLP_DROPOUT_HIDDEN_DIMS_TRAINING_AI,
    ID_MLP_DROPOUT_DROPOUT_TRAINING_AI,
    ID_MLP_DROPOUT_EPOCHS_TRAINING_AI,
    ID_MLP_DROPOUT_BATCH_SIZE_TRAINING_AI,
    ID_MLP_DROPOUT_LEARNING_RATE_TRAINING_AI,
    ID_MLP_DROPOUT_DEVICE_TRAINING_AI,
    OPTIONS_DEVICE_TRAINING_AI,
]

rf_clf_args = [
    ID_RF_CLF_USE_PCA_TRAINING_AI,
    ID_RF_CLF_N_COMPONENTS_TRAINING_AI,
    ID_RF_CLF_N_ESTIMATORS_TRAINING_AI,
    ID_RF_CLF_MAX_DEPTH_NONE_TRAINING_AI,
    ID_RF_CLF_MAX_DEPTH_VALUE_TRAINING_AI,
]

gbdt_clf_args = [
    ID_GBDT_CLF_USE_PCA_TRAINING_AI,
    ID_GBDT_CLF_N_COMPONENTS_TRAINING_AI,
    ID_GBDT_CLF_N_ESTIMATORS_TRAINING_AI,
    ID_GBDT_CLF_LEARNING_RATE_TRAINING_AI,
    ID_GBDT_CLF_MAX_DEPTH_NONE_TRAINING_AI,
    ID_GBDT_CLF_MAX_DEPTH_VALUE_TRAINING_AI,
]

lda_args = [
    ID_LDA_USE_PCA_TRAINING_AI,
    ID_LDA_N_COMPONENTS_TRAINING_AI,
    ID_LDA_SOLVER_TRAINING_AI,
    OPTIONS_LDA_SOLVER_TRAINING_AI,
    ID_LDA_SHRINKAGE_MODE_TRAINING_AI,
    OPTIONS_LDA_SHRINKAGE_MODE_TRAINING_AI,
    ID_LDA_SHRINKAGE_VALUE_TRAINING_AI,
    ID_LDA_PRIORS_MODE_TRAINING_AI,
    OPTIONS_LDA_PRIORS_MODE_TRAINING_AI,
]

nb_args = [
    ID_NB_USE_PCA_TRAINING_AI,
    ID_NB_N_COMPONENTS_TRAINING_AI,
    ID_NB_VAR_SMOOTHING_TRAINING_AI,
    ID_NB_PRIORS_MODE_TRAINING_AI,
    OPTIONS_NB_PRIORS_MODE_TRAINING_AI,
]

svr_args = [
    ID_SVR_USE_PCA_TRAINING_AI,
    ID_SVR_N_COMPONENTS_TRAINING_AI,
    ID_SVR_C_TRAINING_AI,
    ID_SVR_GAMMA_TYPE_TRAINING_AI,
    OPTIONS_SVR_GAMMA_TRAINING_AI,
    ID_SVR_GAMMA_VALUE_TRAINING_AI,
    ID_SVR_EPSILON_TRAINING_AI,
    ID_SVR_KERNEL_TRAINING_AI,
    OPTIONS_SVR_KERNEL_TRAINING_AI,
]

rf_reg_args = [
    ID_RF_REG_USE_PCA_TRAINING_AI,
    ID_RF_REG_N_COMPONENTS_TRAINING_AI,
    ID_RF_REG_N_ESTIMATORS_TRAINING_AI,
    ID_RF_REG_MAX_DEPTH_NONE_TRAINING_AI,
    ID_RF_REG_MAX_DEPTH_VALUE_TRAINING_AI,
    ID_RF_REG_MIN_SAMPLES_SPLIT_TRAINING_AI,
    ID_RF_REG_MIN_SAMPLES_LEAF_TRAINING_AI,
]

gbdt_reg_args = [
    ID_GBDT_REG_USE_PCA_TRAINING_AI,
    ID_GBDT_REG_N_COMPONENTS_TRAINING_AI,
    ID_GBDT_REG_N_ESTIMATORS_TRAINING_AI,
    ID_GBDT_REG_LEARNING_RATE_TRAINING_AI,
    ID_GBDT_REG_MAX_DEPTH_NONE_TRAINING_AI,
    ID_GBDT_REG_MAX_DEPTH_VALUE_TRAINING_AI,
    ID_GBDT_REG_SUBSAMPLE_TRAINING_AI,
]

ridge_args = [
    ID_RIDGE_USE_PCA_TRAINING_AI,
    ID_RIDGE_N_COMPONENTS_TRAINING_AI,
    ID_RIDGE_ALPHA_TRAINING_AI,
]

elasticnet_args = [
    ID_ELASTIC_NET_USE_PCA_TRAINING_AI,
    ID_ELASTIC_NET_N_COMPONENTS_TRAINING_AI,
    ID_ELASTIC_NET_ALPHA_TRAINING_AI,
    ID_ELASTIC_NET_L1_RATIO_TRAINING_AI,
]

TAB_MAPPING = {
    "ae": {
        "id": ID_AUTOENCODER_TAB_TRAINING_AI,
        "dbc_tab": autoencoder_tab,
        "args": autoencoder_args,
        "abbrev": "AE",
    },
    "vae": {"id": ID_VAE_TAB_TRAINING_AI, "dbc_tab": vae_tab, "args": vae_args, "abbrev": "VAE"},
    "cnn1d": {
        "id": ID_CNN1D_TAB_TRAINING_AI,
        "dbc_tab": cnn1d_tab,
        "args": cnn1d_args,
        "abbrev": "CNN 1D",
    },
    "svm": {"id": ID_SVM_TAB_TRAINING_AI, "dbc_tab": svm_tab, "args": svm_args, "abbrev": "SVM"},
    "mlp": {"id": ID_MLP_TAB_TRAINING_AI, "dbc_tab": mlp_tab, "args": mlp_args, "abbrev": "MLP"},
    "mlp_dropout": {
        "id": ID_MLP_DROPOUT_TAB_TRAINING_AI,
        "dbc_tab": mlp_dropout_tab,
        "args": mlp_dropout_args,
        "abbrev": "MLP (dropout)",
    },
    "rf_clf": {
        "id": ID_RF_CLF_TAB_TRAINING_AI,
        "dbc_tab": rf_clf_tab,
        "args": rf_clf_args,
        "abbrev": "RF (class.)",
    },
    "gbdt_clf": {
        "id": ID_GBDT_CLF_TAB_TRAINING_AI,
        "dbc_tab": gbdt_clf_tab,
        "args": gbdt_clf_args,
        "abbrev": "GBDT (class.)",
    },
    "lda": {"id": ID_LDA_TAB_TRAINING_AI, "dbc_tab": lda_tab, "args": lda_args, "abbrev": "LDA"},
    "nb": {"id": ID_NB_TAB_TRAINING_AI, "dbc_tab": nb_tab, "args": nb_args, "abbrev": "NB"},
    "svr": {
        "id": ID_SVR_REG_TAB_TRAINING_AI,
        "dbc_tab": svr_tab,
        "args": svr_args,
        "abbrev": "SVR",
    },
    "rf_reg": {
        "id": ID_RF_REG_TAB_TRAINING_AI,
        "dbc_tab": rf_reg_tab,
        "args": rf_reg_args,
        "abbrev": "RF (quant.)",
    },
    "gbdt_reg": {
        "id": ID_GBDT_REG_TAB_TRAINING_AI,
        "dbc_tab": gbdt_reg_tab,
        "args": gbdt_reg_args,
        "abbrev": "GBDT (quant.)",
    },
    "ridge": {
        "id": ID_RIDGE_REG_TAB_TRAINING_AI,
        "dbc_tab": ridge_tab,
        "args": ridge_args,
        "abbrev": "Ridge",
    },
    "elastic_net": {
        "id": ID_ELASTIC_NET_REG_TAB_TRAINING_AI,
        "dbc_tab": elasticnet_tab,
        "args": elasticnet_args,
        "abbrev": "EN",
    },
}

running_tab_args = [
    ID_RUNNING_STATE_TRAINING_AI,
    ID_INTERVAL_TRAINING_AI,
    ID_CONFIG_SUMMARY_TRAINING_AI,
    ID_BUTTON_SAVE_CONFIG_TRAINING_AI,
    ID_BUTTON_START_TRAINING_AI,
    ID_LOADING_START_TRAINING_AI,
    ID_LOADING_RUN_TRAINING_AI,
    ID_BUTTON_BACK_TO_CONFIG_TRAINING_AI,
    ID_NEXT_PAGE_TRAINING_AI,
    ID_NEXT_LINK_TRAINING_AI,
    ID_LOG_OUTPUT_TRAINING_AI,
    ID_RETRAIN_FULL_SECTION_TRAINING_AI,
    ID_BUTTON_RETRAIN_FULL_TRAINING_AI,
    ID_INTERVAL_FULL_TRAINING_AI,
    ID_RUNNING_STATE_FULL_TRAINING_AI,
    ID_BUTTON_SAVE_FULL_TRAINING_AI,
    ID_STORE_FULL_RESULT_TRAINING_AI,
]


def layout():
    param_panel = dbc.Card(
        [
            dbc.CardHeader(html.H4("Choix et configuration d'un modèle d'IA", className="mb-0")),
            dbc.CardBody(
                dbc.Tabs(
                    id=ID_TABS_TRAINING_AI,
                    active_tab="activation",
                    children=[
                        dbc.Tab(
                            activation_tab(*activation_args),
                            label="ACCUEIL",
                            tab_id="activation",
                            id=ID_ACTIVATION_TAB_TRAINING_AI,
                        ),
                        dbc.Tab(
                            classification_tab(*classification_args),
                            label="Classification",
                            tab_id="classification",
                            id=ID_CLASSIFICATION_TAB_TRAINING_AI,
                            label_style=label_style_hidden,
                        ),
                        dbc.Tab(
                            quantification_tab(*quantification_args),
                            label="Quantification (2+ classes)",
                            tab_id="quantification",
                            id=ID_QUANTIFICATION_TAB_TRAINING_AI,
                            label_style=label_style_hidden,
                        ),
                        dbc.Tab(
                            quantification_1class_tab(*quantification_1class_args),
                            label="Quantification (1 classe)",
                            tab_id="quantification_1classe",
                            id=ID_QUANTIFICATION_1CLASSE_TAB_TRAINING_AI,
                            label_style=label_style_hidden,
                        ),
                    ]
                    + [
                        dbc.Tab(
                            tab["dbc_tab"](*tab["args"]),
                            id=tab["id"],
                            label=tab["abbrev"],
                            tab_id=tab_key,
                            label_style=label_style_hidden,
                        )
                        for tab_key, tab in TAB_MAPPING.items()
                    ]
                    + [
                        dbc.Tab(
                            running_tab(*running_tab_args),
                            label="EXÉCUTION",
                            tab_id="execution",
                        )
                    ],
                    className="tabs-nowrap",
                    style={
                        "flexWrap": "nowrap",
                        "overflowX": "auto",
                        "overflowY": "hidden",
                        "whiteSpace": "nowrap",
                    },
                ),
            ),
        ],
        style={"height": "70vh", "overflow": "auto"},
        className="mb-1",
    )

    description_panel = dbc.Card(
        [
            dbc.CardHeader(html.H5("Description du modèle", className="mb-0")),
            dbc.CardBody(
                id=ID_MODEL_DESCRIPTION_TRAINING_AI,
                children=[
                    html.H6("Description du modèle"),
                    html.P("Sélectionnez un modèle pour afficher une courte description ici."),
                ],
            ),
        ],
        className="mt-1",
    )

    return dbc.Container(
        [
            dbc.Row(
                [
                    dbc.Col([param_panel], width=7),
                    dbc.Col(
                        [
                            html.Div(
                                id=ID_METRICS_PANEL_TRAINING_AI,
                                children=render_metrics_card(None, *render_metrics_ids_args),
                            )
                        ],
                        width=5,
                    ),
                ]
            ),
            dbc.Row(
                [
                    dbc.Col(description_panel, width=12),
                ],
                className="mt-1",
            ),
            dcc.Interval(
                id=ID_RESTORE_INTERVAL_TRAINING_AI,
                interval=50,
                n_intervals=0,
                max_intervals=1,
                disabled=False,
            ),
        ],
        fluid=True,
    )


def callback_exclusive_model_selection(
    ID_CLF_SUPERVISED_MODEL: str,
    ID_CLF_DEEP_MODEL: str,
):
    @callback(
        Output(ID_CLF_SUPERVISED_MODEL, "value", allow_duplicate=True),
        Output(ID_CLF_DEEP_MODEL, "value", allow_duplicate=True),
        Input(ID_CLF_SUPERVISED_MODEL, "value"),
        Input(ID_CLF_DEEP_MODEL, "value"),
        prevent_initial_call=True,
    )
    def exclusive_model_selection(clf_supervised_val, clf_deep_val):
        triggered_id = ctx.triggered_id

        if triggered_id == ID_CLF_SUPERVISED_MODEL and clf_supervised_val is not None:
            return clf_supervised_val, None

        if triggered_id == ID_CLF_DEEP_MODEL and clf_deep_val is not None:
            return None, clf_deep_val

        return no_update, no_update


callback_exclusive_model_selection(
    ID_CLF_SUPERVISED_MODEL_TRAINING_AI, ID_CLF_DEEP_MODEL_TRAINING_AI
)
callback_exclusive_model_selection(
    ID_CLF_SUPERVISED_MODEL_BINARY_TRAINING_AI, ID_CLF_DEEP_MODEL_BINARY_TRAINING_AI
)


@callback(
    [Output(str(tab["id"]), "label_style", allow_duplicate=True) for tab in TAB_MAPPING.values()],
    Output(ID_TABS_TRAINING_AI, "active_tab", allow_duplicate=True),
    Output(ID_CLASSIFICATION_TAB_TRAINING_AI, "label_style"),
    Output(ID_QUANTIFICATION_TAB_TRAINING_AI, "label_style"),
    Output(ID_QUANTIFICATION_1CLASSE_TAB_TRAINING_AI, "label_style"),
    Output(ID_CLF_SUPERVISED_MODEL_TRAINING_AI, "value", allow_duplicate=True),
    Output(ID_CLF_DEEP_MODEL_TRAINING_AI, "value", allow_duplicate=True),
    Output(ID_CLF_SUPERVISED_MODEL_BINARY_TRAINING_AI, "value", allow_duplicate=True),
    Output(ID_CLF_DEEP_MODEL_BINARY_TRAINING_AI, "value", allow_duplicate=True),
    Output(ID_REG_SUPERVISED_MODEL_TRAINING_AI, "value"),
    Input(ID_MODEL_TYPE_TRAINING_AI, "value"),
    Input(ID_DATA_TYPE_TRAINING_AI, "value"),
    prevent_initial_call=True,
)
def switch_to_relevant_tab(model_type, data_type):
    n_outputs_for_models = 5

    if model_type is None or data_type is None:
        return (
            *[label_style_hidden for key in TAB_MAPPING],
            "activation",
            label_style_hidden,
            label_style_hidden,
            label_style_hidden,
            *([no_update] * n_outputs_for_models),
        )

    if model_type == "classification":
        return (
            *[label_style_hidden for key in TAB_MAPPING],
            "classification",
            label_style_visible,
            label_style_hidden,
            label_style_hidden,
            *([None] * n_outputs_for_models),
        )

    if model_type == "quantification":
        return (
            *[label_style_hidden for key in TAB_MAPPING],
            "quantification",
            label_style_hidden,
            label_style_visible,
            label_style_hidden,
            *([None] * n_outputs_for_models),
        )

    if model_type == "quantification_1classe":
        return (
            *[label_style_hidden for key in TAB_MAPPING],
            "quantification_1classe",
            label_style_hidden,  # classification
            label_style_hidden,  # quantification multi
            label_style_visible,  # quantification 1 classe
            *([None] * n_outputs_for_models),
        )


@callback(
    [Output(str(tab["id"]), "label_style", allow_duplicate=True) for tab in TAB_MAPPING.values()],
    Output(ID_TABS_TRAINING_AI, "active_tab", allow_duplicate=True),
    Input(ID_CLF_SUPERVISED_MODEL_TRAINING_AI, "value"),
    Input(ID_CLF_DEEP_MODEL_TRAINING_AI, "value"),
    Input(ID_CLF_SUPERVISED_MODEL_BINARY_TRAINING_AI, "value"),
    Input(ID_CLF_DEEP_MODEL_BINARY_TRAINING_AI, "value"),
    Input(ID_REG_SUPERVISED_MODEL_TRAINING_AI, "value"),
    Input(ID_REG_SUPERVISED_MODEL_1CLASSE_TRAINING_AI, "value"),
    Input(ID_REG_SUBSTANCE_1CLASSE_TRAINING_AI, "value"),
    State(ID_MODEL_TYPE_TRAINING_AI, "value"),
    prevent_initial_call=True,
)
def update_model_tab(
    clf_supervised_val,
    clf_deep_val,
    clf_supervised_val_binary,
    clf_deep_val_binary,
    reg_val,
    reg_1classe_val,
    reg_substance_1classe_val,
    model_type,
):
    if model_type is None:
        return [label_style_hidden for _ in TAB_MAPPING], "activation"

    if model_type == "classification":
        clf_model = clf_supervised_val or clf_deep_val
        if clf_model is not None:
            return (
                *[
                    label_style_visible if key == clf_model else label_style_hidden
                    for key in TAB_MAPPING
                ],
                clf_model,
            )

    if model_type == "quantification":
        clf_model = clf_supervised_val_binary or clf_deep_val_binary
        if reg_val is not None and clf_model is not None:
            return (
                *[
                    label_style_visible if key in [reg_val, clf_model] else label_style_hidden
                    for key in TAB_MAPPING
                ],
                clf_model,
            )

    if model_type == "quantification_1classe":
        if reg_1classe_val is not None and reg_substance_1classe_val is not None:
            return (
                *[
                    label_style_visible if key == reg_1classe_val else label_style_hidden
                    for key in TAB_MAPPING
                ],
                reg_1classe_val,
            )

    return *[label_style_hidden for _ in TAB_MAPPING], model_type


@callback(
    Output(ID_MODEL_DESCRIPTION_TRAINING_AI, "children"),
    Input(ID_TABS_TRAINING_AI, "active_tab"),
)
def update_model_description_section(active_tab):
    info = MODEL_DESCRIPTIONS.get(
        active_tab,
        {
            "title": "Sélectionnez un modèle pour afficher une description.",
            "principe": "",
            "data": "",
            "behavior": "",
            "recommendation": "",
        },
    )

    return [
        html.P([html.Strong("Nom du modèle : "), info["title"]]),
        html.P([html.Strong("Principe : "), info["principe"]]),
        html.P([html.Strong("Données minimales : "), info["data"]]),
        html.P([html.Strong("Comportement : "), info["behavior"]]),
        html.P([html.Strong("Recommandation Raman : "), info["recommendation"]]),
    ]


def callback_sync_lr_sliders(
    ID_LEARNING_RATE_AE: str,
    ID_LEARNING_RATE_CLF: str,
):
    @callback(
        Output(ID_LEARNING_RATE_AE, "value"),
        Output(ID_LEARNING_RATE_CLF, "value"),
        Input(ID_LEARNING_RATE_AE, "value"),
        Input(ID_LEARNING_RATE_CLF, "value"),
        prevent_initial_call=True,
    )
    def _sync_lr_sliders(lr_ae, lr_clf):
        if not ctx.triggered:
            return lr_ae, lr_clf

        triggered_id = ctx.triggered[0]["prop_id"].split(".")[0]

        if triggered_id == ID_LEARNING_RATE_AE and lr_clf > lr_ae:
            lr_clf = lr_ae
        elif triggered_id == ID_LEARNING_RATE_CLF and lr_clf > lr_ae:
            lr_ae = lr_clf

        return lr_ae, lr_clf


callback_sync_lr_sliders(
    ID_AUTOENCODER_LEARNING_RATE_AE_TRAINING_AI, ID_AUTOENCODER_LEARNING_RATE_CLF_TRAINING_AI
)
callback_sync_lr_sliders(ID_VAE_LEARNING_RATE_VAE_TRAINING_AI, ID_VAE_LEARNING_RATE_CLF_TRAINING_AI)


def callback_update_hidden_dims_options(
    ID_LATENT_DIM: str,
    ID_HIDDEN_DIMS: str,
    OPTIONS_HIDDEN_DIMS: list[dict],
    default_hidden_dims: str,
):
    @callback(
        Output(ID_HIDDEN_DIMS, "options"),
        Output(ID_HIDDEN_DIMS, "value"),
        Input(ID_LATENT_DIM, "value"),
        State(ID_HIDDEN_DIMS, "value"),
    )
    def update_hidden_dims_options(latent_dim, current_hidden_dims):
        updated = []
        for opt in OPTIONS_HIDDEN_DIMS:
            last_layer = literal_eval(opt["value"])[-1]
            invalid = last_layer < latent_dim
            updated.append({**opt, "disabled": invalid, "label": opt["label"]})

        if current_hidden_dims is None:
            current_hidden_dims = default_hidden_dims

        current_last = literal_eval(current_hidden_dims)[-1]
        if current_last < latent_dim:
            first_valid = next(
                opt["value"]
                for opt in OPTIONS_HIDDEN_DIMS
                if literal_eval(opt["value"])[-1] >= latent_dim
            )
            return updated, first_valid

        return updated, current_hidden_dims


callback_update_hidden_dims_options(
    ID_AUTOENCODER_LATENT_DIM_TRAINING_AI,
    ID_AUTOENCODER_HIDDEN_DIMS_TRAINING_AI,
    OPTIONS_AUTOENCODER_HIDDEN_DIMS_TRAINING_AI,
    "(128, 64)",
)
callback_update_hidden_dims_options(
    ID_VAE_LATENT_DIM_TRAINING_AI,
    ID_VAE_HIDDEN_DIMS_TRAINING_AI,
    OPTIONS_VAE_HIDDEN_DIMS_TRAINING_AI,
    "(512, 256)",
)


def callback_toggle_sv_gamma_slider(
    ID_SV_GAMMA_VALUE: str,
    ID_SV_GAMMA_TYPE: str,
):
    @callback(
        Output(ID_SV_GAMMA_VALUE, "disabled"),
        Input(ID_SV_GAMMA_TYPE, "value"),
    )
    def toggle_sv_gamma_slider(gamma_type):
        return gamma_type != "value"


callback_toggle_sv_gamma_slider(ID_SVM_GAMMA_VALUE_TRAINING_AI, ID_SVM_GAMMA_TYPE_TRAINING_AI)
callback_toggle_sv_gamma_slider(ID_SVR_GAMMA_VALUE_TRAINING_AI, ID_SVR_GAMMA_TYPE_TRAINING_AI)


def callback_switch_for_slider(
    ID_SLIDER: str,
    ID_SWITCH: str,
    inverse_bool: bool = False,
):
    @callback(
        Output(ID_SLIDER, "disabled"),
        Input(ID_SWITCH, "value"),
    )
    def toggle_slider(switch_value):
        if inverse_bool:
            switch_value = not switch_value
        return not switch_value


_slider_switch_params: list[tuple[str, str] | tuple[str, str, bool]] = [
    (ID_MLP_VALIDATION_FRACTION_TRAINING_AI, ID_MLP_EARLY_STOPPING_TRAINING_AI),
    (ID_SVM_N_COMPONENTS_TRAINING_AI, ID_SVM_USE_PCA_TRAINING_AI),
    (ID_RF_CLF_N_COMPONENTS_TRAINING_AI, ID_RF_CLF_USE_PCA_TRAINING_AI),
    (ID_GBDT_CLF_N_COMPONENTS_TRAINING_AI, ID_GBDT_CLF_USE_PCA_TRAINING_AI),
    (ID_LDA_N_COMPONENTS_TRAINING_AI, ID_LDA_USE_PCA_TRAINING_AI),
    (ID_NB_N_COMPONENTS_TRAINING_AI, ID_NB_USE_PCA_TRAINING_AI),
    (ID_SVR_N_COMPONENTS_TRAINING_AI, ID_SVR_USE_PCA_TRAINING_AI),
    (ID_RF_REG_N_COMPONENTS_TRAINING_AI, ID_RF_REG_USE_PCA_TRAINING_AI),
    (ID_GBDT_REG_N_COMPONENTS_TRAINING_AI, ID_GBDT_REG_USE_PCA_TRAINING_AI),
    (ID_RIDGE_N_COMPONENTS_TRAINING_AI, ID_RIDGE_USE_PCA_TRAINING_AI),
    (ID_ELASTIC_NET_N_COMPONENTS_TRAINING_AI, ID_ELASTIC_NET_USE_PCA_TRAINING_AI),
    (ID_RF_REG_MAX_DEPTH_VALUE_TRAINING_AI, ID_RF_REG_MAX_DEPTH_NONE_TRAINING_AI, True),
    (ID_GBDT_REG_MAX_DEPTH_VALUE_TRAINING_AI, ID_GBDT_REG_MAX_DEPTH_NONE_TRAINING_AI, True),
    (ID_RF_CLF_MAX_DEPTH_VALUE_TRAINING_AI, ID_RF_CLF_MAX_DEPTH_NONE_TRAINING_AI, True),
    (ID_GBDT_CLF_MAX_DEPTH_VALUE_TRAINING_AI, ID_GBDT_CLF_MAX_DEPTH_NONE_TRAINING_AI, True),
]

for _params in _slider_switch_params:
    callback_switch_for_slider(*_params)


@callback(
    Output(ID_LDA_SHRINKAGE_VALUE_TRAINING_AI, "disabled"),
    Input(ID_LDA_SHRINKAGE_MODE_TRAINING_AI, "value"),
    Input(ID_LDA_SOLVER_TRAINING_AI, "value"),
)
def toggle_lda_shrinkage_value(shrinkage_mode, solver):
    return solver not in {"lsqr", "eigen"} or shrinkage_mode != "manual"


@callback(
    Output(ID_CONFIG_SUMMARY_TRAINING_AI, "children"),
    Output(ID_CONFIG_STORE_TRAINING_AI, "data"),
    Output(ID_BUTTON_SAVE_CONFIG_TRAINING_AI, "disabled"),
    Input(ID_MODEL_TYPE_TRAINING_AI, "value"),
    Input(ID_DATA_TYPE_TRAINING_AI, "value"),
    Input(ID_CLF_SUPERVISED_MODEL_TRAINING_AI, "value"),
    Input(ID_CLF_DEEP_MODEL_TRAINING_AI, "value"),
    Input(ID_CLF_SUPERVISED_MODEL_BINARY_TRAINING_AI, "value"),
    Input(ID_CLF_DEEP_MODEL_BINARY_TRAINING_AI, "value"),
    Input(ID_REG_SUPERVISED_MODEL_TRAINING_AI, "value"),
    Input(ID_REG_SUPERVISED_MODEL_1CLASSE_TRAINING_AI, "value"),
    Input(ID_REG_SUBSTANCE_1CLASSE_TRAINING_AI, "value"),
    # SVM
    Input(ID_SVM_USE_PCA_TRAINING_AI, "value"),
    Input(ID_SVM_N_COMPONENTS_TRAINING_AI, "value"),
    Input(ID_SVM_C_TRAINING_AI, "value"),
    Input(ID_SVM_GAMMA_TYPE_TRAINING_AI, "value"),
    Input(ID_SVM_GAMMA_VALUE_TRAINING_AI, "value"),
    # Random Forest (classification)
    Input(ID_RF_CLF_USE_PCA_TRAINING_AI, "value"),
    Input(ID_RF_CLF_N_COMPONENTS_TRAINING_AI, "value"),
    Input(ID_RF_CLF_N_ESTIMATORS_TRAINING_AI, "value"),
    Input(ID_RF_CLF_MAX_DEPTH_NONE_TRAINING_AI, "value"),
    Input(ID_RF_CLF_MAX_DEPTH_VALUE_TRAINING_AI, "value"),
    # GBDT (classification)
    Input(ID_GBDT_CLF_USE_PCA_TRAINING_AI, "value"),
    Input(ID_GBDT_CLF_N_COMPONENTS_TRAINING_AI, "value"),
    Input(ID_GBDT_CLF_N_ESTIMATORS_TRAINING_AI, "value"),
    Input(ID_GBDT_CLF_LEARNING_RATE_TRAINING_AI, "value"),
    Input(ID_GBDT_CLF_MAX_DEPTH_NONE_TRAINING_AI, "value"),
    Input(ID_GBDT_CLF_MAX_DEPTH_VALUE_TRAINING_AI, "value"),
    # LDA
    Input(ID_LDA_USE_PCA_TRAINING_AI, "value"),
    Input(ID_LDA_N_COMPONENTS_TRAINING_AI, "value"),
    Input(ID_LDA_SOLVER_TRAINING_AI, "value"),
    Input(ID_LDA_SHRINKAGE_MODE_TRAINING_AI, "value"),
    Input(ID_LDA_SHRINKAGE_VALUE_TRAINING_AI, "value"),
    Input(ID_LDA_PRIORS_MODE_TRAINING_AI, "value"),
    # Naive Bayes
    Input(ID_NB_USE_PCA_TRAINING_AI, "value"),
    Input(ID_NB_N_COMPONENTS_TRAINING_AI, "value"),
    Input(ID_NB_VAR_SMOOTHING_TRAINING_AI, "value"),
    Input(ID_NB_PRIORS_MODE_TRAINING_AI, "value"),
    # AE
    Input(ID_AUTOENCODER_LATENT_DIM_TRAINING_AI, "value"),
    Input(ID_AUTOENCODER_HIDDEN_DIMS_TRAINING_AI, "value"),
    Input(ID_AUTOENCODER_DROPOUT_TRAINING_AI, "value"),
    Input(ID_AUTOENCODER_PRETRAIN_EPOCHS_TRAINING_AI, "value"),
    Input(ID_AUTOENCODER_FINETUNE_EPOCHS_TRAINING_AI, "value"),
    Input(ID_AUTOENCODER_BATCH_SIZE_TRAINING_AI, "value"),
    Input(ID_AUTOENCODER_LEARNING_RATE_AE_TRAINING_AI, "value"),
    Input(ID_AUTOENCODER_LEARNING_RATE_CLF_TRAINING_AI, "value"),
    Input(ID_AUTOENCODER_FREEZE_ENCODER_TRAINING_AI, "value"),
    Input(ID_AUTOENCODER_DEVICE_TRAINING_AI, "value"),
    # VAE
    Input(ID_VAE_LATENT_DIM_TRAINING_AI, "value"),
    Input(ID_VAE_HIDDEN_DIMS_TRAINING_AI, "value"),
    Input(ID_VAE_DROPOUT_TRAINING_AI, "value"),
    Input(ID_VAE_BETA_TRAINING_AI, "value"),
    Input(ID_VAE_PRETRAIN_EPOCHS_TRAINING_AI, "value"),
    Input(ID_VAE_FINETUNE_EPOCHS_TRAINING_AI, "value"),
    Input(ID_VAE_BATCH_SIZE_TRAINING_AI, "value"),
    Input(ID_VAE_LEARNING_RATE_VAE_TRAINING_AI, "value"),
    Input(ID_VAE_LEARNING_RATE_CLF_TRAINING_AI, "value"),
    Input(ID_VAE_FREEZE_ENCODER_TRAINING_AI, "value"),
    Input(ID_VAE_DEVICE_TRAINING_AI, "value"),
    # MLP
    Input(ID_MLP_HIDDEN_DIMS_TRAINING_AI, "value"),
    Input(ID_MLP_ACTIVATION_TRAINING_AI, "value"),
    Input(ID_MLP_ALPHA_TRAINING_AI, "value"),
    Input(ID_MLP_LEARNING_RATE_TRAINING_AI, "value"),
    Input(ID_MLP_MAX_ITER_TRAINING_AI, "value"),
    Input(ID_MLP_BATCH_SIZE_TRAINING_AI, "value"),
    Input(ID_MLP_EARLY_STOPPING_TRAINING_AI, "value"),
    Input(ID_MLP_VALIDATION_FRACTION_TRAINING_AI, "value"),
    # MLP Dropout
    Input(ID_MLP_DROPOUT_HIDDEN_DIMS_TRAINING_AI, "value"),
    Input(ID_MLP_DROPOUT_DROPOUT_TRAINING_AI, "value"),
    Input(ID_MLP_DROPOUT_EPOCHS_TRAINING_AI, "value"),
    Input(ID_MLP_DROPOUT_BATCH_SIZE_TRAINING_AI, "value"),
    Input(ID_MLP_DROPOUT_LEARNING_RATE_TRAINING_AI, "value"),
    Input(ID_MLP_DROPOUT_DEVICE_TRAINING_AI, "value"),
    # CNN 1D
    Input(ID_CNN1D_NUM_EPOCHS_TRAINING_AI, "value"),
    Input(ID_CNN1D_BATCH_SIZE_TRAINING_AI, "value"),
    Input(ID_CNN1D_LEARNING_RATE_TRAINING_AI, "value"),
    Input(ID_CNN1D_DEVICE_TRAINING_AI, "value"),
    # SVR
    Input(ID_SVR_USE_PCA_TRAINING_AI, "value"),
    Input(ID_SVR_N_COMPONENTS_TRAINING_AI, "value"),
    Input(ID_SVR_C_TRAINING_AI, "value"),
    Input(ID_SVR_GAMMA_TYPE_TRAINING_AI, "value"),
    Input(ID_SVR_GAMMA_VALUE_TRAINING_AI, "value"),
    Input(ID_SVR_EPSILON_TRAINING_AI, "value"),
    Input(ID_SVR_KERNEL_TRAINING_AI, "value"),
    # Random Forest (regression)
    Input(ID_RF_REG_USE_PCA_TRAINING_AI, "value"),
    Input(ID_RF_REG_N_COMPONENTS_TRAINING_AI, "value"),
    Input(ID_RF_REG_N_ESTIMATORS_TRAINING_AI, "value"),
    Input(ID_RF_REG_MAX_DEPTH_NONE_TRAINING_AI, "value"),
    Input(ID_RF_REG_MAX_DEPTH_VALUE_TRAINING_AI, "value"),
    Input(ID_RF_REG_MIN_SAMPLES_SPLIT_TRAINING_AI, "value"),
    Input(ID_RF_REG_MIN_SAMPLES_LEAF_TRAINING_AI, "value"),
    # GBDT (regression)
    Input(ID_GBDT_REG_USE_PCA_TRAINING_AI, "value"),
    Input(ID_GBDT_REG_N_COMPONENTS_TRAINING_AI, "value"),
    Input(ID_GBDT_REG_N_ESTIMATORS_TRAINING_AI, "value"),
    Input(ID_GBDT_REG_LEARNING_RATE_TRAINING_AI, "value"),
    Input(ID_GBDT_REG_MAX_DEPTH_NONE_TRAINING_AI, "value"),
    Input(ID_GBDT_REG_MAX_DEPTH_VALUE_TRAINING_AI, "value"),
    Input(ID_GBDT_REG_SUBSAMPLE_TRAINING_AI, "value"),
    # Ridge
    Input(ID_RIDGE_USE_PCA_TRAINING_AI, "value"),
    Input(ID_RIDGE_N_COMPONENTS_TRAINING_AI, "value"),
    Input(ID_RIDGE_ALPHA_TRAINING_AI, "value"),
    # Elastic Net
    Input(ID_ELASTIC_NET_USE_PCA_TRAINING_AI, "value"),
    Input(ID_ELASTIC_NET_N_COMPONENTS_TRAINING_AI, "value"),
    Input(ID_ELASTIC_NET_ALPHA_TRAINING_AI, "value"),
    Input(ID_ELASTIC_NET_L1_RATIO_TRAINING_AI, "value"),
    prevent_initial_call=True,
)
def build_config_dict_and_update_summary(
    model_type,
    data_type,
    clf_supervised_val,
    clf_deep_val,
    clf_supervised_binary_val,
    clf_deep_binary_val,
    reg_mult_val,
    reg_1_val,
    target_substance_1classe,
    # SVM
    svm_use_pca,
    svm_n_components,
    svm_c,
    svm_gamma_type,
    svm_gamma_value,
    # Random Forest (classification)
    rf_clf_use_pca,
    rf_clf_n_components,
    rf_clf_n_estimators,
    rf_clf_max_depth_none,
    rf_clf_max_depth_value,
    # GBDT (classification)
    gbdt_clf_use_pca,
    gbdt_clf_n_components,
    gbdt_clf_n_estimators,
    gbdt_clf_learning_rate,
    gbdt_clf_max_depth_none,
    gbdt_clf_max_depth_value,
    # LDA
    lda_use_pca,
    lda_n_components,
    lda_solver,
    lda_shrinkage_mode,
    lda_shrinkage_value,
    lda_priors_mode,
    # Naive Bayes
    nb_use_pca,
    nb_n_components,
    nb_var_smoothing,
    nb_priors_mode,
    # AE
    ae_latent_dim,
    ae_hidden_dims,
    ae_dropout,
    ae_pretrain_epochs,
    ae_finetune_epochs,
    ae_batch_size,
    ae_learning_rate_ae,
    ae_learning_rate_clf,
    ae_freeze_encoder,
    ae_device,
    # VAE
    vae_latent_dim,
    vae_hidden_dims,
    vae_dropout,
    vae_beta,
    vae_pretrain_epochs,
    vae_finetune_epochs,
    vae_batch_size,
    vae_learning_rate_vae,
    vae_learning_rate_clf,
    vae_freeze_encoder,
    vae_device,
    # MLP
    mlp_hidden_dims,
    mlp_activation,
    mlp_alpha,
    mlp_learning_rate_init,
    mlp_max_iter,
    mlp_batch_size,
    mlp_early_stopping,
    mlp_validation_fraction,
    # MLP Dropout
    mlp_dropout_hidden_dims,
    mlp_dropout_dropout,
    mlp_dropout_epochs,
    mlp_dropout_batch_size,
    mlp_dropout_learning_rate,
    mlp_dropout_device,
    # CNN 1D
    cnn1d_epochs,
    cnn1d_batch_size,
    cnn1d_learning_rate,
    cnn1d_device,
    # SVR
    svr_use_pca,
    svr_n_components,
    svr_c,
    svr_gamma_type,
    svr_gamma_value,
    svr_epsilon,
    svr_kernel,
    # Random Forest (regression)
    rf_reg_use_pca,
    rf_reg_n_components,
    rf_reg_n_estimators,
    rf_reg_max_depth_none,
    rf_reg_max_depth_value,
    rf_reg_min_samples_split,
    rf_reg_min_samples_leaf,
    # GBDT (regression)
    gbdt_reg_use_pca,
    gbdt_reg_n_components,
    gbdt_reg_n_estimators,
    gbdt_reg_learning_rate,
    gbdt_reg_max_depth_none,
    gbdt_reg_max_depth_value,
    gbdt_reg_subsample,
    # Ridge
    ridge_use_pca,
    ridge_n_components,
    ridge_alpha,
    # Elastic Net
    elastic_net_use_pca,
    elastic_net_n_components,
    elastic_net_alpha,
    elastic_net_l1_ratio,
):
    effective_reg = reg_mult_val if model_type != "quantification_1classe" else reg_1_val
    config = {
        "model_type": str(model_type),
        "data_type": str(data_type),
        "clf_model": str(
            clf_supervised_val
            or clf_deep_val
            or clf_supervised_binary_val
            or clf_deep_binary_val
            or ""
        ),
        "reg_model": str(effective_reg),
        "target_substance": target_substance_1classe,
        "svm": {
            "use_pca": bool(svm_use_pca),
            "n_components": int(svm_n_components),
            "C": float(svm_c),
            "gamma": (
                float(svm_gamma_value) if str(svm_gamma_type) == "value" else str(svm_gamma_type)
            ),
        },
        "rf_clf": {
            "use_pca": bool(rf_clf_use_pca),
            "n_components": int(rf_clf_n_components) if bool(rf_clf_use_pca) else None,
            "n_estimators": int(rf_clf_n_estimators),
            "max_depth": int(rf_clf_max_depth_value) if not bool(rf_clf_max_depth_none) else None,
        },
        "gbdt_clf": {
            "use_pca": bool(gbdt_clf_use_pca),
            "n_components": int(gbdt_clf_n_components) if bool(gbdt_clf_use_pca) else None,
            "n_estimators": int(gbdt_clf_n_estimators),
            "learning_rate": float(gbdt_clf_learning_rate),
            "max_depth": (
                int(gbdt_clf_max_depth_value) if not bool(gbdt_clf_max_depth_none) else None
            ),
        },
        "lda": {
            "use_pca": bool(lda_use_pca),
            "n_components": int(lda_n_components) if bool(lda_use_pca) else None,
            "solver": str(lda_solver),
            "shrinkage": (
                None
                if str(lda_solver) == "svd" or str(lda_shrinkage_mode) == "none"
                else (
                    float(lda_shrinkage_value)
                    if str(lda_shrinkage_mode) == "manual"
                    else str(lda_shrinkage_mode)
                )
            ),
            "priors_mode": str(lda_priors_mode),
        },
        "nb": {
            "use_pca": bool(nb_use_pca),
            "n_components": int(nb_n_components) if bool(nb_use_pca) else None,
            "var_smoothing": float(nb_var_smoothing),
            "priors_mode": str(nb_priors_mode),
        },
        "ae": {
            "latent_dim": int(ae_latent_dim),
            "hidden_dims": ast.literal_eval(str(ae_hidden_dims)),
            "dropout": float(ae_dropout),
            "pretrain_epochs": int(ae_pretrain_epochs),
            "finetune_epochs": int(ae_finetune_epochs),
            "batch_size": int(ae_batch_size),
            "learning_rate_ae": float(ae_learning_rate_ae),
            "learning_rate_clf": float(ae_learning_rate_clf),
            "freeze_encoder": bool(ae_freeze_encoder),
            "device": None if str(ae_device) == "auto" else str(ae_device),
        },
        "vae": {
            "latent_dim": int(vae_latent_dim),
            "hidden_dims": ast.literal_eval(str(vae_hidden_dims)),
            "dropout": float(vae_dropout),
            "beta": float(vae_beta),
            "pretrain_epochs": int(vae_pretrain_epochs),
            "finetune_epochs": int(vae_finetune_epochs),
            "batch_size": int(vae_batch_size),
            "learning_rate_vae": float(vae_learning_rate_vae),
            "learning_rate_clf": float(vae_learning_rate_clf),
            "freeze_encoder": bool(vae_freeze_encoder),
            "device": None if str(vae_device) == "auto" else str(vae_device),
        },
        "mlp": {
            "hidden_dims": ast.literal_eval(str(mlp_hidden_dims)),
            "activation": str(mlp_activation),
            "alpha": float(mlp_alpha),
            "learning_rate_init": float(mlp_learning_rate_init),
            "max_iter": int(mlp_max_iter),
            "batch_size": int(mlp_batch_size),
            "early_stopping": bool(mlp_early_stopping),
            "validation_fraction": float(
                mlp_validation_fraction
            ),  # always given a numerical value although meaningless when early_stopping is False
        },
        "mlp_dropout": {
            "hidden_dims": ast.literal_eval(str(mlp_dropout_hidden_dims)),
            "dropout": float(mlp_dropout_dropout),
            "epochs": int(mlp_dropout_epochs),
            "batch_size": int(mlp_dropout_batch_size),
            "learning_rate": float(mlp_dropout_learning_rate),
            "device": None if str(mlp_dropout_device) == "auto" else str(mlp_dropout_device),
        },
        "cnn1d": {
            "epochs": int(cnn1d_epochs),
            "batch_size": int(cnn1d_batch_size),
            "learning_rate": float(cnn1d_learning_rate),
            "device": None if str(cnn1d_device) == "auto" else str(cnn1d_device),
        },
        "svr": {
            "use_pca": bool(svr_use_pca),
            "n_components": int(svr_n_components),
            "C": float(svr_c),
            "gamma": (
                float(svr_gamma_value) if str(svr_gamma_type) == "value" else str(svr_gamma_type)
            ),
            "epsilon": float(svr_epsilon),
            "kernel": str(svr_kernel),
        },
        "rf_reg": {
            "use_pca": bool(rf_reg_use_pca),
            "n_components": int(rf_reg_n_components),
            "n_estimators": int(rf_reg_n_estimators),
            "max_depth": int(rf_reg_max_depth_value) if not bool(rf_reg_max_depth_none) else None,
            "min_samples_split": int(rf_reg_min_samples_split),
            "min_samples_leaf": int(rf_reg_min_samples_leaf),
        },
        "gbdt_reg": {
            "use_pca": bool(gbdt_reg_use_pca),
            "n_components": int(gbdt_reg_n_components),
            "n_estimators": int(gbdt_reg_n_estimators),
            "learning_rate": float(gbdt_reg_learning_rate),
            "max_depth": (
                int(gbdt_reg_max_depth_value) if not bool(gbdt_reg_max_depth_none) else None
            ),
            "subsample": float(gbdt_reg_subsample),
        },
        "ridge": {
            "use_pca": bool(ridge_use_pca),
            "n_components": int(ridge_n_components),
            "alpha": float(ridge_alpha),
        },
        "elastic_net": {
            "use_pca": bool(elastic_net_use_pca),
            "n_components": int(elastic_net_n_components),
            "alpha": float(elastic_net_alpha),
            "l1_ratio": float(elastic_net_l1_ratio),
        },
    }
    has_class_model = any([clf_supervised_val, clf_deep_val])
    has_binary_model = any([clf_supervised_binary_val, clf_deep_binary_val])
    has_reg_mult_model = reg_mult_val is not None
    has_reg_1_model = reg_1_val is not None
    has_target_substance_1classe = target_substance_1classe is not None

    save_button_disabled = (
        model_type is None
        or data_type is None
        or (model_type == "classification" and not has_class_model)
        or (model_type == "quantification" and not (has_reg_mult_model and has_binary_model))
        or (
            model_type == "quantification_1classe"
            and not (has_reg_1_model and has_target_substance_1classe)
        )
    )
    return build_config_summary(config), config, save_button_disabled


@callback(
    Output(ID_BUTTON_START_TRAINING_AI, "disabled", allow_duplicate=True),
    Output(ID_BUTTON_BACK_TO_CONFIG_TRAINING_AI, "disabled", allow_duplicate=True),
    Output(ID_RUNNING_STATE_TRAINING_AI, "data", allow_duplicate=True),
    Output(ID_BUTTON_SAVE_CONFIG_TRAINING_AI, "disabled", allow_duplicate=True),
    Output(ID_LOADING_START_TRAINING_AI, "children"),
    Output(ID_CLASSIFICATION_TAB_TRAINING_AI, "disabled", allow_duplicate=True),
    Output(ID_QUANTIFICATION_TAB_TRAINING_AI, "disabled", allow_duplicate=True),
    Output(ID_QUANTIFICATION_1CLASSE_TAB_TRAINING_AI, "disabled", allow_duplicate=True),
    [Output(str(tab["id"]), "disabled", allow_duplicate=True) for tab in TAB_MAPPING.values()],
    Output(ID_ACTIVATION_TAB_TRAINING_AI, "disabled", allow_duplicate=True),
    Output(ID_LOG_OUTPUT_TRAINING_AI, "children", allow_duplicate=True),
    Output(ID_LOG_OUTPUT_TRAINING_AI, "style", allow_duplicate=True),
    Input(ID_BUTTON_SAVE_CONFIG_TRAINING_AI, "n_clicks"),
    Input(ID_CONFIG_STORE_TRAINING_AI, "data"),
    prevent_initial_call=True,
)
def save_ai_config(n, ai_config):
    n_outputs = len(ctx.outputs_list)

    if ctx.triggered_id == ID_CONFIG_STORE_TRAINING_AI:
        return (no_update,) * n_outputs

    preproc_df = training_preproc_cache.load_batch(
        items=training_preproc_manager.table_data,
        config_by_dataset=getattr(training_preproc_manager, "config_by_dataset", {}),
    )
    state, play_btn = ("error", True) if preproc_df is None else ("initializing", False)

    model_type = (ai_config or {}).get("model_type", "classification")
    if model_type == "quantification":
        table_data = training_preproc_manager.table_data_quant_multi
    elif model_type == "quantification_1classe":
        target = (ai_config or {}).get("target_substance")
        table_data = training_preproc_manager.table_data_quant_1classe.get(target, [])
    else:
        table_data = training_preproc_manager.table_data

    training_manager.prepare(
        preproc_df=preproc_df,
        batch_uid=training_preproc_manager.batch_uid,
        preproc_config=training_preproc_manager.config,
        ai_config=ai_config,
        table_data=table_data,
    )
    return (
        play_btn,
        False,
        state,
        True,
        "",
        *((True,) * (3 + len(TAB_MAPPING))),
        True,
        "",
        {"display": "none"},
    )


@callback(
    Output(ID_BUTTON_START_TRAINING_AI, "disabled", allow_duplicate=True),
    Output(ID_RUNNING_STATE_TRAINING_AI, "data", allow_duplicate=True),
    Output(ID_INTERVAL_TRAINING_AI, "disabled"),
    Output(ID_BUTTON_BACK_TO_CONFIG_TRAINING_AI, "disabled", allow_duplicate=True),
    Output(GLOBAL_ID_NAVIGATION_LOCK, "data", allow_duplicate=True),
    Input(ID_BUTTON_START_TRAINING_AI, "n_clicks"),
    prevent_initial_call=True,
)
def start_training(n):
    if not n:
        return (
            no_update,
            no_update,
            no_update,
            no_update,
            no_update,
        )

    cached = training_cache.load(training_manager.training_uid)
    if cached is not None:
        training_manager._completed = True
        return True, "cached", False, False, True

    training_manager.begin()
    return True, "running", False, True, True


@callback(
    Output(ID_LOADING_RUN_TRAINING_AI, "style"),
    Input(ID_RUNNING_STATE_TRAINING_AI, "data"),
    Input(ID_RUNNING_STATE_FULL_TRAINING_AI, "data"),
    prevent_initial_call=True,
)
def update_loading_visibility(state, state_100):
    if "running" in [state, state_100]:
        return label_style_visible
    return label_style_hidden


@callback(
    Output(ID_RUNNING_STATE_TRAINING_AI, "data", allow_duplicate=True),
    Output(ID_INTERVAL_TRAINING_AI, "disabled", allow_duplicate=True),
    Output(ID_BUTTON_BACK_TO_CONFIG_TRAINING_AI, "disabled", allow_duplicate=True),
    Output(ID_NEXT_PAGE_TRAINING_AI, "disabled", allow_duplicate=True),
    Output(ID_NEXT_LINK_TRAINING_AI, "style", allow_duplicate=True),
    Output(GLOBAL_ID_NAVIGATION_LOCK, "data", allow_duplicate=True),
    Output(ID_METRICS_PANEL_TRAINING_AI, "children", allow_duplicate=True),
    Output(ID_METRICS_STORE_TRAINING_AI, "data"),
    Output(ID_LOG_OUTPUT_TRAINING_AI, "children", allow_duplicate=True),
    Output(ID_LOG_OUTPUT_TRAINING_AI, "style", allow_duplicate=True),
    Output(ID_RETRAIN_FULL_SECTION_TRAINING_AI, "style", allow_duplicate=True),
    Input(ID_INTERVAL_TRAINING_AI, "n_intervals"),
    State(ID_RUNNING_STATE_TRAINING_AI, "data"),
    prevent_initial_call=True,
)
def poll_training(_, state):
    log_style_visible = {
        "fontFamily": "monospace",
        "fontSize": "0.78rem",
        "backgroundColor": "#1e1e1e",
        "color": "#d4d4d4",
        "padding": "8px",
        "borderRadius": "4px",
        "maxHeight": "200px",
        "overflowY": "auto",
        "whiteSpace": "pre-wrap",
        "display": "block",
        "marginTop": "12px",
    }
    retrain_full_visible = {"display": "block"}

    def _build_log_output(logs: list[str]):
        if not logs:
            return no_update, no_update
        return "\n".join(logs), log_style_visible

    if training_manager._completed or state in ("done", "cached"):
        result = training_cache.load(training_manager.training_uid)
        if result is None:
            return (
                "error",
                True,
                False,
                True,
                nav_off,
                False,
                no_update,
                no_update,
                no_update,
                no_update,
                no_update,
            )
        metrics_only = pool_training_metrics_only(result)
        logs = training_manager.get_logs()
        log_content, log_style = _build_log_output(logs)
        return (
            "done",
            True,
            False,
            False,
            nav_on,
            False,
            render_metrics_card(metrics_only, *render_metrics_ids_args),
            metrics_only,
            log_content,
            log_style,
            retrain_full_visible,
        )

    if not training_manager.is_done():
        logs = training_manager.get_logs()
        log_content, log_style = _build_log_output(logs)
        return (
            no_update,
            no_update,
            no_update,
            no_update,
            no_update,
            no_update,
            no_update,
            no_update,
            log_content,
            log_style,
            no_update,
        )

    result = training_manager.get_result_once()
    if result is None:
        logs = training_manager.get_logs()
        log_content, log_style = _build_log_output(logs)
        return (
            "error",
            True,
            False,
            True,
            nav_off,
            False,
            no_update,
            no_update,
            log_content,
            log_style,
            no_update,
        )

    training_cache.save(
        training_uid=training_manager.training_uid,
        result=result,
        ai_config=training_manager.ai_config,
        preproc_config=training_manager.preproc_config,
        table_data=training_manager.table_data,
    )
    metrics_only = pool_training_metrics_only(result)
    logs = training_manager.get_logs()
    log_content, log_style = _build_log_output(logs)
    return (
        "done",
        True,
        False,
        False,
        nav_on,
        False,
        render_metrics_card(metrics_only, *render_metrics_ids_args),
        metrics_only,
        log_content,
        log_style,
        retrain_full_visible,
    )


@callback(
    Output(ID_METRICS_CLF_VIEW_CONTENT_TRAINING_AI, "children", allow_duplicate=True),
    Input(ID_METRICS_CLF_VIEW_SELECT_TRAINING_AI, "value"),
    State(ID_METRICS_STORE_TRAINING_AI, "data"),
    prevent_initial_call=True,
)
def update_clf_view(view, metrics_data):
    if not metrics_data or metrics_data.get("mode") != "classification":
        return no_update
    return render_clf_view(
        view,
        metrics_data["metrics"],
        metrics_data["model_name"],
    )


@callback(
    Output({"type": ID_METRICS_QUANT_CONTENT_TRAINING_AI, "substance": ALL}, "children"),
    Input({"type": ID_METRICS_QUANT_SELECT_TRAINING_AI, "substance": ALL}, "value"),
    State(ID_METRICS_STORE_TRAINING_AI, "data"),
    prevent_initial_call=True,
)
def update_quant_view(views, metrics_data):
    if not metrics_data or metrics_data.get("mode") != "quantification":
        return [no_update] * len(views)

    models = metrics_data["models"]
    clf_name = metrics_data.get("id_model_name", "svm")
    reg_name = metrics_data["model_name"]
    substances = metrics_data["meta"]["substances"]

    results = []
    for view, substance in zip(views, substances):
        sub_result = models.get(substance, {})
        results.append(render_quant_view(view, substance, sub_result, clf_name, reg_name))
    return results


@callback(
    Output(ID_BUTTON_SAVE_CONFIG_TRAINING_AI, "disabled", allow_duplicate=True),
    Output(ID_BUTTON_START_TRAINING_AI, "disabled", allow_duplicate=True),
    Output(ID_BUTTON_BACK_TO_CONFIG_TRAINING_AI, "disabled", allow_duplicate=True),
    Output(ID_RUNNING_STATE_TRAINING_AI, "data", allow_duplicate=True),
    Output(ID_NEXT_PAGE_TRAINING_AI, "disabled", allow_duplicate=True),
    Output(ID_NEXT_LINK_TRAINING_AI, "style", allow_duplicate=True),
    Output(ID_CLASSIFICATION_TAB_TRAINING_AI, "disabled", allow_duplicate=True),
    Output(ID_QUANTIFICATION_TAB_TRAINING_AI, "disabled", allow_duplicate=True),
    Output(ID_QUANTIFICATION_1CLASSE_TAB_TRAINING_AI, "disabled", allow_duplicate=True),
    [Output(str(tab["id"]), "disabled", allow_duplicate=True) for tab in TAB_MAPPING.values()],
    Output(ID_TABS_TRAINING_AI, "active_tab", allow_duplicate=True),
    Output(ID_ACTIVATION_TAB_TRAINING_AI, "disabled", allow_duplicate=True),
    Output(ID_RETRAIN_FULL_SECTION_TRAINING_AI, "style", allow_duplicate=True),
    Input(ID_BUTTON_BACK_TO_CONFIG_TRAINING_AI, "n_clicks"),
    prevent_initial_call=True,
)
def back_to_config(_):
    return (
        False,
        True,
        True,
        "idle",
        True,
        nav_off,
        *((False,) * (3 + len(TAB_MAPPING))),
        "activation",
        False,
        label_style_hidden,
    )


@callback(
    Output(ID_MODEL_TYPE_TRAINING_AI, "options", allow_duplicate=True),
    Output(ID_DATA_TYPE_TRAINING_AI, "options", allow_duplicate=True),
    Output(ID_MODEL_TYPE_TRAINING_AI, "value", allow_duplicate=True),
    Output(ID_DATA_TYPE_TRAINING_AI, "value", allow_duplicate=True),
    Output(GLOBAL_ID_NAVIGATION_LOCK, "data", allow_duplicate=True),
    Input(ID_RESTORE_INTERVAL_TRAINING_AI, "n_intervals"),
    State(ID_CONFIG_STORE_TRAINING_AI, "data"),
    prevent_initial_call=True,
)
def restore_and_restrict_options(_n, config):
    cols = training_preproc_cache.get_available_columns(
        items=training_preproc_manager.table_data,
        config_by_dataset=getattr(training_preproc_manager, "config_by_dataset", {}),
    )

    col_map = {
        "raw": "y_raw",
        "preprocessed": "y_preprocessed",
        "features": "peak_features_agg",
    }

    data_type_options = [
        {**opt, "disabled": col_map[opt["value"]] not in cols}
        for opt in OPTIONS_DATA_TYPES_TRAINING_AI
    ]

    # ── Sous-groupes précalculés ──────────────────────────────────────────────
    table_data_all = training_preproc_manager.table_data or []
    table_data_quant_multi = training_preproc_manager.table_data_quant_multi
    table_data_quant_1classe = training_preproc_manager.table_data_quant_1classe

    n_tot = len(table_data_all)
    etats_tot = sorted({item.get("state") for item in table_data_all if item.get("state")})

    n_quant_multi = len(table_data_quant_multi)
    etats_quant_multi = sorted(
        {item.get("state") for item in table_data_quant_multi if item.get("state")}
    )

    n_quant_1 = sum(len(v) for v in table_data_quant_1classe.values())

    availability = {
        "classification": bool(table_data_all),
        "quantification": n_quant_multi > 0,
        "quantification_1classe": n_quant_1 > 0,
    }

    def _label(base, n, etats):
        etats_str = ", ".join(etats) if etats else "—"
        return html.Span(
            [
                base,
                html.Br(),
                html.Small(f"{n} spectre(s) — états : {etats_str}", className="text-muted"),
            ]
        )

    labels_by_value = {
        "classification": _label("Classification", n_tot, etats_tot),
        "quantification": _label("Quantification multi-classes", n_quant_multi, etats_quant_multi),
        "quantification_1classe": _label(
            "Quantification 1 classe", n_quant_1, ["A" if n_quant_1 > 0 else "—"]
        ),
    }

    model_type_options = [
        {
            **{k: v for k, v in opt.items() if k != "label"},
            "label": labels_by_value.get(opt["value"], opt["label"]),
            "disabled": not availability.get(opt["value"], True),
        }
        for opt in OPTIONS_MODEL_TYPES_TRAINING_AI
    ]

    saved_model_type = config.get("model_type") if config else None
    saved_data_type = config.get("data_type") if config else None

    available_data = {o["value"] for o in data_type_options if not o.get("disabled")}
    available_model = {o["value"] for o in model_type_options if not o.get("disabled")}

    restored_model_type = saved_model_type if saved_model_type in available_model else None
    restored_data_type = saved_data_type if saved_data_type in available_data else None

    return model_type_options, data_type_options, restored_model_type, restored_data_type, False


@callback(
    Output(ID_REG_SUBSTANCE_1CLASSE_TRAINING_AI, "options"),
    Input(ID_MODEL_TYPE_TRAINING_AI, "value"),
    prevent_initial_call=True,
)
def populate_1classe_substances(model_type):
    if model_type != "quantification_1classe":
        return []

    table_data_quant_1classe = training_preproc_manager.table_data_quant_1classe

    options = []
    for s, items in sorted(table_data_quant_1classe.items()):
        n = len(items)
        options.append(
            {
                "label": html.Span(
                    [
                        s,
                        html.Br(),
                        html.Small(f"{n} spectre(s) A", className="text-muted"),
                    ]
                ),
                "value": s,
            }
        )
    return options


@callback(
    Output(ID_RUNNING_STATE_FULL_TRAINING_AI, "data"),
    Output(ID_INTERVAL_FULL_TRAINING_AI, "disabled"),
    Output(ID_BUTTON_RETRAIN_FULL_TRAINING_AI, "disabled"),
    Output(ID_BUTTON_SAVE_FULL_TRAINING_AI, "disabled", allow_duplicate=True),
    Input(ID_BUTTON_RETRAIN_FULL_TRAINING_AI, "n_clicks"),
    prevent_initial_call=True,
)
def start_retrain_full(n_clicks):
    if not n_clicks:
        raise PreventUpdate

    preproc_df = training_preproc_cache.load_batch(
        items=training_preproc_manager.table_data,
        config_by_dataset=getattr(training_preproc_manager, "config_by_dataset", {}),
    )
    if preproc_df is None:
        raise PreventUpdate

    training_manager.begin(full_data=True)

    return "running", False, True, True


@callback(
    Output(ID_RUNNING_STATE_FULL_TRAINING_AI, "data", allow_duplicate=True),
    Output(ID_INTERVAL_FULL_TRAINING_AI, "disabled", allow_duplicate=True),
    Output(ID_STORE_FULL_RESULT_TRAINING_AI, "data"),
    Output(ID_BUTTON_SAVE_FULL_TRAINING_AI, "disabled", allow_duplicate=True),
    Input(ID_INTERVAL_FULL_TRAINING_AI, "n_intervals"),
    State(ID_RUNNING_STATE_FULL_TRAINING_AI, "data"),
    prevent_initial_call=True,
)
def poll_retrain_full(_, state):
    if state != "running":
        raise PreventUpdate

    if not training_manager.is_done():
        raise PreventUpdate

    result = training_manager.get_result_once()
    if result is None:
        return "error", True, no_update, True

    serialized = base64.b64encode(pickle.dumps(result)).decode()
    return "done", True, serialized, False


@callback(
    Output("retrain-full-saved-alert", "is_open"),
    Output(ID_BUTTON_SAVE_FULL_TRAINING_AI, "disabled", allow_duplicate=True),
    Input(ID_BUTTON_SAVE_FULL_TRAINING_AI, "n_clicks"),
    State(ID_STORE_FULL_RESULT_TRAINING_AI, "data"),
    prevent_initial_call=True,
)
def save_full_model(n_clicks, serialized_result):
    if not n_clicks or not serialized_result:
        raise PreventUpdate

    result = pickle.loads(base64.b64decode(serialized_result))

    training_cache.update_model_to_full(
        training_uid=training_manager.training_uid,
        result=result,
    )

    return True, True
