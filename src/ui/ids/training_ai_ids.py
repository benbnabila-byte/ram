ID_TABS_TRAINING_AI = "training-ai-tabs"
ID_ACTIVATION_TAB_TRAINING_AI = "training-ai-activation-tab"
ID_CLASSIFICATION_TAB_TRAINING_AI = "training-ai-classification-tab"
ID_QUANTIFICATION_TAB_TRAINING_AI = "training-ai-quantification-tab"
ID_QUANTIFICATION_1CLASSE_TAB_TRAINING_AI = "training-ai-quantification-1classe-tab"

ID_AUTOENCODER_TAB_TRAINING_AI = "training-ai-autoencoder-tab"
ID_VAE_TAB_TRAINING_AI = "training-ai-vae-tab"
ID_CNN1D_TAB_TRAINING_AI = "training-ai-cnn1d-tab"
ID_SVM_TAB_TRAINING_AI = "training-ai-svm-tab"
ID_MLP_TAB_TRAINING_AI = "training-ai-mlp-tab"
ID_MLP_DROPOUT_TAB_TRAINING_AI = "training-ai-mlp-dropout-tab"
ID_RF_CLF_TAB_TRAINING_AI = "training-ai-rf-tab"
ID_GBDT_CLF_TAB_TRAINING_AI = "training-ai-gbdt-tab"
ID_LDA_TAB_TRAINING_AI = "training-ai-lda-tab"
ID_NB_TAB_TRAINING_AI = "training-ai-nb-tab"

ID_SVR_REG_TAB_TRAINING_AI = "training-ai-svr-reg-tab"
ID_RF_REG_TAB_TRAINING_AI = "training-ai-rf-reg-tab"
ID_GBDT_REG_TAB_TRAINING_AI = "training-ai-gb-reg-tab"
ID_RIDGE_REG_TAB_TRAINING_AI = "training-ai-ridge-reg-tab"
ID_ELASTIC_NET_REG_TAB_TRAINING_AI = "training-ai-elastic-net-reg-tab"

ID_CLF_SUPERVISED_MODEL_TRAINING_AI = "training-ai-clf-model-supervised"
ID_CLF_SUPERVISED_MODEL_BINARY_TRAINING_AI = "training-ai-clf-model-supervised-binary"
ID_CLF_SVM_TRAINING_AI = "training-ai-clf-svm"
ID_CLF_RF_TRAINING_AI = "training-ai-clf-rf"
ID_CLF_GBDT_TRAINING_AI = "training-ai-clf-gbdt"
ID_CLF_LDA_TRAINING_AI = "training-ai-clf-lda"
ID_CLF_NB_TRAINING_AI = "training-ai-clf-nb"

OPTIONS_CLF_SUPERVISED_MODELS_TRAINING_AI = [
    {"label": "SVM", "value": "svm", "label_id": ID_CLF_SVM_TRAINING_AI},
    {"label": "Random Forest", "value": "rf_clf", "label_id": ID_CLF_RF_TRAINING_AI},
    {"label": "GBDT", "value": "gbdt_clf", "label_id": ID_CLF_GBDT_TRAINING_AI},
    {"label": "LDA", "value": "lda", "label_id": ID_CLF_LDA_TRAINING_AI},
    {"label": "Naive Bayes", "value": "nb", "label_id": ID_CLF_NB_TRAINING_AI},
]

FULL_NAMES_CLF_SUPERVISED_MODELS_TRAINING_AI = {
    ID_CLF_SVM_TRAINING_AI: "Machine à vecteurs de support",
    ID_CLF_RF_TRAINING_AI: "Forêt aléatoire",
    ID_CLF_GBDT_TRAINING_AI: "Arbres de décision amplifiés par gradient",
    ID_CLF_LDA_TRAINING_AI: "Analyse discriminante linéaire",
    ID_CLF_NB_TRAINING_AI: "Bayes naïf gaussien",
}

ID_CLF_DEEP_MODEL_TRAINING_AI = "training-ai-clf-model-deep"
ID_CLF_DEEP_MODEL_BINARY_TRAINING_AI = "training-ai-clf-model-deep-binary"
ID_CLF_AE_TRAINING_AI = "training-ai-clf-ae"
ID_CLF_VAE_TRAINING_AI = "training-ai-clf-vae"
ID_CLF_MLP_TRAINING_AI = "training-ai-clf-mlp"
ID_CLF_MLP_DROPOUT_TRAINING_AI = "training-ai-clf-mlp-dropout"
ID_CLF_CNN1D_TRAINING_AI = "training-ai-clf-cnn1d"

OPTIONS_CLF_DEEP_MODELS_TRAINING_AI = [
    {"label": "AE", "value": "ae", "label_id": ID_CLF_AE_TRAINING_AI},
    {"label": "VAE", "value": "vae", "label_id": ID_CLF_VAE_TRAINING_AI},
    {"label": "MLP", "value": "mlp", "label_id": ID_CLF_MLP_TRAINING_AI},
    {
        "label": "MLP with Dropout",
        "value": "mlp_dropout",
        "label_id": ID_CLF_MLP_DROPOUT_TRAINING_AI,
    },
    {"label": "1D CNN", "value": "cnn1d", "label_id": ID_CLF_CNN1D_TRAINING_AI},
]

FULL_NAMES_CLF_DEEP_MODELS_TRAINING_AI = {
    ID_CLF_CNN1D_TRAINING_AI: "Réseau de neurones convolutif 1D",
    ID_CLF_VAE_TRAINING_AI: "Auto-encodeur variationnel",
    ID_CLF_AE_TRAINING_AI: "Auto-encodeur",
    ID_CLF_MLP_DROPOUT_TRAINING_AI: "Réseau de neurones multicouche (avec élagage)",
    ID_CLF_MLP_TRAINING_AI: "Réseau de neurones multicouche",
}

ID_REG_SUPERVISED_MODEL_TRAINING_AI = "training-ai-reg-supervised-model"
ID_REG_SUPERVISED_MODEL_1CLASSE_TRAINING_AI = "training-ai-reg-supervised-model-1classe"
ID_REG_SUBSTANCE_1CLASSE_TRAINING_AI = "training-ai-reg-1classe-substance"
ID_REG_SVR_TRAINING_AI = "training-ai-reg-svr"
ID_REG_GBDT_TRAINING_AI = "training-ai-reg-gb"
ID_REG_RF_TRAINING_AI = "training-ai-reg-rf"
ID_REG_RIDGE_TRAINING_AI = "training-ai-reg-ridge"
ID_REG_ELASTIC_NET_TRAINING_AI = "training-ai-reg-elastic-net"

OPTIONS_REG_SUPERVISED_MODELS_TRAINING_AI = [
    {"label": "SVR", "value": "svr", "label_id": ID_REG_SVR_TRAINING_AI},
    {"label": "Random Forest", "value": "rf_reg", "label_id": ID_REG_RF_TRAINING_AI},
    {"label": "GBDT", "value": "gbdt_reg", "label_id": ID_REG_GBDT_TRAINING_AI},
    {"label": "Ridge", "value": "ridge", "label_id": ID_REG_RIDGE_TRAINING_AI},
    {"label": "Elastic Net", "value": "elastic_net", "label_id": ID_REG_ELASTIC_NET_TRAINING_AI},
]

FULL_NAMES_REG_SUPERVISED_MODELS_TRAINING_AI = {
    ID_REG_SVR_TRAINING_AI: "Régression par vecteurs de support",
    ID_REG_GBDT_TRAINING_AI: "Arbres de décision amplifiés par gradient",
    ID_REG_RF_TRAINING_AI: "Forêt aléatoire",
    ID_REG_RIDGE_TRAINING_AI: "Régression Ridge",
    ID_REG_ELASTIC_NET_TRAINING_AI: "Réseau élastique",
}


# =========================================================================
# AE
# =========================================================================
ID_AUTOENCODER_LATENT_DIM_TRAINING_AI = "training-ai-autoencoder-latent-dim"
ID_AUTOENCODER_HIDDEN_DIMS_TRAINING_AI = "training-ai-autoencoder-hidden-dims"
OPTIONS_AUTOENCODER_HIDDEN_DIMS_TRAINING_AI = [
    {"label": "1 couche étroite (64)", "value": "(64,)"},
    {"label": "2 couches étroites (128, 64)", "value": "(128, 64)"},
    {"label": "2 couches moyennes (256, 128)", "value": "(256, 128)"},
    {"label": "2 couches larges (512, 256)", "value": "(512, 256)"},
    {"label": "3 couches moyennes (512, 256, 128)", "value": "(512, 256, 128)"},
    {"label": "3 couches larges (1024, 512, 256)", "value": "(1024, 512, 256)"},
    {"label": "4 couches larges (1024, 512, 256, 128)", "value": "(1024, 512, 256, 128)"},
    {"label": "4 couches très larges (2048, 1024, 512, 256)", "value": "(2048, 1024, 512, 256)"},
]
ID_AUTOENCODER_DROPOUT_TRAINING_AI = "training-ai-autoencoder-dropout"
ID_AUTOENCODER_PRETRAIN_EPOCHS_TRAINING_AI = "training-ai-autoencoder-pretrain-epochs"
ID_AUTOENCODER_FINETUNE_EPOCHS_TRAINING_AI = "training-ai-autoencoder-finetune-epochs"
ID_AUTOENCODER_BATCH_SIZE_TRAINING_AI = "training-ai-autoencoder-batch-size"
ID_AUTOENCODER_LEARNING_RATE_AE_TRAINING_AI = "training-ai-autoencoder-learning-rate-ae"
ID_AUTOENCODER_LEARNING_RATE_CLF_TRAINING_AI = "training-ai-autoencoder-learning-rate-clf"
ID_AUTOENCODER_FREEZE_ENCODER_TRAINING_AI = "training-ai-autoencoder-freeze-encoder"
ID_AUTOENCODER_DEVICE_TRAINING_AI = "training-ai-autoencoder-device"


# =========================================================================
# VAE
# =========================================================================
ID_VAE_LATENT_DIM_TRAINING_AI = "training-ai-vae-latent-dim"
ID_VAE_HIDDEN_DIMS_TRAINING_AI = "training-ai-vae-hidden-dims"
OPTIONS_VAE_HIDDEN_DIMS_TRAINING_AI = [
    {"label": "1 couche étroite (64)", "value": "(64,)"},
    {"label": "2 couches étroites (128, 64)", "value": "(128, 64)"},
    {"label": "2 couches moyennes (256, 128)", "value": "(256, 128)"},
    {"label": "2 couches larges (512, 256)", "value": "(512, 256)"},
    {"label": "3 couches moyennes (512, 256, 128)", "value": "(512, 256, 128)"},
    {"label": "3 couches larges (1024, 512, 256)", "value": "(1024, 512, 256)"},
    {"label": "4 couches larges (1024, 512, 256, 128)", "value": "(1024, 512, 256, 128)"},
    {"label": "4 couches très larges (2048, 1024, 512, 256)", "value": "(2048, 1024, 512, 256)"},
]
ID_VAE_DROPOUT_TRAINING_AI = "training-ai-vae-dropout"
ID_VAE_BETA_TRAINING_AI = "training-ai-vae-beta"
ID_VAE_PRETRAIN_EPOCHS_TRAINING_AI = "training-ai-vae-pretrain-epochs"
ID_VAE_FINETUNE_EPOCHS_TRAINING_AI = "training-ai-vae-finetune-epochs"
ID_VAE_BATCH_SIZE_TRAINING_AI = "training-ai-vae-batch-size"
ID_VAE_LEARNING_RATE_VAE_TRAINING_AI = "training-ai-vae-learning-rate-vae"
ID_VAE_LEARNING_RATE_CLF_TRAINING_AI = "training-ai-vae-learning-rate-clf"
ID_VAE_FREEZE_ENCODER_TRAINING_AI = "training-ai-vae-freeze-encoder"
ID_VAE_DEVICE_TRAINING_AI = "training-ai-vae-device"


# =========================================================================
# CNN1D
# =========================================================================
ID_CNN1D_NUM_EPOCHS_TRAINING_AI = "training-ai-cnn1d-num-epochs"
ID_CNN1D_BATCH_SIZE_TRAINING_AI = "training-ai-cnn1d-batch-size"
ID_CNN1D_LEARNING_RATE_TRAINING_AI = "training-ai-cnn1d-learning-rate"
ID_CNN1D_DEVICE_TRAINING_AI = "training-ai-cnn1d-device"


# =========================================================================
# SVM
# =========================================================================
ID_SVM_USE_PCA_TRAINING_AI = "training-ai-svm-use-pca"
ID_SVM_N_COMPONENTS_TRAINING_AI = "training-ai-svm-n-components"
ID_SVM_C_TRAINING_AI = "training-ai-svm-c"
ID_SVM_GAMMA_TYPE_TRAINING_AI = "training-ai-svm-gamma-type"
OPTIONS_SVM_GAMMA_TRAINING_AI = [
    {"label": "Auto", "value": "auto"},
    {"label": "À l'échelle", "value": "scale"},
    {"label": "Manuel", "value": "value"},
]
ID_SVM_GAMMA_VALUE_TRAINING_AI = "training-ai-svm-gamma-value"


# =========================================================================
# MLP (sklearn)
# =========================================================================
ID_MLP_HIDDEN_DIMS_TRAINING_AI = "training-ai-mlp-hidden-dims"
OPTIONS_MLP_HIDDEN_DIMS_TRAINING_AI = [
    {"label": "2 couches étroites (128, 64)", "value": "(128, 64)"},
    {"label": "2 couches moyennes (256, 128)", "value": "(256, 128)"},
    {"label": "3 couches standard (512, 256, 128)", "value": "(512, 256, 128)"},
    {"label": "3 couches larges (1024, 512, 256)", "value": "(1024, 512, 256)"},
]
ID_MLP_ACTIVATION_TRAINING_AI = "training-ai-mlp-activation"
OPTIONS_MLP_ACTIVATION_TRAINING_AI = [
    {"label": "ReLU", "value": "relu"},
    {"label": "Tanh", "value": "tanh"},
    {"label": "Logistique", "value": "logistic"},
    {"label": "Identité", "value": "identity"},
]
ID_MLP_ALPHA_TRAINING_AI = "training-ai-mlp-alpha"
ID_MLP_LEARNING_RATE_TRAINING_AI = "training-ai-mlp-learning-rate"
ID_MLP_MAX_ITER_TRAINING_AI = "training-ai-mlp-max-iter"
ID_MLP_BATCH_SIZE_TRAINING_AI = "training-ai-mlp-batch-size"
ID_MLP_EARLY_STOPPING_TRAINING_AI = "training-ai-mlp-early-stopping"
ID_MLP_VALIDATION_FRACTION_TRAINING_AI = "training-ai-mlp-validation-fraction"


# =========================================================================
# MLP Dropout (PyTorch)
# =========================================================================
ID_MLP_DROPOUT_HIDDEN_DIMS_TRAINING_AI = "training-ai-mlp-dropout-hidden-dims"
OPTIONS_MLP_DROPOUT_HIDDEN_DIMS_TRAINING_AI = [
    {"label": "2 couches étroites (128, 64)", "value": "(128, 64)"},
    {"label": "2 couches moyennes (256, 128)", "value": "(256, 128)"},
    {"label": "3 couches standard (512, 256, 128)", "value": "(512, 256, 128)"},
    {"label": "3 couches larges (1024, 512, 256)", "value": "(1024, 512, 256)"},
]
ID_MLP_DROPOUT_DROPOUT_TRAINING_AI = "training-ai-mlp-dropout-dropout"
ID_MLP_DROPOUT_EPOCHS_TRAINING_AI = "training-ai-mlp-dropout-epochs"
ID_MLP_DROPOUT_BATCH_SIZE_TRAINING_AI = "training-ai-mlp-dropout-batch-size"
ID_MLP_DROPOUT_LEARNING_RATE_TRAINING_AI = "training-ai-mlp-dropout-learning-rate"
ID_MLP_DROPOUT_DEVICE_TRAINING_AI = "training-ai-mlp-dropout-device"


# =========================================================================
# Random Forest classification
# =========================================================================
ID_RF_CLF_USE_PCA_TRAINING_AI = "training-ai-rf-clf-use-pca"
ID_RF_CLF_N_COMPONENTS_TRAINING_AI = "training-ai-rf-clf-n-components"
ID_RF_CLF_N_ESTIMATORS_TRAINING_AI = "training-ai-rf-clf-n-estimators"
ID_RF_CLF_MAX_DEPTH_NONE_TRAINING_AI = "training-ai-rf-clf-max-depth-none"
ID_RF_CLF_MAX_DEPTH_VALUE_TRAINING_AI = "training-ai-rf-clf-max-depth-value"

# =========================================================================
# GBDT classification
# =========================================================================
ID_GBDT_CLF_USE_PCA_TRAINING_AI = "training-ai-gbdt-clf-use-pca"
ID_GBDT_CLF_N_COMPONENTS_TRAINING_AI = "training-ai-gbdt-clf-n-components"
ID_GBDT_CLF_N_ESTIMATORS_TRAINING_AI = "training-ai-gbdt-clf-n-estimators"
ID_GBDT_CLF_LEARNING_RATE_TRAINING_AI = "training-ai-gbdt-clf-learning-rate"
ID_GBDT_CLF_MAX_DEPTH_NONE_TRAINING_AI = "training-ai-gbdt-clf-max-depth-none"
ID_GBDT_CLF_MAX_DEPTH_VALUE_TRAINING_AI = "training-ai-gbdt-clf-max-depth-value"

# =========================================================================
# LDA
# =========================================================================
ID_LDA_USE_PCA_TRAINING_AI = "training-ai-lda-use-pca"
ID_LDA_N_COMPONENTS_TRAINING_AI = "training-ai-lda-n-components"
ID_LDA_SOLVER_TRAINING_AI = "training-ai-lda-solver"
OPTIONS_LDA_SOLVER_TRAINING_AI = [
    {"label": "SVD", "value": "svd"},
    {"label": "LSQR", "value": "lsqr"},
    {"label": "Eigen", "value": "eigen"},
]
ID_LDA_SHRINKAGE_MODE_TRAINING_AI = "training-ai-lda-shrinkage-mode"
OPTIONS_LDA_SHRINKAGE_MODE_TRAINING_AI = [
    {"label": "Aucun", "value": "none"},
    {"label": "Auto", "value": "auto"},
    {"label": "Manuel", "value": "manual"},
]
ID_LDA_SHRINKAGE_VALUE_TRAINING_AI = "training-ai-lda-shrinkage-value"
ID_LDA_PRIORS_MODE_TRAINING_AI = "training-ai-lda-priors-mode"
OPTIONS_LDA_PRIORS_MODE_TRAINING_AI = [
    {"label": "Empirique", "value": "empirical"},
    {"label": "Uniforme", "value": "uniform"},
]


# =========================================================================
# Naive Bayes
# =========================================================================
ID_NB_USE_PCA_TRAINING_AI = "training-ai-nb-use-pca"
ID_NB_N_COMPONENTS_TRAINING_AI = "training-ai-nb-n-components"
ID_NB_VAR_SMOOTHING_TRAINING_AI = "training-ai-nb-var-smoothing"
ID_NB_PRIORS_MODE_TRAINING_AI = "training-ai-nb-priors-mode"
OPTIONS_NB_PRIORS_MODE_TRAINING_AI = [
    {"label": "Empirique", "value": "empirical"},
    {"label": "Uniforme", "value": "uniform"},
]


# =========================================================================
# SVR regression
# =========================================================================
ID_SVR_USE_PCA_TRAINING_AI = "training-ai-svr-use-pca"
ID_SVR_N_COMPONENTS_TRAINING_AI = "training-ai-svr-n-components"
ID_SVR_C_TRAINING_AI = "training-ai-svr-c"
ID_SVR_GAMMA_TYPE_TRAINING_AI = "training-ai-svr-gamma-type"
OPTIONS_SVR_GAMMA_TRAINING_AI = [
    {"label": "Auto", "value": "auto"},
    {"label": "À l'échelle", "value": "scale"},
    {"label": "Manuel", "value": "value"},
]
ID_SVR_GAMMA_VALUE_TRAINING_AI = "training-ai-svr-gamma-value"
ID_SVR_EPSILON_TRAINING_AI = "training-ai-svr-epsilon"
ID_SVR_KERNEL_TRAINING_AI = "training-ai-svr-kernel"
OPTIONS_SVR_KERNEL_TRAINING_AI = [
    {"label": "RBF", "value": "rbf"},
    {"label": "Linéaire", "value": "linear"},
    {"label": "Polynômial", "value": "poly"},
    {"label": "Sigmoïde", "value": "sigmoid"},
]


# =========================================================================
# Random Forest regression
# =========================================================================
ID_RF_REG_USE_PCA_TRAINING_AI = "training-ai-rf-reg-use-pca"
ID_RF_REG_N_COMPONENTS_TRAINING_AI = "training-ai-rf-reg-n-components"
ID_RF_REG_N_ESTIMATORS_TRAINING_AI = "training-ai-rf-reg-n-estimators"
ID_RF_REG_MAX_DEPTH_NONE_TRAINING_AI = "training-ai-rf-reg-max-depth-none"
ID_RF_REG_MAX_DEPTH_VALUE_TRAINING_AI = "training-ai-rf-reg-max-depth-value"
ID_RF_REG_MIN_SAMPLES_SPLIT_TRAINING_AI = "training-ai-rf-reg-min-samples-split"
ID_RF_REG_MIN_SAMPLES_LEAF_TRAINING_AI = "training-ai-rf-reg-min-samples-leaf"


# =========================================================================
# Gradient Boosting regression
# =========================================================================
ID_GBDT_REG_USE_PCA_TRAINING_AI = "training-ai-gb-reg-use-pca"
ID_GBDT_REG_N_COMPONENTS_TRAINING_AI = "training-ai-gb-reg-n-components"
ID_GBDT_REG_N_ESTIMATORS_TRAINING_AI = "training-ai-gb-reg-n-estimators"
ID_GBDT_REG_LEARNING_RATE_TRAINING_AI = "training-ai-gb-reg-learning-rate"
ID_GBDT_REG_MAX_DEPTH_NONE_TRAINING_AI = "training-ai-gb-reg-max-depth-none"
ID_GBDT_REG_MAX_DEPTH_VALUE_TRAINING_AI = "training-ai-gb-reg-max-depth-value"
ID_GBDT_REG_SUBSAMPLE_TRAINING_AI = "training-ai-gb-reg-subsample"


# =========================================================================
# Ridge regression
# =========================================================================
ID_RIDGE_USE_PCA_TRAINING_AI = "training-ai-ridge-use-pca"
ID_RIDGE_N_COMPONENTS_TRAINING_AI = "training-ai-ridge-n-components"
ID_RIDGE_ALPHA_TRAINING_AI = "training-ai-ridge-alpha"


# =========================================================================
# Elastic Net regression
# =========================================================================
ID_ELASTIC_NET_USE_PCA_TRAINING_AI = "training-ai-elastic-net-use-pca"
ID_ELASTIC_NET_N_COMPONENTS_TRAINING_AI = "training-ai-elastic-net-n-components"
ID_ELASTIC_NET_ALPHA_TRAINING_AI = "training-ai-elastic-net-alpha"
ID_ELASTIC_NET_L1_RATIO_TRAINING_AI = "training-ai-elastic-net-l1-ratio"


# =========================================================================
# Device
# =========================================================================
OPTIONS_DEVICE_TRAINING_AI = [
    {"label": "Auto", "value": "auto"},
    {"label": "CPU", "value": "cpu"},
    {"label": "GPU (CUDA)", "value": "cuda"},
]


# =========================================================================
# Running
# =========================================================================
ID_RUNNING_STATE_TRAINING_AI = "training-ai-running-state"
ID_INTERVAL_TRAINING_AI = "training-ai-interval"
ID_CONFIG_SUMMARY_TRAINING_AI = "training-ai-config-summary"
ID_CONFIG_STORE_TRAINING_AI = "training-ai-config-store"
ID_DATA_TYPE_TRAINING_AI = "training-ai-data-type"
OPTIONS_DATA_TYPES_TRAINING_AI = [
    {"label": "Spectres bruts", "value": "raw"},
    {"label": "Spectres prétraités", "value": "preprocessed"},
    {"label": "Caractéristiques des pics", "value": "features"},
]
ID_BUTTON_SAVE_CONFIG_TRAINING_AI = "training-ai-button-save-config"
ID_BUTTON_START_TRAINING_AI = "training-ai-button-start"
ID_LOADING_START_TRAINING_AI = "training-ai-loading-start"
ID_LOADING_RUN_TRAINING_AI = "training-ai-loading-run"
ID_BUTTON_STOP_TRAINING_AI = "training-ai-button-stop"
ID_BUTTON_BACK_TO_CONFIG_TRAINING_AI = "training-ai-button-back-to-config"
ID_NEXT_PAGE_TRAINING_AI = "training-ai-next-page"
ID_NEXT_LINK_TRAINING_AI = "training-ai-next-link"

ID_MODEL_TYPE_TRAINING_AI = "training-ai-model-type"
OPTIONS_MODEL_TYPES_TRAINING_AI = [
    {"label": "Classification", "value": "classification"},
    {"label": "Quantification (1 classe)", "value": "quantification_1classe"},
    {"label": "Quantification (multi-classes)", "value": "quantification"},
]
ID_METRICS_PANEL_TRAINING_AI = "training-ai-metrics-panel"
ID_METRICS_STORE_TRAINING_AI = "training-ai-metrics-store"
ID_METRICS_CLF_VIEW_SELECT_TRAINING_AI = "metrics-card-clf-view-select"
ID_METRICS_CLF_VIEW_CONTENT_TRAINING_AI = "metrics-card-clf-view-content"
ID_METRICS_QUANT_SELECT_TRAINING_AI = "metrics-card-quant-view-select"
ID_METRICS_QUANT_CONTENT_TRAINING_AI = "metrics-card-quant-view-content"

ID_RESTORE_INTERVAL_TRAINING_AI = "training-ai-restore-interval"
ID_LOG_OUTPUT_TRAINING_AI = "log-output-training-ai"

MODEL_DESCRIPTIONS = {
    "activation": {
        "title": "",
        "principe": "",
        "data": "",
        "behavior": "",
        "recommendation": "",
    },
    "svm": {
        "title": "Support Vector Machine (SVM)",
        "principe": "Modèle qui cherche une frontière optimale séparant les classes.",
        "data": "Environ 10 à 30 spectres par classe.",
        "behavior": "Très performant avec peu ou moyennement de données. Le temps d'entraînement augmente lorsque la base devient très grande.",
        "recommendation": "Fortement recommandé pour la spectroscopie Raman.",
    },
    "rf_clf": {
        "title": "Random Forest (RF)",
        "principe": "Ensemble d'arbres de décision combinés.",
        "data": "Environ 10 à 30 spectres par classe.",
        "behavior": "Très robuste même avec peu de données et reste stable lorsque la base augmente.",
        "recommendation": "Fortement recommandé pour la spectroscopie Raman.",
    },
    "gbdt_clf": {
        "title": "Gradient Boosted Decision Trees (GBDT)",
        "principe": "Suite d'arbres entraînés séquentiellement pour corriger les erreurs précédentes.",
        "data": "Environ 20 à 50 spectres par classe.",
        "behavior": "Souvent très performant avec des bases de taille petite à moyenne.",
        "recommendation": "Fortement recommandé pour la spectroscopie Raman.",
    },
    "lda": {
        "title": "Linear Discriminant Analysis (LDA)",
        "principe": "Méthode linéaire qui projette les données pour maximiser la séparation entre classes.",
        "data": "Environ 5 à 20 spectres par classe.",
        "behavior": "Très efficace avec peu de données mais limité si les relations sont fortement non linéaires.",
        "recommendation": "Recommandé pour la spectroscopie Raman.",
    },
    "mlp": {
        "title": "Multi-Layer Perceptron (MLP)",
        "principe": "Réseau de neurones entièrement connecté capable d'apprendre des relations non linéaires.",
        "data": "Environ 30 à 80 spectres par classe.",
        "behavior": "Devient plus performant lorsque la quantité de données augmente. Peut surapprendre avec peu de données.",
        "recommendation": "Recommandation moyenne à bonne.",
    },
    "mlp_dropout": {
        "title": "Multi-Layer Perceptron (MLP) with Dropout",
        "principe": "Version régularisée du MLP limitant le surapprentissage.",
        "data": "Environ 30 à 80 spectres par classe.",
        "behavior": "Plus stable qu'un MLP simple lorsque la base est modérée.",
        "recommendation": "Recommandation moyenne à bonne.",
    },
    "cnn1d": {
        "title": "1D Convolutional Neural Network (1D CNN)",
        "principe": "Réseau convolutif adapté aux signaux séquentiels comme les spectres.",
        "data": "Idéalement plus de 100 spectres par classe.",
        "behavior": "Les performances augmentent fortement lorsque la base de données devient grande.",
        "recommendation": "Peu recommandé selon vos tests.",
    },
    "nb": {
        "title": "Gaussian Naive Bayes (NB)",
        "principe": "Modèle probabiliste basé sur l'hypothèse d'indépendance des variables.",
        "data": "Environ 5 à 20 spectres par classe.",
        "behavior": "Rapide et simple mais souvent limité lorsque les variables sont corrélées.",
        "recommendation": "Peu recommandé selon vos tests.",
    },
    "svr": {
        "title": "Support Vector Regression (SVR)",
        "principe": "Version régression du SVM permettant de prédire une valeur continue.",
        "data": "Environ 10 à 30 spectres par classe.",
        "behavior": "Très performant pour des bases petites à moyennes.",
        "recommendation": "Recommandé pour les problèmes de régression Raman.",
    },
    "rf_reg": {
        "title": "Random Forest Regressor (RF)",
        "principe": "Version régression de la forêt aléatoire.",
        "data": "Environ 10 à 30 spectres par classe.",
        "behavior": "Robuste au bruit et stable avec des bases modérées.",
        "recommendation": "Fortement recommandé pour la régression Raman.",
    },
    "gbdt_reg": {
        "title": "Gradient Boosted Decision Trees Regressor (GBDT)",
        "principe": "Boosting d'arbres appliqué à la régression.",
        "data": "Environ 20 à 50 spectres par classe.",
        "behavior": "Souvent très performant lorsque les paramètres sont bien réglés.",
        "recommendation": "Fortement recommandé.",
    },
    "ridge": {
        "title": "Ridge Regression",
        "principe": "Régression linéaire avec régularisation L2.",
        "data": "Environ 5 à 20 spectres par classe.",
        "behavior": "Stable mais limité si la relation est fortement non linéaire.",
        "recommendation": "Bon modèle de base pour comparaison.",
    },
    "elastic_net": {
        "title": "Elastic Net (EN)",
        "principe": "Régression combinant régularisation L1 et L2.",
        "data": "Environ 10 à 30 spectres par classe.",
        "behavior": "Stable lorsque les variables sont nombreuses et corrélées.",
        "recommendation": "Recommandé.",
    },
    "ae": {
        "title": "Autoencoder (AE)",
        "principe": "Réseau de neurones qui apprend à compresser puis reconstruire les données afin d'extraire une représentation compacte.",
        "data": "Idéalement plus de 50 à 100 spectres par classe.",
        "behavior": "Les performances s'améliorent lorsque la quantité de données augmente. Peut apprendre des représentations utiles même avec des structures complexes.",
        "recommendation": "Recommandation moyenne, surtout utile pour réduire la dimension des données.",
    },
    "vae": {
        "title": "Variational Autoencoder (VAE)",
        "principe": "Extension probabiliste de l'autoencodeur qui apprend une distribution latente continue des données.",
        "data": "Idéalement plus de 100 spectres par classe.",
        "behavior": "Devient plus performant lorsque la base de données est grande et permet une meilleure généralisation des représentations latentes.",
        "recommendation": "Recommandation moyenne, particulièrement utile pour apprendre une structure latente des spectres.",
    },
}

ID_MODEL_DESCRIPTION_TRAINING_AI = "training-ai-model-description"

ID_RETRAIN_FULL_SECTION_TRAINING_AI = "retrain-full-section-training-ai"
ID_BUTTON_RETRAIN_FULL_TRAINING_AI = "button-retrain-full-training-ai"
ID_INTERVAL_FULL_TRAINING_AI = "interval-full-training-ai"
ID_RUNNING_STATE_FULL_TRAINING_AI = "running-state-full-training-ai"
ID_BUTTON_SAVE_FULL_TRAINING_AI = "button-save-full-training-ai"
ID_STORE_FULL_RESULT_TRAINING_AI = "store-full-result-training-ai"
