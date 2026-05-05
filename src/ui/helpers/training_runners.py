# ruff: noqa: PLC0415

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ui.helpers.model_helper import decode_label, identify_substance
from ui.helpers.training_manager_helper import (
    extract_Xy_classification,
    extract_Xy_quantification,
)
from ui.helpers.training_metrics_helper import (
    compute_classification_metrics,
    compute_regression_metrics,
)

REGRESSION_MODELS = {"svr", "rf_reg", "gbdt_reg", "ridge", "elastic_net"}


def run_training(
    preproc_df: pd.DataFrame, ai_config: dict, table_data: list[dict], full_data: bool = False
) -> dict:
    model_type = ai_config.get("model_type", "classification")

    if model_type == "quantification":
        return _run_quantification(preproc_df, ai_config, table_data, full_data=full_data)
    elif model_type == "quantification_1classe":
        return _run_quantification_1classe(preproc_df, ai_config, table_data, full_data=full_data)
    else:
        return _run_classification(preproc_df, ai_config, table_data, full_data=full_data)


# ─────────────────────────────────────────────────────────────────────────────
# Classification multi-classe
# ─────────────────────────────────────────────────────────────────────────────


def _run_classification(preproc_df, ai_config, table_data, full_data: bool = False) -> dict:
    clf_model = ai_config["clf_model"]

    X, y, _ = extract_Xy_classification(preproc_df, ai_config["data_type"], table_data)

    if full_data:
        X_train, y_train = X, y
        n_train, n_test = len(X), 0
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        n_train, n_test = len(X_train), len(X_test)

    model = _clf_runners[clf_model](X_train, y_train, ai_config[clf_model])

    classes = list(model.label_encoder.classes_) if hasattr(model, "label_encoder") else None

    if full_data:
        metrics = None
    else:
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None
        y_pred_decoded = [decode_label(model, lbl, classes or []) for lbl in y_pred]
        metrics = compute_classification_metrics(y_test, y_pred_decoded, y_proba, labels=classes)

    return {
        "model": model,
        "metrics": metrics,
        "model_name": clf_model,
        "mode": "classification",
        "full_data": full_data,
        "meta": {
            "is_regression": False,
            "data_type": ai_config["data_type"],
            "n_train": n_train,
            "n_test": n_test,
            "classes": classes,
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# Quantification multi-classes — identification binaire + régression par substance
# ─────────────────────────────────────────────────────────────────────────────


def _run_quantification(preproc_df, ai_config, table_data, full_data: bool = False) -> dict:
    reg_model_name = ai_config["reg_model"]
    clf_model_name = ai_config["clf_model"]

    # Filtrer pour ne garder que les spectres A et A2
    table_data_filtered = [item for item in table_data if item.get("state") in ("A", "A2")]

    data = extract_Xy_quantification(preproc_df, ai_config["data_type"], table_data_filtered)

    X_global = data["X_global"]
    substances = data["substances"]

    results_by_substance = {}

    for substance in substances:
        sub_data = data["by_substance"][substance]
        y_presence = sub_data["y_presence"]
        X_reg = sub_data["X_reg"]
        y_reg = sub_data["y_reg"]

        # ── Identification binaire ────────────────────────────────────────────
        if full_data:
            X_id_train, y_id_train = X_global, y_presence
            n_id_train, n_id_test = len(X_global), 0
        else:
            X_id_train, X_id_test, y_id_train, y_id_test = train_test_split(
                X_global,
                y_presence,
                test_size=0.2,
                random_state=42,
                stratify=y_presence,
            )
            n_id_train, n_id_test = len(X_id_train), len(X_id_test)

        id_model = _clf_runners[clf_model_name](X_id_train, y_id_train, ai_config[clf_model_name])

        if full_data:
            id_metrics = None
        else:
            y_id_pred_arr, y_id_proba_arr = identify_substance(id_model, X_id_test)
            y_id_proba = (
                np.column_stack([1 - y_id_proba_arr, y_id_proba_arr])
                if y_id_proba_arr is not None
                else None
            )
            id_metrics = compute_classification_metrics(
                y_id_test, y_id_pred_arr, y_id_proba, labels=[0, 1]
            )

        # ── Régression ───────────────────────────────────────────────────────
        reg_result = None
        if len(y_reg) >= 5:
            if full_data:
                X_reg_train, y_reg_train = X_reg, y_reg
                n_reg_train, n_reg_test = len(X_reg), 0
            else:
                X_reg_train, X_reg_test, y_reg_train, y_reg_test = train_test_split(
                    X_reg, y_reg, test_size=0.2, random_state=42
                )
                n_reg_train, n_reg_test = len(X_reg_train), len(X_reg_test)

            reg_model = _reg_runners[reg_model_name](
                X_reg_train, y_reg_train, ai_config[reg_model_name]
            )

            if full_data:
                reg_metrics = None
            else:
                y_reg_pred = reg_model.predict(X_reg_test)
                reg_metrics = compute_regression_metrics(y_reg_test, y_reg_pred, substance)

            reg_result = {
                "model": reg_model,
                "metrics": reg_metrics,
                "n_train": n_reg_train,
                "n_test": n_reg_test,
            }
        else:
            print(
                f"[run_training] {substance}: données insuffisantes pour la régression "
                f"({len(y_reg)} échantillons)"
            )

        results_by_substance[substance] = {
            "identifier": {
                "model": id_model,
                "metrics": id_metrics,
                "n_train": n_id_train,
                "n_test": n_id_test,
            },
            "quantifier": reg_result,
        }

    return {
        "models": results_by_substance,
        "model_name": reg_model_name,
        "id_model_name": clf_model_name,
        "mode": "quantification",
        "full_data": full_data,
        "meta": {
            "is_regression": True,
            "data_type": ai_config["data_type"],
            "substances": substances,
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# Quantification 1 classe — régression directe sans identification binaire
# ─────────────────────────────────────────────────────────────────────────────


def _run_quantification_1classe(preproc_df, ai_config, table_data, full_data: bool = False) -> dict:
    reg_model_name = ai_config["reg_model"]
    target_substance = ai_config["target_substance"]

    # Filtrer pour ne garder que les spectres A de la substance cible
    table_data_filtered = [
        item
        for item in table_data
        if item.get("state") == "A"
        and (item.get("species_1") == target_substance or item.get("species_2") == target_substance)
    ]

    data = extract_Xy_quantification(preproc_df, ai_config["data_type"], table_data_filtered)
    sub_data = data["by_substance"].get(target_substance)

    if sub_data is None:
        raise ValueError(f"Substance '{target_substance}' introuvable dans les données.")

    X_reg = sub_data["X_reg"]
    y_reg = sub_data["y_reg"]

    if len(y_reg) < 5:
        raise ValueError(
            f"Données insuffisantes pour '{target_substance}' ({len(y_reg)} échantillons)."
        )

    if full_data:
        X_train, y_train = X_reg, y_reg
        n_train, n_test = len(X_reg), 0
        reg_metrics = None
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X_reg, y_reg, test_size=0.2, random_state=42
        )
        n_train, n_test = len(X_train), len(X_test)

    reg_model = _reg_runners[reg_model_name](X_train, y_train, ai_config[reg_model_name])

    if not full_data:
        y_pred = reg_model.predict(X_test)
        reg_metrics = compute_regression_metrics(y_test, y_pred, target_substance)

    return {
        "models": {
            target_substance: {
                "identifier": None,
                "quantifier": {
                    "model": reg_model,
                    "metrics": reg_metrics,
                    "n_train": n_train,
                    "n_test": n_test,
                },
            }
        },
        "model_name": reg_model_name,
        "id_model_name": None,
        "mode": "quantification",
        "full_data": full_data,
        "meta": {
            "is_regression": True,
            "data_type": ai_config["data_type"],
            "substances": [target_substance],
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# Runners — classification (lazy imports)
# ─────────────────────────────────────────────────────────────────────────────


def _run_svm(X_train, y_train, cfg):
    from models.svm_classifier import PcaSvmClassifier

    m = PcaSvmClassifier(
        use_pca=cfg["use_pca"], n_components=cfg["n_components"], C=cfg["C"], gamma=cfg["gamma"]
    )
    m.train(X_train, y_train)
    return m


def _run_rf_clf(X_train, y_train, cfg):
    from models.random_forest_classifier import PcaRandomForestClassifier

    m = PcaRandomForestClassifier(
        n_components=cfg["n_components"],
        n_estimators=cfg["n_estimators"],
        max_depth=cfg["max_depth"],
    )
    m.train(X_train, y_train)
    return m


def _run_gbdt_clf(X_train, y_train, cfg):
    from models.gbdt_classifier import PcaGBDTClassifier

    m = PcaGBDTClassifier(
        n_components=cfg["n_components"],
        n_estimators=cfg["n_estimators"],
        learning_rate=cfg["learning_rate"],
        max_depth=cfg["max_depth"],
    )
    m.train(X_train, y_train)
    return m


def _run_lda(X_train, y_train, cfg):
    from models.lda_classifier import LDAClassifier

    m = LDAClassifier(
        n_components=cfg["n_components"],
        solver=cfg["solver"],
        shrinkage=cfg["shrinkage"],
        priors_mode=cfg["priors_mode"],
    )
    m.train(X_train, y_train)
    return m


def _run_nb(X_train, y_train, cfg):
    from models.naive_bayes_classifier import NBClassifier

    m = NBClassifier(
        n_components=cfg["n_components"],
        var_smoothing=cfg["var_smoothing"],
        priors_mode=cfg["priors_mode"],
    )
    m.train(X_train, y_train)
    return m


def _run_mlp(X_train, y_train, cfg):
    from models.MLP import DeepMlpClassifier

    m = DeepMlpClassifier(
        hidden_layer_sizes=tuple(cfg["hidden_dims"]),
        activation=cfg["activation"],
        alpha=cfg["alpha"],
        learning_rate_init=cfg["learning_rate_init"],
        max_iter=cfg["max_iter"],
        batch_size=cfg["batch_size"],
        early_stopping=cfg["early_stopping"],
        validation_fraction=cfg["validation_fraction"],
    )
    m.train(X_train, y_train)
    return m


def _run_mlp_dropout(X_train, y_train, cfg):
    from models.MLP_dropout import MlpDropoutClassifier

    m = MlpDropoutClassifier(
        hidden_dims=tuple(cfg["hidden_dims"]),
        dropout=cfg["dropout"],
        epochs=cfg["epochs"],
        batch_size=cfg["batch_size"],
        lr=cfg["learning_rate"],
        device=cfg["device"],
    )
    m.train(X_train, y_train)
    return m


def _run_autoencoder(X_train, y_train, cfg):
    from models.autoencoder import AutoencoderClassifier

    m = AutoencoderClassifier(
        latent_dim=cfg["latent_dim"],
        hidden_dims=tuple(cfg["hidden_dims"]),
        dropout=cfg["dropout"],
        pretrain_epochs=cfg["pretrain_epochs"],
        finetune_epochs=cfg["finetune_epochs"],
        batch_size=cfg["batch_size"],
        lr_ae=cfg["learning_rate_ae"],
        lr_clf=cfg["learning_rate_clf"],
        freeze_encoder=cfg["freeze_encoder"],
        device=cfg["device"],
    )
    m.train(X_train, y_train)
    return m


def _run_vae(X_train, y_train, cfg):
    from models.VAE import VaeClassifier

    m = VaeClassifier(
        latent_dim=cfg["latent_dim"],
        hidden_dims=tuple(cfg["hidden_dims"]),
        dropout=cfg["dropout"],
        beta=cfg["beta"],
        pretrain_epochs=cfg["pretrain_epochs"],
        finetune_epochs=cfg["finetune_epochs"],
        batch_size=cfg["batch_size"],
        lr_vae=cfg["learning_rate_vae"],
        lr_clf=cfg["learning_rate_clf"],
        freeze_encoder=cfg["freeze_encoder"],
        device=cfg["device"],
    )
    m.train(X_train, y_train)
    return m


def _run_cnn1d(X_train, y_train, cfg):
    from models.oned_cnn import Cnn1DClassifier

    m = Cnn1DClassifier(
        epochs=cfg["epochs"],
        batch_size=cfg["batch_size"],
        lr=cfg["learning_rate"],
        device=cfg["device"],
    )
    m.train(X_train, y_train)
    return m


_clf_runners = {
    "svm": _run_svm,
    "rf_clf": _run_rf_clf,
    "gbdt_clf": _run_gbdt_clf,
    "lda": _run_lda,
    "nb": _run_nb,
    "mlp": _run_mlp,
    "mlp_dropout": _run_mlp_dropout,
    "ae": _run_autoencoder,
    "vae": _run_vae,
    "cnn1d": _run_cnn1d,
}


# ─────────────────────────────────────────────────────────────────────────────
# Runners — régression (lazy imports)
# ─────────────────────────────────────────────────────────────────────────────


def _run_svr(X_train, y_train, cfg):
    from models.svr_regressor import PcaSvrRegressor

    m = PcaSvrRegressor(
        use_pca=cfg["use_pca"],
        n_components=cfg["n_components"],
        C=cfg["C"],
        gamma=cfg["gamma"],
        epsilon=cfg["epsilon"],
        kernel=cfg["kernel"],
    )
    m.fit(X_train, y_train)
    return m


def _run_rf_reg(X_train, y_train, cfg):
    from models.regression_models import PcaRandomForestRegressor

    m = PcaRandomForestRegressor(
        use_pca=cfg["use_pca"],
        n_components=cfg["n_components"],
        n_estimators=cfg["n_estimators"],
        max_depth=cfg["max_depth"],
        min_samples_split=cfg["min_samples_split"],
        min_samples_leaf=cfg["min_samples_leaf"],
    )
    m.fit(X_train, y_train)
    return m


def _run_gbdt_reg(X_train, y_train, cfg):
    from models.regression_models import PcaGradientBoostingRegressor

    m = PcaGradientBoostingRegressor(
        use_pca=cfg["use_pca"],
        n_components=cfg["n_components"],
        n_estimators=cfg["n_estimators"],
        learning_rate=cfg["learning_rate"],
        max_depth=cfg["max_depth"],
        subsample=cfg["subsample"],
    )
    m.fit(X_train, y_train)
    return m


def _run_ridge(X_train, y_train, cfg):
    from models.regression_models import PcaRidgeRegressor

    m = PcaRidgeRegressor(
        use_pca=cfg["use_pca"], n_components=cfg["n_components"], alpha=cfg["alpha"]
    )
    m.fit(X_train, y_train)
    return m


def _run_elasticnet(X_train, y_train, cfg):
    from models.regression_models import PcaElasticNetRegressor

    m = PcaElasticNetRegressor(
        use_pca=cfg["use_pca"],
        n_components=cfg["n_components"],
        alpha=cfg["alpha"],
        l1_ratio=cfg["l1_ratio"],
    )
    m.fit(X_train, y_train)
    return m


_reg_runners = {
    "svr": _run_svr,
    "rf_reg": _run_rf_reg,
    "gbdt_reg": _run_gbdt_reg,
    "ridge": _run_ridge,
    "elastic_net": _run_elasticnet,
}
