import math

import dash_bootstrap_components as dbc
from dash import html

from ui.ids.training_ai_ids import (
    FULL_NAMES_CLF_DEEP_MODELS_TRAINING_AI,
    FULL_NAMES_CLF_SUPERVISED_MODELS_TRAINING_AI,
    FULL_NAMES_REG_SUPERVISED_MODELS_TRAINING_AI,
    OPTIONS_CLF_DEEP_MODELS_TRAINING_AI,
    OPTIONS_CLF_SUPERVISED_MODELS_TRAINING_AI,
    OPTIONS_DATA_TYPES_TRAINING_AI,
    OPTIONS_REG_SUPERVISED_MODELS_TRAINING_AI,
)
from ui.state import training_preproc_manager


def powers_of_two_in_range(min_val, max_val):
    """Return a list of powers of 2 between min_val and max_val (inclusive if it's a power of 2)."""
    start_exp = math.ceil(math.log2(min_val))
    end_exp = math.floor(math.log2(max_val))
    return [2**i for i in range(start_exp, end_exp + 1)]


def multiples_in_range(min_val, max_val, step):
    """Return a list of multiples of `step` within [min_val, max_val]."""
    start = ((min_val + step - 1) // step) * step  # ceiling to next multiple of step
    end = (max_val // step) * step  # floor to last multiple of step
    return list(range(start, end + 1, step))


_ALL_MODEL_LABELS = (
    {
        opt["value"]: next(
            name
            for label_id, name in FULL_NAMES_CLF_SUPERVISED_MODELS_TRAINING_AI.items()
            if label_id == opt["label_id"]
        )
        for opt in OPTIONS_CLF_SUPERVISED_MODELS_TRAINING_AI
    }
    | {
        opt["value"]: next(
            name
            for label_id, name in FULL_NAMES_CLF_DEEP_MODELS_TRAINING_AI.items()
            if label_id == opt["label_id"]
        )
        for opt in OPTIONS_CLF_DEEP_MODELS_TRAINING_AI
    }
    | {
        opt["value"]: next(
            name
            for label_id, name in FULL_NAMES_REG_SUPERVISED_MODELS_TRAINING_AI.items()
            if label_id == opt["label_id"]
        )
        for opt in OPTIONS_REG_SUPERVISED_MODELS_TRAINING_AI
    }
)

_DATA_TYPE_LABELS = {opt["value"]: opt["label"] for opt in OPTIONS_DATA_TYPES_TRAINING_AI}


REGRESSION_MODELS = {"svr", "rf_reg", "gbdt_reg", "ridge", "elastic_net"}


def build_config_summary(config: dict) -> html.Div:
    model_type = config.get("model_type", "classification")
    clf_model = config.get("clf_model")
    reg_model = config.get("reg_model")
    data_type = config.get("data_type", "—")
    is_quant = model_type == "quantification"

    data_type_label = _DATA_TYPE_LABELS.get(data_type, data_type)

    # ── Sous-groupes précalculés ──────────────────────────────────────────────
    table_data_all = training_preproc_manager.table_data or []
    table_data_quant_multi = training_preproc_manager.table_data_quant_multi
    table_data_quant_1classe = training_preproc_manager.table_data_quant_1classe

    def _header_generic(items):
        n = len(items)
        etats = sorted({i.get("state") for i in items if i.get("state")})
        counts = {}
        for item in items:
            for s in [item.get("species_1"), item.get("species_2")]:
                if s:
                    counts[s] = counts.get(s, 0) + 1
        top5 = sorted(counts.items(), key=lambda x: -x[1])[:5]
        n_remaining = len(counts) - len(top5)
        classes_items = [html.Span(f"{s} ({n_s})", className="small me-2") for s, n_s in top5]
        if n_remaining > 0:
            classes_items.append(
                html.Span(f"+ {n_remaining} autre(s)", className="small text-muted")
            )
        return html.Div(
            [
                html.Div(
                    [
                        html.Span("Données : ", className="text-muted small"),
                        html.Span(data_type_label, className="small fw-semibold"),
                    ],
                    className="mb-1",
                ),
                html.Div(
                    [
                        html.Span(f"{n} spectre(s)", className="small me-3"),
                        html.Span(
                            f"États : {', '.join(etats) if etats else '—'}", className="small me-3"
                        ),
                    ],
                    className="text-muted mb-1",
                ),
                html.Div(classes_items, className="mb-2"),
            ]
        )

    if not clf_model and not reg_model:
        return html.Div(
            [
                _header_generic(table_data_all),
                html.Div("Aucun modèle sélectionné.", className="text-muted small"),
            ],
        )

    def _panel(model_key: str, title: str) -> html.Div:
        label = _ALL_MODEL_LABELS.get(model_key, model_key.upper().replace("_", " "))
        params = config.get(model_key, {})
        items = _humanize(model_key, params)
        rows = [
            html.Tr(
                [html.Td(k, className="text-muted pe-2 small"), html.Td(str(v), className="small")]
            )
            for k, v in items.items()
        ]
        return html.Div(
            [
                html.Div(title, className="text-muted small mb-1"),
                html.H6(label, className="mb-1"),
                (
                    html.Table(rows, className="w-100")
                    if rows
                    else html.Div("—", className="text-muted small")
                ),
            ]
        )

    # ── quantification 1 classe ───────────────────────────────────────────────
    if model_type == "quantification_1classe":
        substance = config.get("target_substance") or "—"
        reg_key = reg_model or ""
        items_substance = table_data_quant_1classe.get(substance, [])
        n_spectres_substance = len(items_substance)

        header_1classe = html.Div(
            [
                html.Div(
                    [
                        html.Span("Données : ", className="text-muted small"),
                        html.Span(data_type_label, className="small fw-semibold"),
                    ],
                    className="mb-1",
                ),
                html.Div(
                    [
                        html.Span(
                            f"{n_spectres_substance} spectre(s) de type A avec ", className="small"
                        ),
                        html.Span(substance, className="small fw-semibold"),
                    ],
                    className="text-muted mb-2",
                ),
            ]
        )
        return html.Div([header_1classe, _panel(reg_key, "Quantification 1 classe")])

    # ── classification ────────────────────────────────────────────────────────
    if not is_quant:
        model_key = clf_model or ""
        return html.Div(
            [_header_generic(table_data_all), _panel(model_key, "Modèle de classification")]
        )

    # ── quantification multi-classes ──────────────────────────────────────────
    clf_key = clf_model or ""
    reg_key = reg_model or ""
    return html.Div(
        [
            _header_generic(table_data_quant_multi),
            dbc.Row(
                [
                    dbc.Col(
                        _panel(clf_key, "Identification binaire"),
                        width=6,
                        style={"borderRight": "1px solid #dee2e6", "paddingRight": "12px"},
                    ),
                    dbc.Col(
                        _panel(reg_key, "Quantification multi-classes"),
                        width=6,
                        style={"paddingLeft": "12px"},
                    ),
                ],
                className="g-0",
            ),
        ]
    )


def _humanize(section: str, p: dict) -> dict:
    """Retourne un dict ordonné de paramètres lisibles pour un modèle donné."""
    out = {}

    if p.get("use_pca") and p.get("n_components") is not None:
        out["PCA"] = f"{int(p['n_components'])} composantes"
    elif "n_components" in p:
        out["PCA"] = "Désactivée"

    if section in ("rf_clf", "rf_reg", "gbdt_clf", "gbdt_reg"):
        out["Nb d'arbres"] = p.get("n_estimators", "—")
        depth = p.get("max_depth")
        out["Profondeur max"] = str(int(depth) if depth is not None else "Aucune")

    if section in ("gbdt_clf", "gbdt_reg"):
        out["Taux d'apprentissage"] = p.get("learning_rate", "—")

    if section == "gbdt_reg":
        out["Sous-échantillonnage"] = p.get("subsample", "—")

    if section == "rf_reg":
        out["Éch. min. pour diviser"] = p.get("min_samples_split", "—")
        out["Éch. min. par feuille"] = p.get("min_samples_leaf", "—")

    if section in ("svm", "svr"):
        out["Régularisation (C)"] = p.get("C", "—")
        out["Noyau RBF (γ)"] = p.get("gamma", "—")

    if section == "svr":
        out["Epsilon (ε)"] = p.get("epsilon", "—")
        out["Noyau"] = p.get("kernel", "—")

    if section == "lda":
        out["Solveur"] = p.get("solver", "—")
        out["Rétrécissement"] = p.get("shrinkage") or "Aucun"
        out["Loi a priori"] = p.get("priors_mode", "—")

    if section == "nb":
        out["Lissage (var)"] = p.get("var_smoothing", "—")
        out["Loi a priori"] = p.get("priors_mode", "—")

    if section == "cnn1d":
        out["Époques"] = p.get("epochs", "—")
        out["Taux d'apprentissage"] = p.get("learning_rate", "—")
        out["Taille de lot"] = p.get("batch_size", "—")
        out["Dispositif"] = p.get("device") or "Auto"

    if section in ("ridge", "elastic_net"):
        out["Régularisation (α)"] = p.get("alpha", "—")

    if section == "elastic_net":
        out["Ratio L1"] = p.get("l1_ratio", "—")

    if section in ("ae", "vae"):
        out["Dim. latente"] = p.get("latent_dim", "—")
        out["Couches cachées"] = str(p.get("hidden_dims", "—"))
        out["Dropout"] = p.get("dropout", "—")
        out["Époques pré-entr."] = p.get("pretrain_epochs", "—")
        out["Époques affinage"] = p.get("finetune_epochs", "—")
        out["Taille de lot"] = p.get("batch_size", "—")
        out["η encodeur"] = p.get("learning_rate_ae") or p.get("learning_rate_vae", "—")
        out["η classifieur"] = p.get("learning_rate_clf", "—")
        out["Encodeur gelé"] = "Oui" if p.get("freeze_encoder") else "Non"
        out["Dispositif"] = p.get("device") or "Auto"
        if section == "vae":
            out["Bêta (β)"] = p.get("beta", "—")

    if section == "mlp":
        out["Couches cachées"] = str(p.get("hidden_dims", "—"))
        out["Activation"] = p.get("activation", "—")
        out["Régularisation (α)"] = p.get("alpha", "—")
        out["Arrêt précoce"] = "Oui" if p.get("early_stopping") else "Non"
        if p.get("early_stopping"):
            out["Fraction validation"] = p.get("validation_fraction", "—")

    if section == "mlp_dropout":
        out["Couches cachées"] = str(p.get("hidden_dims", "—"))
        out["Dropout"] = p.get("dropout", "—")
        out["Époques"] = p.get("epochs", "—")
        out["Taille de lot"] = p.get("batch_size", "—")
        out["Dispositif"] = p.get("device") or "Auto"

    return out


def pool_training_metrics_only(result: dict) -> dict | None:
    if result is None:
        return None

    if result.get("mode") == "quantification":
        models_metrics = {}
        for substance, sub in result.get("models", {}).items():
            models_metrics[substance] = {
                "identifier": (
                    {k: v for k, v in sub["identifier"].items() if k != "model"}
                    if sub.get("identifier") is not None
                    else None
                ),
                "quantifier": (
                    {k: v for k, v in sub["quantifier"].items() if k != "model"}
                    if sub.get("quantifier") is not None
                    else None
                ),
            }
        return {
            "models": models_metrics,
            "model_name": result["model_name"],
            "id_model_name": result.get("id_model_name"),
            "mode": "quantification",
            "meta": result["meta"],
        }
    else:
        return {
            "metrics": result["metrics"],
            "model_name": result["model_name"],
            "mode": "classification",
            "meta": result["meta"],
        }
