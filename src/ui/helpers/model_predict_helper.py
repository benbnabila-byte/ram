from __future__ import annotations

from collections import Counter

import dash_bootstrap_components as dbc
import numpy as np
from dash import html
from dash.dash_table import DataTable

from ui.helpers.model_helper import decode_label, identify_substance
from ui.ids.analysis_predict_ids import ID_DETAIL_TABLE_ANALYSIS_PREDICT
from ui.state import analysis_preproc_cache, analysis_preproc_manager, training_cache

_DEFAULT_CLF_THRESHOLD = 65
_DEFAULT_SIGMA_THRESHOLD = 25


# =============================================================================
# Console log
# =============================================================================


class _LogCapture:
    """Capture stdout/stderr durant la prédiction."""

    def __init__(self, cb):
        self._cb = cb

    def write(self, msg):
        if msg.strip():
            self._cb(msg.rstrip())

    def flush(self):
        pass


def render_log_console(lines: list[str]) -> html.Div:
    """Rendu d'une console compacte style terminal."""
    if not lines:
        return html.Div()

    def _line_color(line: str) -> str:
        ll = line.lower()
        if "[erreur]" in ll or "error" in ll or "traceback" in ll:
            return "#ff6b6b"
        if "[warning]" in ll or "warn" in ll:
            return "#ffd166"
        return "#a8d8a8"

    return html.Div(
        html.Pre(
            [html.Span(line + "\n", style={"color": _line_color(line)}) for line in lines],
            style={
                "margin": "0",
                "fontSize": "0.72rem",
                "fontFamily": "monospace",
                "whiteSpace": "pre-wrap",
                "wordBreak": "break-all",
            },
        ),
        style={
            "backgroundColor": "#1e1e1e",
            "borderRadius": "6px",
            "padding": "10px 12px",
            "maxHeight": "160px",
            "overflowY": "auto",
            "marginTop": "10px",
        },
    )


# =============================================================================
# Renderers — résultat détail
# =============================================================================


def render_clf_result(prediction: dict) -> html.Div:
    confidence_pct = round((prediction.get("confiance") or 0) * 100, 1)
    color = "success" if confidence_pct >= 80 else "warning" if confidence_pct >= 50 else "danger"
    rejected = prediction.get("rejected", False)

    return html.Div(
        [
            html.Div(
                [
                    html.Span("Classe prédite", className="text-muted small"),
                    html.Div(
                        [
                            html.H4(
                                prediction.get("classe_predite", "—"),
                                className="mb-0 mt-1 d-inline me-2",
                            ),
                            (
                                dbc.Badge("Rejeté", color="danger", className="align-middle")
                                if rejected
                                else None
                            ),
                        ]
                    ),
                ],
                className="mb-3",
            ),
            html.Div(
                [
                    html.Span("Confiance", className="text-muted small d-block mb-1"),
                    dbc.Progress(
                        value=confidence_pct,
                        label=f"{confidence_pct} %",
                        color=color,
                        style={"height": "22px", "fontSize": "0.85rem"},
                    ),
                ]
            ),
        ]
    )


def render_quant_result(prediction: dict) -> html.Div:
    rejected = prediction.get("rejected", False)

    def _species_block(espece, concentration, confiance):
        if espece is None:
            return None
        conc_str = f"{concentration:.4f} g/L" if concentration is not None else "—"
        conf_str = f"± {confiance:.4f} g/L" if confiance is not None else "Non disponible"
        if concentration and confiance:
            sigma_rel = abs(confiance / concentration) * 100
            sigma_color = "text-danger" if sigma_rel > _DEFAULT_SIGMA_THRESHOLD else "text-muted"
            conf_str += f"  ({sigma_rel:.1f} %)"
        else:
            sigma_color = "text-muted"

        return html.Div(
            [
                dbc.Row(
                    [
                        dbc.Col(html.Span("Espèce", className="text-muted small"), width=5),
                        dbc.Col(html.Strong(espece), width=7),
                    ],
                    className="mb-1",
                ),
                dbc.Row(
                    [
                        dbc.Col(html.Span("Concentration", className="text-muted small"), width=5),
                        dbc.Col(html.Span(conc_str), width=7),
                    ],
                    className="mb-1",
                ),
                dbc.Row(
                    [
                        dbc.Col(
                            html.Span("Intervalle (±1σ)", className="text-muted small"), width=5
                        ),
                        dbc.Col(html.Span(conf_str, className=sigma_color), width=7),
                    ]
                ),
            ],
            className="mb-3",
        )

    substances = prediction.get("substances", [])
    blocks = []
    for i, esp in enumerate(substances):
        if i > 0:
            blocks.append(html.Hr(className="my-2"))
        blocks.append(
            _species_block(
                esp,
                prediction.get(f"concentration_{i + 1}"),
                prediction.get(f"confiance_{i + 1}"),
            )
        )

    children = [b for b in blocks if b is not None]
    if rejected:
        children.insert(0, dbc.Badge("Rejeté", color="danger", className="mb-2"))

    return html.Div(children)


def render_meta_panel(item: dict) -> html.Div:
    rows = [
        ("Nom", item.get("name", "—")),
        ("Dataset", item.get("dataset", "—")),
        ("Source", item.get("source", "—")),
        ("Puissance laser", f"{item['laser_power_mW']} mW" if item.get("laser_power_mW") else "—"),
        ("Intégration", f"{item['integration_ms']} ms" if item.get("integration_ms") else "—"),
        ("Mode d'acquisition", item.get("acquisition_mode") or "—"),
        ("Répétitions", str(item.get("n_repetitions", "—"))),
    ]
    return html.Div(
        [
            dbc.Row(
                [
                    dbc.Col(html.Span(label, className="text-muted small"), width=5),
                    dbc.Col(html.Span(value, className="small"), width=7),
                ],
                className="mb-1",
            )
            for label, value in rows
        ]
    )


# =============================================================================
# Threshold / rejection logic
# =============================================================================


def apply_threshold(predictions: list[dict], threshold: float, task: str) -> list[dict]:
    """
    Marque chaque prédiction comme rejetée selon le seuil.
    - Classification : rejeté si confiance * 100 < threshold
    - Quantification : rejeté si max(std / |concentration|) * 100 > threshold
    """
    result = []
    for p in predictions:
        p = dict(p)
        if task == "classification":
            conf = p.get("confiance")
            p["rejected"] = (conf is None) or (conf * 100 < threshold)
        else:
            sigma_rels = []
            for i, esp in enumerate(p.get("substances", [])):
                conc = p.get(f"concentration_{i + 1}")
                std = p.get(f"confiance_{i + 1}")
                if esp and conc is not None and std is not None and abs(conc) > 1e-9:
                    sigma_rels.append(abs(std / conc) * 100)
            p["rejected"] = max(sigma_rels) > threshold if sigma_rels else False
        result.append(p)
    return result


# =============================================================================
# Summary builders
# =============================================================================


def _stat_badge(value: str, label: str, color: str) -> html.Div:
    return html.Div(
        [
            html.Div(value, className=f"fw-bold text-{color}", style={"fontSize": "1rem"}),
            html.Div(label, className="text-muted", style={"fontSize": "0.7rem"}),
        ],
        className="text-center border rounded p-1",
    )


def build_clf_summary(predictions: list[dict]) -> html.Div:
    accepted = [p for p in predictions if not p.get("rejected", False)]
    n_rejected = len(predictions) - len(accepted)

    if not accepted:
        return html.Div("Aucun spectre accepté avec ce seuil.", className="text-muted small mb-0")

    classes = [p.get("classe_predite", "—") for p in accepted]
    confidences = [p["confiance"] for p in accepted if p.get("confiance") is not None]
    counts = Counter(classes)

    conf_by_class: dict[str, list[float]] = {}
    for p in accepted:
        c = p.get("classe_predite", "—")
        v = p.get("confiance")
        if v is not None:
            conf_by_class.setdefault(c, []).append(v)

    class_rows = [
        {
            "Classe": cls,
            "Nb spectres": counts[cls],
            "Confiance moy.": (
                f"{np.mean(conf_by_class[cls]):.1%}" if cls in conf_by_class else "—"
            ),
        }
        for cls in sorted(counts)
    ]

    low_conf = sum(1 for v in confidences if v < 0.50)
    mid_conf = sum(1 for v in confidences if 0.50 <= v < 0.80)
    high_conf = sum(1 for v in confidences if v >= 0.80)
    mean_conf = np.mean(confidences) if confidences else None

    return html.Div(
        [
            dbc.Alert(
                f"{n_rejected} spectre(s) rejeté(s) exclu(s) des statistiques.",
                color="warning",
                className="py-1 px-2 mb-2 small",
                is_open=n_rejected > 0,
            ),
            DataTable(  # type: ignore[operator]
                data=class_rows,
                columns=(
                    [{"name": c, "id": c} for c in class_rows[0].keys()] if class_rows else []
                ),
                style_table={"overflowX": "auto", "marginBottom": "12px"},
                style_cell={"fontSize": "0.8rem", "padding": "4px 8px", "textAlign": "left"},
                style_header={"fontWeight": "bold", "backgroundColor": "#f8f9fa"},
            ),
            html.Span("Confiance globale (acceptés)", className="text-muted small d-block mb-2"),
            dbc.Row(
                [
                    dbc.Col(
                        _stat_badge(f"{mean_conf:.1%}" if mean_conf else "—", "Moyenne", "primary"),
                        width=3,
                    ),
                    dbc.Col(_stat_badge(str(high_conf), "≥ 80 %", "success"), width=3),
                    dbc.Col(_stat_badge(str(mid_conf), "50–80 %", "warning"), width=3),
                    dbc.Col(_stat_badge(str(low_conf), "< 50 %", "danger"), width=3),
                ],
                className="g-1",
            ),
        ]
    )


def build_quant_summary(predictions: list[dict]) -> html.Div:
    accepted = [p for p in predictions if not p.get("rejected", False)]
    n_rejected = len(predictions) - len(accepted)

    if not accepted:
        return html.Div("Aucun spectre accepté avec ce seuil.", className="text-muted small mb-0")

    species: dict[str, list[float]] = {}
    for p in accepted:
        for i, esp in enumerate(p.get("substances", [])):
            conc = p.get(f"concentration_{i + 1}")
            if esp and conc is not None:
                species.setdefault(esp, []).append(float(conc))

    if not species:
        return html.Div(
            "Aucune substance détectée dans les spectres acceptés.",
            className="text-muted small mb-0",
        )

    species_rows = []
    for esp, concs in sorted(species.items()):
        arr = np.array(concs)
        species_rows.append(
            {
                "Espèce": esp,
                "Détectée": len(concs),
                "Absente": len(accepted) - len(concs),
                "Moy. (g/L)": f"{arr.mean():.4f}",
                "Std (g/L)": f"{arr.std():.4f}",
                "Min (g/L)": f"{arr.min():.4f}",
                "Max (g/L)": f"{arr.max():.4f}",
            }
        )

    return html.Div(
        [
            dbc.Alert(
                f"{n_rejected} spectre(s) rejeté(s) exclu(s) des statistiques.",
                color="warning",
                className="py-1 px-2 mb-2 small",
                is_open=n_rejected > 0,
            ),
            DataTable(  # type: ignore[operator]
                data=species_rows,
                columns=[{"name": c, "id": c} for c in species_rows[0].keys()],
                style_table={"overflowX": "auto"},
                style_cell={"fontSize": "0.8rem", "padding": "4px 8px", "textAlign": "left"},
                style_header={"fontWeight": "bold", "backgroundColor": "#f8f9fa"},
            ),
        ]
    )


def build_detail_table(predictions: list[dict], hide_rejected: bool):
    task = predictions[0]["task"] if predictions else "classification"

    if task == "classification":
        rows = []
        for p in predictions:
            if hide_rejected and p.get("rejected", False):
                continue
            rows.append(
                {
                    "uid": p["uid"],
                    "Spectre": p["name"],
                    "Classe": p.get("classe_predite", "—"),
                    "Confiance": (
                        f"{p['confiance']:.1%}" if p.get("confiance") is not None else "—"
                    ),
                    "_rejected": p.get("rejected", False),
                }
            )
        columns = [
            {"name": "Spectre", "id": "Spectre"},
            {"name": "Classe", "id": "Classe"},
            {"name": "Confiance", "id": "Confiance"},
            {"name": "uid", "id": "uid"},
        ]
    else:
        max_substances = max((len(p.get("substances", [])) for p in predictions), default=0)
        rows = []
        for p in predictions:
            if hide_rejected and p.get("rejected", False):
                continue
            row = {"uid": p["uid"], "Spectre": p["name"], "_rejected": p.get("rejected", False)}
            for i in range(max_substances):
                subs = p.get("substances", [])
                esp = subs[i] if i < len(subs) else None
                conc = p.get(f"concentration_{i + 1}")
                row[f"Espèce {i + 1}"] = esp or "—"
                row[f"Conc. {i + 1}"] = f"{conc:.4f}" if conc is not None else "—"
            rows.append(row)

        columns = [{"name": "Spectre", "id": "Spectre"}]
        for i in range(max_substances):
            columns.append({"name": f"Espèce {i + 1}", "id": f"Espèce {i + 1}"})
            columns.append({"name": f"Conc. {i + 1}", "id": f"Conc. {i + 1}"})
        columns.append({"name": "uid", "id": "uid"})

    return DataTable(  # type: ignore[operator]
        id=ID_DETAIL_TABLE_ANALYSIS_PREDICT,
        data=rows,
        columns=columns,
        filter_action="native",
        sort_action="native",
        page_size=12,
        active_cell=None,
        style_table={"overflowX": "auto"},
        style_cell={
            "fontSize": "0.8rem",
            "padding": "4px 8px",
            "textAlign": "left",
            "maxWidth": "180px",
            "overflow": "hidden",
            "textOverflow": "ellipsis",
            "whiteSpace": "normal",
        },
        style_header={"fontWeight": "bold", "backgroundColor": "#f8f9fa"},
        style_header_conditional=[
            {"if": {"column_id": "uid"}, "display": "none"},
        ],
        style_data_conditional=[
            {
                "if": {"state": "active"},
                "backgroundColor": "#e8f0fe",
                "border": "1px solid #2c7be5",
            },
            {
                "if": {"filter_query": "{_rejected} = true"},
                "color": "#adb5bd",
                "fontStyle": "italic",
            },
        ],
    )


# =============================================================================
# Prediction core (non-callback logic)
# =============================================================================


def build_X_matrix(rows: list[dict], data_type: str) -> np.ndarray | None:
    column_map = {
        "raw": "y_raw",
        "preprocessed": "y_preprocessed",
        "features": "peak_features_agg",
    }
    col = column_map.get(data_type, "y_preprocessed")

    vectors = []
    for row in rows:
        val = row.get(col)
        if val is None:
            return None
        if data_type == "features" and isinstance(val, dict):
            vec = np.array(
                [v for v in val.values() if isinstance(v, (int, float))], dtype=np.float64
            )
        else:
            vec = np.asarray(val, dtype=np.float64).ravel()
        vectors.append(vec)

    return np.vstack(vectors)


def get_spectrum_xy(row: dict) -> tuple[list, list]:
    y_col = next((c for c in ("y_preprocessed", "y_raw") if row.get(c) is not None), None)
    y = list(row[y_col]) if y_col else []
    if row.get("x_preprocessed") is not None:
        x = list(row["x_preprocessed"])
    elif row.get("x_raw") is not None:
        x = list(row["x_raw"])
    else:
        x = list(range(len(y)))
    return x, y


def predict_classification(model_clf, X_all: np.ndarray, classes: list[str]) -> list[dict]:
    labels_raw = model_clf.predict(X_all)
    probas = model_clf.predict_proba(X_all) if hasattr(model_clf, "predict_proba") else None

    results = []
    for i, label_raw in enumerate(labels_raw):
        confiance = float(np.max(probas[i])) if probas is not None else None
        classe_predite = decode_label(model_clf, label_raw, classes)
        results.append(
            {"task": "classification", "classe_predite": classe_predite, "confiance": confiance}
        )
    return results


def predict_quantification(
    model_clf_by_substance: dict,
    model_reg_by_substance: dict | None,
    substances: list[str],
    X_all: np.ndarray,
    quantification_1classe: bool = False,
) -> list[dict]:
    n = X_all.shape[0]
    substance_results = []

    for substance in substances:
        if quantification_1classe:
            # Pas d'identification binaire — tous les spectres sont considérés présents
            presence_arr = np.ones(n, dtype=int)
        else:
            id_model = model_clf_by_substance.get(substance)
            if id_model is None:
                continue
            presence_arr, _ = identify_substance(id_model, X_all)

        conc_arr = np.full(n, None, dtype=object)
        std_arr = np.full(n, None, dtype=object)

        reg_model = (model_reg_by_substance or {}).get(substance)
        if reg_model is not None:
            present_mask = presence_arr == 1
            if present_mask.any():
                conc_preds = reg_model.predict(X_all[present_mask])
                conc_arr[present_mask] = conc_preds

        substance_results.append((substance, presence_arr, conc_arr, std_arr))

    predictions = []
    for i in range(n):
        detected = [
            (sub, conc_arr[i], std_arr[i])
            for sub, presence_arr, conc_arr, std_arr in substance_results
            if presence_arr[i] == 1
        ]
        pred: dict = {"task": "quantification", "substances": []}
        for j, (esp, conc, std) in enumerate(detected):
            pred["substances"].append(esp)
            pred[f"concentration_{j + 1}"] = float(conc) if conc is not None else None
            pred[f"confiance_{j + 1}"] = float(std) if std is not None else None
        predictions.append(pred)

    return predictions


def run_prediction_core(model_key: str, log_lines: list[str]) -> tuple | None:
    """
    Cœur de la prédiction — séparé du callback.
    Retourne (predictions, mode) ou None en cas d'échec.
    """

    def _log(msg: str):
        log_lines.append(msg)

    meta_entry = training_cache.load_meta_by_key(model_key)
    models_pkl = training_cache.load_model_by_key(model_key)

    if not isinstance(meta_entry, dict):
        _log("[ERREUR] Impossible de charger les métadonnées du modèle.")
        return None
    if not isinstance(models_pkl, dict):
        _log("[ERREUR] Impossible de charger les objets modèles (.pkl).")
        return None

    metrics_meta = meta_entry.get("metrics", {})
    mode = metrics_meta.get("mode", "classification")
    ai_meta = metrics_meta.get("meta", {})
    classes = ai_meta.get("classes", [])
    substances = ai_meta.get("substances", [])
    data_type = ai_meta.get("data_type", "preprocessed")
    model_type = meta_entry.get("ai_config", {}).get("model_type", "classification")
    is_1classe = model_type == "quantification_1classe"

    model_clf = models_pkl.get("model_clf")
    model_reg = models_pkl.get("model_reg")

    # Pour quantification_1classe, model_clf peut être None — c'est normal
    if model_clf is None and not is_1classe:
        _log("[ERREUR] Objet modèle introuvable dans le fichier .pkl.")
        return None

    # Pour quantification_1classe, vérifier que model_reg est présent
    if is_1classe and (model_reg is None or not any(v is not None for v in model_reg.values())):
        _log("[ERREUR] Modèle de régression introuvable dans le fichier .pkl.")
        return None

    items = analysis_preproc_manager.table_data or []
    if not items:
        _log("[ERREUR] Aucun spectre chargé dans le gestionnaire d'analyse.")
        return None

    df = analysis_preproc_cache.load_batch(
        items=items,
        config_by_dataset=analysis_preproc_manager.config_by_dataset,
    )
    if df is None or df.empty:
        _log("[ERREUR] Cache de prétraitement vide ou incomplet.")
        _log("         Relancez le prétraitement avant d'effectuer une prédiction.")
        return None

    rows = df.to_dict("records")
    uid_to_row = {r["uid"]: r for r in rows}

    valid_items = [item for item in items if item["uid"] in uid_to_row]
    n_skipped = len(items) - len(valid_items)
    if n_skipped > 0:
        _log(f"[WARNING] {n_skipped} spectre(s) absents du cache ignorés.")
    if not valid_items:
        _log("[ERREUR] Aucun spectre valide après vérification du cache.")
        return None

    aligned_rows = [uid_to_row[item["uid"]] for item in valid_items]

    X_all = build_X_matrix(aligned_rows, data_type)
    if X_all is None:
        _log(f"[ERREUR] Colonne '{data_type}' introuvable dans le cache prétraité.")
        _log("         Vérifiez que le prétraitement a été lancé avec les bons paramètres.")
        return None

    _MODE_LABELS = {
        "classification": "Classification",
        "quantification": "Quantification multi-classes",
        "quantification_1classe": "Quantification 1 classe",
    }
    _DATA_TYPE_LABELS = {
        "raw": "Spectres bruts",
        "preprocessed": "Spectres prétraités",
        "features": "Caractéristiques des pics",
    }

    _log(
        f"Prédiction sur {len(valid_items)} spectre(s) — {_MODE_LABELS.get(model_type, model_type)} — {_DATA_TYPE_LABELS.get(data_type, data_type)}"
    )

    if mode == "classification":
        pred_list = predict_classification(model_clf, X_all, classes)
    else:
        pred_list = predict_quantification(
            model_clf_by_substance=model_clf if isinstance(model_clf, dict) else {},
            model_reg_by_substance=model_reg,
            substances=substances,
            X_all=X_all,
            quantification_1classe=is_1classe,
        )

    predictions = []
    for item, pred in zip(valid_items, pred_list):
        pred.update(
            {
                "uid": item["uid"],
                "name": item.get("name", item["uid"]),
                "meta": {
                    "name": item.get("name", "—"),
                    "dataset": item.get("dataset", "—"),
                    "source": item.get("source", "—"),
                    "laser_power_mW": item.get("laser_power_mW"),
                    "integration_ms": item.get("integration_ms"),
                    "acquisition_mode": item.get("acquisition_mode"),
                    "n_repetitions": item.get("n_repetitions", "—"),
                },
            }
        )
        predictions.append(pred)

    _log(f"Prédiction terminée — {len(predictions)} résultat(s).")
    return predictions, mode
