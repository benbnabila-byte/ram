# ui/components/ai/metrics_card.py
from __future__ import annotations

import dash_bootstrap_components as dbc
import numpy as np
import plotly.graph_objects as go
from dash import dcc, html


def render_metrics_card(
    result: dict | None,
    ID_CLF_VIEW_SELECT: str,
    ID_CLF_VIEW_CONTENT: str,
    ID_QUANT_SELECT: str,
    ID_QUANT_CONTENT: str,
    header_extra=None,
) -> dbc.Card:
    if result is None:
        return _empty_card()
    if result.get("mode") == "quantification":
        return _quantification_card(result, ID_QUANT_SELECT, ID_QUANT_CONTENT, header_extra)
    return _classification_card(result, ID_CLF_VIEW_SELECT, ID_CLF_VIEW_CONTENT, header_extra)


def _empty_card() -> dbc.Card:
    return dbc.Card(
        [
            dbc.CardHeader(html.H4("Évaluation du modèle", className="mb-0")),
            dbc.CardBody(
                html.Div(
                    "Aucun modèle entraîné. Configurez et lancez l'entraînement.",
                    className="text-muted",
                    style={"padding": "20px", "textAlign": "center"},
                )
            ),
        ],
        style={"height": "70vh", "overflow": "auto"},
        className="mb-3",
    )


def _classification_card(
    result: dict, ID_CLF_VIEW_SELECT: str, ID_CLF_VIEW_CONTENT: str, header_extra=None
) -> dbc.Card:
    m = result["metrics"]
    name = result["model_name"]

    options = [
        {"label": "Résumé", "value": "summary"},
        {"label": "Confusion brute", "value": "cm_raw"},
        {"label": "Confusion normalisée", "value": "cm_norm"},
        {"label": "Rapport par classe", "value": "report"},
    ]

    body = html.Div(
        [
            dbc.Select(
                id=ID_CLF_VIEW_SELECT,
                options=options,
                value="summary",
                className="mb-3",
            ),
            html.Div(id=ID_CLF_VIEW_CONTENT, children=_clf_summary(m, name)),
        ]
    )

    return dbc.Card(
        [
            dbc.CardHeader(
                html.Div(
                    [
                        html.H4("Évaluation du modèle (classification)", className="mb-0"),
                        header_extra,
                    ],
                    className="d-flex align-items-center gap-2",
                ),
                className="mb-0",
            ),
            dbc.CardBody(body),
        ],
        style={"height": "70vh", "overflow": "auto"},
        className="mb-3",
    )


def _quantification_card(
    result: dict, ID_QUANT_SELECT: str, ID_QUANT_CONTENT: str, header_extra=None
) -> dbc.Card:
    models_by_sub = result["models"]
    id_name = result.get("id_model_name", "svm")
    substances = result["meta"]["substances"]

    tabs = []
    for substance in substances:
        sub = models_by_sub.get(substance, {})
        id_res = sub.get("identifier")
        reg_res = sub.get("quantifier")

        has_id = id_res is not None and bool(id_res.get("metrics"))
        has_reg = reg_res is not None

        options = []
        if has_id:
            options.append({"label": "Identification binaire", "value": "id"})
        if has_reg:
            options += [
                {"label": "Résumé régression", "value": "reg_summary"},
                {"label": "Parity plot", "value": "parity"},
                {"label": "Résidus", "value": "residuals"},
            ]

        default_view = options[0]["value"] if options else "reg_summary"

        tab_content = html.Div(
            [
                dbc.Select(
                    id={"type": ID_QUANT_SELECT, "substance": substance},
                    options=options,
                    value=default_view,
                    className="mb-3",
                ),
                html.Div(
                    id={"type": ID_QUANT_CONTENT, "substance": substance},
                    children=(
                        _id_panel(id_res, substance, id_name)
                        if has_id
                        else (
                            _reg_summary_panel(reg_res, substance, id_name)
                            if has_reg
                            else html.Div("Aucun résultat disponible.", className="text-muted")
                        )
                    ),
                ),
            ]
        )

        tabs.append(dbc.Tab(tab_content, label=substance, tab_id=substance))

    first = substances[0] if substances else None

    body = (
        dbc.Tabs(tabs, active_tab=first)
        if tabs
        else html.Div("Aucune substance détectée.", className="text-muted")
    )

    return dbc.Card(
        [
            dbc.CardHeader(
                html.Div(
                    [
                        html.H4("Évaluation du modèle (quantification)", className="mb-0"),
                        header_extra,
                    ],
                    className="d-flex align-items-center gap-2",
                ),
                className="mb-0",
            ),
            dbc.CardBody(body),
        ],
        style={"height": "70vh", "overflow": "auto"},
        className="mb-3",
    )


# ─────────────────────────────────────────────────────────────────────────────
# Vues classification
# ─────────────────────────────────────────────────────────────────────────────


def _clf_summary(m: dict, model_name: str) -> html.Div:
    rows = [
        ("Modèle", model_name),
        ("Accuracy", f"{m['accuracy']:.4f}"),
        ("Précision (macro)", f"{m['precision_macro']:.4f}"),
        ("Rappel (macro)", f"{m['recall_macro']:.4f}"),
        ("F1-score (macro)", f"{m['f1_macro']:.4f}"),
    ]
    for k in (1, 3, 5):
        val = m.get(f"top{k}_accuracy")
        if val is not None:
            rows.append((f"Top-{k} accuracy", f"{val:.4f}"))
    return html.Div(
        [
            html.H6("Métriques globales", className="mt-1 mb-2"),
            dbc.Table(
                [html.Tbody([html.Tr([html.Td(html.B(lbl)), html.Td(v)]) for lbl, v in rows])],
                bordered=True,
                size="sm",
                striped=True,
            ),
        ]
    )


def _clf_confusion(m: dict, normalized: bool) -> html.Div:
    labels = m["labels"]
    cm = np.array(m["confusion_matrix_norm" if normalized else "confusion_matrix"])
    fmt = ".2f" if normalized else "d"
    fig = go.Figure(
        go.Heatmap(
            z=cm,
            x=labels,
            y=labels,
            colorscale="Magma" if normalized else "Viridis",
            text=[[f"{v:{fmt}}" for v in row] for row in cm.tolist()],
            texttemplate="%{text}",
            showscale=True,
        )
    )
    fig.update_layout(
        xaxis_title="Prédit",
        yaxis_title="Vrai",
        yaxis_autorange="reversed",
        height=380,
        margin=dict(l=10, r=10, t=20, b=10),
    )
    return html.Div(
        dcc.Graph(
            figure=fig,
            config={
                "displayModeBar": True,
                "displaylogo": False,
                "modeBarButtonsToRemove": ["select2d", "lasso2d"],
                "toImageButtonOptions": {"scale": 2},
            },
        )
    )


def _clf_report(m: dict) -> html.Div:
    report = m.get("report", {})
    labels = m["labels"]
    header = html.Thead(
        html.Tr(
            [
                html.Th("Classe"),
                html.Th("Précision"),
                html.Th("Rappel"),
                html.Th("F1"),
                html.Th("Support"),
            ]
        )
    )
    rows = [
        html.Tr(
            [
                html.Td(str(lbl)),
                html.Td(f"{report.get(str(lbl), {}).get('precision', 0):.3f}"),
                html.Td(f"{report.get(str(lbl), {}).get('recall', 0):.3f}"),
                html.Td(f"{report.get(str(lbl), {}).get('f1-score', 0):.3f}"),
                html.Td(str(int(report.get(str(lbl), {}).get("support", 0)))),
            ]
        )
        for lbl in labels
    ]
    macro = report.get("macro avg", {})
    rows.append(
        html.Tr(
            [
                html.Td(html.B("macro avg")),
                html.Td(f"{macro.get('precision', 0):.3f}"),
                html.Td(f"{macro.get('recall', 0):.3f}"),
                html.Td(f"{macro.get('f1-score', 0):.3f}"),
                html.Td(""),
            ],
            style={"borderTop": "2px solid #dee2e6"},
        )
    )
    return html.Div(
        dbc.Table([header, html.Tbody(rows)], bordered=True, size="sm", striped=True, hover=True),
        style={"overflowX": "auto"},
    )


def render_clf_view(view: str, m: dict, model_name: str) -> html.Div:
    """Appelable depuis un callback externe qui a accès aux métriques."""
    if view == "summary":
        return _clf_summary(m, model_name)
    if view == "cm_raw":
        return _clf_confusion(m, normalized=False)
    if view == "cm_norm":
        return _clf_confusion(m, normalized=True)
    if view == "report":
        return _clf_report(m)
    return html.Div("Vue inconnue.", className="text-muted")


# ─────────────────────────────────────────────────────────────────────────────
# Vues quantification
# ─────────────────────────────────────────────────────────────────────────────


def _id_panel(id_res: dict | None, substance: str, id_model_name: str) -> html.Div:
    if id_res is None or not id_res.get("metrics"):
        return html.Div("Résultats d'identification non disponibles.", className="text-muted p-2")

    m = id_res["metrics"]
    rows = [
        ("Modèle", id_model_name),
        ("Substance", substance),
        ("Accuracy", f"{m['accuracy']:.4f}"),
        ("Précision (macro)", f"{m['precision_macro']:.4f}"),
        ("Rappel (macro)", f"{m['recall_macro']:.4f}"),
        ("F1-score (macro)", f"{m['f1_macro']:.4f}"),
        ("Train", str(id_res["n_train"])),
        ("Test", str(id_res["n_test"])),
    ]

    cm = np.array(m["confusion_matrix"])
    cm_norm = np.array(m["confusion_matrix_norm"])
    labels = [str(lbl) for lbl in m["labels"]]

    text = [
        [f"{cm_norm[i][j]:.2f}\n(n={cm[i][j]})" for j in range(len(labels))]
        for i in range(len(labels))
    ]
    fig = go.Figure(
        go.Heatmap(
            z=cm_norm,
            x=labels,
            y=labels,
            colorscale="Blues",
            text=text,
            texttemplate="%{text}",
            showscale=False,
        )
    )
    fig.update_layout(
        xaxis_title="Prédit (0=absent, 1=présent)",
        yaxis_title="Vrai",
        yaxis_autorange="reversed",
        height=220,
        margin=dict(l=10, r=10, t=10, b=10),
    )

    return html.Div(
        [
            dbc.Table(
                [html.Tbody([html.Tr([html.Td(html.B(lbl)), html.Td(v)]) for lbl, v in rows])],
                bordered=True,
                size="sm",
                striped=True,
                className="mb-2",
            ),
            dcc.Graph(
                figure=fig,
                config={
                    "displayModeBar": True,
                    "displaylogo": False,
                    "modeBarButtonsToRemove": ["select2d", "lasso2d"],
                    "toImageButtonOptions": {"scale": 2},
                },
            ),
        ]
    )


def _reg_summary_panel(reg_res: dict, substance: str, reg_model_name: str) -> html.Div:
    m = reg_res["metrics"]
    rmse_pct_str = f"{m['rmse_pct']:.2f}" if not np.isnan(m["rmse_pct"]) else "N/A"
    rows = [
        ("Modèle", reg_model_name),
        ("Substance", substance),
        ("MAE (g/L)", f"{m['mae']:.4f}"),
        ("RMSE (g/L)", f"{m['rmse']:.4f}"),
        ("RMSE (%)", rmse_pct_str),
        ("R²", f"{m['r2']:.4f}"),
        ("Train", str(reg_res["n_train"])),
        ("Test", str(reg_res["n_test"])),
    ]
    return html.Div(
        [
            dbc.Table(
                [html.Tbody([html.Tr([html.Td(html.B(lbl)), html.Td(v)]) for lbl, v in rows])],
                bordered=True,
                size="sm",
                striped=True,
            ),
        ]
    )


def _parity_panel(m: dict) -> html.Div:
    y_true = np.array(m["y_true"])
    y_pred = np.array(m["y_pred"])
    mn, mx = float(y_true.min()), float(y_true.max())
    margin = (mx - mn) * 0.05
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=y_true,
            y=y_pred,
            mode="markers",
            marker=dict(color="#2E86AB", size=7, opacity=0.7, line=dict(color="white", width=0.5)),
            name="Échantillons",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[mn - margin, mx + margin],
            y=[mn - margin, mx + margin],
            mode="lines",
            line=dict(color="black", dash="dash", width=1.5),
            name="Identité",
        )
    )
    fig.update_layout(
        xaxis_title="Concentration vraie (g/L)",
        yaxis_title="Concentration prédite (g/L)",
        title=dict(text=f"Parity plot  |  R² = {m['r2']:.3f}", x=0.5),
        height=360,
        margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(x=0.02, y=0.98),
    )
    return html.Div(
        dcc.Graph(
            figure=fig,
            config={
                "displayModeBar": True,
                "displaylogo": False,
                "modeBarButtonsToRemove": ["select2d", "lasso2d"],
                "toImageButtonOptions": {"scale": 2},
            },
        )
    )


def _residuals_panel(m: dict) -> html.Div:
    y_true = np.array(m["y_true"])
    y_pred = np.array(m["y_pred"])
    dr = float(y_true.max() - y_true.min())
    if dr > 0:
        res = (y_pred - y_true) / dr * 100
        mae_r = m["mae"] / dr * 100
        y_lbl = "Résidu [%]"
    else:
        res = y_pred - y_true
        mae_r = m["mae"]
        y_lbl = "Résidu [g/L]"
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=y_true,
            y=res,
            mode="markers",
            marker=dict(color="#A23B72", size=7, opacity=0.7, line=dict(color="white", width=0.5)),
        )
    )
    fig.add_hline(y=0, line_dash="dash", line_color="black", opacity=0.5)
    fig.add_hline(
        y=mae_r,
        line_dash="dot",
        line_color="red",
        opacity=0.5,
        annotation_text=f"+MAE ({mae_r:.2f}%)",
        annotation_position="top right",
    )
    fig.add_hline(
        y=-mae_r,
        line_dash="dot",
        line_color="red",
        opacity=0.5,
        annotation_text=f"-MAE ({mae_r:.2f}%)",
        annotation_position="bottom right",
    )
    fig.update_layout(
        xaxis_title="Concentration vraie (g/L)",
        yaxis_title=y_lbl,
        title=dict(text=f"Résidus  |  RMSE = {m['rmse_pct']:.2f}%", x=0.5),
        height=360,
        margin=dict(l=10, r=10, t=40, b=10),
    )
    return html.Div(
        dcc.Graph(
            figure=fig,
            config={
                "displayModeBar": True,
                "displaylogo": False,
                "modeBarButtonsToRemove": ["select2d", "lasso2d"],
                "toImageButtonOptions": {"scale": 2},
            },
        )
    )


def render_quant_view(
    view: str,
    substance: str,
    sub_result: dict,
    clf_model_name: str,
    reg_model_name: str,
) -> html.Div:
    """Appelable depuis un callback externe qui a accès aux métriques."""
    id_res = sub_result.get("identifier")
    reg_res = sub_result.get("quantifier")

    if view == "id":
        return _id_panel(id_res, substance, clf_model_name)
    if view == "reg_summary":
        return (
            _reg_summary_panel(reg_res, substance, reg_model_name)
            if reg_res
            else html.Div("Données insuffisantes.", className="text-muted")
        )
    if view == "parity":
        return (
            _parity_panel(reg_res["metrics"])
            if reg_res
            else html.Div("Données insuffisantes.", className="text-muted")
        )
    if view == "residuals":
        return (
            _residuals_panel(reg_res["metrics"])
            if reg_res
            else html.Div("Données insuffisantes.", className="text-muted")
        )
    return html.Div("Vue inconnue.", className="text-muted")
