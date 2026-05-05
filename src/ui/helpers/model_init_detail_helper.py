from __future__ import annotations

from datetime import datetime

import dash_bootstrap_components as dbc
from dash import html

from ui.components.ai.metrics_card import render_metrics_card
from ui.components.init.badges import (
    classification_badge,
    data_badge,
    quant_1_class_badge,
    quant_multi_class_badge,
    state_badge,
)
from ui.helpers.preproc_helper import build_config_summary as build_preproc_summary
from ui.helpers.training_helper import _ALL_MODEL_LABELS, _DATA_TYPE_LABELS, _humanize

# =============================================================================
# Detail panel — top-level assembler
# =============================================================================


def build_detail_panel(meta: dict, locked: bool, ids: dict) -> html.Div:
    """
    Assemble le panneau complet de détail : header + 4 onglets.

    ids doit contenir :
        clf_select, clf_content, quant_select, quant_content
    """
    return html.Div(
        [
            _detail_header(meta, locked),
            _detail_tabs(meta, ids),
        ]
    )


# =============================================================================
# Header (badge mode + date + icône verrou)
# =============================================================================


def _detail_header(meta: dict, locked: bool) -> html.Div:
    metrics = meta.get("metrics", {})
    saved_at = meta.get("saved_at", "")
    full_data = meta.get("full_data", False)
    mode = metrics.get("mode", "classification")
    ai_config = meta.get("ai_config", {})
    model_type = ai_config.get("model_type", "classification")

    if mode == "quantification":
        if model_type == "quantification_1classe":
            substance = meta.get("ai_config", {}).get("target_substance")
            mode_badge = quant_1_class_badge(substance)
        else:
            mode_badge = quant_multi_class_badge
    else:
        mode_badge = classification_badge

    try:
        dt_str = datetime.fromisoformat(saved_at).strftime("%d %b %Y à %H:%M")
    except Exception:
        dt_str = saved_at

    return html.Div(
        html.Div(
            [
                mode_badge,
                data_badge(full_data),
                html.Span(dt_str, className="text-muted small"),
                (
                    html.Span(
                        html.I(className="bi bi-lock-fill"),
                        className="ms-2 text-success",
                        title="Modèle verrouillé",
                        style={"fontSize": "0.85rem"},
                    )
                    if locked
                    else None
                ),
            ],
            className="d-flex align-items-center gap-2 mb-1",
        ),
        className="mb-3",
    )


# =============================================================================
# Tabs
# =============================================================================


def _detail_tabs(meta: dict, ids: dict) -> dbc.Tabs:
    ai_config = meta.get("ai_config", {})
    preproc_config = meta.get("preproc_config", {})
    table_data = meta.get("table_data", [])
    metrics = meta.get("metrics", {})

    return dbc.Tabs(
        [
            dbc.Tab(
                dbc.Card(
                    dbc.CardBody(build_spectra_tab(table_data)),
                    className="border-top-0",
                ),
                label="Spectres",
                tab_id="tab-spectra",
            ),
            dbc.Tab(
                dbc.Card(
                    dbc.CardBody(build_preproc_summary(preproc_config)),
                    className="border-top-0",
                ),
                label="Prétraitement",
                tab_id="tab-preproc",
            ),
            dbc.Tab(
                dbc.Card(
                    dbc.CardBody(build_ai_config_tab(ai_config, table_data)),
                    className="border-top-0",
                ),
                label="Modèle d'IA",
                tab_id="tab-ai",
            ),
            dbc.Tab(
                dbc.Card(
                    dbc.CardBody(build_metrics_tab(metrics, ids)),
                    className="border-top-0",
                ),
                label="Métriques ",
                tab_id="tab-metrics",
            ),
        ],
        active_tab="tab-spectra",
    )


# =============================================================================
# Tab content builders
# =============================================================================


def build_spectra_tab(table_data: list[dict]) -> html.Div:
    if not table_data:
        return html.Div("Aucun spectre.", className="text-muted small p-3")

    header = html.Thead(
        html.Tr(
            [
                html.Th("Nom", style={"minWidth": "160px"}),
                html.Th("Dataset", style={"minWidth": "120px"}),
                html.Th("Source", style={"minWidth": "100px"}),
                html.Th("État", style={"minWidth": "60px"}),
                html.Th("Espèce 1", style={"minWidth": "100px"}),
                html.Th("Conc. 1 (g/L)", style={"minWidth": "100px"}),
                html.Th("Espèce 2", style={"minWidth": "100px"}),
                html.Th("Conc. 2 (g/L)", style={"minWidth": "100px"}),
                html.Th("Laser (mW)", style={"minWidth": "90px"}),
                html.Th("Intégration (ms)", style={"minWidth": "110px"}),
                html.Th("Mode acq.", style={"minWidth": "90px"}),
                html.Th("Répétitions", style={"minWidth": "90px"}),
                html.Th("Aggr.", style={"minWidth": "80px"}),
                html.Th("Taille groupes", style={"minWidth": "110px"}),
                html.Th("Taille réelle", style={"minWidth": "100px"}),
                html.Th("Index groupe", style={"minWidth": "100px"}),
            ]
        )
    )

    def _row(item: dict) -> html.Tr:
        def _td(val, muted=False):
            cls = "small text-muted" if (muted or val in (None, "", "—")) else "small"
            return html.Td(str(val) if val is not None else "—", className=cls)

        state = item.get("state", "—")
        return html.Tr(
            [
                _td(item.get("name")),
                _td(item.get("dataset"), muted=True),
                _td(item.get("source"), muted=True),
                html.Td(state_badge(state)),
                _td(item.get("species_1")),
                _td(item.get("concentration_1")),
                _td(item.get("species_2"), muted=True),
                _td(item.get("concentration_2"), muted=True),
                _td(item.get("laser_power_mW"), muted=True),
                _td(item.get("integration_ms"), muted=True),
                _td(item.get("acquisition_mode"), muted=True),
                _td(item.get("n_repetitions"), muted=True),
                _td(item.get("aggregation_method"), muted=True),
                _td(item.get("aggregation_requested_group_size"), muted=True),
                _td(item.get("aggregation_group_size"), muted=True),
                _td(item.get("aggregation_group_index"), muted=True),
            ]
        )

    return html.Div(
        dbc.Table(
            [header, html.Tbody([_row(item) for item in table_data])],
            bordered=False,
            hover=True,
            responsive=False,
            size="sm",
            className="mb-0",
            style={"minWidth": "1400px"},
        ),
        style={"overflowX": "auto", "maxHeight": "420px", "overflowY": "auto"},
    )


def build_ai_config_tab(ai_config: dict, table_data: list[dict]) -> html.Div:
    model_type = ai_config.get("model_type", "classification")
    clf_model = ai_config.get("clf_model")
    reg_model = ai_config.get("reg_model")
    data_type = ai_config.get("data_type", "—")
    is_quant_multi = model_type == "quantification"
    is_quant_1 = model_type == "quantification_1classe"

    data_type_label = _DATA_TYPE_LABELS.get(data_type, data_type)

    etats = sorted(set(item.get("state", "?") for item in table_data if item.get("state")))
    classes = set()
    for item in table_data:
        if item.get("species_1"):
            classes.add(item["species_1"])
        if item.get("species_2"):
            classes.add(item["species_2"])

    header = html.Div(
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
                    html.Span(f"{len(table_data)} spectre(s)", className="small me-3"),
                    html.Span(f"{len(classes)} classe(s)", className="small me-3"),
                    html.Span(f"États : {', '.join(etats) if etats else '—'}", className="small"),
                ],
                className="text-muted mb-2",
            ),
        ]
    )

    def _panel(model_key: str, title: str) -> html.Div:
        label = _ALL_MODEL_LABELS.get(model_key, model_key.upper().replace("_", " "))
        params = ai_config.get(model_key, {})
        items = _humanize(model_key, params)
        rows = [
            html.Tr(
                [
                    html.Td(k, className="text-muted pe-2 small"),
                    html.Td(str(v), className="small"),
                ]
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

    if is_quant_1:
        substance = ai_config.get("target_substance", "—")
        content = html.Div(
            [
                html.Div(
                    [
                        html.Span("Substance cible : ", className="text-muted small"),
                        html.Span(substance, className="small fw-semibold"),
                    ],
                    className="mb-2",
                ),
                _panel(reg_model or "", "Quantification 1 classe"),
            ]
        )
    elif is_quant_multi:
        content = dbc.Row(
            [
                dbc.Col(
                    _panel(clf_model or "", "Identification binaire"),
                    width=6,
                    style={"borderRight": "1px solid #dee2e6", "paddingRight": "12px"},
                ),
                dbc.Col(
                    _panel(reg_model or "", "Quantification multi-classes"),
                    width=6,
                    style={"paddingLeft": "12px"},
                ),
            ],
            className="g-0",
        )
    else:
        content = _panel(clf_model or "", "Modèle de classification")

    return html.Div([header, content], className="p-2")


def build_metrics_tab(metrics: dict, ids: dict) -> html.Div:
    if not metrics:
        return html.Div("Métriques non disponibles.", className="text-muted small p-3")
    return render_metrics_card(
        result=metrics,
        ID_CLF_VIEW_SELECT=ids["clf_select"],
        ID_CLF_VIEW_CONTENT=ids["clf_content"],
        ID_QUANT_SELECT=ids["quant_select"],
        ID_QUANT_CONTENT=ids["quant_content"],
        header_extra=data_badge(False, large=True),
    )
