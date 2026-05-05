from __future__ import annotations

from datetime import datetime

import dash_bootstrap_components as dbc
from dash import html

from ui.components.init.badges import (
    classification_badge,
    data_badge,
    quant_1_class_badge,
    quant_multi_class_badge,
    quick_metric_badge,
)
from ui.state import training_cache

# =============================================================================
# Model list rendering
# =============================================================================


def render_model_list(
    selected_key: str | None,
    locked_key: str | None = None,
) -> dbc.ListGroup | html.Div:
    entries = training_cache.scan_all()
    if not entries:
        return html.Div(
            html.Small("Aucun modèle enregistré.", className="text-muted"),
            className="p-2",
        )
    items = [
        build_model_list_item(
            entry,
            selected=(entry.get("_key") == selected_key),
            locked=(entry.get("_key") == locked_key),
        )
        for entry in entries
    ]
    return dbc.ListGroup(items, flush=True)


# =============================================================================
# Individual list item
# =============================================================================


def build_model_list_item(
    entry: dict,
    selected: bool,
    locked: bool = False,
) -> dbc.ListGroupItem:
    """Construit une ligne cliquable pour la liste des modèles."""
    key = entry.get("_key", "")
    saved_at = _fmt_date(entry.get("saved_at", ""))
    ai_config = entry.get("ai_config", {})
    metrics = entry.get("metrics", {})
    mode = metrics.get("mode", ai_config.get("model_type", "classification"))
    full_data = entry.get("full_data", False)

    if mode == "quantification":
        clf_name = metrics.get("id_model_name") or ai_config.get("clf_model", "—")
        reg_name = metrics.get("model_name") or ai_config.get("reg_model", "—")
        is_1classe = ai_config.get("model_type") == "quantification_1classe"

        if is_1classe:
            model_label = html.Span(reg_name.upper(), className="fw-semibold")
            substance = ai_config.get("target_substance")
            mode_badge = quant_1_class_badge(substance)
        else:
            model_label = html.Span(
                [
                    html.Span(clf_name.upper(), className="fw-semibold"),
                    html.Span(" + ", className="fw-semibold"),
                    html.Span(reg_name.upper(), className="fw-semibold"),
                ]
            )
            mode_badge = quant_multi_class_badge
    else:
        clf_name = metrics.get("model_name") or ai_config.get("clf_model", "—")
        model_label = html.Span(clf_name.upper(), className="fw-semibold")
        mode_badge = classification_badge

    quick_metric = quick_metric_badge(metrics)
    n_spectra = len(entry.get("table_data", []))

    return dbc.ListGroupItem(
        [
            html.Div(
                [
                    html.Div(
                        [
                            html.Div(
                                [
                                    model_label,
                                    mode_badge,
                                    data_badge(full_data),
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
                                className="d-flex align-items-center",
                            ),
                            html.Div(
                                [
                                    html.Small(saved_at, className="me-3"),
                                    html.Small(f"{n_spectra} spectre(s)", className="me-2"),
                                    quick_metric,
                                ],
                                className="d-flex align-items-center mt-1",
                            ),
                        ],
                        className="flex-grow-1",
                    ),
                    dbc.Button(
                        html.I(className="bi bi-trash"),
                        id={"type": "model-delete-btn", "key": key},
                        color="link",
                        className="text-danger ms-2 p-1",
                        style={"flexShrink": "0"},
                        n_clicks=0,
                        outline=True,
                    ),
                ],
                className="d-flex align-items-center justify-content-between w-100",
            )
        ],
        id={"type": "model-list-item", "key": key},
        action=True,
        active=selected,
        n_clicks=0,
        style={
            "cursor": "pointer",
            "borderLeft": "3px solid #0d6efd" if selected else "3px solid transparent",
        },
        className="py-2 px-3",
    )


# =============================================================================
# Internal helpers
# =============================================================================


def _fmt_date(iso: str) -> str:
    try:
        return datetime.fromisoformat(iso).strftime("%d %b %Y, %H:%M")
    except Exception:
        return iso or "—"
