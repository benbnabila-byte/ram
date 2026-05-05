import dash_bootstrap_components as dbc
import numpy as np
from dash import dcc, html

from ui.components.init.badges import (
    classification_badge,
    data_badge,
    quant_1_class_badge,
    quant_multi_class_badge,
    quick_metric_badge,
)
from ui.helpers.model_init_list_helper import _fmt_date
from ui.state import training_cache


def row_with_text_and_select(
    text: str,
    select_id: str,
    options: list[dict[str, str]],
    default_value: str | int | float | tuple,
    className: str,
) -> dbc.InputGroup:
    return dbc.InputGroup(
        [
            dbc.InputGroupText(text),
            dbc.Select(
                id=select_id,
                options=options,
                value=default_value,
            ),
        ],
        className=className,
    )


def row_with_text_and_slider(
    text: str,
    slider_id: str,
    slider_min: int | float,
    slider_max: int | float,
    slider_value: int | float,
    className: str,
    slider_step: int | float = 0.01,
    slider_marks: list[int | float] | None = None,
) -> dbc.Row:

    if slider_marks is None and not isinstance(slider_step, int):
        marks_arr = np.round(np.linspace(slider_min, slider_max, num=5), 2)
    else:
        marks_arr = np.array(slider_marks if slider_marks is not None else [])
    marks_dict: dict[str, str] = {str(num): str(num) for num in marks_arr}

    return dbc.Row(
        [
            dbc.Col(
                dbc.InputGroup([dbc.InputGroupText(text)]),
                width="auto",
            ),
            dbc.Col(
                dcc.Slider(
                    id=slider_id,
                    min=slider_min,
                    max=slider_max,
                    step=slider_step,
                    marks=marks_dict,
                    value=slider_value,
                    tooltip={"placement": "top"},
                    updatemode="drag",
                ),
                width=None,
            ),
        ],
        className=className,
    )


def row_with_text_and_switch(
    text: str,
    switch_id: str,
    switch_value: bool,
    className: str,
) -> dbc.Row:
    return dbc.Row(
        [
            dbc.Col(
                dbc.InputGroup([dbc.InputGroupText(text)]),
                width="auto",
            ),
            dbc.Col(
                dbc.Switch(id=switch_id, value=switch_value),
                width=None,
                className="ms-2 mt-2",
            ),
        ],
        className=className,
    )


def _build_marks(
    slider_marks: list[int | float] | None,
    slider_step: int | float,
    slider_min: int | float,
    slider_max: int | float,
) -> dict[str, str]:
    if slider_marks is None and not isinstance(slider_step, int):
        marks_arr = np.round(np.linspace(slider_min, slider_max, num=5), 2)
    else:
        marks_arr = np.array(slider_marks if slider_marks is not None else [])
    return {str(num): str(num) for num in marks_arr}


def row_with_text_and_switch_and_slider(
    text: str,
    switch_id: str,
    switch_label: str,
    switch_value: bool,
    slider_id: str,
    slider_min: int | float,
    slider_max: int | float,
    slider_value: int | float,
    className: str,
    slider_step: int | float = 0.01,
    slider_marks: list[int | float] | None = None,
) -> dbc.Row:
    marks_dict = _build_marks(slider_marks, slider_step, slider_min, slider_max)

    return dbc.Row(
        [
            dbc.Col(
                dbc.InputGroup([dbc.InputGroupText(text)]),
                width="auto",
            ),
            dbc.Col(
                dbc.Switch(
                    id=switch_id,
                    label=switch_label,
                    value=switch_value,
                    className="ms-2 mt-2 mb-0 me-2",
                ),
                width="auto",
            ),
            dbc.Col(
                dcc.Slider(
                    id=slider_id,
                    min=slider_min,
                    max=slider_max,
                    step=slider_step,
                    marks=marks_dict,
                    value=slider_value,
                    tooltip={"placement": "top"},
                    updatemode="drag",
                ),
                width=None,
            ),
        ],
        className=className,
    )


def row_with_text_and_slider_and_switch(
    text: str,
    switch_id: str,
    switch_label: str,
    switch_value: bool,
    slider_id: str,
    slider_min: int | float,
    slider_max: int | float,
    slider_value: int | float,
    className: str,
    slider_step: int | float = 0.01,
    slider_marks: list[int | float] | None = None,
) -> dbc.Row:
    marks_dict = _build_marks(slider_marks, slider_step, slider_min, slider_max)

    return dbc.Row(
        [
            dbc.Col(
                dbc.InputGroup([dbc.InputGroupText(text)]),
                width="auto",
            ),
            dbc.Col(
                dcc.Slider(
                    id=slider_id,
                    min=slider_min,
                    max=slider_max,
                    step=slider_step,
                    marks=marks_dict,
                    value=slider_value,
                    tooltip={"placement": "top"},
                    updatemode="drag",
                ),
                width=None,
            ),
            dbc.Col(
                dbc.Switch(
                    id=switch_id,
                    label=switch_label,
                    value=switch_value,
                    className="ms-2 mt-2 mb-0",
                ),
                width="auto",
            ),
        ],
        className=className,
    )


def row_with_text_and_select_and_slider(
    text: str,
    select_id: str,
    select_options: list[dict[str, str]],
    select_value: str,
    slider_id: str,
    slider_min: int | float,
    slider_max: int | float,
    slider_value: int | float,
    className: str,
    slider_step: int | float = 0.01,
    slider_marks: list[int | float] | None = None,
) -> dbc.Row:
    marks_dict = _build_marks(slider_marks, slider_step, slider_min, slider_max)

    return dbc.Row(
        [
            dbc.Col(
                dbc.InputGroup([dbc.InputGroupText(text)]),
                width="auto",
            ),
            dbc.Col(
                dbc.Select(
                    id=select_id,
                    options=select_options,
                    value=select_value,
                ),
                width="auto",
            ),
            dbc.Col(
                dcc.Slider(
                    id=slider_id,
                    min=slider_min,
                    max=slider_max,
                    step=slider_step,
                    marks=marks_dict,
                    value=slider_value,
                    tooltip={"placement": "top"},
                    updatemode="drag",
                ),
                width=None,
            ),
        ],
        className=className,
    )


def model_banner(model_key: str | None) -> dbc.Alert:
    if not model_key:
        return dbc.Alert(
            [
                html.I(className="bi bi-exclamation-triangle-fill me-2"),
                "Aucun modèle sélectionné. Retournez à l'étape d'initialisation.",
            ],
            color="warning",
            className="mb-3 py-2",
        )
    meta = training_cache.load_meta_by_key(model_key)
    if not meta:
        return dbc.Alert(
            [html.I(className="bi bi-x-circle-fill me-2"), f"Modèle introuvable : {model_key}"],
            color="danger",
            className="mb-3 py-2",
        )

    ai_config = meta.get("ai_config", {})
    metrics = meta.get("metrics", {})
    model_type = ai_config.get("model_type", "classification")
    mode = metrics.get("mode", "classification")
    full_data = meta.get("full_data", False)
    saved_at = _fmt_date(meta.get("saved_at", ""))

    if mode == "quantification":
        clf_name = metrics.get("id_model_name") or ai_config.get("clf_model", "—")
        reg_name = metrics.get("model_name") or ai_config.get("reg_model", "—")
        if model_type == "quantification_1classe":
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

    return dbc.Alert(
        [
            html.I(className="bi bi-check-circle-fill me-2 text-success"),
            html.Div("Modèle actif : ", className="me-2"),
            model_label,
            mode_badge,
            data_badge(full_data),
            html.Div("", className="me-1"),
            quick_metric_badge(metrics),
            html.Small(saved_at, className="ms-3 text-muted"),
        ],
        color="light",
        className="mb-3 py-2 border d-flex flex-wrap align-items-center",
    )


def quant_1class_info_banner(model_key: str | None) -> dbc.Alert:
    if not model_key:
        return dbc.Alert(is_open=False)
    meta = training_cache.load_meta_by_key(model_key)
    if not meta:
        return dbc.Alert(is_open=False)
    model_type = meta.get("ai_config", {}).get("model_type")
    substance = meta.get("ai_config", {}).get("target_substance")
    if model_type != "quantification_1classe" or not substance:
        return dbc.Alert(is_open=False)
    return dbc.Alert(
        [
            html.I(className="bi bi-info-circle-fill me-2"),
            f"Ce modèle quantifie uniquement {substance} en solution aqueuse pure (A). "
            "Importez exclusivement des spectres de cette classe.",
        ],
        color="info",
        className="mb-3 py-2",
    )
