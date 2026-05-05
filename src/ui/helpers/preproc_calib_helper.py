from __future__ import annotations

import base64
import json
from datetime import datetime
from pathlib import Path

import dash_bootstrap_components as dbc
import numpy as np
from dash import dcc, html

RESOURCES_DIR = Path(__file__).resolve().parent.parent.parent.parent / "resources"

OPTECH_PATH = RESOURCES_DIR / "Optech_calib.json"
with open(OPTECH_PATH) as f:
    data = json.load(f)
PARA_REF_CM1 = data["peak_pairs"]["Para"]["cm1"]
PARA_REF_PIXELS = data["peak_pairs"]["Para"]["pixels"]
N_PEAKS = len(PARA_REF_PIXELS)


def load_instrument_registry() -> dict[str, dict]:
    """
    Scans RESOURCES_DIR for *_calib.json and returns a metadata dict keyed by
    instrument key (filename stem without '_calib', lowercased).
    Exported so callbacks can refresh after saving a new calib.
    """
    registry: dict[str, dict] = {}

    for json_path in sorted(RESOURCES_DIR.glob("*_calib.json")):
        key = json_path.stem.replace("_calib", "").lower()
        try:
            artifact = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            continue

        metrics = artifact.get("metrics", {})
        substances = artifact.get("substances", [])
        provenance = artifact.get("provenance", {})

        try:
            created = datetime.fromtimestamp(json_path.stat().st_mtime).strftime("%Y-%m-%d")
        except Exception:
            created = "?"

        has_response = any(
            (RESOURCES_DIR / f"{json_path.stem.replace('_calib', '_response')}{ext}").exists()
            for ext in (".txt", ".csv")
        )

        registry[key] = {
            "rmse": (
                f"{metrics['rmse']:.2f} cm⁻¹" if isinstance(metrics.get("rmse"), float) else "?"
            ),
            "order": str(artifact.get("order", "?")),
            "n_points": str(artifact.get("n_points", "?")),
            "substances": ", ".join(substances) if substances else "?",
            "created": created,
            "has_response": has_response,
            "is_transfer": provenance.get("type") == "transfer_from_master",
        }

    return registry


def instrument_dropdown_options(registry: dict[str, dict]) -> list[dict]:
    return [{"label": key, "value": key} for key in registry]


def build_assignment_table_body(
    groups: list[tuple[str, str]],
    assignments: dict[str, str],
    registry: dict[str, dict],
    id_dropdown_type: str,
) -> list[html.Tr]:
    """
    Exported. Called by the assignment table callback.
    groups:           unique (dataset_label, x_unit) pairs from GLOBAL_ID_TRAINING_SPECTRA
    assignments:      store dict  {"dataset_label||x_unit": "instrument_key"}
    registry:         result of load_instrument_registry()
    id_dropdown_type: pattern-matching "type" for dropdown IDs
                      each dropdown gets id={"type": id_dropdown_type, "index": i}
    """
    if not groups:
        return [
            html.Tr(
                html.Td(
                    html.Small("Aucun spectre chargé.", style={"color": "#868e969d"}),
                    colSpan=2,
                )
            )
        ]

    options = instrument_dropdown_options(registry)
    rows = []

    for i, (dataset_label, x_unit) in enumerate(groups):
        store_key = f"{dataset_label}||{x_unit}"
        is_cm1 = x_unit in ("cm^-1", "cm-1")

        if is_cm1:
            rows.append(
                html.Tr(
                    [
                        html.Td(
                            [
                                html.Span(
                                    dataset_label,
                                    style={"fontSize": "0.82rem", "color": "#868e969d"},
                                ),
                                dbc.Badge(
                                    "cm⁻¹",
                                    color="secondary",
                                    className="ms-1",
                                    style={"fontSize": "0.65rem", "opacity": "0.5"},
                                ),
                            ],
                            style={"verticalAlign": "middle", "paddingRight": "12px"},
                        ),
                        html.Td(
                            html.Small("--", style={"color": "#868e969d"}),
                            style={"verticalAlign": "middle"},
                        ),
                    ],
                    style={"borderBottom": "1px solid #f1f3f5", "opacity": "0.55"},
                )
            )
        else:
            assigned_key = assignments.get(
                store_key, "optech" if "optech" in registry else next(iter(registry), None)
            )

            if not assigned_key or assigned_key not in registry:
                rows.append(
                    html.Tr(
                        html.Td(
                            dbc.Alert(
                                f"Instrument '{assigned_key}' introuvable dans RESOURCES_DIR. "
                                "Veuillez réassigner.",
                                color="warning",
                                className="py-1 px-2 mb-0",
                                style={"fontSize": "0.8rem"},
                            ),
                            colSpan=2,
                        ),
                        style={"borderBottom": "1px solid #f1f3f5"},
                    )
                )
                continue

            meta = registry[assigned_key]

            rows.append(
                html.Tr(
                    [
                        html.Td(
                            [
                                html.Span(
                                    dataset_label,
                                    style={"fontSize": "0.82rem", "fontWeight": "500"},
                                ),
                                dbc.Badge(
                                    "px",
                                    color="primary",
                                    className="ms-1",
                                    style={"fontSize": "0.65rem"},
                                ),
                            ],
                            style={
                                "verticalAlign": "top",
                                "paddingRight": "12px",
                                "paddingTop": "8px",
                            },
                        ),
                        html.Td(
                            [
                                dcc.Dropdown(
                                    id={"type": id_dropdown_type, "index": i},
                                    options=options,
                                    value=assigned_key,
                                    clearable=False,
                                    style={"fontSize": "0.82rem", "minWidth": "200px"},
                                ),
                                _inline_metrics(meta),
                            ],
                            style={
                                "verticalAlign": "top",
                                "paddingTop": "6px",
                                "paddingBottom": "8px",
                            },
                        ),
                    ],
                    style={"borderBottom": "1px solid #f1f3f5"},
                )
            )

    return rows


def _inline_metrics(meta: dict) -> html.Div:
    def badge(text, bg, color):
        return html.Span(
            text,
            style={
                "background": bg,
                "color": color,
                "fontSize": "0.68rem",
                "fontWeight": "600",
                "borderRadius": "3px",
                "padding": "1px 6px",
                "marginRight": "4px",
                "display": "inline-block",
            },
        )

    badges = [
        badge(f"RMSE {meta['rmse']}", "#e8f4fd", "#0d6efd"),
        badge(f"Degré {meta['order']}", "#f1f3f5", "#495057"),
        badge(f"Créé {meta['created']}", "#f1f3f5", "#495057"),
    ]
    if meta.get("has_response"):
        badges.append(badge("correction Y", "#d1e7dd", "#198754"))
    if meta.get("is_transfer"):
        badges.append(badge("inter-instrument", "#fff3cd", "#856404"))
    return html.Div(badges, style={"marginTop": "4px", "lineHeight": "1.8"})


def build_calib_assignments(assignments: dict) -> dict:
    result = {}
    for store_key, calib_key in assignments.items():
        if not calib_key:
            continue
        # Strip l'unité si présente : "Dataset||px" → "Dataset"
        dataset_label = store_key.split("||")[0]

        calib_path = RESOURCES_DIR / f"{calib_key}_calib.json"
        response_path = None
        for ext in (".txt", ".csv"):
            candidate = RESOURCES_DIR / f"{calib_key}_response{ext}"
            if candidate.exists():
                response_path = str(candidate)
                break
        result[dataset_label] = {
            "calib_key": calib_key,
            "calib_path": str(calib_path),
            "response_path": response_path,
        }
    return result


def _decode_upload(content: str, filename: str) -> bytes:
    _, b64 = content.split(",", 1)
    return base64.b64decode(b64)


def _normalize(y: np.ndarray) -> np.ndarray:
    mn, mx = y.min(), y.max()
    if mx - mn < 1e-12:
        return y
    return (y - mn) / (mx - mn)


def _stepper_style(active: bool) -> dict:
    return {
        "width": "28px",
        "height": "28px",
        "borderRadius": "50%",
        "background": "#0d6efd" if active else "#dee2e6",
        "color": "white" if active else "#6c757d",
        "display": "flex",
        "alignItems": "center",
        "justifyContent": "center",
        "fontSize": "0.8rem",
        "fontWeight": "700",
        "margin": "0 auto 4px auto",
    }
