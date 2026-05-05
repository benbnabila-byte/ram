import dash_bootstrap_components as dbc
import numpy as np
import plotly.graph_objects as go
from dash import html
from dash.development.base_component import Component

from ui.helpers.preproc_calib_helper import build_calib_assignments

_VIEW_COLORS = {
    "raw": "rgba(100, 150, 200, 0.7)",
    "preprocessed": "black",
    "smooth": "rgba(50, 180, 100, 0.9)",
    "derivative1": "rgba(220, 80, 50, 0.85)",
    "derivative2": "rgba(180, 50, 180, 0.85)",
}

_VIEW_LABELS = {
    "raw": "Brut",
    "preprocessed": "Prétraité",
    "smooth": "Lissé",
    "derivative1": "Dérivée 1",
    "derivative2": "Dérivée 2",
}


def build_preproc_figure(row: dict, selected_views: list[str], x_unit: str) -> go.Figure:
    """
    row            – one row of the cache DataFrame, converted to dict
    selected_views – list of view keys the user checked
    item_name      – display name for the title
    """
    traces = []

    x_unit_legend_raw, x_unit_legend_preprocessed, x_unit_axis = _add_x_unit_to_fig(
        x_unit, selected_views
    )

    def _arr(val):
        """Safely coerce stored lists / numpy arrays to np.ndarray."""
        return np.asarray(val, dtype=float)

    x_raw = _arr(row["x_raw"])
    y_raw = _arr(row["y_raw"])

    has_preproc = row.get("x_preprocessed") is not None and row.get("y_preprocessed") is not None
    has_deriv = has_preproc and row.get("y_smooth") is not None and len(row["y_smooth"]) > 0
    has_peaks = (
        has_preproc and row.get("peak_main_points") is not None and len(row["peak_main_points"]) > 0
    )

    if has_preproc:
        x_pre = _arr(row["x_preprocessed"])
        y_pre = _arr(row["y_preprocessed"])

    for view in selected_views:
        color = _VIEW_COLORS[view] if view in _VIEW_COLORS else None
        label = _VIEW_LABELS[view] if view in _VIEW_LABELS else None
        if label is not None:
            label += x_unit_legend_raw if view == "raw" else x_unit_legend_preprocessed

        if view == "raw":
            traces.append(
                go.Scatter(
                    x=x_raw,
                    y=y_raw,
                    mode="lines",
                    line=dict(width=1.5, color=color),
                    name=label,
                )
            )

        elif view == "preprocessed" and has_preproc:
            traces.append(
                go.Scatter(
                    x=x_pre,
                    y=y_pre,
                    mode="lines",
                    line=dict(width=1.5, color=color),
                    name=label,
                )
            )

        elif view == "smooth" and has_deriv:
            traces.append(
                go.Scatter(
                    x=x_pre,
                    y=_arr(row["y_smooth"]),
                    mode="lines",
                    line=dict(width=1.5, color=color),
                    name=label,
                )
            )

        elif view == "derivative1" and has_deriv:
            traces.append(
                go.Scatter(
                    x=x_pre,
                    y=_arr(row["y_derivative"]),
                    mode="lines",
                    line=dict(width=1.5, color=color),
                    name=label,
                )
            )

        elif view == "derivative2" and has_deriv:
            traces.append(
                go.Scatter(
                    x=x_pre,
                    y=_arr(row["y_second_derivative"]),
                    mode="lines",
                    line=dict(width=1.5, color=color),
                    name=label,
                )
            )

        elif view == "peaks" and has_peaks:

            raw_peaks = row["peak_main_points"]
            traces.append(
                go.Scatter(
                    x=[p["peak_center_cm-1"] for p in raw_peaks],
                    y=[p["peak_y"] for p in raw_peaks],
                    mode="markers",
                    marker=dict(size=8, color="red", symbol="circle"),
                    name="Pics" + x_unit_legend_preprocessed,
                    showlegend=True,
                )
            )

    title = "Résultat du prétraitement"

    fig = go.Figure(
        data=traces,
        layout=go.Layout(
            title={"text": title, "x": 0.5, "xanchor": "center"},
            xaxis_title="Déplacement Raman" + x_unit_axis,
            yaxis_title="Intensité (u.a.)",
            height=420,
            showlegend=len(traces) > 1,
            legend=dict(x=0.02, y=0.98, bgcolor="rgba(255,255,255,0.8)"),
            plot_bgcolor="white",
            paper_bgcolor="white",
            xaxis=dict(
                gridcolor="rgba(200,200,200,0.3)",
                showline=True,
                linewidth=1,
                linecolor="black",
            ),
            yaxis=dict(
                gridcolor="rgba(200,200,200,0.3)",
                showline=True,
                linewidth=1,
                linecolor="black",
            ),
            margin=dict(l=0, r=0, t=50, b=20),
        ),
    )
    return fig


def _add_x_unit_to_fig(x_unit: str, selected_options: list[str]) -> tuple[str, str, str]:
    has_raw = "raw" in selected_options
    only_raw = has_raw and len(selected_options) == 1

    if x_unit == "cm^-1" or not has_raw:
        return "", "", " (cm⁻¹)"

    if x_unit == "px":
        if only_raw:
            return "", "", " (px)"
        if has_raw:
            return " (px)", " (cm⁻¹)", ""

    raise ValueError(f"Unrecognized x_unit: {x_unit}")


def build_checklist_options(row: dict) -> tuple[list[dict], list[str]]:
    """
    Returns (options, default_value) for the dcc.Checklist,
    enabling only the views that are actually present in this row.
    """
    has_preproc = row.get("x_preprocessed") is not None and row.get("y_preprocessed") is not None
    has_deriv = row.get("y_smooth") is not None and len(row["y_smooth"]) > 0
    has_peaks = row.get("peak_main_points") is not None and len(row["peak_main_points"]) > 0

    base = [
        {"label": "Brut", "value": "raw"},
    ]
    if has_preproc:
        base.append({"label": "Prétraité", "value": "preprocessed"})
    if has_deriv:
        base += [
            {"label": "Lissé", "value": "smooth"},
            {"label": "Dérivée 1", "value": "derivative1"},
            {"label": "Dérivée 2", "value": "derivative2"},
        ]
    if has_peaks:
        base.append({"label": "Pics", "value": "peaks"})

    default = ["preprocessed"] if has_preproc else ["raw"]
    return base, default


def build_preproc_config(
    enabled: bool | None,
    # Calibration
    calib_enabled: bool,
    # ROI
    roi_enabled: bool,
    roi_min: float | None,
    roi_max: float | None,
    # Noise
    noise_enabled: bool,
    noise_spike_sigma: float | None,
    noise_spike_window: int | None,
    noise_sg_window: int | None,
    noise_sg_polyorder: int | None,
    noise_wavelet: str | None,
    noise_wavelet_level: int | None,
    # Baseline
    baseline_enabled: bool,
    baseline_method: str | None,
    baseline_lam: float | None,
    baseline_p: float | None,
    baseline_niter: int | None,
    # Normalize
    normalize_enabled: bool,
    normalize_method: str | None,
    # Resample
    resample_enabled: bool,
    resample_n_points: int | None,
    resample_step: float | None,
    resample_kind: str | None,
    # Deriv
    deriv_enabled: bool,
    deriv_window: int | None,
    deriv_polyorder: int | None,
    # Feature extraction
    feat_enabled: bool,
    feat_peak_method: str | None,
    feat_peak_prominence: float | None,
    feat_peak_distance_cm1: float | None,
    feat_peak_y_min_frac: float | None,
    feat_peak_curvature_sigma: float | None,
    feat_peak_max_peaks: int | None,
    feat_fit_window_cm1: float | None = 12.0,
    feat_fit_baseline: str | None = "linear",
    feat_fit_min_r2: float | None = 0.85,
    feat_fit_merge_distance_cm1: float | None = 4.0,
    feat_fit_overlap_factor: float | None = 0.75,
    features_top_k: int | None = 10,
    features_rank_by: str | None = "area",
    features_min_separation_cm1: float | None = 2.0,
    features_wide_include: list[str] | None = ["center", "area", "fwhm", "amplitude", "r2"],
    calib_assignments: dict | None = None,
) -> dict:
    return {
        "enabled": enabled,
        "roi": {"enabled": roi_enabled, "min": roi_min, "max": roi_max},
        "noise": {
            "enabled": noise_enabled,
            "spike_sigma": noise_spike_sigma,
            "spike_window": noise_spike_window,
            "sg_window": noise_sg_window,
            "sg_polyorder": noise_sg_polyorder,
            "wavelet": noise_wavelet,
            "wavelet_level": noise_wavelet_level,
        },
        "baseline": {
            "enabled": baseline_enabled,
            "method": baseline_method,
            "lam": baseline_lam,
            "p": baseline_p,
            "niter": baseline_niter,
        },
        "calibration": {
            "enabled": calib_enabled,
            "assignments": build_calib_assignments(calib_assignments or {}),
        },
        "normalize": {
            "enabled": normalize_enabled,
            "method": normalize_method,
        },
        "resample": {
            "enabled": resample_enabled,
            "n_points": resample_n_points,
            "step": resample_step,
            "kind": resample_kind,
        },
        "deriv": {
            "enabled": deriv_enabled,
            "window": deriv_window,
            "polyorder": deriv_polyorder,
        },
        "feature_extraction": {
            "enabled": feat_enabled,
            "peak_method": feat_peak_method,
            "prominence": feat_peak_prominence,
            "distance_cm1": feat_peak_distance_cm1,
            "y_min_frac_of_max": feat_peak_y_min_frac,
            "curvature_sigma_mult": feat_peak_curvature_sigma,
            "max_peaks": feat_peak_max_peaks,
            "fit_window_cm1": feat_fit_window_cm1,
            "fit_baseline": feat_fit_baseline,
            "fit_min_r2": feat_fit_min_r2,
            "fit_merge_distance_cm1": feat_fit_merge_distance_cm1,
            "fit_overlap_factor": feat_fit_overlap_factor,
            "top_k": features_top_k,
            "rank_by": features_rank_by,
            "min_separation_cm1": features_min_separation_cm1,
            "wide_include": features_wide_include,
        },
    }


def build_config_summary(config: dict):
    def badge(enabled):
        return dbc.Badge(
            "ON" if enabled else "OFF",
            color="success" if enabled else "danger",
            className="ms-2",
        )

    def row(label, value):
        return html.Tr([html.Td(label, className="text-muted pe-3"), html.Td(str(value))])

    def humanize(section, params):
        """Post-process params for display — clean up None, add context."""
        p = {}
        if params["enabled"]:
            if section == "calibration":
                assignments = params.get("assignments", {})
                if assignments:
                    for dataset_label, info in assignments.items():
                        if info:
                            p[dataset_label] = info.get("calib_key", "?")

            if section == "roi":
                p["Min (cm⁻¹)"] = params["min"]
                p["Max (cm⁻¹)"] = params["max"]

            if section == "noise":
                p["— Résidu Z-score —"] = ""
                p["Seuil (σ)"] = float(params["spike_sigma"])
                p["Fenêtre locale"] = int(params["spike_window"])
                p["— Savitzky–Golay —"] = ""
                p["Ordre polynomial"] = int(params["sg_polyorder"])
                p["Fenêtre de lissage"] = int(params["sg_window"])
                if params["wavelet"] is not None:
                    p["— Ondelettes —"] = ""
                    p["Type"] = str(params["wavelet"])
                    p["Niveau de décomposition"] = int(params["wavelet_level"])

            if section == "baseline":
                if params["method"] == "als":
                    p["Méthode"] = "ALS"
                    p["λ"] = f"{params['lam']:.3e}"
                    p["p"] = float(params["p"])
                elif params["method"] == "airpls":
                    p["Méthode"] = "AIR-PLS"
                    p["λ"] = float(params["lam"])
                elif params["method"] == "snip":
                    p["Méthode"] = "SNIP"
                p["Itérations"] = int(params["niter"])

            if section == "normalize":
                method_map = {"snv": "SNV", "minmax": "min-max", "area": "aire unitaire"}
                p["Méthode"] = method_map[params["method"]]

            if section == "resample":
                method_map = {"linear": "linéaire", "quadratic": "quadratique", "cubic": "cubique"}
                if params["n_points"] is not None:
                    p["Nb de pts"] = int(params["n_points"])
                elif params["step"] is not None:
                    p["Pas Δν (cm⁻¹)"] = float(params["step"])
                p["Interpolation"] = str(method_map[params["kind"]])

            if section == "deriv":
                p["Fenêtre"] = int(params["window"])
                p["Ordre polynomial"] = int(params["polyorder"])
            if section == "feature_extraction":
                method_map = {
                    "d0": "prétraitement",
                    "d0_smooth": "prétraitement + lissage SG",
                    "d2": "2e dérivée",
                }
                baseline_map = {"linear": "linéaire", "constant": "constante", "none": "aucune"}
                sort_by_map = {
                    "area": "aire",
                    "amplitude": "amplitude",
                    "quality": "qualité du fit",
                }
                p["Méthode"] = method_map[params["peak_method"]]
                p["Prominence (cm⁻¹)"] = (
                    float(params["prominence"]) if params["prominence"] is not None else "Auto"
                )
                p["Distance min entre pics (cm⁻¹)"] = float(params["distance_cm1"])
                p["Seuil min"] = float(params["y_min_frac_of_max"])
                p["Sensibilité (σ)"] = float(params["curvature_sigma_mult"])
                p["Nb max de pics candidats"] = int(params["max_peaks"])
                p["Fenêtre (cm⁻¹)"] = float(params["fit_window_cm1"])
                p["Ligne de base"] = baseline_map[params["fit_baseline"]]
                p["R² min"] = float(params["fit_min_r2"])
                p["Pics proches (cm⁻¹)"] = float(params["fit_merge_distance_cm1"])
                p["Recouvrement"] = float(params["fit_overlap_factor"])
                p["Tri des pics retenus"] = sort_by_map[params["rank_by"]]
                p["Nb max de pics retenus"] = int(params["top_k"])
                # p["Séparation minimale entre les caractéristiques (cm⁻¹)"] = float(params["min_separation_cm1"])
                # if isinstance(params["wide_include"], list):
                #     p["Caractéristiques extraites"] = ", ".join(params["wide_include"])

        return p

    sections = []
    section_order = [
        ("calibration", "Calibration"),
        ("roi", "Région d'intérêt"),
        ("noise", "Bruit"),
        ("baseline", "Ligne de base"),
        ("normalize", "Normalisation"),
        ("resample", "Rééchantillonnage"),
        ("deriv", "Dérivées"),
        ("feature_extraction", "Caractéristiques"),
    ]

    config = dict(config)
    config.pop("enabled", None)

    for section_key, section_title in section_order:
        params = config.get(section_key)
        if not isinstance(params, dict):
            continue

        enabled = params["enabled"]
        cleaned = humanize(section_key, params)
        rows = [row(k, v) for k, v in cleaned.items()]

        table: Component
        if len(rows) > 6:
            mid = len(rows) // 2
            table = html.Div(
                [
                    dbc.Row(
                        [
                            dbc.Col(html.Table(rows[:mid], className="small"), width=6),
                            dbc.Col(html.Table(rows[mid:], className="small"), width=6),
                        ]
                    )
                ]
            )
        else:
            table = html.Table(rows, className="small") if rows else html.Div()

        md = 4 if len(rows) <= 6 else 8

        sections.append(
            dbc.Col(
                [
                    html.H6([section_title, badge(enabled)], className="mb-1"),
                    table if enabled else html.Div(),
                ],
                width=12,
                md=md,
                className="mb-3",
            )
        )

    return dbc.Row(sections)
