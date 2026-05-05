import dash_bootstrap_components as dbc
from dash import html


def quant_1_class_badge(substance: str | None = None) -> dbc.Badge:
    label = f"Quantification ({substance})" if substance else "Quantification 1 classe"
    return dbc.Badge(
        label,
        color=None,
        style={"backgroundColor": "#3A86FF", "color": "white", "opacity": "0.7"},
        className="ms-2",
    )


quant_multi_class_badge = dbc.Badge(
    "Quantification (multi-classes)",
    color=None,
    style={"backgroundColor": "#8D62C9", "color": "white", "opacity": "0.6"},
    className="ms-2",
)

classification_badge = dbc.Badge(
    "Classification",
    color=None,
    style={"backgroundColor": "black", "color": "white", "opacity": "1"},
    className="ms-2",
)


def data_badge(full_data: bool, large: bool = False) -> dbc.Badge:
    return dbc.Badge(
        "100%" if full_data else "80%–20%",
        color="secondary",
        className="ms-1 " + ("fs-4 px-3 py-2" if large else ""),
    )


def quick_metric_badge(metrics: dict) -> html.Span:
    """Badge compact avec la métrique principale."""
    mode = metrics.get("mode", "classification")
    try:
        if mode == "classification":
            acc = metrics.get("metrics", {}).get("accuracy")
            if acc is not None:
                color = "success" if acc >= 0.9 else "warning" if acc >= 0.7 else "danger"
                return dbc.Badge(f"Acc {acc:.1%}", color=color)
        else:
            r2_vals = []
            for sub in metrics.get("models", {}).values():
                q = sub.get("quantifier")
                if q and q.get("metrics"):
                    r2_vals.append(q["metrics"].get("r2", 0))
            if r2_vals:
                avg_r2 = sum(r2_vals) / len(r2_vals)
                color = "success" if avg_r2 >= 0.9 else "warning" if avg_r2 >= 0.7 else "danger"
                return dbc.Badge(f"R² {avg_r2:.2f}", color=color)
    except Exception:
        pass
    return html.Span()


def state_badge(state: str) -> dbc.Badge:
    return dbc.Badge(
        state,
        color="secondary",
        className="small",
    )
