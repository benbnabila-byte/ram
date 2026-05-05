"""
collapsible_card.py
-------------------
Utility to make any dbc.Card with a CardHeader + CardBody collapsible.

Usage
-----
1. Wrap your card once at build time:

    card = card_to_collapse(my_card, collapse_id="my-card")

2. Register the generic callback once per app (call it in app.py or any
   module that runs at startup — calling it multiple times is harmless
   because Dash deduplicates callbacks with the same signature):

    from ui.components.collapsible_card import register_collapsible_callbacks
    register_collapsible_callbacks()

That's it — every card wrapped with make_collapsible is handled
automatically via pattern-matching callbacks.
"""

from __future__ import annotations

import dash_bootstrap_components as dbc
from dash import MATCH, Input, Output, State, callback, html
from dash.exceptions import PreventUpdate

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def card_with_collapse(
    card: dbc.Card,
    collapse_id: str,
    *,
    is_open: bool = True,
) -> dbc.Card:
    """
    Take an existing dbc.Card that has a CardHeader and a CardBody,
    and return a new dbc.Card where:
    - The CardHeader is clickable (toggle button style)
    - The CardBody is wrapped in a dbc.Collapse

    Parameters
    ----------
    card        : the original dbc.Card
    collapse_id : unique string id used for the Collapse and toggle button
    is_open     : initial open/closed state (default True)
    """
    children = card.children if isinstance(card.children, list) else [card.children]

    header = next((c for c in children if isinstance(c, dbc.CardHeader)), None)
    body = next((c for c in children if isinstance(c, dbc.CardBody)), None)
    other = [c for c in children if not isinstance(c, (dbc.CardHeader, dbc.CardBody))]

    if header is None or body is None:
        raise ValueError(
            "make_collapsible requires a dbc.Card with both a CardHeader and a CardBody."
        )

    toggle_btn = dbc.Button(
        children=_header_with_chevron(header.children, is_open),
        id={"type": "collapsible-toggle", "id": collapse_id},
        color="link",
        size="sm",
        style={
            "width": "100%",
            "textAlign": "left",
            "padding": "0",
            "textDecoration": "none",
            "color": "inherit",
            "fontWeight": "inherit",
        },
    )

    new_header = dbc.CardHeader(toggle_btn, **_extra_props(header))
    collapse = dbc.Collapse(
        body, id={"type": "collapsible-body", "id": collapse_id}, is_open=is_open
    )

    extra_props = _extra_props(card)
    return dbc.Card([new_header, collapse] + other, **extra_props)


def register_collapsible_callbacks() -> None:
    """
    Register a single pattern-matching callback that handles ALL collapsible
    cards created with make_collapsible.  Safe to call multiple times.
    """

    @callback(
        Output({"type": "collapsible-body", "id": MATCH}, "is_open"),
        Input({"type": "collapsible-toggle", "id": MATCH}, "n_clicks"),
        State({"type": "collapsible-body", "id": MATCH}, "is_open"),
        prevent_initial_call=True,
    )
    def _toggle_collapsible(n_clicks, is_open):
        if not n_clicks:
            raise PreventUpdate
        return not is_open


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _header_with_chevron(header_children, is_open: bool):
    """Wrap header content with a right-aligned chevron indicator."""
    chevron = html.Span(
        "▾",
        style={
            "marginLeft": "8px",
            "fontSize": "2.4em",
            "opacity": "0.7",
            "lineHeight": "0.5",
        },
    )
    return html.Div(
        [html.Span(header_children, style={"flex": "1"}), chevron],
        style={"display": "flex", "alignItems": "center"},
    )


def _extra_props(component) -> dict:
    """Extract non-children props from a Dash component to forward them."""
    props = {}
    if hasattr(component, "className") and component.className:
        props["className"] = component.className
    if hasattr(component, "style") and component.style:
        props["style"] = component.style
    return props
