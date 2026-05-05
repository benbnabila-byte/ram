from __future__ import annotations

import json
import re as _re
from typing import Any

import plotly.graph_objects as go
from dash import callback, ctx, html, html as _html, no_update
from dash.dependencies import ALL, Input, Output, State
from dash.exceptions import PreventUpdate

from ui.components.data.graph_and_metadata_card import render_metadata_panel
from ui.helpers.data_helper import (
    DATASETS,
    _build_upload_status,
    asc_spectrum_to_item,
    build_raw_spectrum_figure,
    db_spectra_to_items,
    expand_asc_item_with_aggregation,
    item_metadata,
    uploaded_asc_batch_to_items,
    uploaded_asc_batch_to_metadata,
)
from ui.ids.global_ids import GLOBAL_ID_NAVIGATION_LOCK
from ui.ids.preproc_options import OPTIONS_AGG_METHODS


def _build_upload_status_with_messages(messages: list[tuple[str, str]]):
    """
    Affiche les messages de statut après parsing des fichiers uploadés.
    status ∈ {"ok", "warning", "error"}
    - ok      : ✅ vert,   sur sa propre ligne
    - warning : ⚠️ jaune, inline après le message ok précédent (même ligne via flex)
    - error   : ❌ rouge,  sur sa propre ligne
    """
    if not messages:
        return "Aucun fichier téléchargé pour l'instant."

    STYLE = {
        "ok": {"color": "#2a7a2a", "fontSize": "0.85em"},
        "warning": {"color": "#a07000", "fontSize": "0.80em", "marginLeft": "8px"},
        "error": {"color": "#b00000", "fontSize": "0.85em"},
    }
    ICON = {"ok": "✅", "warning": "⚠️", "error": "❌"}

    rows = []
    pending_warnings: list[str] = []
    current_ok: _html.Span | None = None

    def _flush():
        """Flush the current ok line + its inline warnings as one row."""
        if current_ok is None and not pending_warnings:
            return
        children = []
        if current_ok is not None:
            children.append(current_ok)
        for w in pending_warnings:
            children.append(
                _html.Span(
                    f"{ICON['warning']} {w}",
                    style=STYLE["warning"],
                )
            )
        rows.append(
            _html.Div(
                children, style={"display": "flex", "flexWrap": "wrap", "alignItems": "baseline"}
            )
        )

    def _shorten_warning(msg: str) -> str:
        """Condense verbose RuntimeWarning messages to short in-app labels."""
        # "N spectra dropped from <path> because they contain negative values: ..."
        m = _re.match(r"(\d+) spectr\w+ dropped from .+ because they contain negative values", msg)
        if m:
            return f"{m.group(1)} spectre(s) supprimé(s) (valeurs négatives)"
        # "No concentration found for aqueous sample 'X' (component='Y'): ..."
        # Also matches A2 variants: "either component of", "one component of"
        m = _re.match(
            r"No concentration found for (?:(?:either|one) component of )?aqueous (?:A2 )?sample '[^']+' \((?:missing=)?(?:component=)?([^\)]+)\)",
            msg,
        )
        if m:
            return f"concentration(s) introuvable(s) ({m.group(1)})"
        # "Integration time mismatch: parsed=N ms vs footer=M ms. Returning parsed value."
        m = _re.match(r"Integration time mismatch: parsed=(\S+) ms vs footer=(\S+) ms", msg)
        if m:
            return f"temps d'intégration : titre={m.group(1)} ms ≠ footer={m.group(2)} ms"

        # "Integration time missing from footer: using parsed value (N ms)."
        m = _re.match(r"Integration time missing from footer", msg)
        if m:
            return "temps d'intégration : footer absent ou invalide"

        # "Integration time missing from filename: using footer value (N ms)."
        m = _re.match(
            r"Integration time missing from filename: using footer value \((\S+) ms\)", msg
        )
        if m:
            return f"temps d'intégration : titre absent, footer={m.group(1)} ms"

        # "Integration time could not be determined: missing from both filename and footer."
        m = _re.match(r"Integration time could not be determined", msg)
        if m:
            return "temps d'intégration : introuvable (titre et footer)"
        # Fallback: truncate
        return msg

    for msg, status in messages:
        if status == "warning":
            pending_warnings.append(_shorten_warning(msg))
        else:
            _flush()
            current_ok = _html.Span(f"{ICON[status]} {msg}", style=STYLE[status])
            pending_warnings = []

    _flush()
    return _html.Div(rows)


def register_data_callbacks(
    ID_INTERNAL_DROPDOWN,
    ID_INTERNAL_SUMMARY,
    ID_INTERNAL_ADD_BTN,
    ID_INTERNAL_LOADING,
    ID_UPLOAD,
    ID_UPLOAD_STATUS,
    ID_UPLOAD_ADD_BTN,
    ID_UPLOAD_LOADING,
    ID_UPLOAD_REMOVE_BTN,
    ID_INTERNAL_AGG_METHOD,
    ID_INTERNAL_AGG_GROUPSIZE,
    ID_INTERNAL_AGG_ALL,
    ID_INTERNAL_AGG_DROP_REMAINDER,
    ID_UPLOAD_AGG_METHOD,
    ID_UPLOAD_AGG_GROUPSIZE,
    ID_UPLOAD_AGG_ALL,
    ID_UPLOAD_AGG_DROP_REMAINDER,
    ID_STORE_UPLOADS,
    ID_STORE_CONFIRMED,
    ID_STORE_SELECTION,
    ID_TABLE,
    ID_COUNTER,
    ID_SELECT_ALL_BTN,
    ID_CHECK_HIGHLIGHTED_BTN,
    ID_INVERT_BTN,
    ID_REMOVE_BTN,
    ID_CLEAR_BTN,
    ID_CONFIRM_BTN,
    ID_NEXT_PAGE,
    ID_NEXT_LINK,
    ID_UNLOCK_BTN,
    ID_GRAPH,
    ID_META,
):

    @callback(
        Output(ID_INTERNAL_SUMMARY, "children"),
        Input(ID_INTERNAL_DROPDOWN, "value"),
    )
    def _update_internal_summary(dataset_key: str):
        ds = DATASETS.get(dataset_key)
        if ds is None:
            return "Aucun dataset sélectionné."

        type_ = ds.get("type")
        n_classes = ds.get("n_classes")
        classes = ds.get("classes")
        spectra_states = ds.get("spectra_states")
        n_spectra_per_class = ds.get("n_spectra_per_class")
        n_rep_per_spectrum = ds.get("n_rep_per_spectrum")

        def info_row(label, value):
            return html.Div(
                [
                    html.B(f"{label}: ", style={"fontSize": "0.9em"}),
                    html.Span(str(value), style={"color": "black", "fontSize": "0.9em"}),
                ]
            )

        rows = [
            info_row("Type", type_) if type_ is not None else None,
            info_row("Spectres (états)", spectra_states) if spectra_states is not None else None,
            info_row("Classes", n_classes) if n_classes is not None else None,
            info_row("Classes (spectres/classe)", classes) if classes is not None else None,
            (
                info_row("Spectres/classe", n_spectra_per_class)
                if n_spectra_per_class is not None
                else None
            ),
            (
                info_row("Répétitions/spectre", n_rep_per_spectrum)
                if n_rep_per_spectrum is not None
                else None
            ),
        ]

        return html.Div([r for r in rows if r is not None])

    @callback(
        Output(ID_STORE_UPLOADS, "data"),
        Output(ID_UPLOAD_STATUS, "children"),
        Output(ID_UPLOAD, "contents"),
        Input(ID_UPLOAD, "contents"),
        State(ID_UPLOAD, "filename"),
        State(ID_STORE_UPLOADS, "data"),
        prevent_initial_call=False,
    )
    def _handle_upload(
        contents: list[str] | None,
        filenames: list[str] | None,
        existing: list[dict] | None,
    ):
        if not contents or not filenames:
            return no_update, "Aucun fichier téléchargé pour l'instant.", no_update

        existing = existing or []
        existing_names = {item["filename"] for item in existing}

        new_metadata, messages = uploaded_asc_batch_to_metadata(contents, filenames)

        added = [m for m in new_metadata if m["filename"] not in existing_names]
        duplicates = [m["filename"] for m in new_metadata if m["filename"] in existing_names]

        accumulated = existing + added

        if duplicates:
            messages += [(f"{f} : déjà en attente, ignoré.", False) for f in duplicates]

        status = _build_upload_status(accumulated)
        # Reset the upload component so the same file can be dropped again
        return accumulated, status, None

    @callback(
        Output(ID_STORE_UPLOADS, "data", allow_duplicate=True),
        Output(ID_UPLOAD_STATUS, "children", allow_duplicate=True),
        Input({"type": ID_UPLOAD_REMOVE_BTN, "index": ALL}, "n_clicks"),
        State(ID_STORE_UPLOADS, "data"),
        prevent_initial_call=True,
    )
    def _remove_upload_item(n_clicks_list, uploads):
        uploads = uploads or []

        triggered = ctx.triggered[0]["prop_id"]
        if not triggered or not any(n for n in n_clicks_list if n):
            raise PreventUpdate

        idx = json.loads(triggered.split(".")[0])["index"]

        if idx < 0 or idx >= len(uploads):
            raise PreventUpdate

        updated = [item for i, item in enumerate(uploads) if i != idx]
        return updated, _build_upload_status(updated)

    @callback(
        Output(ID_UPLOAD_ADD_BTN, "disabled"),
        Input(ID_STORE_UPLOADS, "data"),
        Input(ID_STORE_CONFIRMED, "data"),
    )
    def _toggle_upload_add_btn(uploads: list[dict[str, Any]] | None, confirmed: bool):
        uploads = uploads or []
        if confirmed:
            return True
        return len(uploads) == 0

    def _register_toggle_groupsize_all(
        ID_AGG_GROUPSIZE, ID_AGG_ALL, ID_AGG_DROP_REMAINDER, ID_AGG_METHOD
    ):
        @callback(
            Output(ID_AGG_GROUPSIZE, "disabled"),
            Output(ID_AGG_GROUPSIZE, "value"),
            Output(ID_AGG_DROP_REMAINDER, "disabled"),
            Output(ID_AGG_DROP_REMAINDER, "value"),
            Output(ID_AGG_METHOD, "options"),
            Output(ID_AGG_METHOD, "value"),
            Input(ID_AGG_ALL, "value"),
            prevent_initial_call=False,
        )
        def _toggle_groupsize_all(all_checked):
            all_checked = bool(all_checked)

            method_options = [
                {**opt, "disabled": opt["value"] == "none" and all_checked}
                for opt in OPTIONS_AGG_METHODS
            ]

            if all_checked:
                return True, None, True, False, method_options, "mean"

            return False, 1, False, no_update, method_options, "none"

    _register_toggle_groupsize_all(
        ID_INTERNAL_AGG_GROUPSIZE,
        ID_INTERNAL_AGG_ALL,
        ID_INTERNAL_AGG_DROP_REMAINDER,
        ID_INTERNAL_AGG_METHOD,
    )
    _register_toggle_groupsize_all(
        ID_UPLOAD_AGG_GROUPSIZE,
        ID_UPLOAD_AGG_ALL,
        ID_UPLOAD_AGG_DROP_REMAINDER,
        ID_UPLOAD_AGG_METHOD,
    )

    @callback(
        Output(ID_NEXT_LINK, "style"),
        Output(ID_NEXT_PAGE, "disabled"),
        Output(ID_UNLOCK_BTN, "style"),
        Input(ID_STORE_CONFIRMED, "data"),
        Input("url", "pathname"),
    )
    def enable_next_button(confirmed, _pathname):
        if confirmed:
            return {"pointerEvents": "auto"}, False, {"display": "inline-block"}
        return {"pointerEvents": "none"}, True, {"display": "none"}

    @callback(
        Output(ID_STORE_CONFIRMED, "data", allow_duplicate=True),
        Output(ID_CONFIRM_BTN, "disabled", allow_duplicate=True),
        Input(ID_UNLOCK_BTN, "n_clicks"),
        prevent_initial_call=True,
    )
    def unlock_selection(n_clicks):
        if not n_clicks:
            raise PreventUpdate
        return False, False

    @callback(
        Output(GLOBAL_ID_NAVIGATION_LOCK, "data", allow_duplicate=True),
        Input(ID_INTERNAL_ADD_BTN, "n_clicks"),
        Input(ID_UPLOAD_ADD_BTN, "n_clicks"),
        prevent_initial_call=True,
    )
    def _lock_on_add(n1, n2):
        if not n1 and not n2:
            raise PreventUpdate
        return True

    @callback(
        Output(ID_STORE_SELECTION, "data"),
        Output(ID_TABLE, "selected_rows"),
        Output(ID_INTERNAL_LOADING, "children"),
        Output(ID_UPLOAD_LOADING, "children"),
        Output(ID_STORE_UPLOADS, "data", allow_duplicate=True),
        Output(ID_UPLOAD_STATUS, "children", allow_duplicate=True),
        Output(GLOBAL_ID_NAVIGATION_LOCK, "data", allow_duplicate=True),
        Input(ID_INTERNAL_ADD_BTN, "n_clicks"),
        Input(ID_UPLOAD_ADD_BTN, "n_clicks"),
        Input(ID_REMOVE_BTN, "n_clicks"),
        Input(ID_CLEAR_BTN, "n_clicks"),
        Input(ID_SELECT_ALL_BTN, "n_clicks"),
        Input(ID_CHECK_HIGHLIGHTED_BTN, "n_clicks"),
        Input(ID_INVERT_BTN, "n_clicks"),
        State(ID_INTERNAL_DROPDOWN, "value"),
        State(ID_STORE_UPLOADS, "data"),
        State(ID_STORE_SELECTION, "data"),
        State(ID_TABLE, "selected_rows"),
        State(ID_TABLE, "derived_virtual_indices"),
        State(ID_TABLE, "selected_cells"),
        State(ID_INTERNAL_AGG_METHOD, "value"),
        State(ID_INTERNAL_AGG_GROUPSIZE, "value"),
        State(ID_INTERNAL_AGG_ALL, "value"),
        State(ID_INTERNAL_AGG_DROP_REMAINDER, "value"),
        State(ID_UPLOAD_AGG_METHOD, "value"),
        State(ID_UPLOAD_AGG_GROUPSIZE, "value"),
        State(ID_UPLOAD_AGG_ALL, "value"),
        State(ID_UPLOAD_AGG_DROP_REMAINDER, "value"),
        prevent_initial_call=True,
    )
    def _selection_reducer(
        n_internal_add,
        _n_upload_add,
        _n_remove,
        _n_clear,
        _n_select_all,
        _n_check_highlighted,
        _n_invert,
        dataset_key,
        uploads,
        selection,
        selected_rows,
        derived_virtual_indices,
        selected_cells,
        internal_agg_method,
        internal_agg_groupsize,
        internal_agg_all,
        internal_agg_drop_remainder,
        upload_agg_method,
        upload_agg_groupsize,
        upload_agg_all,
        upload_agg_drop_remainder,
    ):
        selection = selection or []
        selected_rows = selected_rows or []
        uploads = uploads or []
        derived_virtual_indices = derived_virtual_indices or []

        trig = ctx.triggered[0]["prop_id"].split(".")[0]

        if trig == ID_CLEAR_BTN:
            return [], [], "", "", no_update, no_update, no_update

        if trig == ID_REMOVE_BTN:
            if not selected_rows:
                return selection, selected_rows, "", "", no_update, no_update, no_update
            keep = [row for i, row in enumerate(selection) if i not in set(selected_rows)]
            return keep, [], "", "", no_update, no_update, no_update

        if trig == ID_INTERNAL_ADD_BTN:
            if not n_internal_add:
                raise PreventUpdate

            cfg = DATASETS.get(dataset_key)
            if not cfg:
                return selection, selected_rows, "", "", no_update, no_update, False

            if internal_agg_all:
                internal_agg_groupsize = None
            elif internal_agg_groupsize is None:
                internal_agg_groupsize = 1  # fallback au cas où le input est vide
            else:
                internal_agg_groupsize = int(float(internal_agg_groupsize))

            internal_agg_drop_remainder = bool(internal_agg_drop_remainder)

            root = cfg["root"]
            fmt = cfg["format"]

            new_items: list[dict[str, Any]] = []

            if fmt == "asc_files":
                for path in sorted(root.glob("*.asc")):
                    base_item = asc_spectrum_to_item(
                        path,
                        mode="single_multicol",
                        dataset_key=dataset_key,
                    )

                    if base_item == {}:
                        continue

                    expanded = expand_asc_item_with_aggregation(
                        base_item,
                        method=internal_agg_method,
                        group_size=internal_agg_groupsize,
                        drop_remainder=internal_agg_drop_remainder,
                    )
                    new_items.extend(expanded)

            elif fmt == "asc_folders":
                for folder in sorted(root.iterdir()):
                    if folder.is_dir():
                        base_item = asc_spectrum_to_item(
                            folder,
                            mode="folder_pairs",
                            dataset_key=dataset_key,
                        )

                        if base_item == {}:
                            continue

                        expanded = expand_asc_item_with_aggregation(
                            base_item,
                            method=internal_agg_method,
                            group_size=internal_agg_groupsize,
                            drop_remainder=internal_agg_drop_remainder,
                        )
                        new_items.extend(expanded)

            elif fmt == "csv_folder":
                new_items.extend(
                    db_spectra_to_items(
                        root,
                        dataset_key=dataset_key,
                    )
                )

            existing_uids = {row.get("uid") for row in selection}
            deduped_new_items = [row for row in new_items if row.get("uid") not in existing_uids]

            return selection + deduped_new_items, selected_rows, "", "", no_update, no_update, False

        if trig == ID_SELECT_ALL_BTN:
            return selection, list(range(len(selection))), "", "", no_update, no_update, no_update

        if trig == ID_CHECK_HIGHLIGHTED_BTN:
            selected_cells = selected_cells or []
            derived_virtual_indices = derived_virtual_indices or []
            selected_rows = selected_rows or []

            view_rows = sorted({c.get("row") for c in selected_cells if c.get("row") is not None})

            mapped = []
            for r in view_rows:
                if 0 <= r < len(derived_virtual_indices):
                    mapped.append(derived_virtual_indices[r])

            cur = set(selected_rows)
            cur.update(mapped)

            return selection, sorted(cur), "", "", no_update, no_update, no_update

        if trig == ID_INVERT_BTN:
            n = len(selection)
            cur = set(selected_rows or [])
            inv = [i for i in range(n) if i not in cur]
            return selection, inv, "", "", no_update, no_update, no_update

        if trig == ID_UPLOAD_ADD_BTN:
            if not uploads:
                return selection, selected_rows, "", "", no_update, no_update, False

            if upload_agg_all:
                upload_agg_groupsize = None
            elif upload_agg_groupsize is None:
                upload_agg_groupsize = 1
            else:
                upload_agg_groupsize = int(float(upload_agg_groupsize))

            upload_agg_drop_remainder = bool(upload_agg_drop_remainder)

            contents = [u["content"] for u in uploads if "content" in u]
            filenames = [u["filename"] for u in uploads if "filename" in u]

            parsed_items, messages = uploaded_asc_batch_to_items(
                contents,
                filenames,
                keep_temp_file=True,
            )

            new_items: list[dict[str, Any]] = []
            for base_item in parsed_items:
                if not base_item:
                    continue
                expanded = expand_asc_item_with_aggregation(
                    base_item,
                    method=upload_agg_method,
                    group_size=upload_agg_groupsize,
                    drop_remainder=upload_agg_drop_remainder,
                )
                new_items.extend(expanded)

            existing_uids = {row.get("uid") for row in selection}
            deduped_new_items = [row for row in new_items if row.get("uid") not in existing_uids]

            upload_status = _build_upload_status_with_messages(messages)

            return (
                selection + deduped_new_items,
                selected_rows,
                "",
                "",
                [],
                upload_status,
                False,
            )

        return selection, selected_rows, "", "", no_update, no_update, no_update

    @callback(
        Output(ID_TABLE, "data"),
        Output(ID_COUNTER, "children"),
        Input(ID_STORE_SELECTION, "data"),
        Input("url", "pathname"),
    )
    def _sync_table(selection: list[dict[str, Any]], _pathname):
        selection = selection or []
        return selection, f"{len(selection)} spectre(s)"

    @callback(
        Output(ID_GRAPH, "figure"),
        Output(ID_META, "children"),
        Input(ID_TABLE, "active_cell"),
        Input(ID_TABLE, "data"),
        Input(ID_TABLE, "derived_virtual_indices"),
    )
    def _update_graph_and_meta(active_cell, table_data, derived_virtual_indices):
        if not table_data:
            fig = go.Figure(layout=go.Layout(title="Aucun spectre sélectionné", height=420))
            return fig, render_metadata_panel({"Info": "Aucun spectre sélectionné."})

        view_idx = active_cell.get("row") if active_cell else 0

        if derived_virtual_indices:
            view_idx = min(view_idx, len(derived_virtual_indices) - 1)
            row_idx = derived_virtual_indices[view_idx]
        else:
            row_idx = min(view_idx, len(table_data) - 1)

        item = table_data[row_idx]
        meta = item_metadata(item)
        x_unit = meta["_x_unit"]
        agg_method = meta["aggregation_method"]

        fig = build_raw_spectrum_figure(item, agg_method, x_unit)

        return fig, render_metadata_panel(meta)

    @callback(
        Output(ID_INTERNAL_ADD_BTN, "disabled"),
        Output(ID_SELECT_ALL_BTN, "disabled"),
        Output(ID_CHECK_HIGHLIGHTED_BTN, "disabled"),
        Output(ID_INVERT_BTN, "disabled"),
        Output(ID_REMOVE_BTN, "disabled"),
        Output(ID_CLEAR_BTN, "disabled"),
        Input(ID_STORE_CONFIRMED, "data"),
        Input("url", "pathname"),
    )
    def lock_ui_after_confirm(confirmed: bool, _pathname):
        if confirmed:
            return (
                True,
                True,
                True,
                True,
                True,
                True,
            )
        return False, False, False, False, False, False
