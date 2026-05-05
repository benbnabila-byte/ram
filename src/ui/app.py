import dash_bootstrap_components as dbc
from dash import Dash, Input, Output, State, dcc, html, page_container
from dash.exceptions import PreventUpdate

from ui.components.sidebar import build_sidebar
from ui.ids.analysis_data_ids import (
    ID_STORE_CONFIRMED_ANALYSIS_DATA,
    ID_STORE_SELECTION_ANALYSIS_DATA,
)
from ui.ids.analysis_preproc_ids import (
    ID_CALIBRATION_ASSIGNMENT_STORE_ANALYSIS_PREPROC,
    ID_CALIBRATION_TRANSFER_RESULT_STORE_ANALYSIS_PREPROC,
    ID_CONFIG_STORE_ANALYSIS_PREPROC,
    ID_RESAMPLING_NPOINTS_STORE_ANALYSIS_PREPROC,
    ID_RESAMPLING_STEP_STORE_ANALYSIS_PREPROC,
)
from ui.ids.global_ids import (
    GLOBAL_ID_ANALYSIS_SPECTRA,
    GLOBAL_ID_KEY_LOADED_MODEL_ANALYSIS,
    GLOBAL_ID_NAVIGATION_FULL_PAGE_OVERLAY,
    GLOBAL_ID_NAVIGATION_LOCK,
    GLOBAL_ID_NAVIGATION_LOCK_OVERLAY,
    GLOBAL_ID_TRAINING_SPECTRA,
)
from ui.ids.training_ai_ids import ID_CONFIG_STORE_TRAINING_AI, ID_METRICS_STORE_TRAINING_AI
from ui.ids.training_data_ids import (
    ID_STORE_CONFIRMED_TRAINING_DATA,
    ID_STORE_SELECTION_TRAINING_DATA,
)
from ui.ids.training_preproc_ids import (
    ID_CALIBRATION_ASSIGNMENT_STORE_TRAINING_PREPROC,
    ID_CALIBRATION_TRANSFER_RESULT_STORE_TRAINING_PREPROC,
    ID_CONFIG_STORE_TRAINING_PREPROC,
    ID_RESAMPLING_NPOINTS_STORE_TRAINING_PREPROC,
    ID_RESAMPLING_STEP_STORE_TRAINING_PREPROC,
)


def create_app():
    app = Dash(
        __name__,
        use_pages=True,
        suppress_callback_exceptions=True,
        external_stylesheets=[dbc.themes.FLATLY, dbc.icons.BOOTSTRAP],
        title="Raman AI",
    )

    app.layout = html.Div(
        [
            dcc.Store(id=GLOBAL_ID_NAVIGATION_LOCK, data=False),
            dcc.Store(id=ID_STORE_SELECTION_TRAINING_DATA, data=[], storage_type="session"),
            dcc.Store(id=ID_STORE_CONFIRMED_TRAINING_DATA, data=False, storage_type="session"),
            dcc.Store(id=GLOBAL_ID_TRAINING_SPECTRA, storage_type="session"),
            dcc.Store(id=ID_CONFIG_STORE_TRAINING_PREPROC, data={}, storage_type="session"),
            dcc.Store(
                id=ID_RESAMPLING_STEP_STORE_TRAINING_PREPROC, data=1.0, storage_type="session"
            ),
            dcc.Store(
                id=ID_RESAMPLING_NPOINTS_STORE_TRAINING_PREPROC, data=2048, storage_type="session"
            ),
            dcc.Store(id=ID_CONFIG_STORE_TRAINING_AI, data={}, storage_type="session"),
            dcc.Store(
                id=ID_CALIBRATION_ASSIGNMENT_STORE_TRAINING_PREPROC, data={}, storage_type="session"
            ),
            dcc.Store(id=ID_CALIBRATION_TRANSFER_RESULT_STORE_TRAINING_PREPROC, data=None),
            dcc.Store(id=ID_METRICS_STORE_TRAINING_AI, data=None),
            dcc.Store(id=GLOBAL_ID_KEY_LOADED_MODEL_ANALYSIS, data=None, storage_type="session"),
            dcc.Store(id=ID_STORE_SELECTION_ANALYSIS_DATA, data=[], storage_type="session"),
            dcc.Store(id=ID_STORE_CONFIRMED_ANALYSIS_DATA, data=False, storage_type="session"),
            dcc.Store(id=GLOBAL_ID_ANALYSIS_SPECTRA, storage_type="session"),
            dcc.Store(id=ID_CONFIG_STORE_ANALYSIS_PREPROC, data={}, storage_type="session"),
            dcc.Store(
                id=ID_RESAMPLING_STEP_STORE_ANALYSIS_PREPROC, data=1.0, storage_type="session"
            ),
            dcc.Store(
                id=ID_RESAMPLING_NPOINTS_STORE_ANALYSIS_PREPROC, data=2048, storage_type="session"
            ),
            dcc.Store(
                id=ID_CALIBRATION_ASSIGNMENT_STORE_ANALYSIS_PREPROC, data={}, storage_type="session"
            ),
            dcc.Store(id=ID_CALIBRATION_TRANSFER_RESULT_STORE_ANALYSIS_PREPROC, data=None),
            dcc.Location(id="url", refresh=False),
            html.Aside(
                [
                    html.Div(id=GLOBAL_ID_NAVIGATION_LOCK_OVERLAY),
                    html.Div(id="sidebar"),
                ],
                className="sidebar-col",
            ),
            html.Main(
                dbc.Card(
                    dbc.CardBody(page_container),
                    className="content-card",
                ),
                className="content-col",
            ),
            html.Div(id=GLOBAL_ID_NAVIGATION_FULL_PAGE_OVERLAY),
        ],
        className="app-shell",
    )

    @app.callback(Output("sidebar", "children"), Input("url", "pathname"))
    def _render_sidebar(pathname):
        return build_sidebar(active_path=(pathname or "/"))

    @app.callback(
        Output(ID_CALIBRATION_ASSIGNMENT_STORE_TRAINING_PREPROC, "data", allow_duplicate=True),
        Input(GLOBAL_ID_TRAINING_SPECTRA, "data"),
        State(ID_CALIBRATION_ASSIGNMENT_STORE_TRAINING_PREPROC, "data"),
        prevent_initial_call=True,
    )
    def cleanup_assignments_on_data_change(selected_spectra, assignments):
        if not assignments:
            raise PreventUpdate
        active_datasets = {item.get("dataset", "") for item in (selected_spectra or [])}
        updated = {
            key: val for key, val in assignments.items() if key.split("||")[0] in active_datasets
        }
        if updated == assignments:
            raise PreventUpdate
        return updated

    return app
