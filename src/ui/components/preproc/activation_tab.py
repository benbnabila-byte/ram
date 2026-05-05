import dash_bootstrap_components as dbc
from dash import html


def activation_tab(
    ID_ROI_ENABLE: str,
    ID_NOISE_ENABLE: str,
    ID_BASELINE_ENABLE: str,
    ID_CALIBRATION_ENABLE: str,
    ID_NORMALIZATION_ENABLE: str,
    ID_RESAMPLING_ENABLE: str,
    ID_PREPROCESSED_ENABLE: str,
    ID_DERIVATIVES_ENABLE: str,
    ID_FEATURES_ENABLE: str,
    ID_FEATURES_DERIV_CHOICE: str,
    ID_FEATURES_DERIV_CHOICE_COLLAPSE: str,
) -> dbc.Container:

    tab_switches_steps = [
        (ID_CALIBRATION_ENABLE, "Calibration", True),
        (ID_ROI_ENABLE, "Région d'intérêt", True),
        (ID_NOISE_ENABLE, "Filtrage du bruit", True),
        (ID_BASELINE_ENABLE, "Correction de la ligne de base", True),
        (ID_NORMALIZATION_ENABLE, "Normalisation", True),
        (ID_RESAMPLING_ENABLE, "Rééchantillonnage", True),
    ]
    mid = (len(tab_switches_steps) + 1) // 2
    left, right = tab_switches_steps[:mid], tab_switches_steps[mid:]

    return dbc.Container(
        [
            dbc.Card(
                [
                    dbc.CardHeader(html.H5("Étapes (1–6)"), className="mb-0"),
                    dbc.CardBody(
                        dbc.Row(
                            [
                                dbc.Col(
                                    [
                                        dbc.Switch(
                                            id=i,
                                            label=f"{n+1}. {label}",
                                            value=val,
                                            className="mt-2",
                                            disabled=(i == ID_CALIBRATION_ENABLE),
                                        )
                                        for n, (i, label, val) in enumerate(left)
                                    ],
                                    xs=12,
                                    md=5,
                                ),
                                dbc.Col(
                                    [
                                        dbc.Switch(
                                            id=i,
                                            label=f"{n+1+len(left)}. {label}",
                                            value=val,
                                            className="mt-2",
                                            disabled=(i == ID_CALIBRATION_ENABLE),
                                        )
                                        for n, (i, label, val) in enumerate(right)
                                    ],
                                    xs=12,
                                    md=7,
                                ),
                            ]
                        )
                    ),
                ],
                className="mt-2",
            ),
            dbc.Card(
                [
                    dbc.CardHeader(html.H5("Sortie (7ab, 8)"), className="mb-0"),
                    dbc.CardBody(
                        dbc.Row(
                            [
                                dbc.Col(
                                    [
                                        dbc.Switch(
                                            id=ID_PREPROCESSED_ENABLE,
                                            label="Spectres prétraités",
                                            value=True,
                                            className="mt-0",
                                        ),
                                        dbc.Switch(
                                            id=ID_DERIVATIVES_ENABLE,
                                            label="1ère et 2e dérivées",
                                            value=False,
                                            className="mt-2",
                                        ),
                                    ],
                                    width=5,
                                ),
                                dbc.Col(
                                    [
                                        dbc.Card(
                                            dbc.CardBody(
                                                [
                                                    dbc.Switch(
                                                        id=ID_FEATURES_ENABLE,
                                                        label="Caractéristiques des pics",
                                                        value=False,
                                                    ),
                                                    dbc.Collapse(
                                                        html.Div(
                                                            [
                                                                html.Small(
                                                                    "Calculées à partir de",
                                                                    className="text-muted",
                                                                ),
                                                                dbc.RadioItems(
                                                                    id=ID_FEATURES_DERIV_CHOICE,
                                                                    options=[
                                                                        {
                                                                            "label": "Spectre prétraité",
                                                                            "value": "d0",
                                                                        },
                                                                        {
                                                                            "label": "Spectre prétraité lissé",
                                                                            "value": "d0_smooth",
                                                                        },
                                                                        {
                                                                            "label": "2e dérivée",
                                                                            "value": "d2",
                                                                        },
                                                                    ],
                                                                    value="d0",
                                                                    className="mt-0",
                                                                ),
                                                            ]
                                                        ),
                                                        id=ID_FEATURES_DERIV_CHOICE_COLLAPSE,
                                                        is_open=False,
                                                    ),
                                                ],
                                                className="py-2 px-3",
                                            ),
                                            className="mt-0",
                                        ),
                                    ],
                                    width=7,
                                ),
                            ]
                        )
                    ),
                ],
                className="mt-2 mb-2",
            ),
        ],
        fluid=True,
    )
