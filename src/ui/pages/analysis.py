import dash_bootstrap_components as dbc
from dash import html, register_page

register_page(__name__, path="/analyse", name="Analyse")

layout = html.Div(
    [
        html.Div(
            [
                html.H2("Analyse", className="mt-4"),
                html.P(
                    "Cette section présente le fonctionnement des différents sous-modules d'analyse. "
                    "Elle permet de sélectionner un modèle déjà entraîné, de charger de nouvelles données, "
                    "de leur appliquer le prétraitement associé au modèle choisi, puis d'effectuer une prédiction.",
                    style={"textAlign": "justify"},
                    className="mb-3",
                ),
                dbc.Accordion(
                    [
                        # ===================== 2.1 INITIALISATION =====================
                        dbc.AccordionItem(
                            html.Div(
                                [
                                    html.P(
                                        "Cette section permet de choisir le modèle qui sera utilisé pour faire les prédictions.",
                                        style={"textAlign": "justify"},
                                    ),
                                    html.Br(),
                                    html.P(
                                        [
                                            html.Strong("Étape 1 : "),
                                            "Sélectionnez le modèle entraîné que vous souhaitez utiliser pour l'analyse. "
                                            "Il est possible de consulter les spectres utilisés pour l'entraînement, les "
                                            "paramètres de prétraitement, les paramètres du modèle ainsi que ses métriques.",
                                        ],
                                        style={"textAlign": "justify"},
                                    ),
                                    html.Br(),
                                    html.P(
                                        [
                                            html.Strong("Étape 2 : "),
                                            "Lorsque vous êtes satisfait du modèle sélectionné, cliquez sur ",
                                            html.Strong("« Verrouiller »"),
                                            ", puis sur ",
                                            html.Strong("« Prochaine page »"),
                                            ". Il est possible de modifier la sélection en cliquant sur ",
                                            html.Strong("« Déverrouiller »"),
                                            ".",
                                        ],
                                        style={"textAlign": "justify"},
                                    ),
                                ]
                            ),
                            title="2.1 Initialisation",
                        ),
                        # ===================== 2.2 CHARGEMENT =====================
                        dbc.AccordionItem(
                            html.Div(
                                [
                                    html.P(
                                        "Cette section permet d'importer les spectres sur lesquels les prédictions seront faites.",
                                        style={"textAlign": "justify"},
                                    ),
                                    html.Br(),
                                    html.P(
                                        [
                                            html.Strong("Étape 1 : "),
                                            "Chargez les données à analyser en utilisant les données internes ou l'import utilisateur, "
                                            "comme lors de l'étape de chargement pour l'entraînement.",
                                        ],
                                        style={"textAlign": "justify"},
                                    ),
                                    html.Br(),
                                    html.P(
                                        [
                                            html.Strong("Étape 2 : "),
                                            "Tous les fichiers présents dans la boîte ",
                                            html.Strong("« Sélection pour entraînement »"),
                                            " seront utilisés lorsque vous cliquerez sur ",
                                            html.Strong("« Confirmer la sélection »"),
                                            ".",
                                        ],
                                        style={"textAlign": "justify"},
                                    ),
                                    html.Ul(
                                        [
                                            html.Li(
                                                "Pour retirer des fichiers non désirés, sélectionnez-les puis cliquez sur « Retirer »."
                                            ),
                                            html.Li(
                                                "Il est possible de vider entièrement la boîte avec le bouton correspondant."
                                            ),
                                            html.Li(
                                                "L'affichage des spectres est possible en cliquant sur un fichier."
                                            ),
                                        ],
                                        style={"textAlign": "justify"},
                                    ),
                                    html.P(
                                        [
                                            html.Strong("Étape 3 : "),
                                            "Lorsque vous êtes satisfait des fichiers présents dans la boîte de sélection, cliquez sur ",
                                            html.Strong("« Confirmer la sélection »"),
                                            ".",
                                        ],
                                        style={"textAlign": "justify"},
                                    ),
                                ]
                            ),
                            title="2.2 Chargement des données",
                        ),
                        # ===================== 2.3 PRÉTRAITEMENT =====================
                        dbc.AccordionItem(
                            html.Div(
                                [
                                    html.P(
                                        "Cette section effectue le prétraitement sur les spectres qui seront prédits.",
                                        style={"textAlign": "justify"},
                                    ),
                                    html.Br(),
                                    html.P(
                                        [
                                            html.Strong("Étape 1 : "),
                                            "Les paramètres de prétraitement sont automatiquement appliqués selon le "
                                            "modèle sélectionné. Il est cependant possible de modifier la calibration "
                                            "si vous n'utilisez pas la sonde d'Optech.",
                                        ],
                                        style={"textAlign": "justify"},
                                    ),
                                    html.Br(),
                                    html.P(
                                        [
                                            html.Strong("Étape 2 : "),
                                            "Cliquez sur l'onglet ",
                                            html.Strong("« 8. Exécution »"),
                                            ".",
                                        ],
                                        style={"textAlign": "justify"},
                                    ),
                                    html.Ul(
                                        [
                                            html.Li(
                                                "Cliquez d'abord sur l'icône « Enregistrement » pour sauvegarder les paramètres."
                                            ),
                                            html.Li(
                                                "Cliquez ensuite sur « Démarrer » pour lancer le prétraitement."
                                            ),
                                            html.Li(
                                                "Cliquez sur « Stop » pour interrompre le traitement (les données ne seront"
                                                " pas sauvegardées)."
                                            ),
                                            html.Li(
                                                "Cliquez sur « Engrenage » pour modifier les paramètres de prétraitement."
                                            ),
                                        ],
                                        style={"textAlign": "justify"},
                                    ),
                                    html.P(
                                        "Il est normal que cette étape prenne quelques minutes.",
                                        style={"textAlign": "justify", "fontStyle": "italic"},
                                    ),
                                ]
                            ),
                            title="2.3 Prétraitement des données",
                        ),
                        # ===================== 2.4 PRÉDICTION =====================
                        dbc.AccordionItem(
                            html.Div(
                                [
                                    html.P(
                                        "Cette section affiche les prédictions selon le modèle choisi.",
                                        style={"textAlign": "justify"},
                                    ),
                                    html.Br(),
                                    html.P(
                                        [
                                            html.Strong("Étape 1 : "),
                                            "Cliquez sur ",
                                            html.Strong("« Démarrer la prédiction »"),
                                            " pour lancer l'analyse.",
                                        ],
                                        style={"textAlign": "justify"},
                                    ),
                                    html.Br(),
                                    html.P(
                                        [
                                            html.Strong("Étape 2 : "),
                                            "Les résultats sont affichés avec un pourcentage de confiance ou l'écart-type "
                                            "(à venir) selon le type de prédiction (classification ou quantification) .",
                                        ],
                                        style={"textAlign": "justify"},
                                    ),
                                    html.Ul(
                                        [
                                            html.Li(
                                                "Filtrer les prédictions avec un faible niveau de confiance (classification)"
                                                "ou un écart-type relatif élevé (quantification)."
                                            ),
                                            html.Li(
                                                "Cliquer sur un spectre pour voir les détails."
                                            ),
                                            html.Li(
                                                "Exporter les résultats en CSV si désiré en cliquant sur le bouton correspondant."
                                            ),
                                        ],
                                        style={"textAlign": "justify"},
                                    ),
                                ]
                            ),
                            title="2.4 Prédiction",
                        ),
                    ],
                    start_collapsed=True,
                    always_open=False,
                    style={"borderTop": "none"},
                ),
            ]
        ),
    ],
    style={
        "padding": "30px",
        "backgroundColor": "#fff",
        "minHeight": "100vh",
        "width": "100%",
        "margin": "0",
    },
)
