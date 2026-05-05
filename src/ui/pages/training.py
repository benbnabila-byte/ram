import dash_bootstrap_components as dbc
from dash import html, register_page

register_page(__name__, path="/entrainement", name="Entraînement")

layout = html.Div(
    [
        html.H2("Entraînement"),
        html.P(
            "Ici se trouve une explication détaillée de tous les sous-modules d'entraînement.",
            style={"textAlign": "justify"},
        ),
        dbc.Accordion(
            [
                dbc.AccordionItem(
                    html.Div(
                        [
                            html.P(
                                "Cette section permet de choisir les spectres "
                                "qui seront prétraités et utilisés pour l'entraînement."
                            ),
                            html.Br(),
                            html.P(
                                [
                                    html.Strong("Étape 1 : "),
                                    "Il est possible d'utiliser des spectres déjà présents ou "
                                    "d'importer de nouveaux spectres.",
                                ]
                            ),
                            html.Ul(
                                [
                                    html.Li(
                                        [
                                            html.Strong("Données internes : "),
                                            "cliquez sur « Données internes », sélectionnez les fichiers "
                                            "à téléverser en utilisant la barre de recherche. Choisissez "
                                            "ensuite la méthode d'agrégation ainsi que la taille des "
                                            "groupes qui seront combinés, puis cliquez sur "
                                            "« Ajouter à la sélection ».",
                                        ]
                                    ),
                                    html.Li(
                                        [
                                            html.Strong("Import utilisateur : "),
                                            "cliquez sur « Import utilisateur », sélectionnez "
                                            "les fichiers à téléverser en cliquant sur "
                                            "« Parcourir ». Choisissez "
                                            "ensuite la méthode d'agrégation ainsi que la taille des "
                                            "groupes qui seront combinés, puis cliquez sur "
                                            "« Ajouter les fichiers téléchargés à la sélection ». ",
                                            html.Em(
                                                "Les fichiers doivent être en format asc et nommées "
                                                "selon le format fourni dans le guide utilisateur."
                                            ),
                                        ]
                                    ),
                                ]
                            ),
                            html.Br(),
                            html.P(
                                [
                                    html.Strong("Étape 2 : "),
                                    "Tous les fichiers présents dans la boîte « Sélection pour "
                                    "entraînement » seront utilisés lorsque vous cliquerez sur "
                                    "« Confirmer la sélection ».",
                                ]
                            ),
                            html.Ul(
                                [
                                    html.Li(
                                        "Pour retirer des fichiers non désirés, sélectionnez-les "
                                        "puis cliquez sur « Retirer »."
                                    ),
                                    html.Li(
                                        "Il est également possible de vider entièrement la boîte "
                                        "en cliquant sur le bouton correspondant."
                                    ),
                                    html.Li(
                                        "L'affichage des spectres est possible en cliquant sur "
                                        "le fichier correspondant."
                                    ),
                                ]
                            ),
                            html.Br(),
                            html.P(
                                [
                                    html.Strong("Étape 3 : "),
                                    "Lorsque vous êtes satisfait des fichiers présents dans la "
                                    "boîte de sélection, cliquez sur « Confirmer la sélection ».",
                                ]
                            ),
                        ]
                    ),
                    title="1.1 Chargement des données",
                ),
                dbc.AccordionItem(
                    html.Div(
                        [
                            html.P(
                                "Cette section permet de configurer les "
                                "paramètres de prétraitement ainsi que les valeurs des spectres "
                                "à extraire."
                            ),
                            html.Br(),
                            html.P(
                                [
                                    html.Strong("Étape 1 : "),
                                    "Dans l'onglet « Accueil », choisissez les étapes de "
                                    "prétraitement que vous souhaitez appliquer à vos spectres.",
                                ],
                                className="mb-3",
                            ),
                            html.P(
                                [
                                    html.Strong("Étape 2 : "),
                                    "Dans l'onglet « Accueil », sélectionnez les éléments de "
                                    "sortie désirés. Il est nécessaire de calculer les dérivées "
                                    "afin de permettre l'extraction des pics.",
                                ],
                                className="mb-1",
                            ),
                            html.P(
                                html.Em(
                                    "Attention : l'ajout d'éléments de sortie peut augmenter "
                                    "considérablement le temps de traitement des spectres."
                                ),
                                className="mb-3",
                            ),
                            html.P(
                                [
                                    html.Strong("Étape 3 : "),
                                    "Selon les étapes de prétraitement choisies, il est possible "
                                    "de modifier les paramètres dans les onglets correspondants. "
                                    "Ces onglets sont automatiquement remplis avec les "
                                    "paramètres par défaut. Si vos données ne proviennent pas de "
                                    "la sonde Optech,il faut créer une nouvelle calibration.",
                                ],
                                className="mb-1",
                            ),
                            html.P(
                                html.Em(
                                    "Une explication complète des paramètres de prétraitement et "
                                    "de la création d'une calibration est disponible dans le "
                                    "guide utilisateur."
                                ),
                                className="mb-3",
                            ),
                            html.Div(
                                [
                                    html.P(
                                        [
                                            html.Strong("Étape 4 : "),
                                            "Cliquez sur l'onglet « 8. Exécution ».",
                                        ],
                                        className="mb-2",
                                    ),
                                    html.Ul(
                                        [
                                            html.Li(
                                                "Cliquez d'abord sur l'icône « Enregistrement » afin de sauvegarder les paramètres."
                                            ),
                                            html.Li(
                                                "Cliquez ensuite sur l'icône « Démarrer » pour lancer le prétraitement."
                                            ),
                                            html.Li(
                                                "Il est possible d'interrompre le traitement en cliquant sur l'icône « Stop ». "
                                                "Cependant, si le processus est arrêté, les données ne sont pas enregistrées "
                                                "et le prétraitement devra être recommencé au complet."
                                            ),
                                            html.Li(
                                                "En cliquant sur l'icône « Engrenage », il est possible de retourner modifier "
                                                "la sélection des paramètres de prétraitement."
                                            ),
                                        ],
                                        className="mb-1",
                                    ),
                                ]
                            ),
                            html.P(
                                html.Em("Il est normal que cette étape prenne quelques minutes."),
                                className="mb-1",
                            ),
                        ]
                    ),
                    title="1.2 Prétraitement des données",
                ),
                dbc.AccordionItem(
                    html.Div(
                        [
                            html.P(
                                "Cette section permet de sélectionner "
                                "le type d'entraînement, de configurer les paramètres du modèle et de lancer "
                                "l'entraînement."
                            ),
                            html.Br(),
                            html.P(
                                [
                                    html.Strong("Étape 1 : "),
                                    "Dans l'onglet « Accueil », choisissez le type d'entraînement "
                                    "(classification ou quantification) ainsi que le type de données "
                                    "à utiliser pour l'entraînement.",
                                ],
                                className="mb-1",
                            ),
                            html.P(
                                html.Em(
                                    "Pour effectuer un entraînement en quantification, chaque spectre doit "
                                    "être associé à une valeur de concentration (g/L). "
                                    "Ainsi, seuls les spectres dans l'état A ou A2 peuvent être acceptés."
                                ),
                                className="mb-3",
                            ),
                            html.P(
                                [
                                    html.Strong("Étape 2 : "),
                                    "Choisissez un modèle d'intelligence artificielle approprié dans la "
                                    "liste des modèles disponibles et modifiez les paramètres "
                                    "d'entraînement au besoin.",
                                ],
                                className="mb-3",
                            ),
                            html.P(
                                [html.Strong("Étape 3 : "), "Cliquez sur l'onglet « Exécution »."]
                            ),
                            html.Ul(
                                [
                                    html.Li(
                                        "Cliquez d'abord sur l'icône « Enregistrement » afin de "
                                        "sauvegarder les paramètres."
                                    ),
                                    html.Li(
                                        "Cliquez ensuite sur l'icône « Démarrer » pour lancer l'entraînement."
                                    ),
                                ]
                            ),
                            html.P(
                                html.Em(
                                    "La durée de l'entraînement peut varier de quelques secondes "
                                    "à plusieurs minutes selon le modèle choisi et la quantité de "
                                    "données utilisées. Pour interrompre l'entraînement au besoin, "
                                    "il faut actualiser la fenêtre du navigateur."
                                ),
                                className="mb-3",
                            ),
                            html.P(
                                [
                                    html.Strong("Étape 4 : "),
                                    "Une fois l'entraînement terminé, consultez la section "
                                    "« Évaluation du modèle » pour analyser les performances "
                                    "du modèle entraîné.",
                                ]
                            ),
                        ]
                    ),
                    title="1.3 Choix d'un modèle IA",
                ),
            ],
            start_collapsed=True,
            always_open=False,
            style={"borderTop": "none"},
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
