OPTIONS_AGG_METHODS = [
    {"label": "Aucune", "value": "none"},
    {"label": "Moyenne", "value": "mean"},
    {"label": "Médiane", "value": "median"},
]

OPTIONS_NOISE_WAVELET = [
    {"label": "Daubechies 8 (lissage fort)", "value": "db8"},
    {"label": "Symlet 8 (très équilibré)", "value": "sym8"},
    {"label": "Symlet 6 (recommandé)", "value": "sym6"},
    {"label": "Coiflet 4 (analyse fine / dérivées)", "value": "coif4"},
    {"label": "Daubechies 4 (préserve petits pics)", "value": "db4"},
]  # à ajuster selon les besoins

OPTIONS_BASELINE_METHOD = [
    {"label": "Moindres carrés asymétriques (ALS)", "value": "als"},
    {
        "label": "Moindres carrés pénalisés à repondération itérative adaptative (AIR-PLS)",
        "value": "airpls",
    },
    {
        "label": "Écrêtage de pics itératif non-linéaire sensible aux statistiques (SNIP)",
        "value": "snip",
    },
]

OPTIONS_NORMALIZATION_METHOD = [
    {"label": "Variable normale standard (SNV)", "value": "snv"},
    {"label": "Mise à l'échelle min–max", "value": "minmax"},
    {"label": "Normalisation par l'aire (aire unitaire)", "value": "area"},
]

OPTIONS_RESAMPLING_MODE = [
    {"label": "Nombre de points fixe", "value": "n_points"},
    {"label": "Pas Δν fixe ", "value": "step"},
]

OPTIONS_RESAMPLING_METHOD = [
    {"label": "Linéaire", "value": "linear"},
    {"label": "Quadratique", "value": "quadratic"},
    {"label": "Cubique", "value": "cubic"},
]

OPTIONS_FEATURES_ADJUSTMENT_BASELINE = [
    {"label": "Linéaire", "value": "linear"},
    {"label": "Constante", "value": "constant"},
    {"label": "Aucune", "value": "none"},
]

OPTIONS_FEATURES_RETAINED_SORT_CRITERION = [
    {"label": "Aire", "value": "area"},
    {"label": "Amplitude", "value": "amplitude"},
    {"label": "Qualité du fit", "value": "quality"},
]
