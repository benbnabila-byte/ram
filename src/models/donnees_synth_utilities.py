"""
utilities_synthetic.py
======================
Fonctions utilitaires pour la génération de données Raman synthétiques
et l'identification par classificateur One-Class SVM.

Sections :
  1. Chargement du spectre de référence
  2. Augmentation — bruit
  3. Augmentation — décalage spectral
  4. Augmentation — baselines
  5. Génération de la banque synthétique
  6. Interface avec le One-Class SVM
  7. Identification dans la banque RRUFF
"""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

# =============================================================================
# 1. CHARGEMENT DU SPECTRE DE RÉFÉRENCE
# =============================================================================


def load_reference_spectrum(filepath: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """
    Charge un spectre de référence depuis un fichier .txt deux colonnes
    (sans en-tête) : wavenumber  intensity.

    Returns
    -------
    wavenumbers : np.ndarray  (N,)
    intensities : np.ndarray  (N,)
    """
    data = np.loadtxt(filepath)
    wavenumbers = data[:, 0]
    intensities = data[:, 1]
    return wavenumbers, intensities


# =============================================================================
# 2. AUGMENTATION — BRUIT
# =============================================================================


def add_gaussian_noise(
    intensities: np.ndarray,
    snr_db_range: tuple[float, float] = (20.0, 40.0),
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Ajoute du bruit gaussien blanc à un spectre.

    Parameters
    ----------
    intensities     : spectre d'entrée (1D)
    snr_db_range    : (min_SNR, max_SNR) en dB — tiré aléatoirement
    rng             : générateur numpy (reproductibilité)

    Returns
    -------
    spectre bruité (1D, même shape)
    """
    if rng is None:
        rng = np.random.default_rng()

    snr_db = rng.uniform(*snr_db_range)
    signal_power = np.mean(intensities**2)
    noise_power = signal_power / (10 ** (snr_db / 10))
    noise = rng.normal(0, np.sqrt(noise_power), size=intensities.shape)
    return intensities + noise


def add_poisson_noise(
    intensities: np.ndarray,
    scale: float = 1.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Ajoute du bruit de Poisson (photon-counting noise).

    Parameters
    ----------
    scale : facteur d'échelle sur les photons (plus grand → moins de bruit relatif)
    """
    if rng is None:
        rng = np.random.default_rng()

    scaled = intensities * scale
    noisy = rng.poisson(np.clip(scaled, 0, None)).astype(float) / scale
    return noisy


# =============================================================================
# 3. AUGMENTATION — DÉCALAGE SPECTRAL
# =============================================================================


def apply_spectral_shift(
    wavenumbers: np.ndarray,
    intensities: np.ndarray,
    shift_range: tuple[float, float] = (-10.0, 10.0),
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Décale le spectre en wavenumber par interpolation linéaire,
    puis le ré-échantillonne sur la grille originale.

    Parameters
    ----------
    shift_range : (min_shift, max_shift) en cm⁻¹

    Returns
    -------
    intensités ré-interpolées sur la grille originale
    """
    if rng is None:
        rng = np.random.default_rng()

    shift = rng.uniform(*shift_range)
    shifted_wn = wavenumbers + shift
    resampled = np.interp(wavenumbers, shifted_wn, intensities, left=0.0, right=0.0)
    return resampled


# =============================================================================
# 4. AUGMENTATION — BASELINES
# =============================================================================


def _baseline_linear(
    wavenumbers: np.ndarray,
    amplitude_range: tuple[float, float] = (0.0, 0.15),
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Baseline linéaire entre deux ordonnées aléatoires.
    amplitude_range en unités d'intensité normalisée [0, 1]."""
    if rng is None:
        rng = np.random.default_rng()
    y0 = rng.uniform(*amplitude_range)
    y1 = rng.uniform(*amplitude_range)
    return np.linspace(y0, y1, len(wavenumbers))


def _baseline_polynomial(
    wavenumbers: np.ndarray,
    order: int = 3,
    amplitude_range: tuple[float, float] = (0.0, 0.05),
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Baseline polynomiale d'ordre variable avec coefficients aléatoires.
    Les wavenumbers sont normalisés en [-1, 1] pour éviter l'explosion des
    coefficients, puis les coefficients sont tirés directement en intensité."""
    if rng is None:
        rng = np.random.default_rng()
    wn_norm = 2.0 * (wavenumbers - wavenumbers[0]) / (wavenumbers[-1] - wavenumbers[0]) - 1.0
    coeffs = rng.uniform(*amplitude_range, size=order + 1)
    return np.polyval(coeffs, wn_norm)


def _baseline_exponential(
    wavenumbers: np.ndarray,
    amplitude_range: tuple[float, float] = (0.05, 0.30),
    decay_range: tuple[float, float] = (0.001, 0.008),
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Baseline fluorescente exponentielle décroissante.
    amplitude_range : hauteur initiale en intensité normalisée [0, 1].
    decay_range     : constante de décroissance en cm⁻¹."""
    if rng is None:
        rng = np.random.default_rng()
    A = rng.uniform(*amplitude_range)
    decay = rng.uniform(*decay_range)
    wn_shifted = wavenumbers - wavenumbers[0]
    return A * np.exp(-decay * wn_shifted)


def _baseline_spline(
    wavenumbers: np.ndarray,
    n_knots: int = 4,
    amplitude_range: tuple[float, float] = (0.0, 0.10),
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Baseline spline cubique naturelle avec points de contrôle aléatoires.
    amplitude_range en unités d'intensité normalisée [0, 1]."""
    if rng is None:
        rng = np.random.default_rng()
    knot_positions = np.linspace(wavenumbers[0], wavenumbers[-1], n_knots)
    knot_values = rng.uniform(*amplitude_range, size=n_knots)
    cs = CubicSpline(knot_positions, knot_values)
    return cs(wavenumbers)


BASELINE_FUNCTIONS: dict[str, Callable[..., np.ndarray]] = {
    "linear": _baseline_linear,
    "polynomial": _baseline_polynomial,
    "exponential": _baseline_exponential,
    "spline": _baseline_spline,
}


def add_baseline(
    wavenumbers: np.ndarray,
    intensities: np.ndarray,
    baseline_type: str = "polynomial",
    rng: np.random.Generator | None = None,
    **kwargs,
) -> np.ndarray:
    """
    Ajoute une baseline au spectre.

    Parameters
    ----------
    baseline_type : 'linear' | 'polynomial' | 'exponential' | 'spline'
    **kwargs      : paramètres passés à la fonction de baseline

    Returns
    -------
    spectre + baseline
    """
    if baseline_type not in BASELINE_FUNCTIONS:
        raise ValueError(f"baseline_type doit être parmi {list(BASELINE_FUNCTIONS)}")
    bl = BASELINE_FUNCTIONS[baseline_type](wavenumbers, rng=rng, **kwargs)
    return intensities + bl


def apply_peak_intensity_variation(
    wavenumbers: np.ndarray,
    intensities: np.ndarray,
    n_regions: int = 4,
    scale_range: tuple[float, float] = (0.3, 1.5),
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Multiplie l'intensité de différentes régions spectrales par des facteurs
    aléatoires indépendants — simule la variation d'orientation cristalline.
    Les transitions entre régions sont lissées pour éviter les discontinuités.
    """
    if rng is None:
        rng = np.random.default_rng()

    result = intensities.copy()
    n = len(wavenumbers)
    boundaries = np.linspace(0, n, n_regions + 1, dtype=int)
    scales = rng.uniform(*scale_range, size=n_regions)

    scale_vector = np.ones(n)
    for i in range(n_regions):
        start, end = boundaries[i], boundaries[i + 1]
        scale_vector[start:end] = scales[i]

    smooth_window = max(3, n // 20)
    scale_vector = uniform_filter1d(scale_vector, size=smooth_window)

    return result * scale_vector


def apply_peak_broadening(
    wavenumbers: np.ndarray,
    intensities: np.ndarray,
    sigma_range: tuple[float, float] = (0.5, 3.0),
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Applique un flou gaussien pour simuler l'élargissement des pics
    (variation de cristallinité, température, résolution instrumentale).
    """
    if rng is None:
        rng = np.random.default_rng()

    sigma = rng.uniform(*sigma_range)
    return gaussian_filter1d(intensities, sigma=sigma)


# =============================================================================
# 5. GÉNÉRATION DE LA BANQUE SYNTHÉTIQUE
# =============================================================================


def generate_synthetic_dataset(
    wavenumbers: np.ndarray,
    intensities: np.ndarray,
    n_samples: int = 1000,
    add_noise: bool = True,
    add_shift: bool = True,
    add_baseline_flag: bool = True,
    add_peak_variation: bool = True,
    add_broadening: bool = True,
    n_regions: int = 4,
    scale_range: tuple[float, float] = (0.2, 2.0),
    sigma_range: tuple[float, float] = (1.0, 4.0),
    noise_type: str = "gaussian",
    snr_db_range: tuple[float, float] = (30.0, 50.0),
    poisson_scale: float = 1.0,
    shift_range: tuple[float, float] = (-5.0, 5.0),
    baseline_types: list[str] | None = None,
    poly_order: int = 3,
    seed: int | None = None,
) -> pd.DataFrame:
    """
    Génère une banque de données synthétiques à partir d'un spectre de référence.

    Chaque ligne du DataFrame = un spectre augmenté.
    Les colonnes sont les wavenumbers (float) ; label = 1 (minéral cible).

    Parameters
    ----------
    n_samples          : nombre de spectres à générer
    add_noise          : active l'ajout de bruit
    add_shift          : active le décalage spectral
    add_baseline_flag  : active l'ajout d'une baseline
    baseline_types     : liste des types à utiliser (tirés aléatoirement par spectre)
                         ['linear', 'polynomial', 'exponential', 'spline']

    Returns
    -------
    pd.DataFrame de shape (n_samples, N_wavenumbers + 1)
        colonnes : wavenumbers + ['label']
    """
    if baseline_types is None:
        baseline_types = list(BASELINE_FUNCTIONS.keys())

    rng = np.random.default_rng(seed)
    rows = []

    for _ in range(n_samples):
        spec = intensities.copy()

        if add_peak_variation:
            spec = apply_peak_intensity_variation(
                wavenumbers, spec, n_regions=n_regions, scale_range=scale_range, rng=rng
            )

        if add_broadening:
            spec = apply_peak_broadening(wavenumbers, spec, sigma_range=sigma_range, rng=rng)

        if add_shift:
            spec = apply_spectral_shift(wavenumbers, spec, shift_range=shift_range, rng=rng)

        if add_baseline_flag:
            bl_type = str(rng.choice(baseline_types))
            extra = {"order": poly_order} if bl_type == "polynomial" else {}
            spec = add_baseline(wavenumbers, spec, baseline_type=bl_type, rng=rng, **extra)

        if add_noise:
            if noise_type == "gaussian":
                spec = add_gaussian_noise(spec, snr_db_range=snr_db_range, rng=rng)
            elif noise_type == "poisson":
                spec = add_poisson_noise(spec, scale=poisson_scale, rng=rng)
            else:
                raise ValueError("noise_type doit être 'gaussian' ou 'poisson'")

        rows.append(spec)

    df = pd.DataFrame(rows, columns=wavenumbers.astype(str))
    df["label"] = 1
    return df


# =============================================================================
# 6. INTERFACE AVEC LE ONE-CLASS SVM
# =============================================================================


def train_one_class_svm(
    X_train: np.ndarray,
    nu: float = 0.05,
    kernel: str = "rbf",
    gamma: str | float = "scale",
    use_pca: bool = True,
    n_components: int = 50,
) -> Pipeline:
    """
    Entraîne un pipeline StandardScaler + (PCA optionnel) + OneClassSVM
    uniquement sur les spectres positifs (minéral cible synthétique).

    Parameters
    ----------
    X_train      : spectres d'entraînement (n_samples, n_features) — positifs seulement
    nu           : borne supérieure sur la fraction d'outliers tolérée dans le train.
                   Valeur typique : 0.01–0.10. Plus nu est petit, frontière plus serrée.
    kernel       : noyau RBF recommandé pour données spectrales
    gamma        : paramètre du noyau RBF ('scale', 'auto', ou float)
    use_pca      : réduction dimensionnelle avant SVM (fortement recommandé)
    n_components : nombre de composantes PCA

    Returns
    -------
    pipeline sklearn entraîné (StandardScaler → PCA → OneClassSVM)
    """

    steps = [("scaler", StandardScaler())]
    if use_pca:
        steps.append(("pca", PCA(n_components=n_components)))
    steps.append(("ocsvm", OneClassSVM(nu=nu, kernel=kernel, gamma=gamma)))

    pipeline = Pipeline(steps)
    pipeline.fit(X_train)
    return pipeline


def get_decision_scores(
    pipeline: Pipeline,
    X: np.ndarray,
) -> np.ndarray:
    """
    Retourne le score de décision du One-Class SVM pour chaque spectre.

    Score > 0  → inlier  (ressemble au minéral d'entraînement)
    Score < 0  → outlier (différent)

    Plus le score est élevé, plus le spectre ressemble aux positifs.

    Returns
    -------
    scores : np.ndarray (n_samples,)
    """
    return pipeline.decision_function(X)


# =============================================================================
# 7. IDENTIFICATION DANS LA BANQUE RRUFF
# =============================================================================


def identify_mineral_in_database(
    pipeline: Pipeline,
    rruff_df: pd.DataFrame,
    target_mineral: str,
    spectrum_col: str = "y_preprocessed",
    mineral_col: str = "name",
    meta_cols: list[str] | None = None,
    threshold: float = 0.0,
) -> pd.DataFrame:
    """
    Applique le One-Class SVM sur toute la banque RRUFF prétraitée.

    Conçu pour fonctionner avec le format de sortie de preprocess_dataframe_to_df(),
    où chaque spectre est stocké comme une liste dans une colonne (ex: y_preprocessed).

    Parameters
    ----------
    pipeline        : pipeline entraîné par train_one_class_svm()
    rruff_df        : DataFrame issu de preprocess_dataframe_to_df()
    target_mineral  : nom du minéral cible (pour calcul rappel/précision)
    spectrum_col    : colonne contenant les spectres prétraités (listes/arrays)
    mineral_col     : colonne contenant le nom du minéral
    meta_cols       : colonnes méta supplémentaires à conserver dans le résultat
    threshold       : seuil sur le score de décision (0.0 = frontière SVM)

    Returns
    -------
    pd.DataFrame des spectres identifiés avec colonnes méta + 'score' + 'predicted'
    """
    X = np.vstack(rruff_df[spectrum_col].values)
    scores = get_decision_scores(pipeline, X)

    keep_cols = [mineral_col]
    if meta_cols:
        keep_cols += [c for c in meta_cols if c in rruff_df.columns]

    results = rruff_df[keep_cols].copy().reset_index(drop=True)
    results["score"] = scores
    results["predicted"] = (scores >= threshold).astype(int)

    identified = results[results["predicted"] == 1].copy()
    return identified


def summarize_identification(
    identified_df: pd.DataFrame,
    rruff_df: pd.DataFrame,
    target_mineral: str,
    mineral_col: str = "name",
) -> dict:
    """
    Résume les résultats : vrais positifs, faux positifs, rappel, précision.

    Parameters
    ----------
    mineral_col : nom de la colonne minéral dans les deux DataFrames (défaut: 'name')

    Returns
    -------
    dict avec n_identified, n_true_target, n_false_positives,
              recall_%, precision_%, breakdown (DataFrame par minéral)
    """
    n_true_in_db = (rruff_df[mineral_col] == target_mineral).sum()
    n_identified = len(identified_df)

    true_positives = (
        (identified_df[mineral_col] == target_mineral).sum()
        if mineral_col in identified_df.columns
        else None
    )
    false_positives = n_identified - true_positives if true_positives is not None else None

    recall = (
        round(true_positives / n_true_in_db * 100, 1)
        if (n_true_in_db > 0 and true_positives is not None)
        else None
    )
    precision = (
        round(true_positives / n_identified * 100, 1)
        if (n_identified > 0 and true_positives is not None)
        else None
    )

    breakdown = (
        identified_df[mineral_col].value_counts().reset_index()
        if mineral_col in identified_df.columns
        else None
    )

    return {
        "n_identified": n_identified,
        "n_true_target": true_positives,
        "n_false_positives": false_positives,
        "recall_%": recall,
        "precision_%": precision,
        "breakdown": breakdown,
    }
