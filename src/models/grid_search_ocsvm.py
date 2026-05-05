"""
grid_search_ocsvm.py
====================
Recherche de la meilleure combinaison de paramètres pour le One-Class SVM
sur les données synthétiques de Calcite.

Usage :
    cd RamanAI
    python src/models/grid_search_ocsvm.py

Résultats sauvegardés dans :
    data/grid_search_results.csv
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterGrid

# ── Imports projet ────────────────────────────────────────────────────────
from models.donnees_synth_utilities import (
    generate_synthetic_dataset,
    get_decision_scores,
    load_reference_spectrum,
    train_one_class_svm,
)
from preprocessing.database_to_preprocess import load_db_csv_folder
from preprocessing.preprocess_to_AI import preprocess_dataframe_to_df

# ── Chemins (relatifs à la racine du projet) ──────────────────────────────
ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "src"
sys.path.insert(0, str(SRC_DIR))

REFERENCE_SPECTRUM_PATH = ROOT_DIR / "notebooks" / "data_donnes_synth" / "calcite_ref.txt"
DATA_DIR = ROOT_DIR / "data" / "external" / "rruff_less_reduced" / "csv"
OUTPUT_CSV = ROOT_DIR / "notebooks" / "data_donnes_synth" / "grid_search_results.csv"


# =============================================================================
# CONSTANTES
# =============================================================================
TARGET_MINERAL = "Calcite"
N_SAMPLES = 1000  # réduit pour accélérer la grille (2000 en prod)
SEED = 42
THRESHOLD = 0.0  # frontière naturelle du One-Class SVM

# Config preprocessing — identique au notebook
CFG = {
    "roi": {"enabled": True, "min": 126.0, "max": 1376.3},
    "noise": {"enabled": True, "method": "savgol", "window": 11, "polyorder": 3},
    "baseline": {"enabled": True, "method": "als", "lam": 1e5, "p": 0.01, "niter": 10},
    "normalize": {"enabled": True, "method": "minmax"},
    "resample": {"enabled": True, "n_points": 1600},
    "deriv": {"enabled": False, "window": 21, "polyorder": 3, "output_order": 0},
    "feature_extraction": {"enabled": False},
}


def _param_key(params: dict) -> frozenset:
    """Clé déterministe pour identifier une combinaison de paramètres."""
    return frozenset(
        (k, tuple(v) if isinstance(v, (list, tuple)) else v) for k, v in params.items()
    )


def load_completed_params(csv_path: Path) -> set:
    if not csv_path.exists():
        return set()

    # Fichier vide → repartir de zéro
    if csv_path.stat().st_size == 0:
        return set()

    df = pd.read_csv(csv_path)
    # On ignore les lignes avec erreurs (f1 == NaN)
    df = df.dropna(subset=["f1"])

    param_cols = [
        "snr_db_range",
        "shift_range",
        "poly_order",
        "scale_range",
        "sigma_range",
        "nu",
        "n_components",
        "gamma",
    ]
    # Les colonnes tuple sont stockées comme strings dans le CSV → eval()
    completed = set()
    for _, row in df.iterrows():
        entry = {}
        for col in param_cols:
            val = row[col]
            if isinstance(val, str) and val.startswith("("):
                val = eval(val)  # "(20, 40)" → (20, 40)
            entry[col] = val
        completed.add(_param_key(entry))

    return completed


# =============================================================================
# CHARGEMENT DES DONNÉES (une seule fois)
# =============================================================================
def load_data():
    print("── Chargement du spectre de référence...")
    wavenumbers, intensities = load_reference_spectrum(REFERENCE_SPECTRUM_PATH)
    print(f"   {len(wavenumbers)} points, {wavenumbers[0]:.1f}–{wavenumbers[-1]:.1f} cm⁻¹")

    print("── Chargement et prétraitement de la banque RRUFF...")
    spectra_df = load_db_csv_folder(str(DATA_DIR), name_col="sample_name")
    preprocessed_df = preprocess_dataframe_to_df(spectra_df, config=CFG, n_workers=1)

    X_rruff = np.vstack(preprocessed_df["y_preprocessed"].values)
    calcite_mask = preprocessed_df["name"] == TARGET_MINERAL
    n_true = calcite_mask.sum()
    n_non_target = (~calcite_mask).sum()

    print(f"   {len(preprocessed_df)} spectres chargés — {n_true} {TARGET_MINERAL}")
    return wavenumbers, intensities, X_rruff, calcite_mask.values, n_true, n_non_target


# =============================================================================
# UNE ITÉRATION DE LA GRILLE
# =============================================================================
def evaluate_params(params, wavenumbers, intensities, X_rruff, calcite_mask, n_true, n_non_target):
    """
    Génère les synthétiques, les prétraite, entraîne le One-Class SVM,
    évalue sur X_rruff et retourne les métriques.
    """
    # 1. Générer les synthétiques
    synthetic_df = generate_synthetic_dataset(
        wavenumbers=wavenumbers,
        intensities=intensities,
        n_samples=N_SAMPLES,
        add_noise=True,
        add_shift=True,
        add_baseline_flag=True,
        noise_type="gaussian",
        snr_db_range=params["snr_db_range"],
        shift_range=params["shift_range"],
        baseline_types=["polynomial"],
        poly_order=params["poly_order"],
        add_peak_variation=True,
        scale_range=params["scale_range"],
        add_broadening=True,
        sigma_range=params["sigma_range"],
        seed=SEED,
    )

    # 2. Prétraiter les synthétiques avec le même pipeline
    synth_input_df = pd.DataFrame(
        {
            "x": [wavenumbers.tolist()] * len(synthetic_df),
            "y": [
                synthetic_df.drop(columns=["label"]).iloc[i].values.tolist()
                for i in range(len(synthetic_df))
            ],
            "name": "Calcite_synth",
        }
    )
    synth_preprocessed_df = preprocess_dataframe_to_df(synth_input_df, config=CFG, n_workers=1)
    X_train = np.vstack(synth_preprocessed_df["y_preprocessed"].values)

    # 3. Entraîner le One-Class SVM
    ocsvm = train_one_class_svm(
        X_train,
        nu=params["nu"],
        kernel="rbf",
        gamma=params["gamma"],
        use_pca=True,
        n_components=params["n_components"],
    )

    # 4. Évaluer sur toute la banque RRUFF
    scores = get_decision_scores(ocsvm, X_rruff)
    predicted = scores >= THRESHOLD

    tp = int((predicted & calcite_mask).sum())
    fp = int((predicted & ~calcite_mask).sum())
    fn = n_true - tp

    recall = tp / n_true if n_true > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    fp_rate = fp / n_non_target if n_non_target > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        **params,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "recall": round(recall, 4),
        "precision": round(precision, 4),
        "fp_rate": round(fp_rate, 4),
        "f1": round(f1, 4),
    }


# =============================================================================
# GRILLE DE PARAMÈTRES
# =============================================================================
PARAM_GRID = ParameterGrid(
    {
        # ── Augmentations synthétiques ────────────────────────────────────────
        "snr_db_range": [(20, 40), (30, 50)],
        "shift_range": [(-5, 5), (-15, 15)],
        "poly_order": [2, 3],
        "scale_range": [(0.3, 1.5), (0.2, 2.0), (0.5, 1.2)],
        "sigma_range": [(0.5, 2.0), (1.0, 4.0)],
        # ── One-Class SVM ─────────────────────────────────────────────────────
        "nu": [0.05, 0.10, 0.20],
        "n_components": [3, 10, 30, 50],
        "gamma": ["scale", 0.001, 0.01],
    }
)


# =============================================================================
# BOUCLE PRINCIPALE
# =============================================================================
if __name__ == "__main__":
    wavenumbers, intensities, X_rruff, calcite_mask, n_true, n_non_target = load_data()

    n_total = len(PARAM_GRID)

    # ── Chargement du checkpoint ──────────────────────────────────────────
    completed = load_completed_params(OUTPUT_CSV)
    n_skip = len(completed)
    if n_skip:
        print(f"── Resume : {n_skip} combinaisons déjà traitées, skippées ──\n")

    # Recharger les résultats existants si on reprend
    results = []
    if OUTPUT_CSV.exists() and n_skip:
        results = pd.read_csv(OUTPUT_CSV).to_dict("records")

    print(
        f"── Démarrage de la grille : {n_total} combinaisons "
        f"({n_total - n_skip} restantes) ──\n"
    )

    best_f1 = max((r["f1"] for r in results if r.get("f1") is not None), default=-1.0)
    best_row = next((r for r in results if r.get("f1") == best_f1), None)
    t_start = time.time()

    for i, params in enumerate(PARAM_GRID):
        # ── Skip si déjà traité ───────────────────────────────────────────
        if _param_key(params) in completed:
            continue

        t0 = time.time()
        try:
            row = evaluate_params(
                params, wavenumbers, intensities, X_rruff, calcite_mask, n_true, n_non_target
            )
            results.append(row)

            if row["f1"] > best_f1:
                best_f1 = row["f1"]
                best_row = row

            elapsed = time.time() - t0
            n_done = len([r for r in results if r.get("f1") is not None])
            total_elapsed = time.time() - t_start
            eta = (total_elapsed / max(n_done - n_skip, 1)) * (n_total - n_done)

            print(
                f"[{i+1:>4}/{n_total}] "
                f"tp={row['tp']}/20  fp={row['fp']:<4}  "
                f"F1={row['f1']:.3f}  recall={row['recall']:.2f}  "
                f"prec={row['precision']:.2f}  "
                f"({elapsed:.1f}s, ETA {eta/60:.1f}min)"
            )

        except Exception as e:
            print(f"[{i+1:>4}/{n_total}] ✗ ERREUR : {e} | params={params}")
            results.append(
                {
                    **params,
                    "tp": None,
                    "fp": None,
                    "fn": None,
                    "recall": None,
                    "precision": None,
                    "fp_rate": None,
                    "f1": None,
                }
            )

        if (i + 1) % 10 == 0:
            pd.DataFrame(results).sort_values("f1", ascending=False, na_position="last").to_csv(
                OUTPUT_CSV, index=False
            )

    # ── Sauvegarde finale ─────────────────────────────────────────────────
    results_df = pd.DataFrame(results).sort_values("f1", ascending=False, na_position="last")
    results_df.to_csv(OUTPUT_CSV, index=False)

    total_time = time.time() - t_start
    print(f"\n── Terminé en {total_time/60:.1f} min ──")
    print(f"Résultats sauvegardés dans : {OUTPUT_CSV}")
    print("\n── Top 5 combinaisons (F1) ──")
    print(results_df.head(5).to_string(index=False))

    print("\n── Meilleure combinaison ──")
    if best_row is not None:
        print("\n── Meilleure combinaison ──")
        for k, v in best_row.items():
            print(f"  {k:<15} : {v}")
    else:
        print("\n── Aucune combinaison complétée ──")
