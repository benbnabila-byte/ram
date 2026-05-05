"""
Purpose: Compare performances of different classifiers (SVM, RF, GBDT)
         on raw vs preprocessed Raman data.
"""

import os
import time

import numpy as np
from sklearn.model_selection import train_test_split

from evaluation.evaluate_classification import evaluate_model
from models.gbdt_classifier import PcaGBDTClassifier
from models.random_forest_classifier import PcaRandomForestClassifier
from models.svm_classifier import PcaSvmClassifier

# === Import des modules internes ===
from preprocessing.database_to_preprocess import load_db_csv_folder
from preprocessing.preprocess_to_AI import preprocess_dataframe_to_df

# -------------------------------------------------------------------------
# 🔹 Paramètres du test
# -------------------------------------------------------------------------
MODEL_NAME = "rf"  # Choix: "svm", "rf", "gbdt"
USE_PCA = True
N_COMPONENTS = 80
N_POINTS = 2000  # uniform length for raw data comparison
DATA_DIR = os.path.join(os.getcwd(), "data", "external", "rruff_reduced", "csv")


# -------------------------------------------------------------------------
# MODEL FACTORY
# -------------------------------------------------------------------------
def get_model(name: str):
    if name == "svm":
        return PcaSvmClassifier(n_components=N_COMPONENTS if USE_PCA else None)

    elif name == "rf":
        return PcaRandomForestClassifier(n_components=N_COMPONENTS if USE_PCA else None)

    elif name == "gbdt":
        return PcaGBDTClassifier(n_components=N_COMPONENTS if USE_PCA else None)

    else:
        raise ValueError(f"Unknown model: {name}")


# -------------------------------------------------------------------------
# 1) LOAD RAW SPECTRA
# -------------------------------------------------------------------------
print("\n===============================")
print("🔹 Loading and preparing raw spectra")
print("===============================")

spectra_df = load_db_csv_folder(DATA_DIR, name_col="sample_name")


# -------------------------------------------------------------------------
# 2) TRAIN/TEST SPLIT
# -------------------------------------------------------------------------
processed_vectors = np.stack(spectra_df["y"].to_numpy())
labels = np.stack(spectra_df["name"].to_numpy())

X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(
    processed_vectors, labels, test_size=0.2, stratify=labels, random_state=42
)


# -------------------------------------------------------------------------
# 3) TRAIN ON RAW DATA
# -------------------------------------------------------------------------
print("\n===============================")
print("🔹 Training on raw data")
print("===============================")

model_raw = get_model(MODEL_NAME)
model_raw.train(X_train_raw, y_train_raw)
y_pred_raw = model_raw.predict(X_test_raw)
y_proba_raw = model_raw.predict_proba(X_test_raw)

evaluate_model(
    y_true=y_test_raw,
    y_pred=y_pred_raw,
    y_proba=y_proba_raw,
    labels=np.unique(labels),
    title=f"{MODEL_NAME.upper()} – Raw data",
)


# -------------------------------------------------------------------------
# 4) PREPROCESS USING RamanPreprocessPipeline
# -------------------------------------------------------------------------
print("\n===============================")
print("🔹 Full Raman preprocessing on spectra")
print("===============================")

cfg = {
    # Region of interest applied immediately after raw sanitation
    # Example requested: focus on Raman shift 0–1500 cm^-1
    "roi": {"enabled": True, "min": 0.0, "max": 1500.0},
    # Denoising / baseline / normalization
    "noise": {"enabled": True, "method": "savgol", "window": 11, "polyorder": 3},
    "baseline": {"enabled": True, "method": "als", "lam": 1e5, "p": 0.01, "niter": 10},
    "normalize": {"enabled": True, "method": "minmax"},
    # Common grid for y_preprocessed
    "resample": {"enabled": True, "n_points": 2048},
    # Derivatives (computed on x_preprocessed with delta = median(diff(x)))
    "deriv": {"enabled": True, "window": 21, "polyorder": 3, "output_order": 0},
    # Peak picking + features
    # "feature_extraction": {
    #     "enabled": True,
    #     # Force a common grid BEFORE derivatives/peaks (kept here explicit)
    #     "resample_n_points": 2048,
    #     # Use zero-crossing of d1 + negative d2 (maxima)
    #     "peak_method": "derivative_zero",
    #     # Peak selection parameters
    #     "prominence": None,  # auto
    #     "y_min_frac_of_max": 0.02,
    #     "curvature_sigma_mult": 2.0,
    #     "distance_cm1": 8.0,
    #     "max_peaks": 200,
    #     # Keep the 10 main peaks
    #     "top_k": 10,
    #     "rank_by": "amplitude",
    # },
}

start = time.time()
preprocessed_df = preprocess_dataframe_to_df(spectra_df, config=cfg)
end = time.time()

print(f"Preprocessed {len(preprocessed_df)} spectra in {end - start:.2f} seconds.")
print(preprocessed_df.head())

lengths = [len(arr) for arr in preprocessed_df["y_preprocessed"]]
unique_lengths = set(lengths)

if len(unique_lengths) == 1:
    # Already correct
    print(f"All spectra are already the same length ✔ ({unique_lengths.pop()} points)")
    preprocessed_vectors = np.stack(preprocessed_df["y_preprocessed"].to_numpy())
    print("preprocessed_vectors shape:", preprocessed_vectors.shape)

else:
    # Padding required
    print("Spectra have different lengths")

labels_proc = labels  # classes unchanged


# -------------------------------------------------------------------------
# 5) TRAIN/TEST SPLIT FOR PROCESSED DATA
# -------------------------------------------------------------------------
X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(
    preprocessed_vectors, labels_proc, test_size=0.2, random_state=42, stratify=labels_proc
)


# -------------------------------------------------------------------------
# 6) TRAIN ON PREPROCESSED DATA
# -------------------------------------------------------------------------
print("\n===============================")
print("🔹 Training on preprocessed spectra")
print("===============================")

model_proc = get_model(MODEL_NAME)
model_proc.train(X_train_p, y_train_p)
y_pred_p = model_proc.predict(X_test_p)
y_proba_p = model_proc.predict_proba(X_test_p)

evaluate_model(
    y_true=y_test_p,
    y_pred=y_pred_p,
    y_proba=y_proba_p,
    labels=np.unique(labels_proc),
    title=f"{MODEL_NAME.upper()} – Preprocessed data",
)

print("\n✅ Comparison finished.")
