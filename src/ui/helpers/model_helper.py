from __future__ import annotations

import numpy as np

# Helpers partagés entre training_runners.py et analysis_predict.py.
# Contient la logique commune d'identification et de décodage de labels,
# indépendante du contexte (entraînement vs prédiction).


def decode_label(model, label_raw, classes: list[str]) -> str:
    """
    Décode un label brut (entier ou encodé) en nom de classe lisible.

    Ordre de priorité :
      1. label_encoder attaché au modèle (sklearn wrappe souvent les labels)
      2. indexation dans la liste classes fournie
      3. str() brut en dernier recours

    Utilisé en classification multiclasse ET en identification binaire
    (quantification), où le label est 0 ou 1.
    """
    if hasattr(model, "label_encoder") and model.label_encoder is not None:
        return str(model.label_encoder.inverse_transform([label_raw])[0])
    if classes and isinstance(label_raw, (int, np.integer)):
        idx = int(label_raw)
        return classes[idx] if idx < len(classes) else str(label_raw)
    return str(label_raw)


# =============================================================================
# Identification binaire par substance
# =============================================================================


def identify_substance(id_model, X: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Identification binaire vectorisée pour une substance donnée.

    Paramètres
    ----------
    id_model : modèle classificateur binaire (présence / absence)
    X        : matrice (n_samples, n_features)

    Retourne
    --------
    presence_arr : np.ndarray[int] de forme (n_samples,), valeurs 0 ou 1
    proba_arr    : np.ndarray[float] de forme (n_samples,) si predict_proba
                   disponible, sinon None
    """
    labels_raw = id_model.predict(X)
    presence_arr = np.array([int(decode_label(id_model, p, [])) for p in labels_raw], dtype=int)

    proba_arr = None
    if hasattr(id_model, "predict_proba"):
        probas = id_model.predict_proba(X)
        # Probabilité de la classe positive (présence = 1)
        # predict_proba retourne (n_samples, n_classes) — on prend la colonne 1
        try:
            proba_arr = probas[:, 1].astype(float)
        except IndexError:
            proba_arr = np.max(probas, axis=1).astype(float)

    return presence_arr, proba_arr
