import json
import warnings
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
from scipy.optimize import brentq
from scipy.signal import find_peaks

# ─────────────────────────────────────────────────────────────────────────────
# Helpers internes
# ─────────────────────────────────────────────────────────────────────────────


def _apply_poly(x: np.ndarray, coeffs: list[float], order: int) -> np.ndarray:
    """Évalue le polynôme pixels → cm⁻¹.

    coeffs suit la convention np.polyfit : [a_n, ..., a_1, a_0]
    """
    return np.polyval(coeffs, x)


def _load_response_txt(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Charge un fichier texte à deux colonnes (Wavenumber  CalibFactor)."""
    data = np.loadtxt(path, skiprows=1)
    return data[:, 0], data[:, 1]


def correct_instrument_response(
    x_cm1: np.ndarray,
    y: np.ndarray,
    response_file: str,
) -> np.ndarray:
    """Multiplie y par le facteur de calibration interpolé sur x_cm1."""
    wn, cf = _load_response_txt(response_file)
    cf_interp = np.interp(x_cm1, wn, cf, left=cf[0], right=cf[-1])
    # Évite la division par zéro
    cf_interp = np.where(np.abs(cf_interp) < 1e-12, 1.0, cf_interp)
    return y / cf_interp


def _normalize_spectrum(y: np.ndarray) -> tuple[np.ndarray, bool]:
    """Normalise y entre 0 et 1. Retourne (y_norm, was_already_normalized)."""
    y = np.asarray(y, dtype=float)
    y_min, y_max = y.min(), y.max()
    if y_max - y_min < 1e-12:
        raise ValueError("Spectre plat (max - min ≈ 0) — impossible de normaliser.")
    y_norm = (y - y_min) / (y_max - y_min)
    already = bool(y_min >= -1e-6 and y_max <= 1.0 + 1e-6)
    return y_norm, already


# ─────────────────────────────────────────────────────────────────────────────
# Construction de l'artifact depuis les paires de pics
# ─────────────────────────────────────────────────────────────────────────────


def build_calibration_from_pairs(
    peak_pairs: dict[str, dict[str, list[float]]],
    order: int = 2,
    artifact_path: str | None = None,
    transfer_peaks: dict[str, list[int]] | None = None,
) -> dict[str, Any]:
    """Fit polynomial pixels → cm⁻¹ à partir de paires de pics multi-substances.
    ...
    Args:
        transfer_peaks: Sous-ensemble de pics à utiliser pour le transfert
                        inter-instrument, sous forme d'indices dans peak_pairs.
                        Ex: {"Para": [0, 1, 3, 4, 7, 8]} pour sélectionner 6 pics.
                        None → tous les pics de toutes les substances.
        peak_pairs:     Dict de la forme
                        {"Substance": {"pixels": [...], "cm1": [...]}, ...}
        order:          Degré du polynôme (1 = linéaire, 2 = quadratique, …).
        artifact_path:  Si fourni, sauvegarde le JSON à cet emplacement.

    Returns:
        Artifact dict (compatible avec Calibrator).

    Example::

        peak_pairs = {
            "Para": {"pixels": [1462, 1408, 1041, 951, 631, 586],
                     "cm1":    [797,  858,  1168, 1324, 1562, 1648]},
            "Urea": {"pixels": [1677, 1265, 1102, 712, 585],
                     "cm1":    [546,  1014, 1127, 1625, 1650]},
            "AmSu": {"pixels": [1756, 1621, 1293, 568],
                     "cm1":    [450,  618,  974,  2260]},
        }
        artifact = build_calibration_from_pairs(peak_pairs, order=2,
                                                artifact_path="calib.json")
    """
    all_pixels: list[float] = []
    all_cm1: list[float] = []

    for substance, data in peak_pairs.items():
        px = data["pixels"]
        cm = data["cm1"]
        if len(px) != len(cm):
            raise ValueError(
                f"[{substance}] pixels et cm1 doivent avoir la même longueur "
                f"({len(px)} vs {len(cm)})."
            )
        all_pixels.extend(px)
        all_cm1.extend(cm)

    px_arr = np.array(all_pixels, dtype=float)
    cm_arr = np.array(all_cm1, dtype=float)

    # Normalisation pour améliorer la stabilité numérique du fit
    px_mean, px_std = px_arr.mean(), px_arr.std()
    px_norm = (px_arr - px_mean) / px_std
    coeffs_norm = np.polyfit(px_norm, cm_arr, order)

    # Dénormalisation : convertit les coeffs de l'espace normalisé vers l'espace
    # pixel brut, pour que polyval(coeffs, px_brut) soit correct partout.
    # Substitution px_norm = (px - px_mean) / px_std dans le polynôme.

    # Approche grille dense — robuste pour tout ordre
    px_dense = np.linspace(px_arr.min(), px_arr.max(), 4096)
    px_dense_norm = (px_dense - px_mean) / px_std
    cm1_dense = np.polyval(coeffs_norm, px_dense_norm)
    coeffs = np.polyfit(px_dense, cm1_dense, order)  # coeffs dans espace brut

    # Métriques — maintenant cohérentes
    cm1_pred = np.polyval(coeffs, px_arr)
    residuals = cm_arr - cm1_pred
    rmse = float(np.sqrt(np.mean(residuals**2)))

    # Conditionnement de la matrice de Vandermonde
    V = np.vander(px_arr, order + 1)
    cond = float(np.linalg.cond(V))

    artifact: dict[str, Any] = {
        "order": order,
        "coeffs": coeffs.tolist(),
        "n_points": len(all_pixels),
        "substances": list(peak_pairs.keys()),
        "metrics": {"rmse": rmse, "cond": cond},
        "peak_pairs": {s: {"pixels": v["pixels"], "cm1": v["cm1"]} for s, v in peak_pairs.items()},
        "transfer_peaks": transfer_peaks,
    }

    if cond > 1e6:
        warnings.warn(
            f"Conditionnement élevé ({cond:.2e}) — degré {order} potentiellement "
            f"instable avec {len(all_pixels)} points. Réduire l'ordre recommandé.",
            UserWarning,
            stacklevel=2,
        )
    if len(all_pixels) < 5 * (order + 1):
        warnings.warn(
            f"Ratio points/paramètres faible ({len(all_pixels)}/{order+1}) — "
            f"risque d'overfitting.",
            UserWarning,
            stacklevel=2,
        )
    if artifact_path is not None:
        Path(artifact_path).write_text(json.dumps(artifact, indent=2), encoding="utf-8")
        print(
            f"Artifact sauvegardé → {artifact_path}  "
            f"(n={len(all_pixels)}, order={order}, RMSE={rmse:.2f} cm⁻¹)"
        )

    return artifact


# ─────────────────────────────────────────────────────────────────────────────
# Transfert inter-instrument
# ─────────────────────────────────────────────────────────────────────────────


def _invert_poly_for_cm1(
    cm1_targets: np.ndarray,
    coeffs: list[float],
    order: int,
    pixel_range: tuple[float, float] = (0.0, 2048.0),
) -> np.ndarray:
    """Trouve les pixels correspondant à des valeurs cm⁻¹ données par inversion
    numérique du polynôme de calibration (Newton-Raphson + grille initiale).

    Utilisé pour retrouver les pixels *de référence* (appareil maître) associés
    aux cm⁻¹ des pics fournis par l'utilisateur externe.
    """

    px_grid = np.linspace(pixel_range[0], pixel_range[1], 4096)
    cm1_grid = np.polyval(coeffs, px_grid)

    results = []
    for target in cm1_targets:
        # Cherche un encadrement par balayage
        diff = cm1_grid - target
        sign_changes = np.where(np.diff(np.sign(diff)))[0]
        if len(sign_changes) == 0:
            raise ValueError(
                f"Impossible d'inverser le polynôme pour cm⁻¹={target:.1f} — "
                f"hors de la plage [{cm1_grid.min():.0f}, {cm1_grid.max():.0f}]."
            )
        i = sign_changes[0]
        root = brentq(lambda px: np.polyval(coeffs, px) - target, px_grid[i], px_grid[i + 1])
        results.append(root)
    return np.array(results)


def show_transfer_reference(
    foreign_spectrum_x: np.ndarray,
    foreign_spectrum_y: np.ndarray,
    artifact: dict[str, Any] | str,
    master_spectrum: np.ndarray | str | Path | None = None,
    mode: str = "pixels",
    figsize: tuple[float, float] = (13, 4),
) -> dict[str, Any]:
    """Affiche le spectre de référence (Para maître) superposé au spectre
    étranger, avec les pics de transfert annotés.

    Normalise les deux spectres entre 0 et 1 pour la superposition.
    L'utilisateur identifie visuellement les pics sur son spectre, puis
    appelle ``collect_transfer_pixels()`` dans la cellule suivante.

    Args:
        foreign_spectrum_x:  Axe pixel du spectre étranger (1-D).
        foreign_spectrum_y:  Intensités du spectre étranger (1-D).
                             Normalisé automatiquement si nécessaire.
        artifact:            Chemin JSON ou dict de l'artifact maître.
        master_spectrum:     Spectre maître (Para) sous forme de :
                             - array (N, 2) colonnes [pixel, intensité],
                             - chemin vers un CSV deux colonnes,
                             - ``None`` → spectre maître non affiché
                               (utile si indisponible).
        mode:                ``'pixels'`` → pics annotés par leur pixel maître.
                             ``'cm1'``    → pics annotés par leur valeur cm⁻¹.
        figsize:             Taille de la figure.

    Returns:
        Dict de contexte à passer à ``collect_transfer_pixels()``.
        Contient les pics de référence attendus et le spectre normalisé.

    Example::

        ctx = show_transfer_reference(
            foreign_spectrum_x=f_px,
            foreign_spectrum_y=f_int,
            artifact="Optech_calib.json",
            master_spectrum="para_master.csv",
            mode="pixels",
        )
        # → l'utilisateur note les 6 pixels sur son spectre
        validated = collect_transfer_pixels(ctx, [312, 405, 688, 801, 1023, 1187])
        cal = adapt_to_foreign_instrument("Optech_calib.json", validated)
    """

    # ── Charger l'artifact ───────────────────────────────────────────────────
    if isinstance(artifact, (str, Path)):
        art: dict[str, Any] = json.loads(Path(artifact).read_text(encoding="utf-8"))
    else:
        art = artifact

    peak_pairs_master: dict = art.get("peak_pairs", {})
    transfer_peaks: dict | None = art.get("transfer_peaks")

    if not peak_pairs_master:
        raise ValueError(
            "L'artifact ne contient pas de 'peak_pairs'.\n"
            "Regénère-le avec build_calibration_from_pairs(transfer_peaks=...)."
        )
    if "Para" not in peak_pairs_master:
        raise ValueError("L'artifact ne contient pas de pics 'Para'.")

    para_pixels: list[float] = [float(p) for p in peak_pairs_master["Para"]["pixels"]]
    para_cm1: list[float] = [float(c) for c in peak_pairs_master["Para"]["cm1"]]

    # Sélection des pics de transfert
    if transfer_peaks is not None and "Para" in transfer_peaks:
        indices = transfer_peaks["Para"]
        ref_pixels = [para_pixels[i] for i in indices]
        ref_cm1 = [para_cm1[i] for i in indices]
    else:
        ref_pixels = para_pixels
        ref_cm1 = para_cm1

    n_peaks = len(ref_pixels)

    # ── Normaliser le spectre étranger ───────────────────────────────────────
    f_x = np.asarray(foreign_spectrum_x, dtype=float)
    f_y_raw = np.asarray(foreign_spectrum_y, dtype=float)
    f_y, already_normed = _normalize_spectrum(f_y_raw)
    if not already_normed:
        print(
            f"[INFO] Spectre étranger normalisé 0–1 "
            f"(min={f_y_raw.min():.3g}, max={f_y_raw.max():.3g})."
        )

        # ── Détecter les pics du spectre étranger ────────────────────────────────
    y_arr = np.asarray(f_y, dtype=float)
    dynamic_range = float(np.max(y_arr) - np.min(y_arr))
    peaks_idx, _ = find_peaks(y_arr, prominence=dynamic_range * 0.05, distance=20)
    foreign_peak_pixels = [float(f_x[i]) for i in peaks_idx]

    # ── Figure ───────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=figsize)

    # Spectre étranger
    ax.plot(f_x, f_y, color="#4c9be8", lw=1.1, label="Votre spectre", zorder=2)

    # Pics détectés sur le spectre étranger
    for px in foreign_peak_pixels:
        y_at = float(np.interp(px, f_x, f_y))
        ax.plot(px, y_at, marker="v", color="#4c9be8", markersize=5, zorder=5)
        ax.annotate(
            f"{px:.0f}",
            xy=(px, y_at),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=6.5,
            color="#4c9be8",
        )
    # ── Charger et normaliser le spectre maître ──────────────────────────────
    m_x: np.ndarray | None = None
    m_y: np.ndarray | None = None

    if master_spectrum is not None:
        if isinstance(master_spectrum, (str, Path)):
            ms_data = np.loadtxt(master_spectrum, delimiter=",", skiprows=1)
        else:
            ms_data = np.asarray(master_spectrum, dtype=float)
        if ms_data.ndim != 2 or ms_data.shape[1] < 2:
            raise ValueError("master_spectrum doit avoir deux colonnes [pixel, intensité].")
        m_x = ms_data[:, 0]
        m_y, _ = _normalize_spectrum(ms_data[:, 1])

    # ── Figure ───────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=figsize)

    # Spectre étranger
    ax.plot(f_x, f_y, color="#4c9be8", lw=1.1, label="Votre spectre", zorder=2)

    # Pics détectés sur le spectre étranger
    for px in foreign_peak_pixels:
        y_at = float(np.interp(px, f_x, f_y))
        ax.plot(px, y_at, marker="v", color="#4c9be8", markersize=5, zorder=5)
        ax.annotate(
            f"{px:.0f}",
            xy=(px, y_at),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=6.5,
            color="#4c9be8",
        )
    # Spectre maître (Para) si disponible
    if m_x is not None and m_y is not None:
        ax.plot(
            m_x,
            m_y,
            color="#e07b39",
            lw=1.1,
            alpha=0.75,
            label="Para maître (référence)",
            zorder=1,
        )

    # Traits verticaux + annotations des pics de référence
    for i, (px_m, cm) in enumerate(zip(ref_pixels, ref_cm1), start=1):
        label_val = f"{int(round(px_m))} px" if mode == "pixels" else f"{cm:.0f} cm⁻¹"
        ax.axvline(
            px_m if mode == "pixels" else px_m,
            color="#cc3333",
            lw=0.9,
            ls="--",
            alpha=0.7,
            zorder=3,
        )
        # Annotation avec numéro + valeur
        ax.text(
            px_m,
            1.01,
            f"#{i}\n{label_val}",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=7,
            color="#cc3333",
            rotation=0,
        )

    ax.set_xlabel("Pixel (maître)" if mode == "pixels" else "Pixel / cm⁻¹ (référence)")
    ax.set_ylabel("Intensité normalisée")
    ax.set_title(
        f"Identification des {n_peaks} pics de transfert — "
        f"mode {'pixel maître' if mode == 'pixels' else 'cm⁻¹'}",
        fontsize=10,
    )
    ax.set_ylim(-0.05, 1.18)
    ax.legend(fontsize=8, loc="upper right")
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.1f"))
    plt.tight_layout()
    plt.show()

    print(
        f"\nIdentifiez les {n_peaks} pics numérotés (#1 à #{n_peaks}) "
        f"sur VOTRE spectre (axe bleu), puis appelez :\n\n"
        f"    validated = collect_transfer_pixels(ctx, [px1, px2, ..., px{n_peaks}])\n"
    )

    # Contexte retourné pour collect_transfer_pixels
    return {
        "ref_pixels": ref_pixels,
        "ref_cm1": ref_cm1,
        "mode": mode,
        "n_peaks": n_peaks,
        "foreign_x": f_x,
        "foreign_y": f_y,  # version normalisée
        "foreign_peak_pixels": foreign_peak_pixels,
    }


def collect_transfer_pixels(
    ctx: dict[str, Any],
    foreign_pixels: list[float],
    figsize: tuple[float, float] = (13, 4),
) -> dict[str, dict[str, list[float]]]:
    """Enregistre les pixels étrangers saisis et affiche un plot de vérification.

    Args:
        ctx:             Dict retourné par ``show_transfer_reference()``.
        foreign_pixels:  Liste des pixels étrangers dans le même ordre que les
                         pics numérotés (#1, #2, …) sur le plot précédent.
                         Doit contenir exactement ``ctx['n_peaks']`` valeurs.

    Returns:
        Dict de paires validées prêt pour ``adapt_to_foreign_instrument()``.

    Raises:
        ValueError: Si le nombre de pixels ne correspond pas au nombre de pics.

    Example::

        validated = collect_transfer_pixels(ctx, [312, 405, 688, 801, 1023, 1187])
        cal = adapt_to_foreign_instrument("Optech_calib.json", validated)
    """
    n_peaks = ctx["n_peaks"]
    ref_pxs = ctx["ref_pixels"]
    ref_cm1 = ctx["ref_cm1"]
    mode = ctx["mode"]
    f_x = ctx["foreign_x"]
    f_y = ctx["foreign_y"]

    if len(foreign_pixels) != n_peaks:
        raise ValueError(
            f"{n_peaks} pixels attendus, {len(foreign_pixels)} fournis.\n"
            f"Fournissez exactement : [px1, px2, ..., px{n_peaks}]"
        )

    foreign_pixels = [float(p) for p in foreign_pixels]

    # ── Plot de vérification ─────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(f_x, f_y, color="#4c9be8", lw=1.1, label="Votre spectre")

    for i, (f_px, px_m, cm) in enumerate(zip(foreign_pixels, ref_pxs, ref_cm1), start=1):
        ax.axvline(f_px, color="#cc3333", lw=1.0, ls="--", alpha=0.8)
        ax.text(
            f_px,
            1.01,
            f"#{i}\n{int(round(f_px))} px",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=7,
            color="#cc3333",
        )

    ax.set_xlabel("Pixel (votre appareil)")
    ax.set_ylabel("Intensité normalisée")
    ax.set_title("Vérification — vos pixels de transfert", fontsize=10)
    ax.set_ylim(-0.05, 1.18)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.show()

    # Résumé console
    header = f"  {'#':>3}  {'Référence':>18}  {'Votre pixel':>12}"
    print(header)
    print("  " + "─" * (len(header) - 2))
    for i, (f_px, px_m, cm) in enumerate(zip(foreign_pixels, ref_pxs, ref_cm1), start=1):
        ref_str = f"px maître {int(round(px_m))}" if mode == "pixels" else f"{cm:.0f} cm⁻¹"
        print(f"  #{i:>2}  {ref_str:>18}  {int(round(f_px)):>12} px")

    print("\n→ Si correct, appelez adapt_to_foreign_instrument(artifact, validated).")

    # ── Construire le dict de retour ─────────────────────────────────────────
    if mode == "pixels":
        return {"Para": {"pixels_foreign": foreign_pixels, "pixels_master": ref_pxs}}
    else:
        return {"Para": {"pixels": foreign_pixels, "cm1": ref_cm1}}


def adapt_to_foreign_instrument(
    artifact: dict[str, Any] | str,
    foreign_peak_pairs: dict[str, dict[str, list[float]]],
    transfer_order: int = 1,
    response_file: str | None = None,
    save_artifact: str | None = None,
    pixel_range: tuple[float, float] = (0.0, 2048.0),
) -> "Calibrator":
    """Adapte un artifact de calibration existant à un instrument externe.

    L'utilisateur fournit des paires issues de ``collect_transfer_pixels()``
    (via ``show_transfer_reference``) pour au moins une substance de référence.
    La fonction :

    1. Détermine les pixels maîtres correspondants :
       - Mode A (``pixels_foreign`` / ``pixels_master``) : directement fournis.
       - Mode B (``pixels`` / ``cm1``) : par inversion numérique du polynôme.
    2. Fit une fonction de transfert pixel_étranger → pixel_maître
       (polynôme de degré ``transfer_order``, 1 = affine recommandé).
    3. Compose les deux polynômes en un seul pixel_étranger → cm⁻¹
       par rééchantillonnage sur grille dense.

    Args:
        artifact:            Chemin vers un JSON ou dict déjà chargé.
        foreign_peak_pairs:  Dict produit par ``collect_transfer_pixels()``.
                             Format Mode A : ``{"Para": {"pixels_foreign": [...],
                             "pixels_master": [...]}}``.
                             Format Mode B : ``{"Para": {"pixels": [...],
                             "cm1": [...]}}``.
                             Au moins une substance reconnue requise.
        transfer_order:      Degré du polynôme de transfert (1 recommandé).
        response_file:       Fichier de correction de réponse instrumentale
                             de l'appareil étranger (optionnel).
        save_artifact:       Chemin pour sauvegarder le nouvel artifact JSON
                             (optionnel).
        pixel_range:         Plage pixel de l'appareil maître pour l'inversion
                             numérique en Mode B (défaut : 0–2048).

    Returns:
        ``Calibrator`` prêt à l'emploi pour l'appareil étranger.

    Raises:
        FileNotFoundError: Si le chemin artifact est invalide.
        ValueError:        Si aucune substance reconnue, format invalide,
                           mélange Mode A/B, ou pas assez de points.

    Example::

        # Après show_transfer_reference + collect_transfer_pixels :
        cal = adapt_to_foreign_instrument(
            artifact="Optech_calib.json",
            foreign_peak_pairs=validated,
            transfer_order=1,
            save_artifact="foreign_calib.json",
        )
        x_cal, y_corr, _ = cal.apply(foreign_pixels, foreign_intensities)
        print(cal.summary())
    """
    # ── 1. Charger l'artifact maître ─────────────────────────────────────────
    if isinstance(artifact, (str, Path)):
        p = Path(artifact)
        if not p.exists():
            raise FileNotFoundError(
                f"Artifact introuvable : {p}\n"
                "Lance build_calibration_from_pairs() pour le créer."
            )
        master_artifact: dict[str, Any] = json.loads(p.read_text(encoding="utf-8"))
    else:
        master_artifact = artifact

    master_coeffs: list[float] = master_artifact["coeffs"]
    master_order: int = int(master_artifact["order"])
    known_substances: list[str] = master_artifact.get("substances", [])

    # ── 2. Valider les substances ────────────────────────────────────────────
    unrecognized = [s for s in foreign_peak_pairs if s not in known_substances]
    if unrecognized:
        warnings.warn(
            f"Substances non reconnues ignorées : {unrecognized}. "
            f"Substances valides : {known_substances}.",
            UserWarning,
            stacklevel=2,
        )
    valid_pairs = {s: v for s, v in foreign_peak_pairs.items() if s in known_substances}
    if not valid_pairs:
        raise ValueError(
            f"Aucune substance reconnue dans foreign_peak_pairs. "
            f"Fournir au moins une parmi : {known_substances}."
        )

    # ── 3. Collecter les paires selon le format (Mode A ou B) ────────────────
    foreign_px: list[float] = []
    master_px_direct: list[float] = []  # Mode A
    cm1_ref: list[float] = []  # Mode B
    mode_a = False

    for substance, data in valid_pairs.items():
        if "pixels_foreign" in data:
            # Mode A — pixels étrangers ↔ pixels maîtres (depuis collect_transfer_pixels)
            mode_a = True
            pf = data["pixels_foreign"]
            pm = data["pixels_master"]
            if len(pf) != len(pm):
                raise ValueError(
                    f"[{substance}] pixels_foreign et pixels_master doivent "
                    f"avoir la même longueur ({len(pf)} vs {len(pm)})."
                )
            foreign_px.extend(pf)
            master_px_direct.extend(pm)

        elif "pixels" in data and "cm1" in data:
            # Mode B — pixels étrangers ↔ cm⁻¹ standards
            pf = data["pixels"]
            cm = data["cm1"]
            if len(pf) != len(cm):
                raise ValueError(
                    f"[{substance}] pixels et cm1 doivent avoir la même "
                    f"longueur ({len(pf)} vs {len(cm)})."
                )
            foreign_px.extend(pf)
            cm1_ref.extend(cm)

        else:
            raise ValueError(
                f"[{substance}] format non reconnu. Attendu :\n"
                "  Mode A : {'pixels_foreign': [...], 'pixels_master': [...]}\n"
                "  Mode B : {'pixels': [...], 'cm1': [...]}"
            )

    if mode_a and cm1_ref:
        raise ValueError(
            "Mélange de formats Mode A et Mode B détecté dans foreign_peak_pairs. "
            "Utiliser un seul mode par appel."
        )

    # ── 4. Vérification du nombre de points ──────────────────────────────────
    n_pts = len(foreign_px)
    min_pts = transfer_order + 1
    if n_pts < min_pts:
        raise ValueError(
            f"transfer_order={transfer_order} requiert au moins {min_pts} "
            f"point(s), {n_pts} fourni(s)."
        )
    if n_pts < 3 * (transfer_order + 1):
        warnings.warn(
            f"Peu de points de transfert ({n_pts}) pour un ordre "
            f"{transfer_order} — risque d'overfitting. "
            "Ajouter des pics ou réduire transfer_order.",
            UserWarning,
            stacklevel=2,
        )

    # ── 5. Obtenir les pixels maîtres ────────────────────────────────────────
    if mode_a:
        master_px_arr = np.array(master_px_direct, dtype=float)
    else:
        cm1_arr = np.array(cm1_ref, dtype=float)
        master_px_arr = _invert_poly_for_cm1(
            cm1_arr, master_coeffs, master_order, pixel_range=pixel_range
        )

    # ── 6. Fit de la fonction de transfert pixel_étranger → pixel_maître ─────
    foreign_px_arr = np.array(foreign_px, dtype=float)

    fp_mean, fp_std = foreign_px_arr.mean(), foreign_px_arr.std()
    if fp_std < 1e-9:
        fp_std = 1.0
    fp_norm = (foreign_px_arr - fp_mean) / fp_std

    transfer_coeffs_norm = np.polyfit(fp_norm, master_px_arr, transfer_order)

    # Métriques de transfert
    master_px_pred_check = np.polyval(transfer_coeffs_norm, fp_norm)
    transfer_rmse_px = float(np.sqrt(np.mean((master_px_arr - master_px_pred_check) ** 2)))
    cm1_pred_check = np.polyval(master_coeffs, master_px_pred_check)
    cm1_reference = (
        np.polyval(master_coeffs, master_px_arr)  # Mode A : cm⁻¹ recalculés
        if mode_a
        else np.array(cm1_ref, dtype=float)  # Mode B : cm⁻¹ fournis
    )
    transfer_rmse_cm1 = float(np.sqrt(np.mean((cm1_reference - cm1_pred_check) ** 2)))

    # ── 7. Composition pixel_étranger → cm⁻¹ ────────────────────────────────
    composed_order = master_order + transfer_order
    fp_grid_norm = np.linspace(fp_norm.min() - 1.0, fp_norm.max() + 1.0, 2048)
    mp_grid = np.polyval(transfer_coeffs_norm, fp_grid_norm)
    cm1_grid = np.polyval(master_coeffs, mp_grid)
    fp_grid = fp_grid_norm * fp_std + fp_mean
    composed_coeffs = np.polyfit(fp_grid, cm1_grid, composed_order)

    # ── 8. Construire l'artifact et le Calibrator ─────────────────────────────
    new_artifact: dict[str, Any] = {
        "order": composed_order,
        "coeffs": composed_coeffs.tolist(),
        "n_points": n_pts,
        "substances": list(valid_pairs.keys()),
        "metrics": {
            "rmse": transfer_rmse_cm1,
            "transfer_rmse_px": transfer_rmse_px,
            "cond": float(np.linalg.cond(np.vander(foreign_px_arr, composed_order + 1))),
        },
        "provenance": {
            "type": "transfer_from_master",
            "transfer_mode": "A_pixel" if mode_a else "B_cm1",
            "master_substances": known_substances,
            "transfer_order": transfer_order,
            "norm_mean": fp_mean,
            "norm_std": fp_std,
        },
    }

    if save_artifact is not None:
        Path(save_artifact).write_text(json.dumps(new_artifact, indent=2), encoding="utf-8")
        print(
            f"Artifact transféré sauvegardé → {save_artifact}  "
            f"(n={n_pts}, transfer_order={transfer_order}, "
            f"RMSE={transfer_rmse_cm1:.2f} cm⁻¹)"
        )

    instance = Calibrator(response_file=response_file)
    instance._artifact = new_artifact
    instance._coeffs = new_artifact["coeffs"]
    instance._order = composed_order
    return instance


# ─────────────────────────────────────────────────────────────────────────────
# Calibrator
# ─────────────────────────────────────────────────────────────────────────────


class Calibrator:
    """Calibration axe X (pixels → cm⁻¹) et correction de réponse instrumentale Y.

    Peut être initialisé de trois façons :

    1. **Depuis un artifact JSON** (produit par ``build_calibration_from_pairs``) ::

           cal = Calibrator(calib_artifact="calib.json")

    2. **Depuis des paires de pics directement** (sans fichier intermédiaire) ::

           cal = Calibrator.from_peak_pairs(peak_pairs, order=2)

    3. **Sans calibration axe X** (correction Y uniquement) ::

           cal = Calibrator(response_file="response.txt")

    Args:
        calib_artifact:  Chemin vers un artifact JSON.  ``None`` → pas de
                         calibration axe X.
        response_file:   Chemin vers le fichier texte de réponse instrumentale
                         (colonnes ``Wavenumber``  ``CalibFactor``).
                         ``None`` → pas de correction Y.
    """

    def __init__(
        self,
        calib_artifact: str | None = None,
        response_file: str | None = None,
    ) -> None:
        self.response_file = response_file
        self._artifact: dict[str, Any] | None = None
        self._coeffs: list[float] | None = None
        self._order: int = 1

        if calib_artifact is not None:
            p = Path(calib_artifact)
            if not p.exists():
                raise FileNotFoundError(
                    f"Artifact introuvable : {p}\n"
                    "Lance build_calibration_from_pairs() pour le créer."
                )
            self._artifact = json.loads(p.read_text(encoding="utf-8"))
            self._coeffs = self._artifact["coeffs"]
            self._order = int(self._artifact["order"])

    # ------------------------------------------------------------------
    # Constructeur alternatif
    # ------------------------------------------------------------------

    @classmethod
    def from_peak_pairs(
        cls,
        peak_pairs: dict[str, dict[str, list[float]]],
        order: int = 2,
        response_file: str | None = None,
        save_artifact: str | None = None,
    ) -> "Calibrator":
        """Construit un Calibrator directement depuis les paires de pics.

        Args:
            peak_pairs:    Dict ``{"Substance": {"pixels": [...], "cm1": [...]}}``
            order:         Degré du polynôme de calibration.
            response_file: Chemin vers le fichier de réponse instrumentale (optionnel).
            save_artifact: Si fourni, sauvegarde l'artifact JSON à ce chemin.

        Returns:
            Instance de Calibrator prête à l'emploi.

        Example::

            cal = Calibrator.from_peak_pairs(peak_pairs, order=2,
                                             response_file="response.txt")
            x_cal, y_corr, _ = cal.apply(pixels, intensities)
        """
        artifact = build_calibration_from_pairs(
            peak_pairs, order=order, artifact_path=save_artifact
        )
        instance = cls(response_file=response_file)
        instance._artifact = artifact
        instance._coeffs = artifact["coeffs"]
        instance._order = artifact["order"]
        return instance

    # ------------------------------------------------------------------
    # API principale
    # ------------------------------------------------------------------

    def apply_with_report(
        self,
        x: np.ndarray,
        y: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, dict[str, Any]]:
        """Applique la calibration et retourne un rapport diagnostique.

        Clés du rapport (stables) :
            ``ok``, ``schema``, ``order``, ``coeffs``, ``rmse``, ``cond``.

        Returns:
            ``(x_calibrated, y_corrected, coeffs_array_or_None, report_dict)``
        """
        report: dict[str, Any] = {
            "ok": True,
            "schema": "none",
            "order": self._order,
            "coeffs": self._coeffs,
            "rmse": float("nan"),
            "cond": float("nan"),
        }

        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)

        coeffs_arr: np.ndarray | None = None
        x_cal = x.copy()

        if self._coeffs is not None:
            x_cal = _apply_poly(x, self._coeffs, self._order)
            coeffs_arr = np.asarray(self._coeffs, dtype=float)
            report["schema"] = "artifact_poly"
            if self._artifact is not None:
                m = self._artifact.get("metrics", {})
                report["rmse"] = float(m.get("rmse", float("nan")))
                report["cond"] = float(m.get("cond", float("nan")))

        y_corr = y.copy()
        if self.response_file:
            y_corr = correct_instrument_response(x_cal, y_corr, self.response_file)
            report["schema"] = "response_only" if report["schema"] == "none" else "combined"

        return x_cal, y_corr, coeffs_arr, report

    def apply(
        self,
        x: np.ndarray,
        y: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Applique la calibration. Wrapper léger autour de ``apply_with_report``.

        Returns:
            ``(x_calibrated, y_corrected, coeffs_or_None)``
        """
        x_cal, y_corr, coeffs, _report = self.apply_with_report(x, y)
        return x_cal, y_corr, coeffs

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def summary(self) -> str:
        """Résumé lisible de la configuration de calibration."""
        lines = ["── Calibrator ──────────────────────────────"]
        if self._coeffs is not None:
            lines.append(f"  Axe X  : polynôme degré {self._order}")
            lines.append(f"  Coeffs : {[f'{c:.6g}' for c in self._coeffs]}")
            if self._artifact:
                m = self._artifact.get("metrics", {})
                lines.append(f"  RMSE   : {m.get('rmse', float('nan')):.3f} cm⁻¹")
                lines.append(f"  Points : {self._artifact.get('n_points', '?')}")
                lines.append(f"  Subst. : {self._artifact.get('substances', [])}")
        else:
            lines.append("  Axe X  : aucune calibration")
        if self.response_file:
            lines.append(f"  Axe Y  : correction réponse ({self.response_file})")
        else:
            lines.append("  Axe Y  : aucune correction")
        lines.append("────────────────────────────────────────────")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"Calibrator(order={self._order}, "
            f"has_axis_cal={self._coeffs is not None}, "
            f"has_response={self.response_file is not None})"
        )
