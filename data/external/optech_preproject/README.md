# Spectres Optech — pré-projet

Ce dossier contient des spectres Raman partagés par **Marie-Maude (Optech)** le **13-11-2025**, acquis avec la sonde expérimentale avant le début officiel du projet.

Ces données servent principalement à des tests préliminaires (format des fichiers, gestion des répétitions, robustesse du pipeline).

---

## Carotte

- **Échantillon** : carotte
- **Paramètre varié** : distance sonde–échantillon
  Distances testées : 0, 0.5, 1, 1.5, 2 mm

- **Organisation des données** :
  - 1 condition expérimentale = 1 sous-dossier
  - Chaque sous-dossier correspond à un seul spectre
  - Les répétitions sont stockées séparément
  - **1 fichier `.asc` = 1 répétition**
  - Format typique : 1 × Npoints (≈ 2000 points)

- **Nombre de répétitions** :
  - 0 mm : 41 répétitions
  - 0.5 mm : 50 répétitions
  - 1 mm : 31 répétitions
  - 1.5 mm : 50 répétitions
  - 2 mm : 50 répétitions

Exemple de structure :

    XXXXXXXX_XXhXX_S_Carrot_1mm_m1_100mW_400ms/
        0001.asc
        0002.asc
        0003.asc
        ...

---

## Tylenol

- **Échantillon** : pilule de Tylenol
  (acétaminophène / paracétamol sous forme solide)
- **Distance sonde–échantillon** : similaire aux mesures prévues pour le SERS

- **Organisation des données** :
  - **1 fichier `.asc` = 1 spectre**
  - Chaque fichier contient directement **50 répétitions regroupées**
  - Format typique : Nrep × Npoints (≈ 50 × 2000)

- **Notes expérimentales** :
  - Saturation observée pour la mesure `m1`
  - Déplacement possible de la sonde entre les mesures `m7`, `m8` et `m9`
