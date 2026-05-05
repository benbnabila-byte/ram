# Base de données Flanagan & Glavin

Flanagan, A.R., Glavin, F.G. Open-source Raman spectra of chemical compounds
for active pharmaceutical ingredient development.
*Sci Data* **12**, 498 (2025). https://doi.org/10.1038/s41597-025-04848-6

## Version utilisée dans ce projet

Les fichiers CSV proviennent d'une **version convertie** de la base de données originale
(format wide → format long, un fichier par spectre).

32 composés chimiques, ~100–130 spectres chacun (sauf cyclohexane avec 145)

## Procédure de conversion

Les données ont été converties depuis le [CSV original](https://doi.org/10.6084/m9.figshare.27931131) (colonnes = nombres d'onde,
dernière colonne = label) vers le format individuel à l'aide d'un script Python.

## Notes qualité

- Plage couverte: 150–3425 cm⁻¹ (bruit parfois visible au-dessus de 3200 cm⁻¹)
- Résolution: 1 cm⁻¹ (3276 données/spectre)
- Cyclohexane : utilisé pour la calibration, donc plus de spectres
