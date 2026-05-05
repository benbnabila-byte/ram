# Data

Ce dossier contient toutes les données de spectres Raman utilisées dans la plateforme. Les ensembles de données sont séparés selon leur provenance : `external`, `raw` ou `preprocessed` (à venir).

## `external/`

Données provenant de sources externes au projet.

- `optech_preproject/` : spectres acquis avec la sonde d'Optech **avant** le début du projet (carottes, Tylenol)
- `rruff_reduced/` : sous-ensemble de la base de données [**RRUFF**](https://www.rruff.net/) (minéraux), exporté en fichiers `.csv`
- `rruff_less_reduced/` : sous-ensemble de la base de données [**RRUFF**](https://www.rruff.net/) (minéraux), exporté en fichiers `.csv`
- `flanagan_glavin/` : spectres de 32 composés chimiques (solvants/réactifs API) provenant de
  [**Flanagan & Glavin (2025)**](https://doi.org/10.1038/s41597-025-04848-6), convertis en fichiers `.csv`
- `sshade`: spectres provenant de la base de données [**SSHADE**](https://www.sshade.eu/) (solides), convertis en fichiers `.csv`

> D'autres bases de données pourront être ajoutées ici au besoin.

## `raw/`

Données brutes acquises pendant le projet (chez Optech).
Chaque campagne est regroupée par date (`YYYY-MM-DD/`).

Exemples :
- `2025-12-11/asc/` : mesures (paracétamol + contrôles).
- `2026-01-28/asc/` : mesures (paracétamol, urée, sulfate d'ammonium + mélanges + contrôles).

## Nomenclature (convention)

### Types d'échantillons (2e champ du nom)
- `S` : solide
- `A` : solution aqueuse à 1 composant (concentration en g/L incluse)
- `A2` : solution aqueuse à 2 composants (concentrations en g/L incluses)
- `L` : liquide
- `V` : vide (contrôle)

### Format de nommage — fichiers `.asc`
Convention générale :

`YYYYMMDD_HHhMM_<TYPE>_<MATERIAL>_<DETAILS>_m<idx>_<POWER>mW_<EXPOSURE>ms.asc`

Exemples :
- `20251211_11h22_A_Para_8gL_m1_100mW_400ms.asc`
- `20260128_13h18_A_Urea_90gL_m1_380mW_2000ms.asc`
- `20260128_14h58_A2_Para-AmSu_10gL-30gL_m2_380mW_2000ms.asc`

Notes :
- `<DETAILS>` peut contenir une ou plusieurs concentrations (`8gL`, `2.5gL`, `80gL-4.3gL`, etc.) ou des précisions (ex. `distant`).
- `m<idx>` correspond à un identifiant de mesure / répétition (selon la prise de données).

### Format de nommage — dossiers multi-fichiers (pré-projet)
Dans `external/optech_preproject/`, certaines acquisitions sont enregistrées sous forme de **dossiers** contenant plusieurs fichiers `0001.asc`, `0002.asc`, …

⚠️ Important : ces fichiers ne correspondent pas à des “spectres différents”.
Ils correspondent aux **répétitions d'un même spectre**, enregistrées **1 répétition par fichier** (`1 × Npoints`, ex. `1 × 2000`), plutôt que regroupées dans un seul fichier (`Nrep × Npoints`, ex. `100 × 2000`).

Convention :

`YYYYMMDD_HHhMM_S_<MATERIAL>_<PARAMS...>/0001.asc ...`

Exemple :
- `XXXXXXXX_XXhXX_S_Carrot_1mm_m1_100mW_400ms/0001.asc ...`

Ici, le nom du dossier encode la condition expérimentale, et chaque fichier numéroté est une répétition.
